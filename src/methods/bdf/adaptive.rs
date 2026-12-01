use crate::{
    error::Error,
    interpolate::{Interpolation, interpolation_out_of_bounds},
    linalg::{Matrix, lin_solve, lu_decomp},
    methods::{Ordinary, h_init::InitialStepSize},
    ode::{ODE, OrdinaryNumericalMethod},
    stats::Evals,
    status::Status,
    traits::{Real, State},
    utils::{constrain_step_size, validate_step_size_parameters},
};

use super::{BACKWARD_DIFFERENTIATION_FORMULA_ROWS, BackwardDifferentiationFormula, MAX_ORDER};

impl<T: Real, Y: State<T>> BackwardDifferentiationFormula<Ordinary, T, Y> {
    fn scalar(value: f64) -> T {
        T::from_f64(value).expect("BackwardDifferentiationFormula constants must be representable as the solver scalar type")
    }

    fn order_scalar(order: usize) -> T {
        T::from_usize(order)
            .expect("BackwardDifferentiationFormula order constants must be representable as the solver scalar type")
    }

    fn init_coefficients(&mut self) {
        let kappa = [
            T::zero(),
            Self::scalar(-0.1850),
            -T::one() / Self::scalar(9.0),
            Self::scalar(-0.0823),
            Self::scalar(-0.0415),
            T::zero(),
        ];

        self.gamma[0] = T::zero();
        for order in 1..=MAX_ORDER {
            self.gamma[order] = self.gamma[order - 1] + T::one() / Self::order_scalar(order);
            self.alpha[order] = (T::one() - kappa[order]) * self.gamma[order];
            self.error_const[order] =
                kappa[order] * self.gamma[order] + T::one() / Self::order_scalar(order + 1);
        }
    }

    fn weighted_rms_norm(&self, value: &Y, scale: &Y) -> T {
        (value.component_div(scale).norm_squared() / Self::order_scalar(value.len())).sqrt()
    }

    fn scale_from(&self, y: &Y) -> Y {
        let mut scale = y.zeros_like();
        scale.map_components_mut(|i, s| {
            *s = self.atol[i] + self.rtol[i] * y.get_component(i).abs();
        });
        scale
    }

    fn predict(&self, order: usize) -> Y {
        let mut y_predict = self.y.zeros_like();
        for i in 0..=order {
            y_predict.add_scaled(T::one(), &self.d[i]);
        }
        y_predict
    }

    fn compute_psi(&self, order: usize) -> Y {
        let mut psi = self.y.zeros_like();
        for i in 1..=order {
            psi.add_scaled(self.gamma[i], &self.d[i]);
        }
        psi.scaled(T::one() / self.alpha[order])
    }

    fn compute_r(
        order: usize,
        factor: T,
    ) -> [[T; BACKWARD_DIFFERENTIATION_FORMULA_ROWS]; BACKWARD_DIFFERENTIATION_FORMULA_ROWS] {
        let mut r = [[T::zero(); BACKWARD_DIFFERENTIATION_FORMULA_ROWS];
            BACKWARD_DIFFERENTIATION_FORMULA_ROWS];
        for j in 0..=order {
            r[0][j] = T::one();
        }

        for i in 1..=order {
            for j in 1..=order {
                r[i][j] = (Self::order_scalar(i - 1) - factor * Self::order_scalar(j))
                    / Self::order_scalar(i);
            }
        }

        for i in 1..=order {
            for j in 1..=order {
                r[i][j] *= r[i - 1][j];
            }
        }

        r
    }

    fn save_dense_output(&mut self) {
        if self.dense_order.is_none() && self.t != self.t_prev {
            for i in 0..=self.order {
                self.dense_d[i].clone_from(&self.d[i]);
            }
            self.dense_order = Some(self.order);
        }
    }

    fn change_d(&mut self, order: usize, factor: T) {
        if factor == T::one() {
            return;
        }

        self.save_dense_output();
        let r = Self::compute_r(order, factor);
        let u = Self::compute_r(order, T::one());
        let mut ru = [[T::zero(); BACKWARD_DIFFERENTIATION_FORMULA_ROWS];
            BACKWARD_DIFFERENTIATION_FORMULA_ROWS];

        for i in 0..=order {
            for j in 0..=order {
                let mut sum = T::zero();
                for (k, u_row) in u.iter().enumerate().take(order + 1) {
                    sum += r[i][k] * u_row[j];
                }
                ru[i][j] = sum;
            }
        }

        let old = self.d.clone();
        for i in 0..=order {
            let mut transformed = self.y.zeros_like();
            for j in 0..=order {
                transformed.add_scaled(ru[j][i], &old[j]);
            }
            self.d[i] = transformed;
        }
    }

    fn factor_matrix(&mut self, c: T) -> bool {
        let dim = self.y.len();
        for i in 0..dim {
            for j in 0..dim {
                self.newton_matrix[(i, j)] = if i == j {
                    T::one() - c * self.jacobian[(i, j)]
                } else {
                    -c * self.jacobian[(i, j)]
                };
            }
        }

        lu_decomp(&mut self.newton_matrix, &mut self.ip).is_ok()
    }

    fn solve_system<F>(
        &mut self,
        ode: &F,
        t_new: T,
        y_predict: Y,
        c: T,
        psi: Y,
        scale: Y,
        evals: &mut Evals,
    ) -> (bool, usize, Y, Y)
    where
        F: ODE<T, Y> + ?Sized,
    {
        let mut d = self.y.zeros_like();
        let mut y = y_predict;
        let mut dy_norm_old: Option<T> = None;

        for iter in 0..self.max_newton_iter {
            ode.diff(t_new, &y, &mut self.dydt);
            evals.function += 1;

            let mut dy = self.dydt.scaled(c);
            dy.add_scaled(-T::one(), &psi);
            dy.add_scaled(-T::one(), &d);
            lin_solve(&self.newton_matrix, &mut dy, &self.ip);
            let dy_norm = self.weighted_rms_norm(&dy, &scale);

            let rate = dy_norm_old.map(|old| dy_norm / old);
            if let Some(rate) = rate {
                let remaining = self.max_newton_iter - iter;
                if rate >= T::one()
                    || rate.powf(Self::order_scalar(remaining)) / (T::one() - rate) * dy_norm
                        > self.newton_tol
                {
                    return (false, iter + 1, y, d);
                }
            }

            y.add_scaled(T::one(), &dy);
            d.add_scaled(T::one(), &dy);

            if dy_norm == T::zero()
                || rate.is_some_and(|rate| rate / (T::one() - rate) * dy_norm < self.newton_tol)
            {
                return (true, iter + 1, y, d);
            }

            dy_norm_old = Some(dy_norm);
        }

        (false, self.max_newton_iter, y, d)
    }

    fn step_too_small(&self) -> bool {
        let min_step = self
            .h_min
            .max(T::default_epsilon() * Self::scalar(10.0) * (self.t.abs() + T::one()));
        self.h.abs() < min_step
    }

    fn apply_step_factor(&mut self, order: usize, factor: T) {
        let h = (self.filter)(constrain_step_size(self.h * factor, self.h_min, self.h_max));
        self.change_d(order, h / self.h);
        self.h = h;
        self.n_equal_steps = 0;
        self.lu_valid = false;
    }
}

impl<T: Real, Y: State<T>> OrdinaryNumericalMethod<T, Y>
    for BackwardDifferentiationFormula<Ordinary, T, Y>
{
    fn init<F>(&mut self, ode: &F, t0: T, tf: T, y0: &Y) -> Result<Evals, Error<T, Y>>
    where
        F: ODE<T, Y> + ?Sized,
    {
        let mut evals = Evals::new();

        if self.h0 == T::zero() {
            self.h0 = InitialStepSize::<Ordinary>::compute(
                ode, t0, tf, y0, 1, &self.rtol, &self.atol, self.h_min, self.h_max, &mut evals,
            );
        }

        self.h = validate_step_size_parameters(self.h0, self.h_min, self.h_max, t0, tf)?;
        self.h = (self.filter)(self.h);
        self.init_coefficients();
        if self.newton_tol == T::zero() {
            let rtol = self.rtol.average();
            self.newton_tol = (Self::scalar(10.0) * T::default_epsilon() / rtol)
                .max(Self::scalar(0.03).min(rtol.sqrt()));
        }

        self.t = t0;
        self.y = y0.clone();
        self.t_prev = t0;
        self.y_prev = y0.clone();
        self.h_prev = self.h;
        self.order = 1;
        self.dense_order = None;
        self.n_equal_steps = 0;
        self.steps = 0;
        self.lu_valid = false;

        ode.diff(t0, y0, &mut self.dydt);
        evals.function += 1;

        let dim = y0.len();
        self.d = core::array::from_fn(|_| y0.zeros_like());
        self.d[0] = y0.clone();
        self.d[1] = self.dydt.scaled(self.h);
        self.jacobian = Matrix::zeros(dim, dim);
        self.newton_matrix = Matrix::zeros(dim, dim);
        self.ip = vec![0; dim];

        ode.jacobian(t0, y0, &mut self.jacobian);
        evals.jacobian += 1;

        self.status = Status::Initialized;
        Ok(evals)
    }

    fn step<F>(&mut self, ode: &F) -> Result<Evals, Error<T, Y>>
    where
        F: ODE<T, Y> + ?Sized,
    {
        let mut evals = Evals::new();

        if self.step_too_small() {
            let e = Error::StepSize {
                t: self.t,
                y: self.y.clone(),
            };
            self.status = Status::Error(e.clone());
            return Err(e);
        }

        if self.steps >= self.max_steps {
            let e = Error::MaxSteps {
                t: self.t,
                y: self.y.clone(),
            };
            self.status = Status::Error(e.clone());
            return Err(e);
        }

        let mut order = self.order;
        let mut step_accepted = false;
        let mut accepted_y = self.y.clone();
        let mut accepted_d = self.y.zeros_like();
        let mut accepted_error_norm = T::zero();
        let mut accepted_safety = T::one();

        while !step_accepted {
            if self.step_too_small() {
                let e = Error::StepSize {
                    t: self.t,
                    y: self.y.clone(),
                };
                self.status = Status::Error(e.clone());
                return Err(e);
            }

            let t_new = self.t + self.h;
            let y_predict = self.predict(order);
            let scale_predict = self.scale_from(&y_predict);
            let psi = self.compute_psi(order);
            let c = self.h / self.alpha[order];

            let mut converged = false;
            let mut n_iter = self.max_newton_iter;
            let mut y_new = y_predict.clone();
            let mut d = self.y.zeros_like();
            let mut jacobian_current = false;

            while !converged {
                if !self.lu_valid {
                    if !self.factor_matrix(c) {
                        converged = false;
                        break;
                    }
                    self.lu_valid = true;
                }

                (converged, n_iter, y_new, d) = self.solve_system(
                    ode,
                    t_new,
                    y_predict.clone(),
                    c,
                    psi.clone(),
                    scale_predict.clone(),
                    &mut evals,
                );

                if !converged {
                    if jacobian_current {
                        break;
                    }
                    ode.jacobian(t_new, &y_predict, &mut self.jacobian);
                    evals.jacobian += 1;
                    self.lu_valid = false;
                    jacobian_current = true;
                }
            }

            if !converged {
                self.apply_step_factor(order, Self::scalar(0.5));
                continue;
            }

            let safety = Self::scalar(0.9) * Self::order_scalar(2 * self.max_newton_iter + 1)
                / Self::order_scalar(2 * self.max_newton_iter + n_iter);
            let scale = self.scale_from(&y_new);
            let error = d.scaled(self.error_const[order]);
            let error_norm = self.weighted_rms_norm(&error, &scale);

            if error_norm > T::one() {
                let factor = self
                    .min_scale
                    .max(safety * error_norm.powf(-T::one() / Self::order_scalar(order + 1)));
                self.apply_step_factor(order, factor);
            } else {
                step_accepted = true;
                accepted_y = y_new;
                accepted_d = d;
                accepted_error_norm = error_norm;
                accepted_safety = safety;
            }
        }

        self.t_prev = self.t;
        self.y_prev = self.y.clone();
        self.h_prev = self.h;
        self.t += self.h;
        self.y = accepted_y;
        self.dense_order = None;
        self.steps += 1;
        self.n_equal_steps += 1;

        self.d[order + 2] = accepted_d.minus(&self.d[order + 1]);
        self.d[order + 1] = accepted_d.clone();
        for i in (0..=order).rev() {
            let next = self.d[i + 1].clone();
            self.d[i].add_scaled(T::one(), &next);
        }

        if self.n_equal_steps > order {
            let scale = self.scale_from(&self.y);
            let error_m_norm = if order > 1 {
                self.weighted_rms_norm(&self.d[order].scaled(self.error_const[order - 1]), &scale)
            } else {
                T::infinity()
            };
            let error_p_norm = if order < self.max_order {
                self.weighted_rms_norm(
                    &self.d[order + 2].scaled(self.error_const[order + 1]),
                    &scale,
                )
            } else {
                T::infinity()
            };

            let current_factor =
                accepted_error_norm.powf(-T::one() / Self::order_scalar(order + 1));
            let lower_factor = error_m_norm.powf(-T::one() / Self::order_scalar(order));
            let higher_factor = error_p_norm.powf(-T::one() / Self::order_scalar(order + 2));

            let mut best_factor = current_factor;
            let mut delta_order: isize = 0;
            if lower_factor > best_factor {
                best_factor = lower_factor;
                delta_order = -1;
            }
            if higher_factor > best_factor {
                best_factor = higher_factor;
                delta_order = 1;
            }

            if delta_order != 0 {
                self.save_dense_output();
                order = (order as isize + delta_order) as usize;
                self.order = order;
            }

            let factor = self.max_scale.min(accepted_safety * best_factor);
            self.apply_step_factor(order, factor);
        }

        self.status = Status::Solving;
        Ok(evals)
    }

    fn t(&self) -> T {
        self.t
    }

    fn y(&self) -> &Y {
        &self.y
    }

    fn t_prev(&self) -> T {
        self.t_prev
    }

    fn y_prev(&self) -> &Y {
        &self.y_prev
    }

    fn h(&self) -> T {
        self.h
    }

    fn set_h(&mut self, h: T) {
        let h = (self.filter)(h);
        if self.h != T::zero() {
            let factor = h / self.h;
            self.change_d(self.order, factor);
            self.n_equal_steps = 0;
            self.lu_valid = false;
        }
        self.h = h;
    }

    fn status(&self) -> &Status<T, Y> {
        &self.status
    }

    fn set_status(&mut self, status: Status<T, Y>) {
        self.status = status;
    }
}

impl<T: Real, Y: State<T>> Interpolation<T, Y> for BackwardDifferentiationFormula<Ordinary, T, Y> {
    fn interpolate(&mut self, t_interp: T) -> Result<Y, Error<T, Y>> {
        if interpolation_out_of_bounds(t_interp, self.t_prev, self.t) {
            return Err(Error::OutOfBounds {
                t_interp,
                t_prev: self.t_prev,
                t_curr: self.t,
            });
        }

        if self.h_prev == T::zero() {
            return Ok(self.y.clone());
        }

        let differences = match self.dense_order {
            Some(order) => &self.dense_d[..=order],
            None => &self.d[..=self.order],
        };
        let mut y_interp = differences[0].clone();
        let mut product = T::one();
        for (j, difference) in differences.iter().enumerate().skip(1) {
            let shift = self.t - self.h_prev * Self::order_scalar(j - 1);
            let denom = self.h_prev * Self::order_scalar(j);
            product = product * (t_interp - shift) / denom;
            y_interp.add_scaled(product, difference);
        }

        Ok(y_interp)
    }
}

#[cfg(all(test, feature = "nalgebra"))]
mod tests {
    use super::*;
    use crate::prelude::*;
    use nalgebra::{SVector, vector};

    struct ExponentialDecay {
        k: f64,
    }

    impl ODE<f64, SVector<f64, 1>> for ExponentialDecay {
        fn diff(&self, _t: f64, y: &SVector<f64, 1>, dydt: &mut SVector<f64, 1>) {
            dydt[0] = -self.k * y[0];
        }

        fn jacobian(&self, _t: f64, _y: &SVector<f64, 1>, j: &mut Matrix<f64>) {
            j[(0, 0)] = -self.k;
        }
    }

    #[test]
    fn backward_differentiation_formula_tracks_exponential_decay() {
        let system = ExponentialDecay { k: 1.0 };
        let backward_differentiation_formula: BackwardDifferentiationFormula<
            Ordinary,
            f64,
            SVector<f64, 1>,
        > = BackwardDifferentiationFormula::adaptive()
            .rtol(1e-7)
            .atol(1e-9);

        let results = IVP::ode(&system, 0.0, 1.0, vector![1.0])
            .method(backward_differentiation_formula)
            .solve()
            .unwrap();

        let actual = results.y.last().unwrap()[0];
        let expected = (-1.0_f64).exp();
        assert!((actual - expected).abs() < 1e-6);
    }

    #[test]
    fn backward_differentiation_formula_can_run_at_order_one() {
        let system = ExponentialDecay { k: 1.0 };
        let backward_differentiation_formula: BackwardDifferentiationFormula<
            Ordinary,
            f64,
            SVector<f64, 1>,
        > = BackwardDifferentiationFormula::adaptive()
            .max_order(1)
            .rtol(1e-7)
            .atol(1e-9);

        let results = IVP::ode(&system, 0.0, 1.0, vector![1.0])
            .method(backward_differentiation_formula)
            .solve()
            .unwrap();

        let actual = results.y.last().unwrap()[0];
        let expected = (-1.0_f64).exp();
        assert!(
            (actual - expected).abs() < 1e-4,
            "got {actual}, expected {expected}"
        );
    }
}
