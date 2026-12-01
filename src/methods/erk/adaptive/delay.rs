//! Adaptive Runge-Kutta methods for Delay Differential Equations (DDEs)

use crate::{
    dde::{DDE, DelayNumericalMethod},
    error::Error,
    interpolate::{Interpolation, interpolation_out_of_bounds},
    methods::{Adaptive, Delay, ExplicitRungeKutta, h_init::InitialStepSize},
    stats::Evals,
    status::Status,
    traits::{Real, State},
    utils::{constrain_step_size, validate_step_size_parameters},
};

use super::super::delay::initial_delay_values;

impl<
    const L: usize,
    T: Real,
    Y: State<T>,
    H: Fn(T) -> Y,
    const O: usize,
    const S: usize,
    const I: usize,
> DelayNumericalMethod<L, T, Y, H> for ExplicitRungeKutta<Delay, Adaptive, T, Y, O, S, I>
{
    fn init<F>(&mut self, dde: &F, t0: T, tf: T, y0: &Y, phi: &H) -> Result<Evals, Error<T, Y>>
    where
        F: DDE<L, T, Y> + ?Sized,
    {
        let mut evals = Evals::new();

        // DDE requires at least one lag
        if L == 0 {
            return Err(Error::NoLags);
        }

        // Init solver state
        self.t0 = t0;
        self.t = t0;
        self.y = y0.clone();
        self.dydt = y0.zeros_like();
        self.y_prev = y0.clone();
        self.dydt_prev = y0.zeros_like();
        self.k = core::array::from_fn(|_| y0.zeros_like());
        self.cont = core::array::from_fn(|_| y0.zeros_like());
        self.t_prev = self.t;
        self.y_prev = self.y.clone();
        self.status = Status::Initialized;
        self.steps = 0;
        self.stiffness_counter = 0;
        self.history.clear();
        self.h_prev = T::zero();

        let y_delayed = initial_delay_values(dde, t0, tf, y0, phi)?;

        // Initial derivative and seed history
        dde.diff(self.t, &self.y, &y_delayed, &mut self.dydt);
        evals.function += 1;
        self.dydt_prev = self.dydt.clone(); // Store initial state in history
        self.history
            .push_back((self.t, self.y.clone(), self.dydt.clone()));

        // Initial step size
        if self.h0 == T::zero() {
            // Adaptive step size for DDEs
            self.h0 = InitialStepSize::<Delay>::compute(
                dde, t0, tf, y0, self.order, &self.rtol, &self.atol, self.h_min, self.h_max, phi,
                &self.dydt, &mut evals,
            );
        }

        // Validate initial step size
        {
            let h0 =
                validate_step_size_parameters::<T, Y>(self.h0, self.h_min, self.h_max, t0, tf)?;
            self.h = (self.filter)(h0)
        }
        Ok(evals)
    }

    fn step<F>(&mut self, dde: &F, phi: &H) -> Result<Evals, Error<T, Y>>
    where
        F: DDE<L, T, Y> + ?Sized,
    {
        let mut evals = Evals::new();

        // Validate step size
        if self.h.abs() < self.h_prev.abs() * T::from_f64(1e-14).unwrap() {
            self.status = Status::Error(Error::StepSize {
                t: self.t,
                y: self.y.clone(),
            });
            return Err(Error::StepSize {
                t: self.t,
                y: self.y.clone(),
            });
        }

        // Max steps
        if self.steps >= self.max_steps {
            self.status = Status::Error(Error::MaxSteps {
                t: self.t,
                y: self.y.clone(),
            });
            return Err(Error::MaxSteps {
                t: self.t,
                y: self.y.clone(),
            });
        }
        self.steps += 1;

        let mut delayed = core::array::from_fn(|_| self.y.zeros_like());
        self.k[0].clone_from(&self.dydt);
        let result = (|| {
            for i in 1..self.stages {
                let t_stage = self.t + self.c[i] * self.h;
                let mut y_stage = self.y.clone();
                for j in 0..i {
                    y_stage.add_scaled(self.a[i][j] * self.h, &self.k[j]);
                }
                self.stage_delay_values(dde, t_stage, &y_stage, &mut delayed, phi, |t| {
                    self.dense_delay_value(t)
                })?;
                dde.diff(t_stage, &y_stage, &delayed, &mut self.k[i]);
                evals.function += 1;
            }

            let bh = self
                .bh
                .as_ref()
                .expect("adaptive ERK requires embedded weights");
            let mut y_high = self.y.clone();
            let mut y_low = self.y.clone();
            for i in 0..self.stages {
                y_high.add_scaled(self.b[i] * self.h, &self.k[i]);
                y_low.add_scaled(bh[i] * self.h, &self.k[i]);
            }

            let error = y_high.minus(&y_low);
            let err_norm = self
                .y
                .error_norm_inf(&y_high, &error, &self.atol, &self.rtol);
            let order = T::from_usize(self.order).expect("ERK order is representable");
            let mut scale = self.safety_factor * err_norm.powf(-T::one() / order);
            scale = scale.max(self.min_scale).min(self.max_scale);

            if err_norm <= T::one() {
                let dydt_new = if self.fsal {
                    self.k[S - 1].clone()
                } else {
                    let t_new = self.t + self.h;
                    self.stage_delay_values(dde, t_new, &y_high, &mut delayed, phi, |t| {
                        self.dense_delay_value(t)
                    })?;
                    let mut derivative = self.y.zeros_like();
                    dde.diff(t_new, &y_high, &delayed, &mut derivative);
                    evals.function += 1;
                    derivative
                };

                if let Some(bi) = &self.bi {
                    for i in S..I {
                        let t_stage = self.t + self.c[i] * self.h;
                        let mut y_stage = self.y.clone();
                        for j in 0..i {
                            y_stage.add_scaled(self.a[i][j] * self.h, &self.k[j]);
                        }
                        self.stage_delay_values(dde, t_stage, &y_stage, &mut delayed, phi, |t| {
                            self.dense_delay_value(t)
                        })?;
                        dde.diff(t_stage, &y_stage, &delayed, &mut self.k[i]);
                        evals.function += 1;
                    }

                    // Keep the accepted polynomial after the next trial overwrites the stages.
                    for (power, coefficient) in self.cont.iter_mut().enumerate() {
                        coefficient.fill(T::zero());
                        for (row, stage) in bi.iter().zip(&self.k) {
                            coefficient.add_scaled(row[power], stage);
                        }
                        coefficient.scale_by(self.h);
                    }
                }

                self.accept_delay_step(y_high, dydt_new);
                if let Status::RejectedStep = self.status {
                    self.stiffness_counter = 0;
                    scale = scale.min(T::one());
                }
                self.status = Status::Solving;
            } else {
                self.status = Status::RejectedStep;
                self.stiffness_counter += 1;
                if self.stiffness_counter >= self.max_rejects {
                    return Err(Error::Stiffness {
                        t: self.t,
                        y: self.y.clone(),
                    }
                    .into());
                }
            }

            self.h = (self.filter)(constrain_step_size(self.h * scale, self.h_min, self.h_max));
            Ok(())
        })();
        self.finish_delay_step(result, evals)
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
        self.h = (self.filter)(h);
    }
    fn status(&self) -> &Status<T, Y> {
        &self.status
    }
    fn set_status(&mut self, status: Status<T, Y>) {
        self.status = status;
    }
}

impl<T: Real, Y: State<T>, const O: usize, const S: usize, const I: usize>
    ExplicitRungeKutta<Delay, Adaptive, T, Y, O, S, I>
{
    fn dense_delay_value(&self, t: T) -> Y {
        if self.bi.is_none() {
            return self.hermite_delay_value(t);
        }
        let theta = (t - self.t_prev) / self.h_prev;
        let mut poly = self.cont[O - 1].clone();
        for term in self.cont[..O - 1].iter().rev() {
            poly.scale_by(theta);
            poly.add_scaled(T::one(), term);
        }
        self.y_prev.plus_scaled(theta, &poly)
    }
}

impl<T: Real, Y: State<T>, const O: usize, const S: usize, const I: usize> Interpolation<T, Y>
    for ExplicitRungeKutta<Delay, Adaptive, T, Y, O, S, I>
{
    /// Interpolates the solution at a given time `t_interp`.
    fn interpolate(&mut self, t_interp: T) -> Result<Y, Error<T, Y>> {
        if interpolation_out_of_bounds(t_interp, self.t_prev, self.t) {
            return Err(Error::OutOfBounds {
                t_interp,
                t_prev: self.t_prev,
                t_curr: self.t,
            });
        }
        if t_interp == self.t {
            return Ok(self.y.clone());
        }
        Ok(self.dense_delay_value(t_interp))
    }
}
