//! Dormand–Prince explicit Runge–Kutta methods for Delay Differential Equations (DDEs)

use crate::{
    dde::{DDE, DelayNumericalMethod},
    error::Error,
    interpolate::Interpolation,
    methods::{Delay, DormandPrince, ExplicitRungeKutta, h_init::InitialStepSize},
    stats::Evals,
    status::Status,
    traits::{Real, State},
    utils::{constrain_step_size, validate_step_size_parameters},
};

use super::super::delay::{DelayStepError, initial_delay_values};

impl<
    const L: usize,
    T: Real,
    Y: State<T>,
    H: Fn(T) -> Y,
    const O: usize,
    const S: usize,
    const I: usize,
> DelayNumericalMethod<L, T, Y, H> for ExplicitRungeKutta<Delay, DormandPrince, T, Y, O, S, I>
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

        // Initialize solver state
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
        self.non_stiffness_counter = 0;
        self.history.clear();
        self.h_prev = T::zero();

        let y_delayed = initial_delay_values(dde, t0, tf, y0, phi)?;

        // Initial derivative
        dde.diff(self.t, &self.y, &y_delayed, &mut self.k[0]);
        self.dydt = self.k[0].clone();
        evals.function += 1;
        self.dydt_prev = self.dydt.clone();

        // Seed history
        self.history
            .push_back((self.t, self.y.clone(), self.dydt.clone()));

        // Initial step size
        if self.h0 == T::zero() {
            self.h0 = InitialStepSize::<Delay>::compute(
                dde, t0, tf, y0, self.order, &self.rtol, &self.atol, self.h_min, self.h_max, phi,
                &self.k[0], &mut evals,
            );
        }

        // Validate and set initial step size h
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

        // Check maximum number of steps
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
            let mut y_stage = self.y.clone();
            for i in 1..self.stages {
                let t_stage = self.t + self.c[i] * self.h;
                y_stage.clone_from(&self.y);
                for j in 0..i {
                    y_stage.add_scaled(self.a[i][j] * self.h, &self.k[j]);
                }
                self.lagvals(dde, t_stage, &y_stage, &mut delayed, phi)?;
                dde.diff(t_stage, &y_stage, &delayed, &mut self.k[i]);
                evals.function += 1;
            }

            let mut yseg = self.y.zeros_like();
            for i in 0..self.stages {
                yseg.add_scaled(self.b[i], &self.k[i]);
            }
            let y_new = self.y.plus_scaled(self.h, &yseg);

            // Dormand–Prince error estimation
            let er = self.er.expect("Dormand-Prince requires error weights");
            let n = self.y.len();
            let mut err2 = T::zero();
            let mut err_state = self.y.zeros_like();
            for (j, coefficient) in er.iter().enumerate().take(self.stages) {
                err_state.add_scaled(*coefficient, &self.k[j]);
            }
            let err_val = self
                .y
                .error_norm(&y_new, &err_state, &self.atol, &self.rtol);

            if let Some(bh) = &self.bh {
                let mut err2_state = yseg.clone();
                for (j, coefficient) in bh.iter().enumerate().take(self.stages) {
                    err2_state.add_scaled(-*coefficient, &self.k[j]);
                }
                err2 = self
                    .y
                    .error_norm(&y_new, &err2_state, &self.atol, &self.rtol);
            }
            let mut deno = err_val + T::from_f64(0.01).expect("0.01 is representable") * err2;
            if deno <= T::zero() {
                deno = T::one();
            }
            let err_norm = self.h.abs()
                * err_val
                * (T::one() / (deno * T::from_usize(n).expect("state dimension is representable")))
                    .sqrt();

            let order = T::from_usize(self.order).expect("ERK order is representable");
            let mut scale = self.safety_factor * err_norm.powf(-T::one() / order);
            scale = scale.max(self.min_scale).min(self.max_scale);

            if err_norm <= T::one() {
                let t_new = self.t + self.h;
                self.lagvals(dde, t_new, &y_new, &mut delayed, phi)?;
                let mut dydt_new = self.y.zeros_like();
                dde.diff(t_new, &y_new, &delayed, &mut dydt_new);
                evals.function += 1;

                let y_last_stage = y_stage;
                if self.bi.is_some() && I > S {
                    self.k[self.stages].clone_from(&dydt_new);
                    let mut y_stage = self.y.clone();
                    for i in S + 1..I {
                        y_stage.clone_from(&self.y);
                        for j in 0..i {
                            y_stage.add_scaled(self.a[i][j] * self.h, &self.k[j]);
                        }
                        let t_stage = self.t + self.c[i] * self.h;
                        self.lagvals(dde, t_stage, &y_stage, &mut delayed, phi)?;
                        dde.diff(t_stage, &y_stage, &delayed, &mut self.k[i]);
                        evals.function += 1;
                    }
                }

                // Stiffness detection (every 100 steps)
                let n_stiff_threshold = 100;
                if self.steps.is_multiple_of(n_stiff_threshold) {
                    let stdnum = yseg.diff_norm_squared(&self.k[S - 1]);
                    let stden = dydt_new.diff_norm_squared(&y_last_stage);

                    if stden > T::zero() {
                        let h_lamb = self.h * (stdnum / stden).sqrt();
                        if h_lamb > T::from_f64(6.1).expect("6.1 is representable") {
                            self.non_stiffness_counter = 0;
                            self.stiffness_counter += 1;
                            if self.stiffness_counter == 15 {
                                return Err(Error::Stiffness {
                                    t: self.t,
                                    y: self.y.clone(),
                                }
                                .into());
                            }
                        }
                    } else {
                        self.non_stiffness_counter += 1;
                        if self.non_stiffness_counter == 6 {
                            self.stiffness_counter = 0;
                        }
                    }
                }

                // Prepare dense output / interpolation
                self.cont[0] = self.y.clone();
                let ydiff = y_new.minus(&self.y);
                self.cont[1] = ydiff.clone();
                let mut bspl = ydiff.zeros_like();
                bspl.add_scaled(self.h, &self.k[0]);
                bspl.add_scaled(-T::one(), &ydiff);
                self.cont[2] = bspl.clone();
                let mut cont3 = ydiff;
                cont3.add_scaled(-self.h, &dydt_new);
                cont3.add_scaled(-T::one(), &bspl);
                self.cont[3] = cont3;

                if let Some(bi) = &self.bi {
                    // Dense output coefficients
                    for i in 4..self.order {
                        self.cont[i].fill(T::zero());
                        for j in 0..self.dense_stages {
                            self.cont[i].add_scaled(bi[i][j], &self.k[j]);
                        }
                        self.cont[i].scale_by(self.h);
                    }
                }

                self.accept_delay_step(y_new, dydt_new);
                if let Status::RejectedStep = self.status {
                    scale = scale.min(T::one());
                }
                self.status = Status::Solving;
            } else {
                self.status = Status::RejectedStep;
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
    ExplicitRungeKutta<Delay, DormandPrince, T, Y, O, S, I>
{
    fn lagvals<const L: usize>(
        &self,
        dde: &(impl DDE<L, T, Y> + ?Sized),
        t_stage: T,
        y_stage: &Y,
        yd: &mut [Y; L],
        phi: &impl Fn(T) -> Y,
    ) -> Result<(), DelayStepError<T, Y>> {
        let mut lags = [T::zero(); L];
        dde.lags(t_stage, y_stage, &mut lags);
        for i in 0..L {
            if lags[i] == T::zero() {
                yd[i] = y_stage.clone();
                continue;
            }
            let t_delayed = self.stage_delay_time(t_stage, lags[i])?;

            // Check if delayed time falls within the history period (t_delayed <= t0)
            if t_delayed == self.t {
                yd[i] = self.y.clone();
            } else if (t_delayed - self.t0) * self.h.signum() <= T::zero() {
                yd[i] = phi(t_delayed);
            } else if t_delayed == self.t_prev {
                yd[i] = self.y_prev.clone();
            // If t_delayed is after t_prev then use interpolation function
            } else if (t_delayed - self.t_prev) * self.h.signum() > T::zero() {
                if self.bi.is_some() {
                    let theta = (t_delayed - self.t_prev) / self.h_prev;
                    let one_minus_theta = T::one() - theta;

                    // Functional implementation of: cont[0] + (cont[1] + (cont[2] + (cont[3] + conpar*s1)*s)*s1)*s
                    let ilast = self.cont.len() - 1;
                    let poly = (1..ilast)
                        .rev()
                        .fold(self.cont[ilast].clone(), |mut acc, i| {
                            let factor = if i >= 4 {
                                if (ilast - i) % 2 == 1 {
                                    one_minus_theta
                                } else {
                                    theta
                                }
                            } else if i % 2 == 1 {
                                one_minus_theta
                            } else {
                                theta
                            };
                            acc.scale_by(factor);
                            acc.add_scaled(T::one(), &self.cont[i]);
                            acc
                        });

                    // Final multiplication by theta for the outermost level
                    let y_interp = self.cont[0].plus_scaled(theta, &poly);
                    yd[i] = y_interp;
                } else {
                    yd[i] = self.hermite_delay_value(t_delayed);
                }
            } else {
                yd[i] = self.older_delay_value(t_delayed)?;
            }
        }
        Ok(())
    }
}

impl<T: Real, Y: State<T>, const O: usize, const S: usize, const I: usize> Interpolation<T, Y>
    for ExplicitRungeKutta<Delay, DormandPrince, T, Y, O, S, I>
{
    fn interpolate(&mut self, t_interp: T) -> Result<Y, Error<T, Y>> {
        // Check if interpolation is out of bounds
        let dir = (self.t - self.t_prev).signum();
        if (t_interp - self.t_prev) * dir < T::zero() || (t_interp - self.t) * dir > T::zero() {
            return Err(Error::OutOfBounds {
                t_interp,
                t_prev: self.t_prev,
                t_curr: self.t,
            });
        }

        if t_interp == self.t {
            return Ok(self.y.clone());
        }
        // Evaluate the interpolation polynomial at the requested time
        let theta = (t_interp - self.t_prev) / self.h_prev;
        let one_minus_theta = T::one() - theta;

        // Functional implementation of: cont[0] + (cont[1] + (cont[2] + (cont[3] + conpar*s1)*s)*s1)*s
        let ilast = self.cont.len() - 1;
        let poly = (1..ilast)
            .rev()
            .fold(self.cont[ilast].clone(), |mut acc, i| {
                let factor = if i >= 4 {
                    if (ilast - i) % 2 == 1 {
                        one_minus_theta
                    } else {
                        theta
                    }
                } else if i % 2 == 1 {
                    one_minus_theta
                } else {
                    theta
                };
                acc.scale_by(factor);
                acc.add_scaled(T::one(), &self.cont[i]);
                acc
            });

        // Final multiplication by theta for the outermost level
        let y_interp = self.cont[0].plus_scaled(theta, &poly);

        Ok(y_interp)
    }
}
