//! Fixed-step explicit Runge–Kutta methods for Delay Differential Equations (DDEs)

use crate::{
    dde::{DDE, DelayNumericalMethod},
    error::Error,
    interpolate::{Interpolation, interpolation_out_of_bounds},
    methods::{Delay, ExplicitRungeKutta, Fixed},
    stats::Evals,
    status::Status,
    traits::{Real, State},
    utils::validate_step_size_parameters,
};

use super::super::delay::{initial_delay_values, validate_lag};

impl<
    const L: usize,
    T: Real,
    Y: State<T>,
    H: Fn(T) -> Y,
    const O: usize,
    const S: usize,
    const I: usize,
> DelayNumericalMethod<L, T, Y, H> for ExplicitRungeKutta<Delay, Fixed, T, Y, O, S, I>
{
    fn init<F>(&mut self, dde: &F, t0: T, tf: T, y0: &Y, phi: &H) -> Result<Evals, Error<T, Y>>
    where
        F: DDE<L, T, Y> + ?Sized,
    {
        // Initialize solver state
        let mut evals = Evals::new();

        // DDE requires at least one lag
        if L == 0 {
            return Err(Error::NoLags);
        }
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
        self.history.clear();
        self.h_prev = T::zero();

        let y_delayed = initial_delay_values(dde, t0, tf, y0, phi)?;

        // Initial derivative
        dde.diff(self.t, &self.y, &y_delayed, &mut self.dydt);
        evals.function += 1;
        self.dydt_prev = self.dydt.clone(); // Store initial state in history
        self.history
            .push_back((self.t, self.y.clone(), self.dydt.clone()));

        // Initial step size
        if self.h0 == T::zero() {
            let duration = tf - t0;
            let default_steps = T::from_usize(100).unwrap();
            self.h0 = duration / default_steps;
        }

        // Validate and set initial step size h
        {
            let h0 =
                validate_step_size_parameters::<T, Y>(self.h0, self.h_min, self.h_max, t0, tf)?;
            self.h = h0
        }
        Ok(evals)
    }

    fn step<F>(&mut self, dde: &F, phi: &H) -> Result<Evals, Error<T, Y>>
    where
        F: DDE<L, T, Y> + ?Sized,
    {
        let mut evals = Evals::new();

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
            for i in 1..self.stages {
                let t_stage = self.t + self.c[i] * self.h;
                let mut y_stage = self.y.clone();
                for j in 0..i {
                    y_stage.add_scaled(self.a[i][j] * self.h, &self.k[j]);
                }
                self.stage_delay_values(dde, t_stage, &y_stage, &mut delayed, phi, |t| {
                    self.hermite_delay_value(t)
                })?;
                dde.diff(t_stage, &y_stage, &delayed, &mut self.k[i]);
                evals.function += 1;
            }

            let mut y_new = self.y.clone();
            for i in 0..self.stages {
                y_new.add_scaled(self.b[i] * self.h, &self.k[i]);
            }

            let t_new = self.t + self.h;
            self.stage_delay_values(dde, t_new, &y_new, &mut delayed, phi, |t| {
                self.hermite_delay_value(t)
            })?;
            let mut dydt_new = self.y.zeros_like();
            dde.diff(t_new, &y_new, &delayed, &mut dydt_new);
            evals.function += 1;

            self.accept_delay_step(y_new, dydt_new);
            self.status = Status::Solving;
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
        self.h = h;
    }
    fn status(&self) -> &Status<T, Y> {
        &self.status
    }
    fn set_status(&mut self, status: Status<T, Y>) {
        self.status = status;
    }
}

impl<T: Real, Y: State<T>, const O: usize, const S: usize, const I: usize>
    ExplicitRungeKutta<Delay, Fixed, T, Y, O, S, I>
{
    /// Fill the delayed values using the prescribed history and accepted steps.
    pub fn lagvals<const L: usize, H>(
        &mut self,
        t_stage: T,
        delays: &[T; L],
        y_delayed: &mut [Y; L],
        phi: &H,
    ) -> Result<(), Error<T, Y>>
    where
        H: Fn(T) -> Y,
    {
        for (&lag, value) in delays.iter().zip(y_delayed) {
            validate_lag(lag, self.h.signum())?;
            *value = self.delay_value(t_stage - lag, phi, |t| self.hermite_delay_value(t))?;
        }
        Ok(())
    }
}

impl<T: Real, Y: State<T>, const O: usize, const S: usize, const I: usize> Interpolation<T, Y>
    for ExplicitRungeKutta<Delay, Fixed, T, Y, O, S, I>
{
    /// Interpolates the solution at time `t_interp` within the last accepted step.
    fn interpolate(&mut self, t_interp: T) -> Result<Y, Error<T, Y>> {
        if interpolation_out_of_bounds(t_interp, self.t_prev, self.t) {
            return Err(Error::OutOfBounds {
                t_interp,
                t_prev: self.t_prev,
                t_curr: self.t,
            });
        }
        Ok(self.hermite_delay_value(t_interp))
    }
}
