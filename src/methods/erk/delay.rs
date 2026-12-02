//! Accepted-step history and trial-step limits for explicit DDE methods.

use crate::{
    dde::DDE,
    error::Error,
    interpolate::{cubic_hermite_interpolate, interpolation_out_of_bounds},
    methods::{Delay, ExplicitRungeKutta},
    stats::Evals,
    status::Status,
    traits::{Real, State},
};

pub(super) enum DelayStepError<T: Real, Y: State<T>> {
    ShortLag(T),
    Failed(Error<T, Y>),
}

impl<T: Real, Y: State<T>> From<Error<T, Y>> for DelayStepError<T, Y> {
    fn from(error: Error<T, Y>) -> Self {
        Self::Failed(error)
    }
}

pub(super) fn validate_lag<T: Real, Y: State<T>>(lag: T, direction: T) -> Result<(), Error<T, Y>> {
    if !lag.is_finite() || lag * direction < T::zero() {
        return Err(Error::BadInput {
            msg: format!("Delay {lag} must be finite and point into the history."),
        });
    }
    Ok(())
}

impl<F, T: Real, Y: State<T>, const O: usize, const S: usize, const I: usize>
    ExplicitRungeKutta<Delay, F, T, Y, O, S, I>
{
    pub(super) fn initialize_delay_history<const L: usize>(
        &mut self,
        dde: &(impl DDE<L, T, Y> + ?Sized),
        t0: T,
        tf: T,
        y0: &Y,
        phi: &impl Fn(T) -> Y,
    ) -> Result<Evals, Error<T, Y>> {
        if L == 0 {
            return Err(Error::NoLags);
        }

        self.t0 = t0;
        self.t = t0;
        self.t_prev = t0;
        self.h_prev = T::zero();
        self.y = y0.clone();
        self.y_prev = y0.clone();
        self.dydt = y0.zeros_like();
        self.dydt_prev = y0.zeros_like();
        self.k = core::array::from_fn(|_| y0.zeros_like());
        self.cont = core::array::from_fn(|_| y0.zeros_like());
        self.steps = 0;
        self.stiffness_counter = 0;
        self.non_stiffness_counter = 0;
        self.status = Status::Initialized;
        self.history.clear();

        let mut lags = [T::zero(); L];
        dde.lags(t0, y0, &mut lags);
        let mut delayed = core::array::from_fn(|_| y0.zeros_like());
        let direction = (tf - t0).signum();
        for (lag, value) in lags.into_iter().zip(&mut delayed) {
            validate_lag(lag, direction)?;
            *value = if lag == T::zero() {
                y0.clone()
            } else {
                phi(t0 - lag)
            };
        }

        dde.diff(t0, &self.y, &delayed, &mut self.dydt);
        self.dydt_prev.clone_from(&self.dydt);
        self.history
            .push_back((t0, self.y.clone(), self.dydt.clone()));

        let mut evals = Evals::new();
        evals.function = 1;
        Ok(evals)
    }

    fn stage_delay_time(&self, t_stage: T, lag: T) -> Result<T, DelayStepError<T, Y>> {
        let direction = self.h.signum();
        validate_lag(lag, direction)?;
        let latest_stage = self.t + lag;
        if (t_stage - latest_stage) * direction > T::zero() {
            return Err(DelayStepError::ShortLag(lag));
        }
        // Subtracting a lag from an endpoint can round past accepted history.
        let t_delayed = t_stage - lag;
        if (t_delayed - self.t) * direction >= T::zero() {
            Ok(self.t)
        } else {
            Ok(t_delayed)
        }
    }

    pub(super) fn stage_delay_values<const L: usize>(
        &self,
        dde: &(impl DDE<L, T, Y> + ?Sized),
        t_stage: T,
        y_stage: &Y,
        delayed: &mut [Y; L],
        phi: &impl Fn(T) -> Y,
        interpolate_latest: impl Fn(T) -> Y,
    ) -> Result<(), DelayStepError<T, Y>> {
        let mut lags = [T::zero(); L];
        dde.lags(t_stage, y_stage, &mut lags);
        for (lag, value) in lags.into_iter().zip(delayed) {
            *value = if lag == T::zero() {
                y_stage.clone()
            } else {
                let t_delayed = self.stage_delay_time(t_stage, lag)?;
                self.delay_value(t_delayed, phi, &interpolate_latest)?
            };
        }
        Ok(())
    }

    pub(super) fn delay_value(
        &self,
        t_delayed: T,
        phi: &impl Fn(T) -> Y,
        interpolate_latest: impl Fn(T) -> Y,
    ) -> Result<Y, Error<T, Y>> {
        if t_delayed == self.t {
            Ok(self.y.clone())
        } else if (t_delayed - self.t0) * self.h.signum() <= T::zero() {
            Ok(phi(t_delayed))
        } else if (t_delayed - self.t) * self.h.signum() > T::zero() {
            Err(Error::InsufficientHistory {
                t_delayed,
                t_prev: self.t_prev,
                t_curr: self.t,
            })
        } else if t_delayed == self.t_prev {
            Ok(self.y_prev.clone())
        } else if !interpolation_out_of_bounds(t_delayed, self.t_prev, self.t) {
            Ok(interpolate_latest(t_delayed))
        } else {
            self.older_delay_value(t_delayed)
        }
    }

    fn older_delay_value(&self, t_delayed: T) -> Result<Y, Error<T, Y>> {
        let direction = self.h.signum();
        let right = self
            .history
            .partition_point(|(t, _, _)| (t_delayed - *t) * direction >= T::zero());
        if let Some((tl, yl, dl)) = right.checked_sub(1).and_then(|i| self.history.get(i)) {
            if *tl == t_delayed {
                return Ok(yl.clone());
            }
            if let Some((tr, yr, dr)) = self.history.get(right) {
                return Ok(cubic_hermite_interpolate(
                    *tl, *tr, yl, yr, dl, dr, t_delayed,
                ));
            }
        }
        Err(Error::InsufficientHistory {
            t_delayed,
            t_prev: self.t_prev,
            t_curr: self.t,
        })
    }

    pub(super) fn hermite_delay_value(&self, t: T) -> Y {
        if t == self.t {
            return self.y.clone();
        }
        cubic_hermite_interpolate(
            self.t_prev,
            self.t,
            &self.y_prev,
            &self.y,
            &self.dydt_prev,
            &self.dydt,
            t,
        )
    }

    pub(super) fn accept_delay_step(&mut self, y_new: Y, dydt_new: Y) {
        self.t_prev = self.t;
        self.h_prev = self.h;
        self.y_prev = std::mem::replace(&mut self.y, y_new);
        self.dydt_prev = std::mem::replace(&mut self.dydt, dydt_new);
        self.t += self.h;
        self.history
            .push_back((self.t, self.y.clone(), self.dydt.clone()));

        if let Some(max_delay) = self.max_delay {
            let direction = self.h.signum();
            let cutoff = self.t - direction * max_delay;
            while self
                .history
                .get(1)
                .is_some_and(|(t, _, _)| (*t - cutoff) * direction < T::zero())
            {
                self.history.pop_front();
            }
        }
    }

    pub(super) fn finish_delay_step(
        &mut self,
        result: Result<(), DelayStepError<T, Y>>,
        evals: Evals,
    ) -> Result<Evals, Error<T, Y>> {
        let error = match result {
            Ok(()) => return Ok(evals),
            Err(DelayStepError::Failed(error)) => error,
            Err(DelayStepError::ShortLag(lag)) => {
                let mut limit = lag.abs();
                if limit >= self.h.abs() {
                    limit = self.h.abs() / (T::one() + T::one());
                }
                let direction = self.h.signum();
                let filtered = (self.filter)(limit * direction);
                let h = (filtered * direction).min(limit) * direction;
                if filtered.is_finite()
                    && h * direction > T::zero()
                    && h.abs() >= self.h_min
                    && self.t + h != self.t
                {
                    self.h = h;
                    self.status = Status::RejectedStep;
                    return Ok(evals);
                }
                Error::StepSize {
                    t: self.t,
                    y: self.y.clone(),
                }
            }
        };
        self.status = Status::Error(error.clone());
        Err(error)
    }
}
