//! T-Evaluation Solout Implementation, for outputting at specific evaluation points.
//!
//! This module provides an output strategy that generates solution points at specific
//! user-defined time points through interpolation.

use super::*;

/// An output handler that evaluates the solution at specific user-defined time points.
///
/// # Overview
///
/// `TEvalSolout` provides the ability to evaluate the solution at a list of arbitrary
/// time points specified by the user. This is useful when you need the solution at
/// specific times that don't necessarily align with the solver's internal steps,
/// such as for:
///
/// - Comparison with experimental data at specific measurement times
/// - Uniform or non-uniform time grids defined by the application
/// - Evaluating the solution at specific times of interest
///
/// The solout uses interpolation to evaluate the solution at each requested time point,
/// ensuring accurate results even if the solver doesn't naturally step through those points.
///
/// # Example
///
/// ```rust
/// use differential_equations::prelude::*;
/// use differential_equations::solout::TEvalSolout;
///
/// // Simple harmonic oscillator
/// struct HarmonicOscillator;
///
/// impl ODE<f64, [f64; 2]> for HarmonicOscillator {
///     fn diff(&self, _t: f64, y: &[f64; 2], dydt: &mut [f64; 2]) {
///         // y[0] = position, y[1] = velocity
///         dydt[0] = y[1];
///         dydt[1] = -y[0];
///     }
/// }
///
/// // Create the system and solver
/// let system = HarmonicOscillator;
/// let t0 = 0.0;
/// let tf = 10.0;
/// let y0 = [1.0, 0.0];
/// let solver = ExplicitRungeKutta::dop853().rtol(1e-6).atol(1e-8);
///
/// // Define specific time points of interest
/// let evaluation_points = vec![0.0, 0.5, 1.0, 2.0, 3.14, 5.0, 7.5, 10.0];
/// let t_eval_output = TEvalSolout::new(evaluation_points, t0, tf);
///
/// // Solve with specific evaluation points
/// let solution = IVP::ode(&system, t0, tf, y0)
///     .solout(t_eval_output)
///     .method(solver)
///     .solve()
///     .unwrap();
///
/// // Note: This is equivalent to using the convenience method:
/// let solution = IVP::ode(&system, t0, tf, y0)
///     .t_eval(vec![0.0, 0.5, 1.0, 2.0, 3.14, 5.0, 7.5, 10.0])
///     .method(ExplicitRungeKutta::dop853().rtol(1e-6).atol(1e-8))
///     .solve()
///     .unwrap();
/// ```
///
/// # Output Characteristics
///
/// The output will contain exactly the points specified in the `t_evals` vector,
/// in the order appropriate for the integration direction. Points that fall outside
/// the integration interval [t0, tf] are ignored.
///
pub struct TEvalSolout<T: Real> {
    /// Points to evaluate the solution at
    t_evals: Vec<T>,
    /// Next evaluation point index
    next_eval_idx: usize,
    final_time: T,
    /// Direction of integration (positive for forward, negative for backward)
    integration_direction: T,
}

impl<T, Y> Solout<T, Y> for TEvalSolout<T>
where
    T: Real,
    Y: State<T>,
{
    fn solout<I>(
        &mut self,
        t_curr: T,
        t_prev: T,
        y_curr: &Y,
        _y_prev: &Y,
        interpolator: &mut I,
        solution: &mut Solution<T, Y>,
    ) -> ControlFlag<T, Y>
    where
        I: Interpolation<T, Y> + ?Sized,
    {
        // Process evaluation points that fall within current step
        let mut idx = self.next_eval_idx;
        let at_final_step = t_curr != t_prev
            && (self.final_time - t_curr).abs()
                <= T::default_epsilon() * T::from_f64(10.0).expect("10 is representable");
        while idx < self.t_evals.len() {
            let t_eval = self.t_evals[idx];

            // Check if this evaluation point is within the current step
            let in_range = if self.integration_direction > T::zero() {
                (t_eval == t_prev && idx == 0) || (t_eval > t_prev && t_eval <= t_curr)
            } else {
                (t_eval == t_prev && idx == 0) || (t_eval < t_prev && t_eval >= t_curr)
            };

            // The solve loop can finish within roundoff of the requested final time.
            let at_rounded_end = at_final_step
                && (t_eval - t_curr) * self.integration_direction > T::zero()
                && (t_eval - self.final_time) * self.integration_direction <= T::zero();
            if in_range || at_rounded_end {
                if t_eval == t_curr || at_rounded_end {
                    solution.push(t_eval, y_curr.clone());
                } else {
                    // Otherwise interpolate
                    let y_eval = interpolator.interpolate(t_eval).unwrap();
                    solution.push(t_eval, y_eval);
                }
                idx += 1;
            } else {
                // If we've gone beyond the current step, stop processing
                if (self.integration_direction > T::zero() && t_eval > t_curr)
                    || (self.integration_direction < T::zero() && t_eval < t_curr)
                {
                    break;
                }
                idx += 1;
            }
        }

        // Update next_eval_idx for the next call
        self.next_eval_idx = idx;

        // Continue the integration
        ControlFlag::Continue
    }
}

impl<T: Real> TEvalSolout<T> {
    /// Creates a new TEvalSolout with the specified evaluation points.
    ///
    /// The evaluation points are automatically sorted according to the integration
    /// direction determined by `t0` and `tf`.
    ///
    /// # Arguments
    /// * `t_evals` - Vector of time points at which to evaluate the solution
    /// * `t0` - Initial time of the integration
    /// * `tf` - Final time of the integration
    ///
    /// # Returns
    /// * A new `TEvalSolout` instance
    ///
    pub fn new(t_evals: impl AsRef<[T]>, t0: T, tf: T) -> Self {
        // Sort evaluation points according to integration direction
        let integration_direction = (tf - t0).signum();
        // Accept Vec, slice, or array by copying into a Vec for internal ownership and sorting
        let mut sorted_t_evals: Vec<T> = t_evals.as_ref().to_vec();

        if integration_direction > T::zero() {
            sorted_t_evals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        } else {
            sorted_t_evals.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        }

        TEvalSolout {
            t_evals: sorted_t_evals,
            next_eval_idx: 0,
            final_time: tf,
            integration_direction,
        }
    }
}
