// Suite of test cases for checking the interpolation of DDE solvers.

use super::systems::ExponentialGrowth;
use differential_equations::ivp::IVP;
use differential_equations::methods::ExplicitRungeKutta;

macro_rules! test_dde_interpolation {
    (
        tolerance: $tolerance:expr,
        $(
            solver_name: $solver_name:ident, solver: $solver:expr
        ),+
    ) => {
        // Set initial conditions and system parameters
        let t0 = 0.0;
        let tf = 2.0;
        let y0 = 1.0;
        let k = 1.0;

        let phi = |_t: f64| {
            y0
        };

        $(
            // Define the system
            let system = ExponentialGrowth { k };

            // Create Initial Value Problem for the system
            // For L=0, the history function's exact form for t < t0 is less critical
            // as long as it provides a value at t0 if needed by an internal mechanism.
            // The primary check is for t > t0 via interpolation.
            let problem = IVP::dde(&system, t0, tf, y0, phi);

            // Initialize the solver
            let solver = $solver;

            // Points for interpolation
            let t_eval_points = vec![0.5, 1.0, 1.69];

            // Solve the system, requesting solutions at t_eval_points
            let results = problem
                .t_eval(t_eval_points.clone())
                .method(solver).solve()
                .unwrap_or_else(|e| {
                    panic!("{} failed to solve: {:?}", stringify!($solver_name), e);
                });

            // Calculate the expected values using the exact solution y(t) = y0 * exp(k*t)
            for (idx, t_val) in t_eval_points.iter().enumerate() {
                let expected_y_val = y0 * (k * t_val).exp();
                let interpolated_y_val = results.y[idx];

                assert!(
                    (interpolated_y_val - expected_y_val).abs() < $tolerance,
                    "Interpolation failed for {} at t={}: Expected: {:.6e}, Got: {:.6e}, Diff: {:.3e}",
                    stringify!($solver_name),
                    t_val,
                    expected_y_val,
                    interpolated_y_val,
                    (interpolated_y_val - expected_y_val).abs()
                );
            }
            println!("Interpolation for {} passed.", stringify!($solver_name));
        )+
    };
}

#[test]
fn interpolation() {
    test_dde_interpolation! {
        tolerance: 1e-3,

        solver_name: RKV4, solver: ExplicitRungeKutta::rk4(0.1),
        solver_name: RKV655, solver: ExplicitRungeKutta::rkv655e(),
        solver_name: DOPRI5, solver: ExplicitRungeKutta::dopri5(),
        solver_name: DOP853, solver: ExplicitRungeKutta::dop853()
    }
}

#[test]
fn short_lags_use_finite_history() {
    let lag = 0.05_f64;
    let diff = |_: f64, _: &f64, yd: &[f64; 1], dy: &mut f64| {
        assert!(yd[0].is_finite());
        *dy = lag.exp() * yd[0];
    };
    let lags = |_, _: &f64, lags: &mut [f64; 1]| lags[0] = lag;
    macro_rules! check {
        ($solver:expr) => {
            let result = IVP::dde_from_fn(diff, lags, 0.0, 0.1, 1.0, f64::exp)
                .t_eval([0.025, 0.075, 0.1])
                .method($solver)
                .solve()
                .unwrap();
            assert_eq!(result.t, [0.025, 0.075, 0.1]);
            for (t, y) in result.t.iter().zip(result.y) {
                assert!(
                    (y - t.exp()).abs() < 1e-6,
                    "{} at {t}: {y}",
                    stringify!($solver)
                );
            }
        };
    }
    check!(ExplicitRungeKutta::rk4(0.1));
    check!(ExplicitRungeKutta::dopri5().h0(0.1));
    check!(ExplicitRungeKutta::dop853().h0(0.1));
    check!(ExplicitRungeKutta::rkv655e().h0(0.1));
}

#[test]
fn dop853_extra_stages_keep_the_previous_interpolant() {
    let lag = 0.15_f64;
    let result = IVP::dde_from_fn(
        |t, _: &f64, yd: &[f64; 1], dy: &mut f64| {
            assert!(
                (yd[0] - (1.0 + t - lag)).abs() < 1e-12,
                "DOP853 delayed state at {t}: {}",
                yd[0]
            );
            *dy = yd[0] - t + lag;
        },
        |_, _, lags| lags[0] = lag,
        0.0,
        0.2,
        1.0,
        |t| 1.0 + t,
    )
    .t_eval([0.05, 0.15, 0.2])
    .method(ExplicitRungeKutta::dop853().h0(0.1).h_max(0.1))
    .solve()
    .unwrap();

    assert_eq!(result.t, [0.05, 0.15, 0.2]);
    for (t, y) in result.t.iter().zip(result.y) {
        assert!((y - (1.0 + t)).abs() < 1e-12, "DOP853 at {t}: {y}");
    }
}

#[test]
fn verner_uses_the_accepted_step_to_evaluate_history() {
    let lag = 0.15_f64;
    let result = IVP::dde_from_fn(
        |t, _: &f64, yd: &[f64; 1], dy: &mut f64| *dy = yd[0] - t + lag,
        |_, _, lags| lags[0] = lag,
        0.0,
        0.3,
        1.0,
        |t| 1.0 + t,
    )
    .method(
        ExplicitRungeKutta::rkv655e()
            .h0(0.1)
            .h_max(0.1)
            .rtol(0.01)
            .atol(0.01),
    )
    .solve()
    .unwrap();

    assert_eq!(result.t, [0.0, 0.1, 0.2, 0.3]);
    for (t, y) in result.t.iter().zip(result.y) {
        assert!((y - (1.0 + t)).abs() < 1e-12, "RKV655E at {t}: {y}");
    }
}

#[test]
fn state_dependent_lag_at_an_intermediate_stage_limits_the_step() {
    let lag = |y: f64| {
        if (1.03..1.08).contains(&y) {
            0.025
        } else {
            0.2
        }
    };
    let problem = || {
        IVP::dde_from_fn(
            |t, y: &f64, yd: &[f64; 1], dy: &mut f64| *dy = yd[0] - t + lag(*y),
            |_, y: &f64, lags| lags[0] = lag(*y),
            0.0,
            0.1,
            1.0,
            |t| {
                assert!(t <= 0.0, "history requested at {t}");
                1.0 + t
            },
        )
    };

    let solution = problem()
        .method(ExplicitRungeKutta::rk4(0.1))
        .solve()
        .unwrap();
    assert!(solution.steps.rejected > 0);
    assert_eq!(solution.t.last(), Some(&0.1));
    assert!((solution.y.last().unwrap() - 1.1).abs() < 1e-12);

    let error = problem()
        .method(ExplicitRungeKutta::rk4(0.1).h_min(0.05))
        .solve()
        .unwrap_err();
    assert!(matches!(
        error,
        differential_equations::error::Error::StepSize { .. }
    ));
}

#[test]
fn dop853_dense_output_matches_analytic_history() {
    let lag = 0.94_f64;
    let times = [0.123_f64, 0.347, 0.7123, 0.954];
    let result = IVP::dde_from_fn(
        |t: f64, _: &f64, yd: &[f64; 1], dy: &mut f64| {
            let exact = (t - lag).sin();
            assert!(
                (yd[0] - exact).abs() < 1e-9,
                "DOP853 delayed state at {t}: {}",
                yd[0]
            );
            *dy = t.cos() + yd[0] - exact;
        },
        |_, _, lags| lags[0] = lag,
        0.0,
        1.0,
        0.0,
        f64::sin,
    )
    .t_eval(times)
    .method(
        ExplicitRungeKutta::dop853()
            .h0(0.5)
            .h_max(0.5)
            .atol(1e-5)
            .rtol(1e-5),
    )
    .solve()
    .unwrap();

    assert_eq!(result.steps.accepted, 2);
    assert_eq!(result.t, times);
    assert_eq!(result.y.len(), times.len());
    for (t, y) in result.t.iter().zip(result.y) {
        assert!((y - t.sin()).abs() < 1e-9, "DOP853 at {t}: {y}");
    }
}
