//! Suite of test cases for checking the interpolation of the solvers.

use super::systems;
use differential_equations::{
    ivp::IVP,
    methods::{
        AdamsPredictorCorrector, BackwardDifferentiationFormula, ExplicitRungeKutta,
        ImplicitRungeKutta,
    },
    traits::State,
};
use nalgebra::SVector;
use systems::{ExponentialGrowth, HarmonicOscillator};

macro_rules! test_interpolation {
    (
        tolerance: $tolerance:expr,
        $(
            solver_name: $solver_name:ident, solver: $solver:expr
        ),+
    ) => {
        // Set initial conditions
        let t0 = 0.0;
        let tf = 2.0;
        let y0 = 1.0;

        $(
            // Define the system
            let system = ExponentialGrowth { k: 1.0 };

            // Create Initial Value Problem for the system
            let problem = IVP::ode(&system, t0, tf, y0);

            // Initialize the solver
            let solver = $solver;

            // Solve the system
            let results = problem
                .t_eval(
                    vec![0.5, 1.0, 1.69] // Get the Point at t = 0.5, 1.0, 1.69
                )
                .method(solver).solve()
                .unwrap();

            // Calculate the expected value using the exact solution
            let expected_y = vec![f64::exp(0.5), f64::exp(1.0), f64::exp(1.69)];

            // Check if the interpolated value is close to the expected value
            assert!(
                (results.y[0] - expected_y[0]).abs() < $tolerance,
                "Interpolation failed for {}: Expected: {:?}, Got: {:?}",
                stringify!($solver_name),
                expected_y[0],
                results.y[0]
            );
        )+
    };
}

#[test]
fn interpolation() {
    test_interpolation! {
        tolerance: 1e-3,
        // This method uses a internal high order interpolation method
        solver_name: DOP853, solver: ExplicitRungeKutta::dop853(),
        solver_name: DOPRI5, solver: ExplicitRungeKutta::dopri5(),
        solver_name: RKV65, solver: ExplicitRungeKutta::rkv655e(),
        solver_name: RKV87, solver: ExplicitRungeKutta::rkv877e(),
        solver_name: RKV98, solver: ExplicitRungeKutta::rkv988e(),

        // These methods use cubic Hermite interpolation
        solver_name: RKF, solver: ExplicitRungeKutta::rkf45(),
        solver_name: RK4, solver: ExplicitRungeKutta::rk4(0.01),
        solver_name: APCF4, solver: AdamsPredictorCorrector::f4(0.01),
        solver_name: APCV4, solver: AdamsPredictorCorrector::v4().h0(0.01),
        solver_name: CrankNicolson, solver: ImplicitRungeKutta::crank_nicolson(0.01),
        solver_name: GaussLegendre6, solver: ImplicitRungeKutta::gauss_legendre_6(),
        solver_name: Radau5, solver: ImplicitRungeKutta::radau5(),
        solver_name: BackwardDifferentiationFormula, solver: BackwardDifferentiationFormula::adaptive()
    }

    test_interpolation! {
        tolerance: 1e-2,
        // Euler's method produces less accurate y values thus affecting the interpolation
        // cubic Hermite interpolation is used.
        solver_name: Euler, solver: ExplicitRungeKutta::euler(0.01)
    }
}

#[test]
fn backward_differentiation_formula_interpolation_all_eval_points() {
    let system = ExponentialGrowth { k: 1.0 };
    let results = IVP::ode(&system, 0.0, 2.0, 1.0)
        .t_eval(vec![0.5, 1.0, 1.69])
        .method(BackwardDifferentiationFormula::adaptive())
        .solve()
        .unwrap();

    let expected_y = [f64::exp(0.5), f64::exp(1.0), f64::exp(1.69)];
    for i in 0..expected_y.len() {
        assert!(
            (results.y[i] - expected_y[i]).abs() < 1e-3,
            "BackwardDifferentiationFormula interpolation failed at t={}: Expected: {:?}, Got: {:?}",
            results.t[i],
            expected_y[i],
            results.y[i]
        );
    }
}

#[test]
fn dop853_dense_output_matches_step_accuracy() {
    // y'' = -y with y(0) = 1, y'(0) = 0, so y(t) = cos t.
    let system = HarmonicOscillator { k: 1.0 };
    let t_eval: Vec<f64> = (1..=400).map(|i| 0.1 * f64::from(i) + 0.0123).collect();
    let results = IVP::ode(&system, 0.0, 40.0123, SVector::<f64, 2>::new(1.0, 0.0))
        .t_eval(t_eval)
        .method(ExplicitRungeKutta::dop853().rtol(1e-10).atol(1e-9))
        .solve()
        .unwrap();

    let max_error = results
        .t
        .iter()
        .zip(&results.y)
        .map(|(t, y)| (y[0] - t.cos()).abs().max((y[1] + t.sin()).abs()))
        .fold(0.0, f64::max);
    // The steps alone are accurate to about 5e-9 here.
    assert!(max_error < 5e-8, "DOP853 dense output error {max_error:e}");
}
