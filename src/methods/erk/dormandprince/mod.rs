//! Dormand-Prince Runge-Kutta methods.

mod delay;
mod ordinary;

use crate::{
    methods::{DormandPrince, ExplicitRungeKutta},
    tableau::ButcherTableau,
    traits::{Real, State},
};

// Macro for adaptive step constructors
macro_rules! impl_erk_dormand_prince_constructor {
    ($method_name:ident, $order_val:expr, $s_val:expr, $m_val:expr, $doc:expr) => {
        impl<E, T: Real, Y: State<T>>
            ExplicitRungeKutta<E, DormandPrince, T, Y, $order_val, $s_val, $m_val>
        {
            #[doc = $doc]
            pub fn $method_name() -> Self {
                let tableau = ButcherTableau::<T, $s_val, $m_val>::$method_name();
                let c = tableau.c;
                let a = tableau.a;
                let b = tableau.b;
                let bh = tableau.bh;
                let er = tableau.er;
                let bi = tableau.bi;

                ExplicitRungeKutta {
                    c,
                    a,
                    b,
                    bh,
                    er,
                    bi,
                    fsal: true,
                    ..Default::default()
                }
            }
        }
    };
}

impl_erk_dormand_prince_constructor!(
    dop853,
    8,
    12,
    16,
    "Creates the DOP853 method (8th order, 12 stages, 4 dense output stages)."
);
impl_erk_dormand_prince_constructor!(
    dopri5,
    5,
    7,
    7,
    "Creates the DOPRI5 method (5th order, 7 stages)."
);

impl<E, T: Real, Y: State<T>, const O: usize, const S: usize, const I: usize>
    ExplicitRungeKutta<E, DormandPrince, T, Y, O, S, I>
{
    fn dense_value(&self, t: T) -> Y {
        let theta = (t - self.t_prev) / self.h_prev;
        let complement = T::one() - theta;
        let last = self.cont.len() - 1;
        let mut value = self.cont[last].clone();
        // CONTD5 and CONTD8 alternate factors throughout the nested polynomial.
        for i in (1..last).rev() {
            let factor = if i % 2 == 1 { complement } else { theta };
            value.scale_by(factor);
            value.add_scaled(T::one(), &self.cont[i]);
        }
        self.cont[0].plus_scaled(theta, &value)
    }
}
