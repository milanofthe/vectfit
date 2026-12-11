//! Fast Relaxed Vector Fitting (Gustavsen-Semlyen 1999; relaxed pole relocation, Gustavsen
//! 2006; multiport, Deschrijver 2008) with automatic order selection by adding-and-skimming
//! (Grivet-Talocia-Bandinu 2006): a set-valued macromodel of a matrix response on the j*omega axis
//! with COMMON poles. Ported (compact, clean-room from the algorithm) from the author's
//! Python package [Vectorfitting](https://github.com/milanofthe/Vectorfitting).
//!
//! The dense QR, least squares, SVD and Schur form come from `rslab`, the workers from `rspool`
//! and the scopes, measures and events of the fit phases from `rsprobe`. [`fit`] is the
//! fixed-order primitive; [`fit_auto`] grows and skims the pole set to the minimal one that meets
//! a target error.
//!
//! Per relocation step: identify the weighting sigma with a RELAXED constant `d_relax` (so the pole
//! relocation is not biased by the sigma(inf)=1 normalisation), get the new poles as the zeros of sigma
//! (eigenvalues of `A - b*r^T/d_relax`), reflect unstable poles, then fit the residues. Real and
//! complex-conjugate poles are tracked separately. The sigma least squares eliminates the residues
//! of every entry by the QR of its rows (the fast relaxed form of Deschrijver), so the system that
//! is solved has the sigma residues and `d_relax` as its only unknowns.

use num_complex::Complex;

pub type C = Complex<f64>;

mod constants;
mod delay;
mod engine;
pub mod export;
mod model;
pub mod passivity;
pub mod ratmodel;

pub use delay::{phase_slope, phase_turns};
pub use engine::fit as fit_order;
pub use engine::{fit_auto, fit_auto_opts, fit_auto_with, fit_residues, Options};
pub use model::VfModel;

#[cfg(test)]
mod tests {
    use super::engine::fit;
    use super::*;

    #[test]
    fn vf_recovers_known_rational() {
        let p = [C::new(-0.05, 0.7), C::new(-0.2, 2.3)];
        let r = [
            [C::new(0.4, 0.1), C::new(-0.2, 0.3)],
            [C::new(0.5, -0.2), C::new(0.1, 0.05)],
        ];
        let cst = [C::new(0.3, 0.0), C::new(-0.1, 0.0)];
        let s: Vec<C> = (0..60)
            .map(|i| C::new(0.0, 0.05 + 3.0 * i as f64 / 59.0))
            .collect();
        let data: Vec<Vec<C>> = s
            .iter()
            .map(|&z| {
                (0..2)
                    .map(|e| {
                        let mut v = cst[e];
                        for (pp, rr) in p.iter().zip(&r) {
                            v += rr[e] / (z - pp) + rr[e].conj() / (z - pp.conj());
                        }
                        v
                    })
                    .collect()
            })
            .collect();
        let m = fit(&s, &data, 2, 0, 1e-6, 8);
        let mut maxerr = 0.0f64;
        for (k, &z) in s.iter().enumerate() {
            let got = m.eval(z);
            for e in 0..2 {
                maxerr = maxerr.max((got[e] - data[k][e]).norm());
            }
        }
        assert!(maxerr < 1e-4, "VF recovery error {maxerr:e}");
        assert!(m.n_support() <= 5, "VF order {}", m.n_support());
    }

    #[test]
    fn a_fit_writes_no_line_at_info_and_its_start_and_end_at_debug() {
        let tally = rsprobe::Tally::default();
        let ctx = rsprobe::Context::builder()
            .threshold(rsprobe::Level::TRACE)
            .sink(tally.clone())
            .build();
        let p = [C::new(-0.05, 0.7), C::new(-0.2, 2.3)];
        let s: Vec<C> = (0..40)
            .map(|i| C::new(0.0, 0.05 + 3.0 * i as f64 / 39.0))
            .collect();
        let data: Vec<Vec<C>> = (s.iter())
            .map(|&z| vec![p.iter().map(|&q| C::new(0.3, 0.1) / (z - q)).sum()])
            .collect();
        {
            let _on = ctx.enter();
            fit_auto(&s, &data, 1e-6, 12);
        }
        let (info, debug) = (
            tally.at(rsprobe::Level::INFO),
            tally.at(rsprobe::Level::DEBUG),
        );
        assert_eq!(info, 0, "{:?}", tally.sites(rsprobe::Level::INFO));
        assert!(debug <= 2, "{:?}", tally.sites(rsprobe::Level::DEBUG));
    }

    #[test]
    fn fit_auto_recovers_setvalued_and_is_parsimonious() {
        let p = [C::new(-0.05, 0.7), C::new(-0.05, -0.7)];
        let r0 = [C::new(0.4, 0.1), C::new(0.4, -0.1)];
        let r1 = [C::new(-0.2, 0.3), C::new(-0.2, -0.3)];
        let s: Vec<C> = (0..50)
            .map(|i| C::new(0.0, 0.05 + 1.95 * i as f64 / 49.0))
            .collect();
        let data: Vec<Vec<C>> = s
            .iter()
            .map(|&z| {
                let e0 = C::new(0.2, 0.0) + r0[0] / (z - p[0]) + r0[1] / (z - p[1]);
                let e1 = C::new(-0.1, 0.0) + r1[0] / (z - p[0]) + r1[1] / (z - p[1]);
                vec![e0, e1]
            })
            .collect();
        let m = fit_auto(&s, &data, 1e-3, 12);
        let mut maxerr = 0.0f64;
        for (k, &z) in s.iter().enumerate() {
            let got = m.eval(z);
            for e in 0..2 {
                maxerr = maxerr.max((got[e] - data[k][e]).norm());
            }
        }
        assert!(maxerr < 1e-3, "set-valued recovery error {maxerr:e}");
        assert!(
            m.n_support() <= 4,
            "over-parametrised: order {}",
            m.n_support()
        );
    }

    #[test]
    fn few_samples_give_a_model_of_fewer_poles() {
        let opts = Options {
            proportional: false,
            relative: false,
            ..Options::default()
        };
        for ns in 1..6usize {
            let s: Vec<C> = (0..ns).map(|i| C::new(0.0, i as f64 / 4.0)).collect();
            let data: Vec<Vec<C>> = s
                .iter()
                .map(|&z| vec![C::new(1.0, 0.0) / (z + 1.0), C::new(0.5, 0.0)])
                .collect();
            let m = fit_auto_opts(&s, &data, 1e-9, ns - 1, &opts);
            assert!(m.order() < ns, "{ns} samples, {} poles", m.order());
            if ns == 1 {
                assert!((m.eval(s[0])[0] - data[0][0]).norm() < 1e-12);
            }
        }
    }
}
