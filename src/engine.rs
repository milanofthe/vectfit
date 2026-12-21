//! The relaxed vector-fitting engine: the `Vf` least-squares workspace (sigma identification -> pole
//! relocation -> residue fit), the fixed-order [`fit`], and the automatic-order [`fit_auto`] with
//! Grivet-Talocia/Bandinu-style *adding and skimming*: grow the pole set at the worst-error band,
//! drop spurious poles by their band-limited energy, until the response is met with a minimal set.
//!
//! [`fit_auto_opts`] takes the basis, the weighting, per-entry delays, the poles to start from and
//! the parameters of the order search as [`Options`]. With absolute weights the residue basis is
//! the same for every entry (one factorisation for all), and a response of more entries than real
//! equations a sample identifies its poles on the real combinations of its entries that span it
//! (the many-port compression: the least-squares residual of any pole set is the same).

use rslab::dense::{eigenvalues, least_squares, qr_triangle, svd};
use rspool::Work;

use super::constants::{
    BAND_TOP_FLOOR, COMPRESS_DROP, QR_NS_PER_FLOP, REAL_EIGENVALUE_SHARE, RELAX_FLOOR,
    REL_FLOOR_MEDIAN, REL_FLOOR_PEAK, START_DAMPING,
};
use super::model::VfModel;
use super::C;

#[allow(clippy::too_many_arguments)]
fn fill_x_into(
    s: C,
    pr: &[f64],
    pc: &[C],
    fit_const: bool,
    fit_diff: bool,
    fit_sqrt: bool,
    xf: &mut [C],
    xs: &mut [C],
) {
    let nr = pr.len();
    for (i, &p) in pr.iter().enumerate() {
        xs[i] = C::new(1.0, 0.0) / (s - C::new(p, 0.0));
    }
    for (i, &p) in pc.iter().enumerate() {
        xs[nr + i] = C::new(1.0, 0.0) / (s - p) + C::new(1.0, 0.0) / (s - p.conj());
        xs[nr + pc.len() + i] = C::new(0.0, 1.0) / (s - p) - C::new(0.0, 1.0) / (s - p.conj());
    }
    let mut o = 0;
    if fit_const {
        xf[o] = C::new(1.0, 0.0);
        o += 1;
    }
    if fit_diff {
        xf[o] = s;
        o += 1;
    }
    if fit_sqrt {
        // https://github.com/milanofthe/vectfit/issues/6
        xf[o] = s.sqrt();
        o += 1;
    }
    xf[o..].copy_from_slice(xs);
}

// https://github.com/milanofthe/vectfit/issues/6
pub(crate) fn weights(data: &[Vec<C>], relative: bool) -> Vec<Vec<f64>> {
    let nf = data[0].len();
    if !relative {
        return vec![vec![1.0; nf]; data.len()];
    }
    let floor: Vec<f64> = (0..nf)
        .map(|e| {
            let mut mags: Vec<f64> = data.iter().map(|row| row[e].norm()).collect();
            mags.sort_by(f64::total_cmp);
            let (med, peak) = (mags[mags.len() / 2], mags[mags.len() - 1]);
            (REL_FLOOR_MEDIAN * med)
                .max(REL_FLOOR_PEAK * peak)
                .max(f64::MIN_POSITIVE)
        })
        .collect();
    data.iter()
        .map(|row| (0..nf).map(|e| 1.0 / row[e].norm().max(floor[e])).collect())
        .collect()
}

/// What a fit holds besides its poles, how it weighs the samples, where it starts and how it
/// searches the order ([`fit_auto_opts`]). The default is the admittance fit: the proportional
/// term, no sqrt(s) term, relative weights, no delays, the spread start, and the order search of
/// [`fit_auto`].
#[derive(Clone, Debug)]
pub struct Options {
    /// The proportional term `s*h` per entry: an admittance or impedance grows with frequency
    /// (a capacitance, an inductance); a bounded response (scattering parameters) has none.
    pub proportional: bool,
    /// The sqrt(s) skin-effect branch term per entry ([`fit_auto_with`]).
    pub sqrt: bool,
    /// Relative weights, `tol` a relative error; off, absolute ones ([`weights`]).
    pub relative: bool,
    /// Per-entry delays on the normalised axis (empty: none): entry `e` is modelled as
    /// `exp(-s*delays[e])` times a rational function, so a propagation delay costs no poles. The
    /// fit takes the delays out of the samples, fits the rational parts and puts the delays back
    /// into the model ([`VfModel::eval`]); [`crate::phase_slope`] estimates them from the samples.
    pub delays: Vec<f64>,
    /// The poles to start from, as [`VfModel::poles`] lists them (the real ones, then each c.c.
    /// pair as the pole with `Im > 0` and its conjugate): a refit after a few more samples starts
    /// from the poles of the fit before. Empty, or more than the order may take: one c.c. pair
    /// and one real pole spread over the band.
    pub start: Vec<C>,
    /// Skim threshold: a pole whose band energy is below this share of the mean pole energy in
    /// every entry is spurious (the scikit-rf default).
    pub skim: f64,
    /// A skim is kept where the rms error grows by no more than this factor (else the pole
    /// was load-bearing and comes back).
    pub skim_slack: f64,
    /// Relocation steps per order.
    pub relocations: usize,
    /// Pairs added in a row without lowering the rms error before the order is final.
    pub patience: usize,
    /// The smallest magnitude of the relaxation constant `d`: below it `d` is fixed at this
    /// magnitude (its sign kept) and sigma solved again without the relaxation row (Gustavsen).
    pub relax_floor: f64,
    /// `tol` bounds the largest weighted error over the samples and entries instead of the rms,
    /// and the order grows while that falls: a response of many entries whose tolerance holds
    /// for every entry, where a few entries off by more than it hardly move the rms.
    pub max_error: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            proportional: true,
            sqrt: false,
            relative: true,
            delays: Vec::new(),
            start: Vec::new(),
            skim: 0.03,
            skim_slack: 1.05,
            relocations: 8,
            patience: 3,
            relax_floor: RELAX_FLOOR,
            max_error: false,
        }
    }
}

struct Vf<'a> {
    s: &'a [C],
    data: &'a [Vec<C>],
    nf: usize,
    wt: Vec<Vec<f64>>,
    uniform: bool,
    norm_entries: usize,
    relax_floor: f64,
    fit_const: bool,
    fit_diff: bool,
    fit_sqrt: bool,
    pr: Vec<f64>,
    pc: Vec<C>,
    rr: Vec<Vec<C>>,
    rc: Vec<Vec<C>>,
    cst: Vec<C>,
    dif: Vec<C>,
    sqt: Vec<C>,
    sr: Vec<f64>,
    sc: Vec<C>,
    d_relax: f64,
    xf: Vec<C>,
    xs: Vec<C>,
}

impl<'a> Vf<'a> {
    fn new(s: &'a [C], data: &'a [Vec<C>], pc: Vec<C>, pr: Vec<f64>, relative: bool) -> Self {
        let nf = data[0].len();
        Vf {
            s,
            data,
            nf,
            wt: weights(data, relative),
            uniform: !relative,
            norm_entries: nf,
            relax_floor: Options::default().relax_floor,
            fit_const: true,
            fit_diff: true,
            fit_sqrt: false,
            pr,
            pc,
            rr: Vec::new(),
            rc: Vec::new(),
            cst: Vec::new(),
            dif: Vec::new(),
            sqt: Vec::new(),
            sr: Vec::new(),
            sc: Vec::new(),
            d_relax: 1.0,
            xf: Vec::new(),
            xs: Vec::new(),
        }
    }

    fn ncd(&self) -> usize {
        self.fit_const as usize + self.fit_diff as usize + self.fit_sqrt as usize
    }
    fn nrf(&self) -> usize {
        self.ncd() + self.pr.len() + 2 * self.pc.len()
    }
    fn nrs(&self) -> usize {
        self.pr.len() + 2 * self.pc.len()
    }

    fn cache_x(&mut self) {
        let (n, nrf, nrs) = (self.s.len(), self.nrf(), self.nrs());
        self.xf.resize(n * nrf, C::new(0.0, 0.0));
        self.xs.resize(n * nrs, C::new(0.0, 0.0));
        for k in 0..n {
            let (xf, xs) = (
                &mut self.xf[k * nrf..(k + 1) * nrf],
                &mut self.xs[k * nrs..(k + 1) * nrs],
            );
            fill_x_into(
                self.s[k],
                &self.pr,
                &self.pc,
                self.fit_const,
                self.fit_diff,
                self.fit_sqrt,
                xf,
                xs,
            );
        }
    }

    // https://github.com/milanofthe/vectfit/issues/6
    fn compute_sigma(&mut self) {
        let _s = rsprobe::scope!(DEBUG, "sigma");
        let (n, nf) = (self.s.len(), self.nf);
        let (nrf, nrs) = (self.nrf(), self.nrs());
        let nu = nrs + 1;
        if 2 * n <= nrf {
            return;
        }
        self.cache_x();
        let ncol = nrf + nu;
        let r22_rows = (2 * n).min(ncol) - nrf;
        if nf * r22_rows + 1 < nu {
            return;
        }
        let (xf, xs, data) = (&self.xf, &self.xs, self.data);
        let wt = &self.wt;
        let qrs = Work::ns((nf * 4 * n * ncol * ncol) as f64 * QR_NS_PER_FLOP);
        let r22: Vec<Vec<f64>> = rspool::map(nf, qrs, |e| {
            let ae = real_rows(n, ncol, |k, row| {
                let (d, w) = (data[k][e], wt[k][e]);
                for (v, &x) in row.iter_mut().zip(&xf[k * nrf..(k + 1) * nrf]) {
                    *v = x * w;
                }
                for (v, &x) in row[nrf..].iter_mut().zip(&xs[k * nrs..(k + 1) * nrs]) {
                    *v = -x * d * w;
                }
                row[nrf + nrs] = -d * w;
            });
            let r = qr_triangle(&ae, 2 * n, ncol).expect("a 2n x ncol matrix");
            (0..r22_rows)
                .flat_map(|i| r[(nrf + i) * ncol + nrf..(nrf + i + 1) * ncol].to_vec())
                .collect()
        });
        let mut rr: Vec<f64> = r22.concat();
        rr.extend((0..nrs).map(|c| (0..n).map(|k| xs[k * nrs + c].re).sum::<f64>()));
        rr.push(n as f64);
        let m = nf * r22_rows;
        let mut rhs = vec![0.0; m + 1];
        rhs[m] = n as f64;
        let Ok(mut x) = least_squares(&rr, m + 1, nu, &rhs, 1) else {
            return;
        };
        let mut d = x[nrs];
        if d.abs() < self.relax_floor && nrs > 0 {
            d = if d < 0.0 {
                -self.relax_floor
            } else {
                self.relax_floor
            };
            let a: Vec<f64> = (0..m)
                .flat_map(|r| rr[r * nu..r * nu + nrs].to_vec())
                .collect();
            let b: Vec<f64> = (0..m).map(|r| -rr[r * nu + nrs] * d).collect();
            let Ok(fixed) = least_squares(&a, m, nrs, &b, 1) else {
                return;
            };
            x = fixed;
        }
        let (npr, npc) = (self.pr.len(), self.pc.len());
        self.sr = x[..npr].to_vec();
        self.sc = (0..npc)
            .map(|i| C::new(x[npr + i], x[npr + npc + i]))
            .collect();
        self.d_relax = d;
    }

    // https://github.com/milanofthe/vectfit/issues/6
    fn compute_poles(&mut self) {
        let _s = rsprobe::scope!(DEBUG, "poles");
        let (nr, nc) = (self.pr.len(), self.pc.len());
        let dim = nr + 2 * nc;
        if dim == 0 {
            return;
        }
        if self.sr.len() != nr || self.sc.len() != nc {
            return;
        }
        let mut a = vec![0.0f64; dim * dim];
        let mut b = vec![0.0f64; dim];
        for i in 0..nr {
            a[i * dim + i] = self.pr[i];
            b[i] = 1.0;
        }
        for (i, pole) in self.pc.iter().enumerate() {
            let j = nr + 2 * i;
            let (re, im) = (pole.re, pole.im);
            a[j * dim + j] = re;
            a[(j + 1) * dim + j + 1] = re;
            a[j * dim + j + 1] = im;
            a[(j + 1) * dim + j] = -im;
            b[j] = 2.0;
        }
        let mut r = vec![0.0f64; dim];
        r[..nr].copy_from_slice(&self.sr[..nr]);
        for i in 0..nc {
            r[nr + 2 * i] = self.sc[i].re;
            r[nr + 2 * i + 1] = self.sc[i].im;
        }
        for i in 0..dim {
            for k in 0..dim {
                a[i * dim + k] -= b[i] * r[k] / self.d_relax;
            }
        }
        let Ok(eigs) = eigenvalues(&a, dim) else {
            return;
        };
        let itol = band_top(self.s) * REAL_EIGENVALUE_SHARE;
        let (mut pr, mut pc) = (Vec::new(), Vec::new());
        for p in eigs {
            if p.im.abs() <= itol {
                pr.push(p.re);
            } else if p.im > 0.0 {
                pc.push(p);
            }
        }
        self.pr = pr;
        self.pc = pc;
    }

    fn enforce_stability(&mut self) {
        for p in self.pr.iter_mut() {
            *p = -p.abs();
        }
        for p in self.pc.iter_mut() {
            *p = C::new(-p.re.abs(), p.im);
        }
    }

    fn compute_residues(&mut self) {
        let _s = rsprobe::scope!(DEBUG, "residues");
        let (nrf, ncd, n) = (self.nrf(), self.ncd(), self.s.len());
        let (nr, nc) = (self.pr.len(), self.pc.len());
        if 2 * n < nrf {
            return;
        }
        self.cache_x();
        let xf = &self.xf;
        let (data, wt) = (self.data, &self.wt);
        let (fit_const, fit_diff, fit_sqrt) = (self.fit_const, self.fit_diff, self.fit_sqrt);
        let solve = |e0: usize, ne: usize| {
            let basis = real_rows(n, nrf, |k, row| {
                for (v, &x) in row.iter_mut().zip(&xf[k * nrf..(k + 1) * nrf]) {
                    *v = x * wt[k][e0];
                }
            });
            let rhs = real_rows(n, ne, |k, row| {
                for (i, v) in row.iter_mut().enumerate() {
                    *v = data[k][e0 + i] * wt[k][e0 + i];
                }
            });
            least_squares(&basis, 2 * n, nrf, &rhs, ne).unwrap_or_else(|_| vec![f64::NAN; nrf * ne])
        };
        let x: Vec<Vec<f64>> = if self.uniform {
            let x = solve(0, self.nf);
            (0..self.nf)
                .map(|e| (0..nrf).map(|i| x[i * self.nf + e]).collect())
                .collect()
        } else {
            let solves = Work::ns((self.nf * 4 * n * nrf * nrf) as f64 * QR_NS_PER_FLOP);
            rspool::map(self.nf, solves, |e| solve(e, 1))
        };
        self.rr = Vec::with_capacity(self.nf);
        self.rc = Vec::with_capacity(self.nf);
        self.cst = Vec::with_capacity(self.nf);
        self.dif = Vec::with_capacity(self.nf);
        self.sqt = Vec::with_capacity(self.nf);
        for x in x {
            let mut o = 0;
            let mut cst = C::new(0.0, 0.0);
            if fit_const {
                cst = C::new(x[o], 0.0);
                o += 1;
            }
            let mut dif = C::new(0.0, 0.0);
            if fit_diff {
                dif = C::new(x[o], 0.0);
                o += 1;
            }
            let mut sqt = C::new(0.0, 0.0);
            if fit_sqrt {
                sqt = C::new(x[o], 0.0);
            }
            self.cst.push(cst);
            self.dif.push(dif);
            self.sqt.push(sqt);
            self.rr
                .push((0..nr).map(|i| C::new(x[ncd + i], 0.0)).collect());
            self.rc.push(
                (0..nc)
                    .map(|i| C::new(x[ncd + nr + i], x[ncd + nr + nc + i]))
                    .collect(),
            );
        }
    }

    fn relocate(&mut self, tol: f64, max_steps: usize, err_of: impl Fn(&Vf<'a>) -> f64) {
        for _ in 0..max_steps {
            rsprobe::add!(DEBUG, "relocations", 1);
            self.compute_sigma();
            self.compute_poles();
            self.enforce_stability();
            self.compute_residues();
            if err_of(self) < tol {
                break;
            }
        }
    }

    // https://github.com/milanofthe/vectfit/issues/6
    fn skim_spurious(&mut self, gamma: f64) -> bool {
        let (nr, nc) = (self.pr.len(), self.pc.len());
        if nr + nc == 0 {
            return false;
        }
        if self.rr.iter().any(|r| r.len() != nr) || self.rc.iter().any(|r| r.len() != nc) {
            return false;
        }
        let npole = nr + nc;
        let band_energy = |h: &dyn Fn(C) -> C| -> f64 {
            self.s.iter().map(|&z| h(z).norm_sqr()).sum::<f64>().sqrt()
        };
        let real_energy = self.pr.iter().enumerate().map(|(i, &p)| {
            let p = C::new(p, 0.0);
            self.rr
                .iter()
                .map(|rr| {
                    let r = rr[i];
                    band_energy(&|z| r / (z - p))
                })
                .collect::<Vec<f64>>()
        });
        let pair_energy = self.pc.iter().enumerate().map(|(i, &p)| {
            self.rc
                .iter()
                .map(|rc| {
                    let r = rc[i];
                    band_energy(&|z| r / (z - p) + r.conj() / (z - p.conj()))
                })
                .collect::<Vec<f64>>()
        });
        let energy: Vec<Vec<f64>> = real_energy.chain(pair_energy).collect();
        let mean: Vec<f64> = (0..self.nf)
            .map(|e| energy.iter().map(|row| row[e]).sum::<f64>() / npole as f64)
            .collect();
        let spurious: Vec<bool> = (0..npole)
            .map(|m| (0..self.nf).all(|e| mean[e] <= 0.0 || energy[m][e] < gamma * mean[e]))
            .collect();
        if !spurious.iter().any(|&x| x) {
            return false;
        }
        self.pr = (0..nr)
            .filter(|&i| !spurious[i])
            .map(|i| self.pr[i])
            .collect();
        self.pc = (0..nc)
            .filter(|&i| !spurious[nr + i])
            .map(|i| self.pc[i])
            .collect();
        true
    }

    fn model(&self) -> VfModel {
        let mut poles = self.pr.iter().map(|&p| C::new(p, 0.0)).collect::<Vec<_>>();
        for &p in &self.pc {
            poles.push(p);
            poles.push(p.conj());
        }
        let res = (0..self.nf)
            .map(|e| {
                let mut r: Vec<C> = self.rr[e].clone();
                for &rc in &self.rc[e] {
                    r.push(rc);
                    r.push(rc.conj());
                }
                r
            })
            .collect();
        VfModel {
            poles,
            res,
            cst: self.cst.clone(),
            dif: self.dif.clone(),
            sqt: self.sqt.clone(),
            delay: vec![0.0; self.nf],
            d: self.nf,
        }
    }

    fn weighted_residuals<'m>(&'m self, m: &VfModel, k: usize) -> impl Iterator<Item = f64> + 'm {
        m.eval(self.s[k])
            .into_iter()
            .zip(&self.data[k])
            .zip(&self.wt[k])
            .map(|((got, d), w)| (got - d).norm() * w)
    }

    // https://github.com/milanofthe/vectfit/issues/6
    fn err_max(&self) -> f64 {
        let m = self.model();
        (0..self.s.len())
            .flat_map(|k| self.weighted_residuals(&m, k))
            .fold(0.0f64, f64::max)
    }

    // https://github.com/milanofthe/vectfit/issues/6
    fn err_rms(&self) -> f64 {
        let m = self.model();
        let s2 = (0..self.s.len())
            .flat_map(|k| self.weighted_residuals(&m, k))
            .fold(0.0f64, |s2, d| s2 + d * d);
        (s2 / (self.s.len() * self.norm_entries) as f64).sqrt()
    }

    fn worst_sample(&self, exclude: &[usize]) -> usize {
        let m = self.model();
        let mut best = (0usize, -1.0f64);
        for k in 0..self.s.len() {
            if exclude.contains(&k) {
                continue;
            }
            let e: f64 = self.weighted_residuals(&m, k).sum();
            if e > best.1 {
                best = (k, e);
            }
        }
        best.0
    }
}

fn real_rows(n: usize, width: usize, mut row: impl FnMut(usize, &mut [C])) -> Vec<f64> {
    let mut out = vec![0.0; 2 * n * width];
    let mut z = vec![C::new(0.0, 0.0); width];
    for k in 0..n {
        row(k, &mut z);
        for (c, v) in z.iter().enumerate() {
            out[k * width + c] = v.re;
            out[(n + k) * width + c] = v.im;
        }
    }
    out
}

fn band_top(s: &[C]) -> f64 {
    s.iter().map(|z| z.im.abs()).fold(0.0, f64::max)
}

fn spread_cpx(n: usize, wmax: f64) -> Vec<C> {
    (0..n)
        .map(|i| {
            let w = wmax * (i as f64 + 1.0) / (n as f64 + 1.0);
            C::new(-w * START_DAMPING, w)
        })
        .collect()
}
fn spread_real(n: usize, wmax: f64) -> Vec<f64> {
    (0..n)
        .map(|i| -wmax * (i as f64 + 1.0) / (n as f64 + 1.0) * START_DAMPING)
        .collect()
}

// https://github.com/milanofthe/vectfit/issues/6
fn compress(data: &[Vec<C>]) -> Option<(Vec<Vec<C>>, Vec<f64>)> {
    let _s = rsprobe::scope!(DEBUG, "compress");
    let (ns, nf) = (data.len(), data[0].len());
    let a: Vec<f64> = (0..2 * ns)
        .flat_map(|r| (0..nf).map(move |e| (r, e)))
        .map(|(r, e)| {
            if r < ns {
                data[r][e].re
            } else {
                data[r - ns][e].im
            }
        })
        .collect();
    let svd = svd(&a, 2 * ns, nf).ok()?;
    let sv = svd.s;
    let top = sv.first().copied().unwrap_or(0.0);
    let q = sv
        .iter()
        .filter(|&&x| x > COMPRESS_DROP * top)
        .count()
        .max(1);
    let r = sv.len();
    let u = |i: usize, j: usize| svd.u[i * r + j];
    let ident: Vec<Vec<C>> = (0..ns)
        .map(|k| {
            (0..q)
                .map(|j| C::new(u(k, j) * sv[j], u(ns + k, j) * sv[j]))
                .collect()
        })
        .collect();
    let mut vt = vec![0.0; q * nf];
    for j in 0..q {
        for e in 0..nf {
            vt[j * nf + e] = svd.v[e * r + j];
        }
    }
    Some((ident, vt))
}

fn projected_max_error(vf: &Vf, vt: &[f64], nf: usize) -> f64 {
    let m = vf.model();
    let q = vf.nf;
    let mut err_re = vec![0.0; nf];
    let mut err_im = vec![0.0; nf];
    let mut worst = 0.0_f64;
    for (k, &z) in vf.s.iter().enumerate() {
        let got = m.eval(z);
        err_re.fill(0.0);
        err_im.fill(0.0);
        for (j, (&g, &d)) in got.iter().zip(&vf.data[k]).enumerate().take(q) {
            let diff = g - d;
            let row = &vt[j * nf..(j + 1) * nf];
            for e in 0..nf {
                err_re[e] += diff.re * row[e];
                err_im[e] += diff.im * row[e];
            }
        }
        for e in 0..nf {
            worst = worst.max(err_re[e].hypot(err_im[e]));
        }
    }
    worst
}

fn without_delays(s: &[C], data: &[Vec<C>], opts: &Options) -> (Vec<f64>, Option<Vec<Vec<C>>>) {
    let nf = data[0].len();
    let delays = if opts.delays.is_empty() {
        vec![0.0; nf]
    } else {
        assert_eq!(opts.delays.len(), nf, "one delay per entry");
        opts.delays.clone()
    };
    let shifted = delays.iter().any(|&t| t != 0.0).then(|| {
        s.iter()
            .zip(data)
            .map(|(&z, row)| {
                row.iter()
                    .zip(&delays)
                    .map(|(v, &t)| v * (z * t).exp())
                    .collect()
            })
            .collect()
    });
    (delays, shifted)
}

fn split_poles(poles: &[C]) -> (Vec<C>, Vec<f64>) {
    (
        poles
            .iter()
            .filter(|p| p.im > 0.0)
            .map(|p| C::new(-p.re.abs(), p.im))
            .collect(),
        poles
            .iter()
            .filter(|p| p.im == 0.0)
            .map(|p| -p.re.abs())
            .collect(),
    )
}

/// The residues, constants and the optional terms of every entry for the given `poles` (as
/// [`VfModel::poles`] lists them), with the basis, weights and delays of `opts`: one
/// least-squares solve, no relocation (a refit of a model on other samples, a leave-one-out
/// model). `None` where the samples do not determine them: two equations a sample, fewer than
/// the poles, the constant and the optional terms.
pub fn fit_residues(s: &[C], data: &[Vec<C>], poles: &[C], opts: &Options) -> Option<VfModel> {
    let (delays, shifted) = without_delays(s, data, opts);
    let data = shifted.as_deref().unwrap_or(data);
    let (pc, pr) = split_poles(poles);
    let mut vf = Vf::new(s, data, pc, pr, opts.relative);
    vf.fit_diff = opts.proportional;
    vf.fit_sqrt = opts.sqrt;
    if 2 * s.len() < vf.nrf() {
        return None;
    }
    vf.compute_residues();
    let mut m = vf.model();
    m.delay = delays;
    Some(m)
}

/// Fixed-order set-valued fit by relaxed vector fitting. `n_cpx`/`n_real` are the initial pole
/// counts; `tol`/`max_steps` the relocation convergence target. The order is whatever the poles
/// relocate to (a c.c. pair may split into two reals or vice-versa), NOT trimmed here. The
/// fixed-order primitive `fit_auto` builds on, part of the public surface, exercised by the tests.
pub fn fit(
    s: &[C],
    data: &[Vec<C>],
    n_cpx: usize,
    n_real: usize,
    tol: f64,
    max_steps: usize,
) -> VfModel {
    let wmax = band_top(s).max(BAND_TOP_FLOOR);
    let mut vf = Vf::new(
        s,
        data,
        spread_cpx(n_cpx, wmax),
        spread_real(n_real, wmax),
        true,
    );
    vf.compute_residues();
    vf.relocate(tol, max_steps, Vf::err_max);
    vf.model()
}

/// Automatic-order set-valued fit by *adding and skimming* (Grivet-Talocia/Bandinu; the scheme
/// behind scikit-rf's `auto_fit`). Start from one c.c. pair, relocate, and repeatedly: add a pair
/// seeded at the worst-error band, relocate, then skim poles whose band energy is spurious. Stop at
/// `tol`, when a new pair no longer cuts the RMS error (parsimony), or at the over-determination
/// cap. This decouples the model order from the anchor count and never fits solver noise into
/// spurious poles: the source of the between-anchor wobble/spikes. `max_poles` caps the order.
pub fn fit_auto(s: &[C], data: &[Vec<C>], tol: f64, max_poles: usize) -> VfModel {
    fit_auto_with(s, data, tol, max_poles, false)
}

/// [`fit_auto`] with an optional **sqrt(s) skin-effect branch term** in the basis:
/// surface impedance goes as sqrt(f), which is not rational:
/// a common-pole fit floors at ~1e-3 on wide lossy bands with the residual
/// error piled at the top band edge. One real sqrt(s) coefficient per entry (the
/// KK-consistent resistance+inductance pair) removes that floor. The LS drives
/// the coefficient to ~0 when the data carries no sqrt(f) content, so enabling it
/// is safe whenever enough samples support the extra column.
pub fn fit_auto_with(
    s: &[C],
    data: &[Vec<C>],
    tol: f64,
    max_poles: usize,
    sqrt_term: bool,
) -> VfModel {
    fit_auto_opts(
        s,
        data,
        tol,
        max_poles,
        &Options {
            sqrt: sqrt_term,
            ..Options::default()
        },
    )
}

/// [`fit_auto`] with the basis, weights, delays, start and order search of `opts`. The order
/// never exceeds `max_poles` (counting both members of a c.c. pair), nor what the samples
/// determine: the spread start is one c.c. pair and one real pole where both fit, fewer where
/// they do not. With absolute weights and more entries than real equations a sample, the poles
/// are identified on the compressed response ([`compress`]) and the residues of every entry
/// fitted with them at the end.
pub fn fit_auto_opts(
    s: &[C],
    data: &[Vec<C>],
    tol: f64,
    max_poles: usize,
    opts: &Options,
) -> VfModel {
    let _s = rsprobe::scope!("vector fit");
    let ns = s.len();
    let nf = data[0].len();
    let (delays, shifted) = without_delays(s, data, opts);
    let data = shifted.as_deref().unwrap_or(data);
    let compressed: Option<(Vec<Vec<C>>, Vec<f64>)> = (!opts.relative && nf > 2 * ns)
        .then(|| compress(data))
        .flatten();
    let ident: &[Vec<C>] = compressed.as_ref().map_or(data, |(id, _)| id.as_slice());
    let nq = ident[0].len();
    let wmax = band_top(s).max(BAND_TOP_FLOOR);
    // https://github.com/milanofthe/vectfit/issues/6
    let wlo = s
        .iter()
        .map(|z| z.im.abs())
        .filter(|&w| w > 0.0)
        .fold(wmax, f64::min);
    let nc_lim = (2 * ns * nq).saturating_sub(3 * nq + 1) / (2 * (nq + 1));
    let max_cpx = (max_poles / 2).min(nc_lim);
    // https://github.com/milanofthe/vectfit/issues/6
    let ncd = 1 + opts.proportional as usize + opts.sqrt as usize;
    let room = max_poles.min((2 * ns).saturating_sub(ncd));
    let (pc0, pr0) = if !opts.start.is_empty() && opts.start.len() <= room {
        split_poles(&opts.start)
    } else {
        let (n_cpx0, n_real0) = match room {
            0 => (0, 0),
            1 => (0, 1),
            2 => (1, 0),
            _ => (1, 1),
        };
        let n_turns = crate::delay::phase_turns(s, data).ceil() as usize;
        let n_cpx = n_cpx0
            .max(n_turns)
            .min(max_cpx)
            .min(room.saturating_sub(n_real0) / 2)
            .max(n_cpx0);
        (spread_cpx(n_cpx, wmax), vec![-wlo; n_real0])
    };

    let score = |vf: &Vf| -> f64 {
        if !opts.max_error {
            return vf.err_rms();
        }
        match &compressed {
            None => vf.err_max(),
            Some((_, vt)) => projected_max_error(vf, vt, nf),
        }
    };
    let refine_and_score = |vf: &mut Vf| {
        vf.compute_residues();
        vf.relocate(tol, opts.relocations, score);
        let before = score(vf);
        let (pr, pc) = (vf.pr.clone(), vf.pc.clone());
        if !vf.skim_spurious(opts.skim) {
            return before;
        }
        vf.compute_residues();
        let after = score(vf);
        rsprobe::trace!(
            "skim: {} -> {} poles (err {before:.2e} -> {after:.2e})",
            pr.len() + pc.len(),
            vf.pr.len() + vf.pc.len()
        );
        if after > before * opts.skim_slack {
            rsprobe::trace!("skim rejected");
            vf.pr = pr;
            vf.pc = pc;
            vf.compute_residues();
            before
        } else {
            after
        }
    };
    let start_at = |pc: Vec<C>, pr: Vec<f64>| {
        let mut vf = Vf::new(s, ident, pc, pr, opts.relative);
        vf.norm_entries = nf;
        vf.relax_floor = opts.relax_floor;
        vf.fit_diff = opts.proportional;
        vf.fit_sqrt = opts.sqrt;
        let err = refine_and_score(&mut vf);
        (vf, err)
    };
    let (mut vf, mut best_err) = start_at(pc0, pr0);
    let mut best = vf.model();
    let mut best_poles = (vf.pr.clone(), vf.pc.clone());
    rsprobe::debug!(
        "start: {ns} samples x {nf} entries ({nq} identified), cpx={} real={} err={:.2e} (tol={tol:.0e}, max_cpx={max_cpx})",
        vf.pc.len(),
        vf.pr.len(),
        best_err
    );

    // https://github.com/milanofthe/vectfit/issues/6
    let mut tried: Vec<usize> = Vec::new();
    let mut misses = 0usize;
    loop {
        while vf.pc.len() < max_cpx
            && vf.pr.len() + 2 * (vf.pc.len() + 1) <= max_poles
            && best_err >= tol
            && misses < opts.patience
        {
            if 2 * ns <= vf.nrf() + 2 {
                break;
            }
            let k = vf.worst_sample(&tried);
            tried.push(k);
            let w = s[k].im.abs().max(wlo);
            vf.pc.push(C::new(-w * START_DAMPING, w));
            let e = refine_and_score(&mut vf);
            if e < best_err {
                rsprobe::trace!(
                    "+pair@w={w:.3}: cpx={} real={} err={e:.2e} (improved)",
                    vf.pc.len(),
                    vf.pr.len()
                );
                best = vf.model();
                best_poles = (vf.pr.clone(), vf.pc.clone());
                best_err = e;
                misses = 0;
                tried.clear();
            } else {
                misses += 1;
                rsprobe::trace!(
                "+pair@w={w:.3}: cpx={} real={} err={e:.2e} (miss {misses}/{}, best {best_err:.2e})",
                vf.pc.len(),
                vf.pr.len(),
                opts.patience
            );
            }
        }
        let n2 = 2 * best_poles.1.len().max(1);
        if best_err < tol || n2 > max_cpx || best_poles.0.len() + 2 * n2 > room {
            break;
        }
        let (wide, e) = start_at(spread_cpx(n2, wmax), best_poles.0.clone());
        rsprobe::trace!(
            "doubled: cpx={} real={} err={e:.2e} (best {best_err:.2e})",
            wide.pc.len(),
            wide.pr.len()
        );
        if e >= best_err {
            break;
        }
        best = wide.model();
        best_poles = (wide.pr.clone(), wide.pc.clone());
        best_err = e;
        vf = wide;
        misses = 0;
        tried.clear();
    }
    if compressed.is_some() {
        let (pr, pc) = best_poles;
        let mut full = Vf::new(s, data, pc, pr, opts.relative);
        full.fit_diff = opts.proportional;
        full.fit_sqrt = opts.sqrt;
        full.compute_residues();
        best = full.model();
    }
    rsprobe::debug!("done: {} poles, err={best_err:.2e}", best.poles.len());
    best.delay = delays;
    best
}

#[cfg(test)]
mod par_tests {
    use super::*;
    use crate::constants::TEST_MAX_ERROR_TOL;

    fn synth(ns: usize, nf: usize, npole: usize) -> (Vec<C>, Vec<Vec<C>>) {
        let s: Vec<C> = (0..ns)
            .map(|i| C::new(0.0, 0.02 + 3.0 * i as f64 / (ns - 1) as f64))
            .collect();
        let poles: Vec<C> = (0..npole)
            .map(|k| C::new(-0.02 - 0.01 * k as f64, 0.1 + 2.8 * k as f64 / npole as f64))
            .collect();
        let data: Vec<Vec<C>> = s
            .iter()
            .map(|&z| {
                (0..nf)
                    .map(|e| {
                        let mut v = C::new(0.05 * ((e % 7) as f64 - 3.0), 0.0);
                        for (k, p) in poles.iter().enumerate() {
                            let r = C::new(
                                0.3 * (((e + k) % 5) as f64 - 2.0),
                                0.2 * (((e * 3 + k) % 4) as f64 - 1.5),
                            );
                            v += r / (z - p) + r.conj() / (z - p.conj());
                        }
                        v
                    })
                    .collect()
            })
            .collect();
        (s, data)
    }

    #[test]
    fn fit_is_bit_identical_across_thread_counts() {
        let (s, data) = synth(120, 16, 6);
        let run = |threads: usize| {
            let workers = std::sync::Arc::new(rspool::Workers::new(threads).unwrap());
            rspool::install(workers, || fit_auto(&s, &data, 1e-8, 16))
        };
        let (a, b) = (run(1), run(8));
        assert_eq!(a.poles, b.poles);
        assert_eq!(a.res, b.res);
        assert_eq!(a.cst, b.cst);
        assert_eq!(a.dif, b.dif);
    }

    // https://github.com/milanofthe/vectfit/issues/6
    #[test]
    fn a_response_that_turns_many_times_is_fitted() {
        let s: Vec<C> = (0..200)
            .map(|i| C::new(0.0, 0.01 + 3.0 * i as f64 / 199.0))
            .collect();
        let poles: Vec<C> = (0..9)
            .map(|k| C::new(-0.03, 0.2 + 2.6 * k as f64 / 8.0))
            .collect();
        let data: Vec<Vec<C>> = s
            .iter()
            .map(|&z| {
                vec![poles.iter().fold(C::new(0.9, 0.0), |a, &p| {
                    a * (z + p.conj()) * (z + p) / ((z - p) * (z - p.conj()))
                })]
            })
            .collect();
        assert!(crate::phase_turns(&s, &data) > 8.5);
        let opts = Options {
            proportional: false,
            relative: false,
            max_error: true,
            ..Options::default()
        };
        let m = fit_auto_opts(&s, &data, TEST_MAX_ERROR_TOL, 60, &opts);
        let err = s
            .iter()
            .zip(&data)
            .map(|(&z, row)| (m.eval(z)[0] - row[0]).norm())
            .fold(0.0, f64::max);
        assert!(
            err < TEST_MAX_ERROR_TOL,
            "error {err:e} with {} poles",
            m.order()
        );
    }

    #[test]
    fn a_compressed_many_port_fit_matches_and_restarts() {
        let (s, data) = synth(30, 100, 4);
        let opts = Options {
            relative: false,
            ..Options::default()
        };
        let m = fit_auto_opts(&s, &data, 1e-9, 20, &opts);
        let err = s
            .iter()
            .zip(&data)
            .flat_map(|(&z, row)| {
                let got = m.eval(z);
                row.iter()
                    .zip(got)
                    .map(|(a, b)| (a - b).norm())
                    .collect::<Vec<_>>()
            })
            .fold(0.0, f64::max);
        assert!(err < 1e-6, "compressed fit error {err:e}");
        let max_opts = Options {
            max_error: true,
            ..opts.clone()
        };
        let m_max = fit_auto_opts(&s, &data, TEST_MAX_ERROR_TOL, 20, &max_opts);
        let err_max = s
            .iter()
            .zip(&data)
            .flat_map(|(&z, row)| {
                let got = m_max.eval(z);
                row.iter()
                    .zip(got)
                    .map(|(a, b)| (a - b).norm())
                    .collect::<Vec<_>>()
            })
            .fold(0.0, f64::max);
        assert!(
            err_max < TEST_MAX_ERROR_TOL,
            "compressed max_error fit missed tol: {err_max:e}"
        );
        let again = fit_auto_opts(
            &s,
            &data,
            1e-9,
            20,
            &Options {
                start: m.poles().to_vec(),
                ..opts
            },
        );
        assert!(
            again.order() <= m.order(),
            "{} after {}",
            again.order(),
            m.order()
        );
        for (&z, row) in s.iter().zip(&data) {
            for (a, b) in row.iter().zip(again.eval(z)) {
                assert!(
                    (a - b).norm() < 1e-6,
                    "warm-started fit error {}",
                    (a - b).norm()
                );
            }
        }
    }

    #[test]
    #[ignore = "timing probe: cargo test --release fit_multiport_timing -- --ignored --nocapture"]
    fn fit_multiport_timing() {
        let ports = 14;
        let (s, data) = synth(300, ports * ports, 10);
        for threads in [1usize, 8] {
            let workers = std::sync::Arc::new(rspool::Workers::new(threads).unwrap());
            let ctx = rsprobe::Context::builder()
                .threshold(rsprobe::Level::DEBUG)
                .build();
            let m = {
                let _on = ctx.enter();
                rspool::install(workers, || fit_auto(&s, &data, 1e-6, 24))
            };
            let record = ctx.record();
            let get = |path: &[&str], measure: &str| {
                record
                    .find(path)
                    .map_or(0, |n| record.nodes[n as usize].get(measure))
            };
            let phase = |name: &str| {
                format!(
                    "{name} {:.0} ms in {} calls",
                    get(&["vector fit", name], "wall") as f64 * 1e-6,
                    get(&["vector fit", name], "calls")
                )
            };
            eprintln!(
                "threads={threads}: {:.0} ms, {} relocations, {}, {}, {} ({} poles)",
                get(&["vector fit"], "wall") as f64 * 1e-6,
                get(&["vector fit"], "relocations"),
                phase("sigma"),
                phase("poles"),
                phase("residues"),
                m.poles.len()
            );
        }
    }
}

#[cfg(test)]
mod sqrt_tests {
    use super::*;

    fn synth_skin(ns: usize, nf: usize, c_sqrt: f64) -> (Vec<C>, Vec<Vec<C>>) {
        let s: Vec<C> = (0..ns)
            .map(|i| C::new(0.0, 0.02 + 1.0 * i as f64 / (ns - 1) as f64))
            .collect();
        let p = C::new(-0.05, 0.4);
        let data: Vec<Vec<C>> = s
            .iter()
            .map(|&z| {
                (0..nf)
                    .map(|e| {
                        let r = C::new(0.3 + 0.1 * e as f64, 0.05);
                        C::new(0.2, 0.0)
                            + r / (z - p)
                            + r.conj() / (z - p.conj())
                            + z.sqrt() * (c_sqrt * (1.0 + e as f64))
                    })
                    .collect()
            })
            .collect();
        (s, data)
    }

    #[test]
    fn sqrt_term_removes_the_rational_floor() {
        let (s, data) = synth_skin(160, 2, 0.05);
        let rational = fit_auto_with(&s, &data, 1e-9, 20, false);
        let with_sqrt = fit_auto_with(&s, &data, 1e-9, 20, true);
        let err = |m: &VfModel| -> f64 {
            let mut worst = 0.0f64;
            for (k, &z) in s.iter().enumerate() {
                let got = m.eval(z);
                for e in 0..2 {
                    worst = worst.max((got[e] - data[k][e]).norm() / data[k][e].norm().max(1e-12));
                }
            }
            worst
        };
        let (e_rat, e_sqrt) = (err(&rational), err(&with_sqrt));
        assert!(
            e_sqrt < 1e-7,
            "sqrt-basis fit should be near-exact, got {e_sqrt:.2e}"
        );
        assert!(
            e_sqrt < e_rat / 100.0,
            "sqrt basis must beat the rational floor by >100x: rational {e_rat:.2e}, sqrt {e_sqrt:.2e}"
        );
        for (e, sqt) in with_sqrt.sqt.iter().enumerate() {
            let want = 0.05 * (1.0 + e as f64);
            assert!(
                (sqt.re - want).abs() < 1e-6,
                "entry {e}: sqt {} vs {want}",
                sqt.re
            );
        }
    }

    #[test]
    fn sqrt_term_is_inert_on_rational_data() {
        let (s, data) = synth_skin(160, 2, 0.0);
        let m = fit_auto_with(&s, &data, 1e-9, 20, true);
        for (e, sqt) in m.sqt.iter().enumerate() {
            assert!(sqt.norm() < 1e-6, "entry {e}: spurious sqt {}", sqt.norm());
        }
    }
}
