/// The cost of one flop of a per-entry least-squares factorization in ns, counted as `4 n c^2`
/// for `2 n` rows and `c` columns. It sizes the work that runs on the lent workers.
/// Used by: `engine::Vf::compute_sigma`, `engine::Vf::compute_residues`.
/// Measured on one thread of a Ryzen 9 5950X with the 14-port case of `fit_multiport_timing`
/// (300 samples, 196 entries), with the rows built and the QR and least squares of rslab: 0.18 ns
/// for the QR of the pole relocation over 9.85e9 flops (1.78 s), and 0.25 ns for the least squares
/// of the residues over 3.15e9 flops (0.80 s).
pub const QR_NS_PER_FLOP: f64 = 0.2;

/// The magnitude floor of a relative weight as a share of the median magnitude of the entry.
/// Used by: `engine::weights`.
/// The value is not measured. It was set with the relative weighting, low enough that the band of
/// an entry away from its resonances keeps its own relative accuracy.
pub const REL_FLOOR_MEDIAN: f64 = 0.05;

/// The magnitude floor of a relative weight as a share of the peak magnitude of the entry. A
/// transmission zero is weighted as at most this far below the peak and not as noise that the fit
/// has to follow exactly.
/// Used by: `engine::weights`.
/// The value is not measured. It was set with the relative weighting.
pub const REL_FLOOR_PEAK: f64 = 1e-6;

/// The default of `Options::relax_floor`, the smallest magnitude of the relaxation constant `d` of
/// the sigma identification before `d` is fixed (Gustavsen 2006).
/// Used by: `engine::Options::default`.
/// The value is not measured.
pub const RELAX_FLOOR: f64 = 1e-12;

/// The damping of a starting pole as a share of its frequency: `-a + jb` with `a = b * this`
/// (Gustavsen and Semlyen 1999, `a = b / 100` for complex starting poles). The real starting poles
/// and the pairs seeded while the order grows take the same share.
/// Used by: `engine::spread_cpx`, `engine::spread_real`, `engine::fit_auto_opts`.
pub const START_DAMPING: f64 = 0.01;

/// The floor of the highest sample frequency from which the starting poles are spread. Samples at
/// DC alone then still give starting poles off the origin, where a partial fraction at a sample
/// would divide by zero.
/// Used by: `engine::fit`, `engine::fit_auto_opts`.
/// Any positive value far below the samples of a normalised band serves. The value is not measured.
pub const BAND_TOP_FLOOR: f64 = 1e-12;

/// An eigenvalue of the pole relocation whose imaginary part is at most this share of the highest
/// sample frequency is taken as a real pole.
/// Used by: `engine::Vf::compute_poles`.
/// The real Schur form gives a real eigenvalue no imaginary part, and the share takes a complex pair
/// whose imaginary part is negligible against the band as two real poles. The value is not
/// measured.
pub const REAL_EIGENVALUE_SHARE: f64 = 1e-9;

/// Singular values of the stacked real and imaginary parts of a response (samples x entries)
/// below this share of the largest are left out of its compression.
/// Used by: `engine::compress`.
/// The share is round-off, about 450 times the machine epsilon.
pub const COMPRESS_DROP: f64 = 1e-13;

/// A pole of a `VfModel` whose imaginary part is at most this share of the largest pole magnitude
/// is taken as real when the poles are split into real poles and pair representatives.
/// Used by: `ratmodel::RationalModel::from_vf`.
/// The engine lists a real pole with an imaginary part of exactly zero (`engine::Vf::model`), so
/// any share between zero and the smallest imaginary part of a pair serves. The value is not
/// measured.
pub const REAL_POLE_SHARE: f64 = 1e-12;

/// The share of the constant term `|D|` of an entry above which its sqrt(s) term at the top of the
/// band, `|sq| sqrt(2 pi fmax)`, counts as significant, so that the Verilog-A export refuses the
/// model. The top of the band is where sqrt(f) is largest.
/// Used by: `export::export_verilog_a`.
/// The value is not measured.
pub const SQRT_TERM_SIGNIFICANT: f64 = 1e-9;

/// The magnitude below which a pivot, an entry, a norm or a divisor counts as zero, and the floor
/// to which a divisor is raised so that a division stays finite.
/// Used by: `export::export_verilog_a`, `passivity::inv`, `passivity::sym_min_eig`,
/// `passivity::enforce`.
/// The value lies far below any quantity of a model in physical units and above the subnormal
/// range of f64, which starts at 2.2e-308.
pub const TINY: f64 = 1e-300;

/// The floor of a conductance scale in S: the largest magnitude of the Hermitian part in the
/// inverse iteration, and the scale of a model for its relative tolerances. A matrix or a model of
/// zeros then still has a positive scale.
/// Used by: `passivity::sym_min_eig`, `passivity::model_scale`.
/// The value is not measured.
pub const SCALE_FLOOR: f64 = 1e-12;

/// The smallest eigenvalue of the Hermitian part counts as a passivity violation below minus this
/// share of the conductance scale of the model.
/// Used by: `passivity::scan`, `passivity::check`.
/// The share is about 4500 times the machine epsilon, above the round-off of an eigenvalue of a
/// matrix of that scale. The value is not measured.
pub const PASSIVITY_TOL: f64 = 1e-12;

/// The shift of the inverse iteration below the smallest eigenvalue of the Hermitian part, as a
/// share of the largest magnitude of its entries. The shifted matrix is then nonsingular, and the
/// iteration converges fast where the shift is small against the gap to the next eigenvalue.
/// Used by: `passivity::sym_min_eig`.
/// The value is not measured.
pub const INVERSE_ITERATION_SHIFT: f64 = 1e-4;

/// The lowest frequency of the passivity scan as a share of `fmax`, in place of omega = 0.
/// Used by: `passivity::scan_grid`.
/// The value is not measured.
pub const DC_PROXY: f64 = 1e-6;

/// The smallest magnitude of the imaginary part of an eigenvalue of the Hamiltonian matrix on the
/// normalised axis `s / (2 pi fmax)` that counts as a crossing. Eigenvalues at or near the origin
/// carry no crossing frequency.
/// Used by: `passivity::hamiltonian_crossings`.
/// The value is not measured.
pub const CROSSING_MIN_FREQ: f64 = 1e-9;

/// An eigenvalue of the Hamiltonian matrix counts as purely imaginary where its real part is at
/// most this share of its imaginary part.
/// Used by: `passivity::hamiltonian_crossings`.
/// The value is not measured.
pub const CROSSING_RE_SHARE: f64 = 1e-6;

/// Crossing frequencies closer than this share of the frequency are taken as one.
/// Used by: `passivity::hamiltonian_crossings`.
/// The value is not measured.
pub const CROSSING_MERGE: f64 = 1e-3;

/// The margin that the passivity enforcement aims at, as a share of the conductance scale of the
/// model: headroom for a transient simulation and for thin notches between the points of the scan.
/// Used by: `passivity::enforce`.
/// The value is not measured.
pub const ENFORCE_MARGIN: f64 = 1e-4;

/// The factor by which the passivity enforcement may raise the fit error. The ceiling of the fit
/// error is the larger of this factor times the error before and [`FIT_ERROR_SLACK`] above it.
/// Used by: `passivity::enforce`.
/// The value is not measured.
pub const FIT_ERROR_GROWTH: f64 = 20.0;

/// The amount by which the passivity enforcement may raise the fit error in any case, so that a
/// fit with an error near zero still has room ([`FIT_ERROR_GROWTH`]).
/// Used by: `passivity::enforce`.
/// The value is not measured.
pub const FIT_ERROR_SLACK: f64 = 3e-3;

/// The ridge of the least squares of the passivity enforcement, as a share of the largest diagonal
/// entry of its normal matrix.
/// Used by: `passivity::enforce`.
/// The value is not measured.
pub const RIDGE_SHARE: f64 = 1e-6;

/// The smallest gain of the passivity margin, as a share of the conductance scale of the model,
/// for which a step of the enforcement is accepted.
/// Used by: `passivity::enforce`.
/// The value is not measured.
pub const MARGIN_GAIN: f64 = 1e-9;

/// The tolerance that a test passes to a fit with `Options::max_error` and absolute weights. The
/// fit then aims the largest absolute error over the samples and entries at the tolerance itself,
/// so the test asserts that error against the same value.
/// Used by: `engine::par_tests::a_response_that_turns_many_times_is_fitted`.
#[cfg(test)]
pub const TEST_MAX_ERROR_TOL: f64 = 1e-6;
