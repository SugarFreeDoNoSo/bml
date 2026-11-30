//! Separate opt-in FMA experiment for native F32 projections.
//!
//! Numerical policy (`NUMERICAL_POLICY`):
//! - Strictly separated from `native_f32::Backend::Avx`, which remains AVX-only
//!   with separate `vmulpd`/`vaddpd` instructions and is never conflated with FMA.
//! - Each F32 operand is widened to F64 (`f64::from`), rows visit columns in
//!   ascending order from `-0.0f64`, and each step evaluates a fused
//!   multiply-accumulate (`_mm256_fmadd_pd` for 4-row groups, `f64::mul_add`
//!   for scalar tail rows) before the final F32 cast.
//! - On finite F32 operands, two 24-bit significands multiply to at most 48 bits
//!   within the normal F64 exponent range (53-bit significand), so the product
//!   incurs zero intermediate rounding. Equivalence is still verified empirically
//!   and reported explicitly via [`compare_against_exact`], never assumed.
//! - A genuine diverging control ([`f32_fma_divergence_control`]) exercises
//!   32-bit FMA vs separate multiply-add where intermediate rounding differs,
//!   ensuring the divergence reporter catches distinct bits honestly.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::native_f32::weight_at;
use crate::native_f32::{validate_shape, PackedHead, ProjectionError};
use std::fmt;

/// Declared numerical policy identifier for the separate FMA experiment.
pub const NUMERICAL_POLICY: &str = "experimental-f32-widened-to-f64-ordered-fma-f32-output";

/// Explicit selection mode for the separate FMA experiment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FmaMode {
    /// Experimental FMA explicitly disabled (always rejected as unavailable).
    Disabled,
    /// Opt-in AVX+FMA widened F64 evaluation when supported by CPU and OS.
    AvxFma,
}

impl FmaMode {
    /// Whether this mode is enabled and supported by target, CPU and OS.
    pub fn available(self) -> bool {
        match self {
            Self::Disabled => false,
            Self::AvxFma => {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                {
                    fma_supported(
                        std::is_x86_feature_detected!("avx"),
                        std::is_x86_feature_detected!("fma"),
                    )
                }
                #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
                {
                    fma_supported(false, false)
                }
            }
        }
    }

    /// Resolve this mode without executing a projection.
    pub fn resolve(self) -> Result<(), FmaError> {
        select_fma(self.available())
    }
}

fn fma_supported(avx: bool, fma: bool) -> bool {
    avx && fma
}

fn select_fma(fma_available: bool) -> Result<(), FmaError> {
    if fma_available {
        Ok(())
    } else {
        Err(FmaError::FmaUnavailable)
    }
}

/// Preflight errors for the experimental FMA path; no output bits are modified on error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FmaError {
    /// Row-major shape or weight-slice preflight failed.
    Shape(ProjectionError),
    /// Packed head dimensions did not match caller input/output slices.
    PackedShapeMismatch {
        /// Rows stored in the packed head.
        expected_rows: usize,
        /// Columns stored in the packed head.
        expected_cols: usize,
        /// Rows supplied by the output slice.
        actual_rows: usize,
        /// Columns supplied by the input slice.
        actual_cols: usize,
    },
    /// CPU and OS do not report both AVX and FMA support on this target.
    FmaUnavailable,
}

impl fmt::Display for FmaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape(err) => write!(f, "{err}"),
            Self::PackedShapeMismatch {
                expected_rows,
                expected_cols,
                actual_rows,
                actual_cols,
            } => write!(
                f,
                "packed FMA shape mismatch: expected {expected_rows}x{expected_cols}, got {actual_rows}x{actual_cols}"
            ),
            Self::FmaUnavailable => f.write_str("experimental F32 AVX+FMA backend unavailable"),
        }
    }
}

impl std::error::Error for FmaError {}

/// Work breakdown completed by a successful experimental FMA projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FmaProjectionWork {
    /// Groups of four independent rows evaluated with `_mm256_fmadd_pd`.
    pub vector_groups: usize,
    /// Remaining tail rows evaluated with scalar FMA (`f64::mul_add`).
    pub scalar_rows: usize,
}

/// First observed bit divergence between the exact reference and an FMA output.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FmaDivergence {
    /// Zero-based output row index.
    pub row: usize,
    /// IEEE-754 bit pattern of the exact non-FMA reference output.
    pub exact_bits: u32,
    /// IEEE-754 bit pattern of the experimental FMA output.
    pub fma_bits: u32,
    /// Absolute difference computed in F64 (`|exact - fma|`).
    pub abs_diff_f64: f64,
}

/// Explicit bit-comparison report between exact non-FMA and experimental FMA outputs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FmaDivergenceReport {
    /// Total output elements compared.
    pub total_outputs: usize,
    /// Number of outputs whose F32 bits matched identically.
    pub exact_bit_matches: usize,
    /// Number of finite pairs whose F32 bits differed (including `+0.0` vs `-0.0`).
    pub finite_bit_divergences: usize,
    /// Number of non-finite pairs whose F32 bits differed.
    pub non_finite_bit_divergences: usize,
    /// First differing output, if any.
    pub first_divergence: Option<FmaDivergence>,
}

impl FmaDivergenceReport {
    /// True only when every compared output bit matched identically.
    pub fn is_bit_exact(&self) -> bool {
        self.finite_bit_divergences == 0
            && self.non_finite_bit_divergences == 0
            && self.exact_bit_matches == self.total_outputs
    }
}

/// Genuine diverging control comparing separate F32 multiply-add against F32 FMA.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FmaDivergenceControl {
    /// Bits of separate `(a * b) + c` in F32.
    pub separate_bits: u32,
    /// Bits of fused `a.mul_add(b, c)` in F32.
    pub fused_bits: u32,
    /// Report produced by [`compare_against_exact`] on the control pair.
    pub report: FmaDivergenceReport,
}

/// Compare experimental FMA outputs against the exact non-FMA reference bit by bit.
pub fn compare_against_exact(
    exact: &[f32],
    experimental: &[f32],
) -> Result<FmaDivergenceReport, String> {
    if exact.len() != experimental.len() {
        return Err(format!(
            "FMA comparison length mismatch: exact={}, experimental={}",
            exact.len(),
            experimental.len()
        ));
    }
    let mut exact_bit_matches = 0usize;
    let mut finite_bit_divergences = 0usize;
    let mut non_finite_bit_divergences = 0usize;
    let mut first_divergence = None;
    for (row, (&e, &f)) in exact.iter().zip(experimental).enumerate() {
        let exact_bits = e.to_bits();
        let fma_bits = f.to_bits();
        if exact_bits == fma_bits {
            exact_bit_matches += 1;
        } else {
            if e.is_finite() && f.is_finite() {
                finite_bit_divergences += 1;
            } else {
                non_finite_bit_divergences += 1;
            }
            if first_divergence.is_none() {
                first_divergence = Some(FmaDivergence {
                    row,
                    exact_bits,
                    fma_bits,
                    abs_diff_f64: (f64::from(e) - f64::from(f)).abs(),
                });
            }
        }
    }
    Ok(FmaDivergenceReport {
        total_outputs: exact.len(),
        exact_bit_matches,
        finite_bit_divergences,
        non_finite_bit_divergences,
        first_divergence,
    })
}

/// Genuine diverging control where F32 FMA differs from separate F32 multiply-add.
///
/// For `a = 1 + 2^-23`, `b = 1 - 2^-23`, `c = -1`, the exact product is `1 - 2^-46`.
/// Separate F32 arithmetic rounds `a * b` to `1.0`, yielding `1.0 + (-1.0) = 0.0`
/// (`0x0000_0000`), whereas `f32::mul_add` retains `-2^-46` (`0xa880_0000`).
pub fn f32_fma_divergence_control() -> FmaDivergenceControl {
    let u = 2.0f32.powi(-23);
    let a = std::hint::black_box(1.0f32 + u);
    let b = std::hint::black_box(1.0f32 - u);
    let c = std::hint::black_box(-1.0f32);
    let product = std::hint::black_box(a * b);
    let separate = std::hint::black_box(product + c);
    let fused = std::hint::black_box(a.mul_add(b, c));
    let report = compare_against_exact(&[separate], &[fused]).unwrap();
    FmaDivergenceControl {
        separate_bits: separate.to_bits(),
        fused_bits: fused.to_bits(),
        report,
    }
}

/// Project row-major little-endian F32 weights using experimental AVX+FMA.
///
/// Preflight checks shape/length and runtime AVX+FMA support before writing any
/// output element. Errors leave every caller output bit unchanged.
pub fn project(
    weights: &[u8],
    input: &[f32],
    output: &mut [f32],
) -> Result<FmaProjectionWork, FmaError> {
    validate_shape(output.len(), input.len(), weights.len()).map_err(FmaError::Shape)?;
    FmaMode::AvxFma.resolve()?;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let vector_groups = {
        // SAFETY: resolve checked runtime AVX and FMA CPU/OS support;
        // validate_shape established positive dimensions and exact byte length.
        unsafe { project_avx_fma_rows(weights, input, output) }
    };
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    return Err(FmaError::FmaUnavailable);

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Ok(FmaProjectionWork {
        vector_groups,
        scalar_rows: output.len() - vector_groups * 4,
    })
}

/// Apply a reusable [`PackedHead`] using experimental AVX+FMA.
///
/// Preflight checks packed dimensions and runtime AVX+FMA support before writing
/// any output element. Errors leave every caller output bit unchanged.
pub fn run_packed(
    head: &PackedHead,
    input: &[f32],
    out: &mut [f32],
) -> Result<FmaProjectionWork, FmaError> {
    if input.len() != head.cols() || out.len() != head.rows() {
        return Err(FmaError::PackedShapeMismatch {
            expected_rows: head.rows(),
            expected_cols: head.cols(),
            actual_rows: out.len(),
            actual_cols: input.len(),
        });
    }
    FmaMode::AvxFma.resolve()?;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        // SAFETY: resolve checked runtime AVX and FMA CPU/OS support;
        // PackedHead construction and shape check establish all slice bounds.
        unsafe { vector_packed_avx_fma(head, input, out) };
        let groups = head.rows() / 4;
        Ok(FmaProjectionWork {
            vector_groups: groups,
            scalar_rows: head.rows() - groups * 4,
        })
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        Err(FmaError::FmaUnavailable)
    }
}

/// # Safety
/// The CPU and OS must support AVX and FMA. Shape validation must have
/// established positive dimensions and the exact row-major byte length.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx,fma")]
#[inline(never)]
unsafe fn project_avx_fma_rows(weights: &[u8], input: &[f32], output: &mut [f32]) -> usize {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::{_mm256_fmadd_pd, _mm256_set1_pd, _mm256_set_pd, _mm256_storeu_pd};
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{_mm256_fmadd_pd, _mm256_set1_pd, _mm256_set_pd, _mm256_storeu_pd};

    let groups = output.len() / 4;
    let stride = std::mem::size_of_val(input);
    for group in 0..groups {
        let first_row = group * 4;
        let start = first_row * stride;
        let mut sums = [0.0f64; 4];
        // SAFETY: caller established AVX+FMA availability; weight_at uses checked
        // slice indexing; all four rows exist because group < output.len()/4;
        // storeu writes four f64s into this stack array.
        unsafe {
            let mut accumulators = _mm256_set1_pd(-0.0);
            for (col, &x) in input.iter().enumerate() {
                let offset = start + col * size_of::<f32>();
                let lanes = _mm256_set_pd(
                    weight_at(weights, offset + 3 * stride),
                    weight_at(weights, offset + 2 * stride),
                    weight_at(weights, offset + stride),
                    weight_at(weights, offset),
                );
                accumulators = _mm256_fmadd_pd(lanes, _mm256_set1_pd(f64::from(x)), accumulators);
            }
            _mm256_storeu_pd(sums.as_mut_ptr(), accumulators);
        }
        for (lane, sum) in sums.into_iter().enumerate() {
            output[first_row + lane] = sum as f32;
        }
    }
    for (row, value) in output.iter_mut().enumerate().skip(groups * 4) {
        let start = row * stride;
        let mut acc = -0.0f64;
        for (col, &x) in input.iter().enumerate() {
            acc = weight_at(weights, start + col * size_of::<f32>()).mul_add(f64::from(x), acc);
        }
        *value = acc as f32;
    }
    groups
}

/// # Safety
/// The CPU and OS must support AVX and FMA. PackedHead construction and caller
/// dimension validation must have established all slice lengths.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx,fma")]
#[inline(never)]
unsafe fn vector_packed_avx_fma(head: &PackedHead, input: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::{
        _mm256_cvtpd_ps, _mm256_cvtps_pd, _mm256_fmadd_pd, _mm256_set1_pd, _mm_loadu_ps,
        _mm_storeu_ps,
    };
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{
        _mm256_cvtpd_ps, _mm256_cvtps_pd, _mm256_fmadd_pd, _mm256_set1_pd, _mm_loadu_ps,
        _mm_storeu_ps,
    };

    let cols = head.cols();
    let data = head.data();
    for (weights, dst) in data
        .chunks_exact(4 * cols)
        .zip(out.as_chunks_mut::<4>().0.iter_mut())
    {
        let mut sum = _mm256_set1_pd(-0.0);
        for (w, &x) in weights.as_chunks::<4>().0.iter().zip(input) {
            // SAFETY: each chunk holds four valid F32 values with no alignment requirement.
            let v = _mm256_cvtps_pd(unsafe { _mm_loadu_ps(w.as_ptr()) });
            sum = _mm256_fmadd_pd(v, _mm256_set1_pd(f64::from(x)), sum);
        }
        // SAFETY: each output chunk has space for four F32 values.
        unsafe {
            _mm_storeu_ps(dst.as_mut_ptr(), _mm256_cvtpd_ps(sum));
        }
    }
    let base = (head.rows() / 4) * 4;
    for (row, dst) in out[base..].iter_mut().enumerate() {
        let start = (base + row) * cols;
        let mut acc = -0.0f64;
        for (&w, &x) in data[start..start + cols].iter().zip(input) {
            acc = f64::from(w).mul_add(f64::from(x), acc);
        }
        *dst = acc as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_f32::{project as exact_project, Backend};

    #[test]
    fn capability_detection_selection_and_error_formatting_are_explicit() {
        assert!(!FmaMode::Disabled.available());
        assert_eq!(FmaMode::Disabled.resolve(), Err(FmaError::FmaUnavailable));

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        assert_eq!(
            FmaMode::AvxFma.available(),
            std::is_x86_feature_detected!("avx") && std::is_x86_feature_detected!("fma")
        );
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        assert!(!FmaMode::AvxFma.available());

        assert!(fma_supported(true, true));
        assert!(!fma_supported(true, false));
        assert!(!fma_supported(false, true));
        assert!(!fma_supported(false, false));

        assert_eq!(select_fma(true), Ok(()));
        assert_eq!(select_fma(false), Err(FmaError::FmaUnavailable));
        assert_eq!(
            FmaMode::AvxFma.resolve().is_ok(),
            FmaMode::AvxFma.available()
        );

        assert_eq!(
            FmaError::Shape(ProjectionError::EmptyInput).to_string(),
            "F32 projection input has no columns"
        );
        assert_eq!(
            FmaError::PackedShapeMismatch {
                expected_rows: 5,
                expected_cols: 3,
                actual_rows: 4,
                actual_cols: 2,
            }
            .to_string(),
            "packed FMA shape mismatch: expected 5x3, got 4x2"
        );
        assert_eq!(
            FmaError::FmaUnavailable.to_string(),
            "experimental F32 AVX+FMA backend unavailable"
        );
    }

    #[test]
    fn divergence_reporter_and_f32_control_flag_distinct_bits_without_claiming_parity() {
        assert_eq!(
            compare_against_exact(&[1.0], &[1.0, 2.0]).unwrap_err(),
            "FMA comparison length mismatch: exact=1, experimental=2"
        );

        let exact_report = compare_against_exact(&[-0.0, 1.5], &[-0.0, 1.5]).unwrap();
        assert!(exact_report.is_bit_exact());
        assert_eq!(exact_report.total_outputs, 2);
        assert_eq!(exact_report.exact_bit_matches, 2);
        assert_eq!(exact_report.finite_bit_divergences, 0);
        assert_eq!(exact_report.non_finite_bit_divergences, 0);
        assert_eq!(exact_report.first_divergence, None);

        // Inconsistent match count must not report bit exactness.
        let incomplete = FmaDivergenceReport {
            total_outputs: 2,
            exact_bit_matches: 1,
            finite_bit_divergences: 0,
            non_finite_bit_divergences: 0,
            first_divergence: None,
        };
        assert!(!incomplete.is_bit_exact());

        // Signed-zero difference + finite difference + both directions of finite/non-finite mismatch.
        let mixed = compare_against_exact(
            &[1.0, -0.0, 2.0, f32::INFINITY, f32::NAN, 1.0],
            &[1.0, 0.0, 2.5, f32::NEG_INFINITY, 1.0, f32::NAN],
        )
        .unwrap();
        assert!(!mixed.is_bit_exact());
        assert_eq!(mixed.total_outputs, 6);
        assert_eq!(mixed.exact_bit_matches, 1);
        assert_eq!(mixed.finite_bit_divergences, 2);
        assert_eq!(mixed.non_finite_bit_divergences, 3);
        let first = mixed.first_divergence.unwrap();
        assert_eq!(first.row, 1);
        assert_eq!(first.exact_bits, 0x8000_0000);
        assert_eq!(first.fma_bits, 0x0000_0000);
        assert_eq!(first.abs_diff_f64, 0.0);

        // Finite divergence with nonzero magnitude in both sign directions.
        let diff_up = compare_against_exact(&[1.0, 2.0], &[1.25, 3.0]).unwrap();
        assert!(!diff_up.is_bit_exact());
        assert_eq!(diff_up.finite_bit_divergences, 2);
        assert_eq!(diff_up.first_divergence.unwrap().abs_diff_f64, 0.25);

        let diff_down = compare_against_exact(&[2.0], &[1.25]).unwrap();
        assert_eq!(diff_down.first_divergence.unwrap().abs_diff_f64, 0.75);

        // Non-finite only divergence must still make is_bit_exact() false.
        let non_finite_only =
            compare_against_exact(&[f32::INFINITY], &[f32::NEG_INFINITY]).unwrap();
        assert!(!non_finite_only.is_bit_exact());
        assert_eq!(non_finite_only.finite_bit_divergences, 0);
        assert_eq!(non_finite_only.non_finite_bit_divergences, 1);

        // Genuine 32-bit FMA divergence control.
        let control = f32_fma_divergence_control();
        assert_eq!(control.separate_bits, 0x0000_0000);
        assert_eq!(control.fused_bits, 0xa880_0000);
        assert!(!control.report.is_bit_exact());
        assert_eq!(control.report.exact_bit_matches, 0);
        assert_eq!(control.report.finite_bit_divergences, 1);
        assert_eq!(control.report.non_finite_bit_divergences, 0);
        let ctrl_div = control.report.first_divergence.unwrap();
        assert_eq!(ctrl_div.row, 0);
        assert_eq!(ctrl_div.exact_bits, 0x0000_0000);
        assert_eq!(ctrl_div.fma_bits, 0xa880_0000);
        assert_eq!(ctrl_div.abs_diff_f64, 2.0f64.powi(-46));
    }

    #[test]
    fn errors_preserve_output_bits_and_available_fma_matches_exact_f32_contract() {
        let sentinel = [f32::from_bits(0x7fc1_2345), -0.0, 3.5, -1.25, 0.5];
        let sentinel_bits = sentinel.map(f32::to_bits);
        let mut out = sentinel;
        assert_eq!(
            project(&[], &[], &mut out),
            Err(FmaError::Shape(ProjectionError::EmptyInput))
        );
        assert_eq!(out.map(f32::to_bits), sentinel_bits);

        let head = PackedHead::new(&[0u8; 5 * 3 * 4], 3, 5, 5 * 3 * 4).unwrap();
        assert_eq!(
            run_packed(&head, &[1.0, 2.0], &mut out),
            Err(FmaError::PackedShapeMismatch {
                expected_rows: 5,
                expected_cols: 3,
                actual_rows: 5,
                actual_cols: 2,
            })
        );
        assert_eq!(out.map(f32::to_bits), sentinel_bits);
        assert_eq!(
            run_packed(&head, &[1.0, 2.0, 3.0], &mut out[..4]),
            Err(FmaError::PackedShapeMismatch {
                expected_rows: 5,
                expected_cols: 3,
                actual_rows: 4,
                actual_cols: 3,
            })
        );
        assert_eq!(out.map(f32::to_bits), sentinel_bits);

        if !FmaMode::AvxFma.available() {
            assert_eq!(
                project(&[0u8; 5 * 3 * 4], &[1.0, 2.0, 3.0], &mut out),
                Err(FmaError::FmaUnavailable)
            );
            assert_eq!(out.map(f32::to_bits), sentinel_bits);
            assert_eq!(
                run_packed(&head, &[1.0, 2.0, 3.0], &mut out),
                Err(FmaError::FmaUnavailable)
            );
            assert_eq!(out.map(f32::to_bits), sentinel_bits);
            return;
        }

        // Signed-zero negative seed check in both vector lanes (row 0) and scalar tail (row 4).
        let neg_zero_raw: Vec<u8> = [-0.0f32; 5 * 3]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let mut nz_row = [0.0f32; 5];
        let mut nz_packed = [0.0f32; 5];
        project(&neg_zero_raw, &[1.0; 3], &mut nz_row).unwrap();
        let nz_head = PackedHead::new(&neg_zero_raw, 3, 5, neg_zero_raw.len()).unwrap();
        run_packed(&nz_head, &[1.0; 3], &mut nz_packed).unwrap();
        assert_eq!(nz_row.map(f32::to_bits), [0x8000_0000; 5]);
        assert_eq!(nz_packed.map(f32::to_bits), [0x8000_0000; 5]);

        // Available AVX+FMA: verify row-major and packed across vector groups + scalar tails,
        // signed zeros, cancellation, subnormals, rounding ties, and odd offsets.
        for rows in 1..=9 {
            for cols in 1..=7 {
                let raw: Vec<u8> = (0..rows)
                    .flat_map(|r| {
                        (0..cols).map(move |c| {
                            let idx = (r * 11 + c * 5) % 8;
                            [
                                -0.0f32,
                                0.0,
                                1.0,
                                -1.0,
                                2.0f32.powi(-23),
                                f32::from_bits(1),
                                2.0f32.powi(24),
                                -2.0f32.powi(24),
                            ][idx]
                        })
                    })
                    .flat_map(f32::to_le_bytes)
                    .collect();
                let mut unaligned = vec![0xa5];
                unaligned.extend(&raw);
                let input: Vec<f32> = (0..cols)
                    .map(|c| [1.0f32, -0.5, 0.25, 1.0 + 2.0f32.powi(-23), -1.0][c % 5])
                    .collect();
                let mut exact = vec![0.0f32; rows];
                let mut fma_row = vec![f32::NAN; rows];
                let mut fma_packed = vec![f32::NAN; rows];
                exact_project(&unaligned[1..], &input, &mut exact, Backend::Scalar).unwrap();
                let work_row = project(&unaligned[1..], &input, &mut fma_row).unwrap();
                assert_eq!(work_row.vector_groups, rows / 4);
                assert_eq!(work_row.scalar_rows, rows % 4);
                let report_row = compare_against_exact(&exact, &fma_row).unwrap();
                assert!(
                    report_row.is_bit_exact(),
                    "rows={rows} cols={cols} row-major FMA report={report_row:?}"
                );

                let packed = PackedHead::new(&unaligned[1..], cols, rows, raw.len()).unwrap();
                let work_packed = run_packed(&packed, &input, &mut fma_packed).unwrap();
                assert_eq!(work_packed, work_row);
                let report_packed = compare_against_exact(&exact, &fma_packed).unwrap();
                assert!(
                    report_packed.is_bit_exact(),
                    "rows={rows} cols={cols} packed FMA report={report_packed:?}"
                );
            }
        }
    }
}
