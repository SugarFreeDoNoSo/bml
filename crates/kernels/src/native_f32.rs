//! Opt-in row-major F32 projections with ordered F64 accumulation.
//!
//! Weights are little-endian F32 bytes; no alignment, packing or allocation is
//! required. Both operands are widened before multiplication, each row visits
//! columns in ascending order, and its F64 sum starts at negative zero before
//! the final F32 cast. AVX assigns four independent rows to its four lanes.
//!
//! This is a native IEEE arithmetic API, not a finite-domain validator. NaN,
//! infinity and overflow results can be written to output. Consumers that need
//! finite results must validate them afterward. Structural and backend errors,
//! in contrast, are checked before any output is written.

use std::fmt;

/// Requested projection implementation; automatic selection stays scalar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    /// Keep the scalar reference on every CPU.
    Auto,
    /// Ordered portable F64 sums of widened F32 operands.
    Scalar,
    /// Four independent row accumulators using AVX, with scalar tail rows.
    Avx,
}

impl Backend {
    /// Whether this target, CPU and operating system support the backend.
    pub fn available(self) -> bool {
        match self {
            Self::Auto | Self::Scalar => true,
            Self::Avx => {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                {
                    std::is_x86_feature_detected!("avx")
                }
                #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
                {
                    false
                }
            }
        }
    }

    /// Resolve the policy without executing a projection.
    ///
    /// `Auto` always returns `Scalar`. Forced AVX requires CPU and OS support.
    pub fn resolve(self) -> Result<Self, ProjectionError> {
        select_backend(self, Self::Avx.available())
    }
}

// Pure selection supports capability-negative tests without providing any way
// to bypass real feature detection in the public projection entrypoint.
fn select_backend(requested: Backend, avx_available: bool) -> Result<Backend, ProjectionError> {
    match requested {
        Backend::Auto | Backend::Scalar => Ok(Backend::Scalar),
        Backend::Avx if avx_available => Ok(Backend::Avx),
        Backend::Avx => Err(ProjectionError::BackendUnavailable(Backend::Avx)),
    }
}

/// Preflight errors; no output elements have been written when returned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProjectionError {
    /// The projection has no input columns.
    EmptyInput,
    /// The projection has no output rows.
    EmptyOutput,
    /// The row-major weight byte count cannot be represented by `usize`.
    ShapeOverflow,
    /// The supplied byte slice does not exactly match the projection shape.
    WeightLength {
        /// Required number of bytes, including all rows and columns.
        expected: usize,
        /// Number of bytes actually supplied.
        actual: usize,
    },
    /// The explicitly requested backend is unavailable on this CPU/OS/target.
    BackendUnavailable(Backend),
}

impl fmt::Display for ProjectionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput => f.write_str("F32 projection input has no columns"),
            Self::EmptyOutput => f.write_str("F32 projection output has no rows"),
            Self::ShapeOverflow => f.write_str("F32 projection weight byte count overflow"),
            Self::WeightLength { expected, actual } => {
                write!(
                    f,
                    "F32 projection requires {expected} weight bytes, got {actual}"
                )
            }
            Self::BackendUnavailable(backend) => {
                write!(f, "F32 projection backend {backend:?} unavailable")
            }
        }
    }
}

impl std::error::Error for ProjectionError {}

/// Actual backend and row work completed by a successful projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProjectionWork {
    /// Backend selected after runtime capability detection.
    pub backend: Backend,
    /// Number of groups of four rows evaluated with AVX.
    pub vector_groups: usize,
    /// Number of rows evaluated with the scalar reference, including tails.
    pub scalar_rows: usize,
}

pub(crate) fn validate_shape(
    rows: usize,
    cols: usize,
    weight_bytes: usize,
) -> Result<(), ProjectionError> {
    if cols == 0 {
        return Err(ProjectionError::EmptyInput);
    }
    if rows == 0 {
        return Err(ProjectionError::EmptyOutput);
    }
    let expected = rows
        .checked_mul(cols)
        .and_then(|values| values.checked_mul(size_of::<f32>()))
        .ok_or(ProjectionError::ShapeOverflow)?;
    if weight_bytes != expected {
        return Err(ProjectionError::WeightLength {
            expected,
            actual: weight_bytes,
        });
    }
    Ok(())
}

/// Project row-major little-endian F32 weights into caller-provided output.
///
/// There must be `output.len() * input.len()` weights and both dimensions must
/// be nonzero. Shape arithmetic and byte length are checked first, followed by
/// backend availability; these errors leave every output bit unchanged.
/// Execution performs no allocations or packing and requires no byte alignment.
///
/// Every row uses the Rust 1.98.1 scalar reference order: widen each F32 operand
/// to F64, multiply, sum in column order from `-0.0`, then cast to F32. AVX uses
/// separate multiply/add instructions with no horizontal reduction. Numerical
/// results, including non-finite values, are written without domain filtering.
pub fn project(
    weights: &[u8],
    input: &[f32],
    output: &mut [f32],
    requested: Backend,
) -> Result<ProjectionWork, ProjectionError> {
    validate_shape(output.len(), input.len(), weights.len())?;
    let backend = requested.resolve()?;
    let vector_groups = match backend {
        Backend::Scalar | Backend::Auto => {
            project_scalar_rows(weights, input, output, 0);
            0
        }
        Backend::Avx => {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                // SAFETY: resolve checked AVX CPU and OS support. Shape and
                // exact byte length were checked before any output writes.
                unsafe { project_avx_rows(weights, input, output) }
            }
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            {
                return Err(ProjectionError::BackendUnavailable(Backend::Avx));
            }
        }
    };
    Ok(ProjectionWork {
        backend,
        vector_groups,
        scalar_rows: output.len() - vector_groups * 4,
    })
}

#[inline]
pub(crate) fn weight_at(weights: &[u8], byte_offset: usize) -> f64 {
    f64::from(f32::from_le_bytes(
        weights[byte_offset..][..4].try_into().unwrap(),
    ))
}

fn project_scalar_rows(weights: &[u8], input: &[f32], output: &mut [f32], first_row: usize) {
    for (row, value) in output.iter_mut().enumerate().skip(first_row) {
        let start = row * input.len() * size_of::<f32>();
        *value = input
            .iter()
            .enumerate()
            .map(|(col, &x)| weight_at(weights, start + col * size_of::<f32>()) * f64::from(x))
            .sum::<f64>() as f32;
    }
}

/// # Safety
/// The CPU and OS must support AVX. Shape validation must have established
/// positive dimensions and the exact row-major byte length without overflow.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx")]
#[inline(never)]
unsafe fn project_avx_rows(weights: &[u8], input: &[f32], output: &mut [f32]) -> usize {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::{
        _mm256_add_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_set_pd, _mm256_storeu_pd,
    };
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_set_pd, _mm256_storeu_pd,
    };

    let groups = output.len() / 4;
    let stride = std::mem::size_of_val(input);
    for group in 0..groups {
        let first_row = group * 4;
        let start = first_row * stride;
        let mut sums = [0.0f64; 4];
        // SAFETY: the caller established AVX availability. Weight decoding uses
        // checked slice indexing; all four rows exist because group < len/4.
        // storeu writes exactly four f64s to this distinct, live stack array;
        // no alignment or aliasing beyond the array's own storage is assumed.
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
                let products = _mm256_mul_pd(lanes, _mm256_set1_pd(f64::from(x)));
                accumulators = _mm256_add_pd(accumulators, products);
            }
            _mm256_storeu_pd(sums.as_mut_ptr(), accumulators);
        }
        for (lane, sum) in sums.into_iter().enumerate() {
            output[first_row + lane] = sum as f32;
        }
    }
    project_scalar_rows(weights, input, output, groups * 4);
    groups
}

#[cfg(test)]
mod tests {
    use super::*;

    fn backends() -> impl Iterator<Item = Backend> {
        [Backend::Scalar, Backend::Auto, Backend::Avx]
            .into_iter()
            .filter(|backend| backend.available())
    }

    fn assert_golden(input: &[f32], rows: &[&[f32]], expected: &[u32]) {
        assert_eq!(rows.len(), expected.len());
        assert!(rows.iter().all(|row| row.len() == input.len()));
        // An odd byte offset demonstrates that weights require no F32 alignment.
        let mut storage = vec![0xa5];
        storage.extend(
            rows.iter()
                .flat_map(|row| row.iter().flat_map(|x| x.to_le_bytes())),
        );
        for backend in backends() {
            let mut output = vec![f32::NAN; rows.len()];
            let work = project(&storage[1..], input, &mut output, backend).unwrap();
            assert_eq!(
                output.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                expected,
                "{backend:?}"
            );
            assert_eq!(work.backend, backend.resolve().unwrap());
            let groups = if backend == Backend::Avx {
                rows.len() / 4
            } else {
                0
            };
            assert_eq!(work.vector_groups, groups);
            assert_eq!(work.scalar_rows, rows.len() - groups * 4);
        }
    }

    #[test]
    fn structural_errors_preserve_output_bits() {
        let original = [f32::from_bits(0x7fc1_2345), -0.0];
        let bits = original.map(f32::to_bits);
        let mut output = original;
        assert_eq!(
            project(&[], &[], &mut output, Backend::Avx),
            Err(ProjectionError::EmptyInput)
        );
        assert_eq!(output.map(f32::to_bits), bits);
        assert_eq!(
            project(&[], &[1.0], &mut [], Backend::Scalar),
            Err(ProjectionError::EmptyOutput)
        );
        for size in [0, 15, 17] {
            assert_eq!(
                project(&[0; 17][..size], &[1.0, 2.0], &mut output, Backend::Avx),
                Err(ProjectionError::WeightLength {
                    expected: 16,
                    actual: size
                })
            );
            assert_eq!(output.map(f32::to_bits), bits);
        }
        if !Backend::Avx.available() {
            assert_eq!(
                project(&[0; 8], &[1.0], &mut output, Backend::Avx),
                Err(ProjectionError::BackendUnavailable(Backend::Avx))
            );
            assert_eq!(output.map(f32::to_bits), bits);
        }
    }

    #[test]
    fn shape_overflow_is_checked_without_constructing_impossible_slices() {
        assert_eq!(
            validate_shape(usize::MAX, 2, 0),
            Err(ProjectionError::ShapeOverflow)
        );
        assert_eq!(
            validate_shape(usize::MAX / 4 + 1, 1, 0),
            Err(ProjectionError::ShapeOverflow)
        );
        assert_eq!(validate_shape(1, 1, 4), Ok(()));
    }

    #[test]
    fn automatic_selection_is_scalar_and_unavailable_avx_is_rejected() {
        for available in [false, true] {
            assert_eq!(
                select_backend(Backend::Auto, available),
                Ok(Backend::Scalar)
            );
            assert_eq!(
                select_backend(Backend::Scalar, available),
                Ok(Backend::Scalar)
            );
        }
        assert_eq!(
            select_backend(Backend::Avx, false),
            Err(ProjectionError::BackendUnavailable(Backend::Avx))
        );
        assert_eq!(Backend::Auto.resolve(), Ok(Backend::Scalar));
        assert_eq!(Backend::Avx.resolve().is_ok(), Backend::Avx.available());
    }

    #[test]
    fn selected_backends_match_signed_zero_and_ordered_sum_goldens() {
        assert_golden(
            &[1.0; 3],
            &[
                &[-0.0; 3],
                &[0.0; 3],
                &[-0.0, 0.0, -0.0],
                &[-1.0, 1.0, -0.0],
                &[-0.0; 3],
            ],
            &[0x8000_0000, 0, 0, 0, 0x8000_0000],
        );
        let a = 2.0f32.powi(54);
        let b = 2.0f32.powi(24);
        assert_golden(
            &[1.0; 3],
            &[
                &[a, 1.0, -a],
                &[a, -a, 1.0],
                &[b, 1.0, -b],
                &[a, -a, -1.0],
                &[a, 3.0, -a],
                &[-b, -1.0, b],
            ],
            &[
                0,
                0x3f80_0000,
                0x3f80_0000,
                0xbf80_0000,
                0x4080_0000,
                0xbf80_0000,
            ],
        );
    }

    #[test]
    fn selected_backends_widen_both_operands_and_preserve_subnormal_casts() {
        let u = 2.0f32.powi(-23);
        let row = [1.0 - u, -1.0, 0.0];
        assert_golden(
            &[1.0 + u, 1.0, 0.0],
            &[row.as_slice(); 7],
            &[0xa880_0000; 7],
        );
        let s = f32::from_bits(1);
        assert_golden(
            &[0.5, 0.5],
            &[
                &[s, 0.0],
                &[-s, 0.0],
                &[s, s],
                &[3.0 * s, 0.0],
                &[5.0 * s, 0.0],
                &[f32::MIN_POSITIVE, 0.0],
            ],
            &[0, 0x8000_0000, 1, 2, 2, 0x0040_0000],
        );
        let half = 2.0f32.powi(-24);
        assert_golden(
            &[1.0; 3],
            &[
                &[1.0, half, 0.0],
                &[1.0, 3.0 * half, 0.0],
                &[-1.0, -half, 0.0],
                &[-1.0, -3.0 * half, 0.0],
                &[1.0, half, 2.0f32.powi(-50)],
                &[1.0, half, 2.0f32.powi(-53)],
            ],
            &[
                0x3f80_0000,
                0x3f80_0002,
                0xbf80_0000,
                0xbf80_0002,
                0x3f80_0001,
                0x3f80_0000,
            ],
        );
    }

    #[test]
    fn selected_backends_preserve_small_shapes_offsets_and_all_tail_rows() {
        for rows in 1..=9 {
            for cols in 1..=9 {
                let input: Vec<_> = (0..cols)
                    .map(|c| ((c % 5) as i32 - 2) as f32 * 0.5)
                    .collect();
                let weights: Vec<_> = (0..rows)
                    .flat_map(|r| {
                        (0..cols).map(move |c| (((r * 13 + c * 7) % 17) as i32 - 8) as f32 * 0.25)
                    })
                    .flat_map(f32::to_le_bytes)
                    .collect();
                let expected: Vec<_> = (0..rows)
                    .map(|r| {
                        let numerator: i32 = (0..cols)
                            .map(|c| (((r * 13 + c * 7) % 17) as i32 - 8) * ((c % 5) as i32 - 2))
                            .sum();
                        (numerator as f32 * 0.125).to_bits()
                    })
                    .collect();
                for offset in 0..4 {
                    let mut bytes = vec![0xa5; offset];
                    bytes.extend(&weights);
                    bytes.push(0x5a);
                    for backend in backends() {
                        let sentinel = f32::from_bits(0x7fc1_2345);
                        let mut output = vec![sentinel; rows + 2];
                        let work = project(
                            &bytes[offset..offset + weights.len()],
                            &input,
                            &mut output[1..rows + 1],
                            backend,
                        )
                        .unwrap();
                        assert_eq!(
                            output[1..rows + 1]
                                .iter()
                                .map(|x| x.to_bits())
                                .collect::<Vec<_>>(),
                            expected,
                            "rows={rows}, cols={cols}, offset={offset}, backend={backend:?}"
                        );
                        assert_eq!(output[0].to_bits(), sentinel.to_bits());
                        assert_eq!(output[rows + 1].to_bits(), sentinel.to_bits());
                        assert_eq!(work.vector_groups * 4 + work.scalar_rows, rows);
                    }
                }
            }
        }
    }

    #[test]
    fn native_ieee_results_are_not_filtered_as_domain_errors() {
        let weights: Vec<_> = [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::MAX, -0.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        for backend in backends() {
            let mut output = [0.0; 5];
            project(&weights, &[2.0], &mut output, backend).unwrap();
            assert_eq!(output[0], f32::INFINITY);
            assert_eq!(output[1], f32::NEG_INFINITY);
            assert!(output[2].is_nan());
            assert_eq!(output[3], f32::INFINITY);
            assert_eq!(output[4].to_bits(), (-0.0f32).to_bits());
            let mut result = [1.0];
            project(&0.0f32.to_le_bytes(), &[f32::NAN], &mut result, backend).unwrap();
            assert!(result[0].is_nan());
        }
    }
}

/// Reusable four-row F32 head layout.
#[derive(Debug)]
pub struct PackedHead {
    data: Vec<f32>,
    cols: usize,
    rows: usize,
}
impl PackedHead {
    fn required(rows: usize, cols: usize, budget: usize) -> Result<usize, String> {
        let required = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or("packed head size overflow")?;
        if required > budget {
            return Err(format!(
                "packed head requires {required} bytes; budget is {budget} bytes"
            ));
        }
        Ok(required)
    }
    /// Validate the full shape and payload budget before allocating the packed weights.
    pub fn new(raw: &[u8], cols: usize, rows: usize, budget: usize) -> Result<Self, String> {
        let required = Self::required(rows, cols, budget)?;
        validate_shape(rows, cols, raw.len()).map_err(|e| e.to_string())?;
        let mut data = Vec::new();
        data.try_reserve_exact(required / 4)
            .map_err(|e| e.to_string())?;
        if data.capacity() > budget / 4 {
            return Err("packed head allocation exceeds budget".into());
        }
        let words = raw.as_chunks::<4>().0;
        for block in words.chunks_exact(4 * cols) {
            for col in 0..cols {
                for row in 0..4 {
                    data.push(f32::from_le_bytes(block[row * cols + col]));
                }
            }
        }
        for w in &words[(rows / 4) * 4 * cols..] {
            data.push(f32::from_le_bytes(*w));
        }
        Ok(Self { data, cols, rows })
    }
    /// Bytes reserved for reusable weights, excluding the original model.
    pub fn bytes(&self) -> usize {
        self.data.capacity() * 4
    }
    /// Number of output rows represented by this packed layout.
    pub fn rows(&self) -> usize {
        self.rows
    }
    /// Number of input columns represented by this packed layout.
    pub fn cols(&self) -> usize {
        self.cols
    }
    #[cfg(all(
        feature = "native-f32-fma-experimental",
        any(target_arch = "x86", target_arch = "x86_64")
    ))]
    pub(crate) fn data(&self) -> &[f32] {
        &self.data
    }
    /// Apply the AVX head to one activation and write the ordered F64 sums as F32.
    pub fn run(&self, input: &[f32], out: &mut [f32]) -> Result<ProjectionWork, String> {
        if input.len() != self.cols || out.len() != self.rows || !Backend::Avx.available() {
            return Err("packed shape or AVX unavailable".into());
        }
        // The public checks plus constructor establish all slice bounds.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        unsafe {
            self.vector(input, out);
        }

        let base = self.rows / 4 * 4;
        for (row, dst) in out[base..].iter_mut().enumerate() {
            let start = (base + row) * self.cols;
            *dst = self.data[start..start + self.cols]
                .iter()
                .zip(input)
                .map(|(&w, &x)| f64::from(w) * f64::from(x))
                .sum::<f64>() as f32;
        }
        Ok(ProjectionWork {
            backend: Backend::Avx,
            vector_groups: base / 4,
            scalar_rows: self.rows - base,
        })
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx")]
    #[inline(never)]
    unsafe fn vector(&self, input: &[f32], out: &mut [f32]) {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;
        for (weights, dst) in self
            .data
            .chunks_exact(4 * self.cols)
            .zip(out.as_chunks_mut::<4>().0.iter_mut())
        {
            let mut sum = _mm256_set1_pd(-0.0);
            for (w, &x) in weights.as_chunks::<4>().0.iter().zip(input) {
                // SAFETY: each chunk contains four valid F32 values, with no alignment requirement.
                let v = _mm256_cvtps_pd(unsafe { _mm_loadu_ps(w.as_ptr()) });
                sum = _mm256_add_pd(sum, _mm256_mul_pd(v, _mm256_set1_pd(f64::from(x))));
            }
            // SAFETY: each output chunk has space for exactly four F32 values.
            unsafe {
                _mm_storeu_ps(dst.as_mut_ptr(), _mm256_cvtpd_ps(sum));
            }
        }
    }
}
#[test]
fn packed_tail() {
    if !Backend::Avx.available() {
        return;
    }
    for rows in 1..=11 {
        for cols in 1..=8 {
            let raw: Vec<u8> = (0..rows * cols)
                .flat_map(|i| {
                    [0x80000000u32, 1, 0x3f800000, 0xbf800000, 0x40000000][i % 5].to_le_bytes()
                })
                .collect();
            let input: Vec<f32> = (0..cols)
                .map(|i| if i % 2 == 0 { 1.0 } else { -0.5 })
                .collect();
            let mut a = vec![0.0; rows];
            let mut b = a.clone();
            project(&raw, &input, &mut a, Backend::Scalar).unwrap();
            PackedHead::new(&raw, cols, rows, raw.len())
                .unwrap()
                .run(&input, &mut b)
                .unwrap();
            assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
        }
    }
}

#[test]
fn head_budget_precedes_allocation() {
    for budget in [0, 31] {
        assert!(PackedHead::new(&[], 2, 4, budget)
            .unwrap_err()
            .contains("requires 32 bytes"));
    }
    let packed = PackedHead::new(&[0; 32], 2, 4, 32).unwrap();
    assert_eq!(packed.bytes(), 32);
    assert_eq!(packed.rows(), 4);
    assert_eq!(packed.cols(), 2);
    for (r, c) in [
        (usize::MAX, 2),
        (1, usize::MAX / 4 + 1),
        (1, isize::MAX as usize / 4 + 1),
    ] {
        assert!(PackedHead::required(r, c, usize::MAX)
            .unwrap_err()
            .contains("overflow"));
    }
}

#[test]
fn negative_controls_distinguish_positive_seed_reassociation_and_f32_math() {
    // Negative control 1: +0.0 seed flips all-negative-zero product sums from -0.0 to +0.0.
    let neg_zeros: Vec<u8> = [-0.0f32; 3]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let mut exact = [0.0f32];
    project(&neg_zeros, &[1.0; 3], &mut exact, Backend::Scalar).unwrap();
    let wrong_seed = [-0.0f32; 3]
        .iter()
        .zip([1.0f32; 3])
        .fold(0.0f64, |acc, (&w, x)| acc + f64::from(w) * f64::from(x)) as f32;
    assert_eq!(exact[0].to_bits(), 0x8000_0000);
    assert_ne!(wrong_seed.to_bits(), exact[0].to_bits());

    // Negative control 2: reversing / reassociating [2^54, -2^54, 1.0] changes output bits.
    let a = 2.0f32.powi(54);
    let cancel = [a, -a, 1.0f32];
    let cancel_bytes: Vec<u8> = cancel.into_iter().flat_map(f32::to_le_bytes).collect();
    project(&cancel_bytes, &[1.0; 3], &mut exact, Backend::Scalar).unwrap();
    let reversed = cancel
        .iter()
        .rev()
        .map(|&w| f64::from(w) * 1.0f64)
        .sum::<f64>() as f32;
    assert_eq!(exact[0].to_bits(), 0x3f80_0000);
    assert_ne!(reversed.to_bits(), exact[0].to_bits());

    // Negative control 3: F32 accumulation loses +1 against 2^24, whereas F64 preserves it.
    let b = 2.0f32.powi(24);
    let f64_needed = [b, 1.0f32, -b];
    let f64_bytes: Vec<u8> = f64_needed.into_iter().flat_map(f32::to_le_bytes).collect();
    project(&f64_bytes, &[1.0; 3], &mut exact, Backend::Scalar).unwrap();
    let f32_accum = f64_needed.iter().copied().sum::<f32>();
    assert_eq!(exact[0].to_bits(), 0x3f80_0000);
    assert_ne!(f32_accum.to_bits(), exact[0].to_bits());
}

#[test]
fn packed_head_rejects_mismatched_shapes_and_unavailable_avx() {
    assert!(PackedHead::new(&[], 0, 1, 64).is_err());
    assert!(PackedHead::new(&[], 1, 0, 64).is_err());
    assert!(PackedHead::new(&[0; 12], 2, 2, 64).is_err());
    let packed = PackedHead::new(&[0; 32], 2, 4, 32).unwrap();
    let mut out = [0.0f32; 4];
    assert!(packed.run(&[1.0], &mut out).is_err());
    assert!(packed.run(&[1.0, 2.0], &mut out[..3]).is_err());
    if !Backend::Avx.available() {
        assert!(packed.run(&[1.0, 2.0], &mut out).is_err());
    }
}
