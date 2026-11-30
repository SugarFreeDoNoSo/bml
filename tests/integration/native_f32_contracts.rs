use bml_kernels::native_f32::{project, Backend, PackedHead, ProjectionError};
use bml_kernels::native_f32_fma_experimental::{
    self as fma_exp, compare_against_exact, f32_fma_divergence_control, FmaError, FmaMode,
    NUMERICAL_POLICY,
};

fn encode_rows(rows: &[&[f32]]) -> Vec<u8> {
    rows.iter()
        .flat_map(|row| row.iter().flat_map(|v| v.to_le_bytes()))
        .collect()
}

#[test]
fn packed_head_enforces_exact_budget_reuse_dimensions_and_overflow_bounds() {
    let rows = 7usize;
    let cols = 5usize;
    let raw: Vec<u8> = (0..rows)
        .flat_map(|r| (0..cols).map(move |c| (((r * 13 + c * 7) % 17) as i32 - 8) as f32 * 0.25))
        .flat_map(f32::to_le_bytes)
        .collect();
    let required = rows * cols * size_of::<f32>();
    assert_eq!(raw.len(), required);

    // Exact budget minus one and zero must reject before packing.
    assert!(PackedHead::new(&raw, cols, rows, required - 1)
        .unwrap_err()
        .contains(&format!("requires {required} bytes")));
    assert!(PackedHead::new(&raw, cols, rows, 0).is_err());

    // Overflowing dimensions must reject cleanly.
    assert!(PackedHead::new(&[], usize::MAX / 4 + 1, 2, usize::MAX)
        .unwrap_err()
        .contains("overflow"));

    // Exact budget succeeds and exposes exact dimensions and reserved payload bytes.
    let head = PackedHead::new(&raw, cols, rows, required).unwrap();
    assert_eq!(head.rows(), rows);
    assert_eq!(head.cols(), cols);
    assert_eq!(head.bytes(), required);

    let input = [1.0f32, -0.5, 0.25, -1.0, 0.75];
    let mut scalar_out = vec![0.0f32; rows];
    project(&raw, &input, &mut scalar_out, Backend::Scalar).unwrap();

    // Shape mismatches always fail.
    let mut packed_out = vec![0.0f32; rows];
    assert!(head.run(&input[..cols - 1], &mut packed_out).is_err());
    assert!(head.run(&input, &mut packed_out[..rows - 1]).is_err());

    if Backend::Avx.available() {
        for _ in 0..3 {
            packed_out.fill(f32::NAN);
            let work = head.run(&input, &mut packed_out).unwrap();
            assert_eq!(work.backend, Backend::Avx);
            assert_eq!(work.vector_groups, 1);
            assert_eq!(work.scalar_rows, 3);
            assert_eq!(
                packed_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                scalar_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            );
        }
    } else {
        assert!(head.run(&input, &mut packed_out).is_err());
    }
}

#[test]
fn experimental_fma_contract_separates_capability_policy_and_divergence_reporting() {
    assert_eq!(
        NUMERICAL_POLICY,
        "experimental-f32-widened-to-f64-ordered-fma-f32-output"
    );

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    assert_eq!(
        FmaMode::AvxFma.available(),
        std::is_x86_feature_detected!("avx") && std::is_x86_feature_detected!("fma")
    );
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    assert!(!FmaMode::AvxFma.available());

    assert!(!FmaMode::Disabled.available());
    assert_eq!(FmaMode::Disabled.resolve(), Err(FmaError::FmaUnavailable));
    assert_eq!(
        FmaMode::AvxFma.resolve().is_ok(),
        FmaMode::AvxFma.available()
    );

    // Error messages remain explicit across all FmaError variants.
    assert_eq!(
        FmaError::Shape(ProjectionError::EmptyOutput).to_string(),
        "F32 projection output has no rows"
    );
    assert_eq!(
        FmaError::PackedShapeMismatch {
            expected_rows: 7,
            expected_cols: 5,
            actual_rows: 6,
            actual_cols: 5,
        }
        .to_string(),
        "packed FMA shape mismatch: expected 7x5, got 6x5"
    );
    assert_eq!(
        FmaError::FmaUnavailable.to_string(),
        "experimental F32 AVX+FMA backend unavailable"
    );

    // Explicit divergence reporting catches finite, signed-zero, and non-finite mismatches.
    assert!(compare_against_exact(&[0.0], &[0.0, 1.0]).is_err());

    let exact = compare_against_exact(&[-0.0, 1.0, -2.5], &[-0.0, 1.0, -2.5]).unwrap();
    assert!(exact.is_bit_exact());
    assert_eq!(exact.first_divergence, None);

    let diverged = compare_against_exact(
        &[1.0, -0.0, 2.0, f32::INFINITY],
        &[1.0, 0.0, 2.25, f32::NAN],
    )
    .unwrap();
    assert!(!diverged.is_bit_exact());
    assert_eq!(diverged.exact_bit_matches, 1);
    assert_eq!(diverged.finite_bit_divergences, 2);
    assert_eq!(diverged.non_finite_bit_divergences, 1);
    let first = diverged.first_divergence.unwrap();
    assert_eq!(first.row, 1);
    assert_eq!(first.exact_bits, 0x8000_0000);
    assert_eq!(first.fma_bits, 0x0000_0000);

    // Genuine 32-bit FMA control demonstrates real bit divergence under intermediate rounding.
    let control = f32_fma_divergence_control();
    assert_eq!(control.separate_bits, 0x0000_0000);
    assert_eq!(control.fused_bits, 0xa880_0000);
    assert!(!control.report.is_bit_exact());
    assert_eq!(control.report.finite_bit_divergences, 1);
    assert_eq!(
        control.report.first_divergence.unwrap().abs_diff_f64,
        2.0f64.powi(-46)
    );
}

#[test]
fn experimental_fma_preserves_output_on_error_and_reports_exact_bits_on_supported_cpu() {
    let sentinel = [f32::from_bits(0x7fc1_2345), -0.0, 4.0, -2.0, 1.0];
    let sentinel_bits = sentinel.map(f32::to_bits);
    let mut out = sentinel;

    assert_eq!(
        fma_exp::project(&[], &[], &mut out),
        Err(FmaError::Shape(ProjectionError::EmptyInput))
    );
    assert_eq!(out.map(f32::to_bits), sentinel_bits);
    assert_eq!(
        fma_exp::project(&[], &[1.0], &mut []),
        Err(FmaError::Shape(ProjectionError::EmptyOutput))
    );
    assert_eq!(
        fma_exp::project(&[0; 12], &[1.0, 2.0], &mut out),
        Err(FmaError::Shape(ProjectionError::WeightLength {
            expected: 40,
            actual: 12,
        }))
    );
    assert_eq!(out.map(f32::to_bits), sentinel_bits);

    let dummy_head = PackedHead::new(&[0u8; 5 * 3 * 4], 3, 5, 5 * 3 * 4).unwrap();
    assert_eq!(
        fma_exp::run_packed(&dummy_head, &[1.0, 2.0], &mut out),
        Err(FmaError::PackedShapeMismatch {
            expected_rows: 5,
            expected_cols: 3,
            actual_rows: 5,
            actual_cols: 2,
        })
    );
    assert_eq!(out.map(f32::to_bits), sentinel_bits);
    assert_eq!(
        fma_exp::run_packed(&dummy_head, &[1.0, 2.0, 3.0], &mut out[..4]),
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
            fma_exp::project(&[0u8; 5 * 3 * 4], &[1.0, 2.0, 3.0], &mut out),
            Err(FmaError::FmaUnavailable)
        );
        assert_eq!(out.map(f32::to_bits), sentinel_bits);
        assert_eq!(
            fma_exp::run_packed(&dummy_head, &[1.0, 2.0, 3.0], &mut out),
            Err(FmaError::FmaUnavailable)
        );
        assert_eq!(out.map(f32::to_bits), sentinel_bits);
        return;
    }

    // Signed zero, cancellation, subnormals, and rounding ties across vector + tail rows.
    let a = 2.0f32.powi(54);
    let b = 2.0f32.powi(24);
    let half = 2.0f32.powi(-24);
    let rows: [&[f32]; 9] = [
        &[-0.0, -0.0, -0.0],
        &[-0.0, 0.0, -0.0],
        &[-1.0, 1.0, -0.0],
        &[a, 1.0, -a],
        &[a, -a, 1.0],
        &[b, 1.0, -b],
        &[1.0, half, 0.0],
        &[1.0, half, 2.0f32.powi(-50)],
        &[1.0, half, 2.0f32.powi(-53)],
    ];
    let raw = encode_rows(&rows);
    let input = [1.0f32, 1.0, 1.0];
    let mut scalar = vec![0.0f32; rows.len()];
    let mut fma_row = vec![f32::NAN; rows.len()];
    let mut fma_packed = vec![f32::NAN; rows.len()];

    project(&raw, &input, &mut scalar, Backend::Scalar).unwrap();
    let work_row = fma_exp::project(&raw, &input, &mut fma_row).unwrap();
    assert_eq!(work_row.vector_groups, 2);
    assert_eq!(work_row.scalar_rows, 1);
    assert!(compare_against_exact(&scalar, &fma_row)
        .unwrap()
        .is_bit_exact());

    let head = PackedHead::new(&raw, input.len(), rows.len(), raw.len()).unwrap();
    let work_packed = fma_exp::run_packed(&head, &input, &mut fma_packed).unwrap();
    assert_eq!(work_packed, work_row);
    assert!(compare_against_exact(&scalar, &fma_packed)
        .unwrap()
        .is_bit_exact());

    // Non-finite IEEE behavior remains unfiltered native IEEE.
    let ieee_weights: Vec<u8> = [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::MAX, -0.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let mut ieee_out = [0.0f32; 5];
    fma_exp::project(&ieee_weights, &[2.0], &mut ieee_out).unwrap();
    assert_eq!(ieee_out[0], f32::INFINITY);
    assert_eq!(ieee_out[1], f32::NEG_INFINITY);
    assert!(ieee_out[2].is_nan());
    assert_eq!(ieee_out[3], f32::INFINITY);
    assert_eq!(ieee_out[4].to_bits(), (-0.0f32).to_bits());
}
