//! Contracts for the opt-in native projection diagnostic, distinct from BML.
//! The primary oracle is the compiler's project_rows entry point with its CLI
//! ordered F64 row fold. All weights and GGUFs here are synthetic local fixtures.

#[allow(dead_code)]
#[path = "support/fragment_model_admission.rs"]
mod admission;
#[allow(dead_code)]
#[path = "support/fragment_block_initialization.rs"]
mod blocks;
#[allow(dead_code)]
#[path = "../../runtime/tests/support/symbolic_fixture.rs"]
mod fixture;
#[allow(dead_code)]
#[path = "support/fragment_native_projection.rs"]
mod native;
#[allow(dead_code)]
#[path = "support/fragment_compute_probe.rs"]
mod probe;

use admission::{Prepared, Request};
use bml_compiler::gguf_compiler::InferenceCompiler;
use bml_gguf::GgufReader;
use probe::Matrix;
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

const FIXTURE_SHA256: &str = "9e5087b0970864516daf076ef39b8536391d510c8311b1caff13617d3c951d96";
const SYNTHETIC_SHA256: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn rejected<T>(result: Result<T, String>) -> String {
    match result {
        Ok(_) => panic!("invalid native projection was accepted"),
        Err(error) => error,
    }
}

fn request(path: &Path) -> Request {
    Request {
        model_path: path.to_owned(),
        sha256: format!("{:x}", Sha256::digest(fs::read(path).unwrap())),
        prompts: ["AB".into(), "BA".into()],
        context: 8,
        generated_tokens: 2,
    }
}

fn loaded(matrices: &[Matrix], source_sha: &str, context: u32, part: u8) -> blocks::Loaded {
    let source = blocks::Plan::from_matrices(matrices, source_sha, context, part).unwrap();
    let mut receiver = blocks::Receiver::new(
        source.manifest.clone(),
        &source.digest,
        source_sha,
        context,
        part,
    )
    .unwrap();
    for block in source.blocks {
        receiver.accept_block(block).unwrap();
    }
    receiver.finish().unwrap()
}

fn engine(matrix: &Matrix, part: u8) -> native::Engine {
    native::Engine::from_loaded(loaded(
        std::slice::from_ref(matrix),
        SYNTHETIC_SHA256,
        8,
        part,
    ))
    .unwrap()
}

fn cli_projection(model: &InferenceCompiler, name: &str, inputs: &[f64]) -> Vec<f64> {
    model
        .project_rows(inputs, name, |input, weights| {
            // Literal row callback used by InferenceCompiler::matmul_f64; weights
            // come from the actual compiler, not the candidate's loaded blocks.
            Ok(input
                .iter()
                .zip(weights)
                .fold(0.0, |sum, (&x, &w)| sum + x * f64::from(w)))
        })
        .unwrap()
}

fn reference(matrix: &Matrix, inputs: &[f64]) -> Vec<f64> {
    assert_eq!(inputs.len(), matrix.cols);
    matrix
        .weights
        .chunks_exact(matrix.cols)
        .map(|row| {
            inputs
                .iter()
                .zip(row)
                .fold(0.0, |sum, (&input, &weight)| sum + input * weight)
        })
        .collect()
}

fn custom_q_projection(weights: &[f32; 16]) -> Prepared {
    let source = fixture::fixture_layers(0.25, 2);
    let offset = {
        let reader = GgufReader::open(&source.0).unwrap();
        let tensor = reader.find_tensor("blk.0.attn_q.weight").unwrap();
        assert_eq!(tensor.dims, [4, 4]);
        let data = reader.tensor_data(tensor).unwrap();
        assert_eq!(data.len(), 64);
        data.as_ptr() as usize - reader.bytes().as_ptr() as usize
    };
    // The reader above is gone before editing this freshly generated private
    // fixture. No live mapped file or preserved diagnostic input is modified.
    let mut bytes = fs::read(&source.0).unwrap();
    for (index, weight) in weights.iter().enumerate() {
        bytes[offset + 4 * index..offset + 4 * index + 4].copy_from_slice(&weight.to_le_bytes());
    }
    fs::write(&source.0, bytes).unwrap();
    Prepared::open_blocked(request(&source.0)).unwrap()
}

#[test]
fn native_fixture_projections_match_cli_rows_for_every_tensor_and_partition() {
    let source = fixture::fixture_layers(0.25, 2);
    let selection = request(&source.0);
    assert_eq!(selection.sha256, FIXTURE_SHA256);
    let prepared = Prepared::open_blocked(selection).unwrap();
    assert_eq!(prepared.matrices.len(), 15);
    let mut full =
        native::Engine::from_loaded(loaded(&prepared.matrices, FIXTURE_SHA256, 8, 0)).unwrap();
    let mut first =
        native::Engine::from_loaded(loaded(&prepared.matrices, FIXTURE_SHA256, 8, 1)).unwrap();
    let mut second =
        native::Engine::from_loaded(loaded(&prepared.matrices, FIXTURE_SHA256, 8, 2)).unwrap();
    for matrix in &prepared.matrices {
        let inputs: Vec<_> = (0..matrix.cols)
            .map(|column| [16.0, -8.0, 512.0, 0.125][column % 4])
            .collect();
        let expected = cli_projection(&prepared.model, &matrix.name, &inputs);
        let actual = full.run(&matrix.name, &inputs, 1).unwrap();
        let left = first.run(&matrix.name, &inputs, 1).unwrap();
        let right = second.run(&matrix.name, &inputs, 1).unwrap();
        assert_eq!(bits(&actual.output), bits(&expected), "{}", matrix.name);
        let mut combined = left.output;
        combined.extend(right.output);
        assert_eq!(
            bits(&combined),
            bits(&expected),
            "{} owned rows",
            matrix.name
        );
        assert_eq!(actual.source_sha256, FIXTURE_SHA256);
        assert_eq!((actual.context, actual.part), (8, 0));
        assert_eq!(actual.logical_macs_reserved, matrix.rows * matrix.cols);
    }
}

#[test]
fn native_cli_adversaries_require_separate_products_column_order_and_f64_activations() {
    let next_f32_one = f32::from_bits(1.0f32.to_bits() + 1);
    let prepared = custom_q_projection(&[
        1.0,
        next_f32_one,
        0.0,
        0.0,
        1.0,
        1.0,
        1.0,
        1.0,
        -0.0,
        0.0,
        -0.0,
        0.0,
        f32::from_bits(1),
        1.0,
        -1.0,
        0.5,
    ]);
    let matrix = prepared
        .matrices
        .iter()
        .find(|matrix| matrix.name == "blk.0.attn_q.weight")
        .unwrap();
    let weight = f64::from(next_f32_one);
    let input = 1.0 - 2.0f64.powi(-52);
    let rounded_product = input * weight;
    let fma_case = [-rounded_product, input, 0.0, 0.0];
    let order_case = [2.0f64.powi(54), 1.0, -2.0f64.powi(54), 1.0];
    let cast_case = [1.0 + 2.0f64.powi(-30), 0.0, 0.0, 0.0];
    let zero_case = [-0.0, 0.0, -0.0, 0.0];
    let expected_fma = cli_projection(&prepared.model, &matrix.name, &fma_case);
    assert_eq!(expected_fma[0].to_bits(), 0.0f64.to_bits());
    assert_ne!(
        input.mul_add(weight, -rounded_product).to_bits(),
        expected_fma[0].to_bits()
    );
    let expected_order = cli_projection(&prepared.model, &matrix.name, &order_case);
    assert_eq!(expected_order[1], 1.0);
    assert_ne!(
        expected_order[1],
        (order_case[0] + order_case[1]) + (order_case[2] + order_case[3])
    );
    let expected_cast = cli_projection(&prepared.model, &matrix.name, &cast_case);
    assert_ne!(
        expected_cast[1].to_bits(),
        f64::from(cast_case[0] as f32).to_bits()
    );
    for part in [0, 1, 2] {
        let mut candidate = native::Engine::from_loaded(loaded(
            std::slice::from_ref(matrix),
            &prepared.request.sha256,
            8,
            part,
        ))
        .unwrap();
        for inputs in [fma_case, order_case, cast_case, zero_case] {
            let expected = cli_projection(&prepared.model, &matrix.name, &inputs);
            let start = if part == 2 { 2 } else { 0 };
            let end = if part == 1 { 2 } else { 4 };
            let actual = candidate.run(&matrix.name, &inputs, 1).unwrap();
            assert_eq!(bits(&actual.output), bits(&expected[start..end]));
            let encoded = serde_json::to_vec(&actual).unwrap();
            let decoded: native::NativeMeasurement = serde_json::from_slice(&encoded).unwrap();
            assert_eq!(bits(&decoded.output), bits(&actual.output));
        }
    }
}

#[test]
fn native_blocks_preserve_row_order_and_weights_across_independent_requests() {
    let mut matrix = Matrix {
        name: "native-35x288".into(),
        rows: 35,
        cols: 288,
        weights: (0..35 * 288)
            .map(|index| (index % 17) as f64 / 64.0 - 0.125)
            .collect(),
    };
    let original = matrix.clone();
    let first_inputs: Vec<_> = (0..288)
        .map(|column| [10.0, -5.0, 0.25][column % 3])
        .collect();
    let second_inputs: Vec<_> = first_inputs.iter().map(|value| -value / 2.0).collect();
    let mut reconstructed = Vec::new();
    for part in [0, 1, 2] {
        matrix.clone_from(&original);
        let mut candidate = engine(&matrix, part);
        matrix.weights.fill(4.0); // Changing the caller's independent data cannot change owned blocks.
        let start = if part == 2 { 17 } else { 0 };
        let end = if part == 1 { 17 } else { 35 };
        for inputs in [&first_inputs, &second_inputs, &first_inputs] {
            let expected = reference(&original, inputs);
            let actual = candidate.run(&original.name, inputs, 1).unwrap();
            assert_eq!(bits(&actual.output), bits(&expected[start..end]));
            assert_eq!(actual.rows, end - start);
            assert_eq!(actual.macs, (end - start) * 288);
            assert_eq!(actual.logical_macs_reserved, 35 * 288);
            assert_eq!(actual.blocks, if part == 0 { 2 } else { 1 });
            let mut next_row = start;
            for progress in &actual.progress {
                assert_eq!(progress.row_start, next_row);
                next_row = progress.row_end;
                assert_eq!(progress.cumulative_macs, (next_row - start) * 288);
            }
            assert_eq!(next_row, end);
        }
        reconstructed.push(
            candidate
                .run(&original.name, &first_inputs, 1)
                .unwrap()
                .output,
        );
    }
    let mut halves = reconstructed[1].clone();
    halves.extend_from_slice(&reconstructed[2]);
    assert_eq!(bits(&reconstructed[0]), bits(&halves));
    assert_ne!(
        bits(&reference(&matrix, &first_inputs)),
        bits(&reconstructed[0])
    );
}

#[test]
fn native_profiles_admit_full_head_without_allocating_weights_and_keep_mac_caps() {
    assert_eq!(native::MAX_PROJECTION_MACS, 32 * 1024 * 1024);
    assert_eq!(native::MAX_ENGINE_MACS, 256 * 1024 * 1024);
    for (rows, cols, macs) in [
        (288, 288, 82_944),
        (768, 288, 221_184),
        (288, 768, 221_184),
        (32_000, 288, 9_216_000),
    ] {
        let profile = native::profile(rows, cols).unwrap();
        assert_eq!(profile.logical_macs, macs);
        assert_eq!(profile.output_bytes, rows * 8);
        assert_eq!(profile.row_scratch_bytes, cols * 4);
    }
    assert_eq!(
        native::profile(32_768, 1024).unwrap().logical_macs,
        native::MAX_PROJECTION_MACS
    );
    assert!(native::profile(2, 4096).is_ok());
    for (rows, cols) in [
        (0, 1),
        (1, 0),
        (32_769, 1),
        (1, 4097),
        (32_768, 1025),
        (usize::MAX, 2),
        (2, usize::MAX),
    ] {
        assert!(native::profile(rows, cols).is_err(), "{rows}x{cols}");
    }
}

#[test]
fn native_admission_requires_exact_f32_weights_including_subnormal_and_signed_zero() {
    for value in [
        0.1f64,
        f64::from_bits(1.0f64.to_bits() + 1),
        f64::from_bits(1),
    ] {
        let matrix = Matrix {
            name: "not-f32".into(),
            rows: 2,
            cols: 2,
            weights: vec![value; 4],
        };
        let error = rejected(native::Engine::from_loaded(loaded(
            &[matrix],
            SYNTHETIC_SHA256,
            8,
            0,
        )));
        assert!(error.contains("exact finite F32"), "{error}");
    }
    let tiny = f64::from(f32::from_bits(1));
    let matrix = Matrix {
        name: "exact-f32-extremes".into(),
        rows: 2,
        cols: 2,
        weights: vec![-0.0, 0.0, tiny, -tiny],
    };
    let mut candidate = engine(&matrix, 0);
    let inputs = [512.0, 1.0];
    let result = candidate.run(&matrix.name, &inputs, 1).unwrap();
    assert_eq!(bits(&result.output), bits(&reference(&matrix, &inputs)));
    assert_eq!(result.output[0].to_bits(), 0.0f64.to_bits());
    for value in [f64::NAN, f64::INFINITY, 4.5] {
        let invalid = Matrix {
            name: "outside-admission".into(),
            rows: 2,
            cols: 2,
            weights: vec![value; 4],
        };
        assert!(blocks::Plan::from_matrices(&[invalid], SYNTHETIC_SHA256, 8, 0).is_err());
    }
}

#[test]
fn native_nonfinite_inputs_and_overflow_return_no_partial_output_and_invalidate() {
    let matrix = Matrix {
        name: "native-errors".into(),
        rows: 2,
        cols: 2,
        weights: vec![0.0, 0.0, 2.0, 2.0],
    };
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut candidate = engine(&matrix, 0);
        assert!(candidate.run(&matrix.name, &[1.0, bad], 1).is_err());
        assert_eq!(candidate.macs_evaluated(), 0);
        assert_eq!(candidate.macs_reserved(), 0);
        assert!(candidate.run(&matrix.name, &[1.0, 1.0], 1).is_err());
    }
    for inputs in [[f64::MAX, f64::MAX], [f64::MAX / 2.0, f64::MAX / 2.0]] {
        let expected = reference(&matrix, &inputs);
        assert!(expected[0].is_finite());
        assert!(!expected[1].is_finite());
        let mut candidate = engine(&matrix, 0);
        let error = rejected(candidate.run(&matrix.name, &inputs, 1));
        assert!(error.contains("row 1"), "{error}");
        assert_eq!(candidate.macs_reserved(), 4);
        assert_eq!(candidate.macs_evaluated(), 4);
        assert!(candidate.run(&matrix.name, &[1.0, 1.0], 1).is_err());
    }
}

#[test]
fn native_initialization_rechecks_identity_hash_order_and_complete_ownership() {
    let matrix = Matrix {
        name: "native-coverage".into(),
        rows: 35,
        cols: 2,
        weights: vec![0.25; 70],
    };
    let plan =
        blocks::Plan::from_matrices(std::slice::from_ref(&matrix), SYNTHETIC_SHA256, 8, 0).unwrap();
    assert!(
        blocks::Receiver::new(plan.manifest.clone(), &plan.digest, &"b".repeat(64), 8, 0).is_err()
    );
    for variant in 0..8 {
        let mut source = loaded(std::slice::from_ref(&matrix), SYNTHETIC_SHA256, 8, 0);
        match variant {
            0 => source.blocks.swap(0, 1),
            1 => source.blocks[1] = source.blocks[0].clone(),
            2 => source.blocks[0].weights_bits[0] ^= 1,
            3 => {
                source.blocks.pop();
            }
            4 => source.manifest.matrices[0].row_end -= 1,
            5 => source.manifest.context = 9,
            6 => source.manifest.part = 3,
            7 => source.manifest.blocks[0].frame_bytes = probe::MAX_FRAME + 1,
            _ => unreachable!(),
        }
        assert!(
            native::Engine::from_loaded(source).is_err(),
            "variant {variant}"
        );
    }
}

#[test]
fn native_repeats_and_lifetime_quotas_cannot_reset_full_logical_work_by_partition() {
    let matrix = Matrix {
        name: "native-quota".into(),
        rows: 2,
        cols: 4,
        weights: vec![0.25; 8],
    };
    let inputs = [1.0, 2.0, 3.0, 4.0];
    for (name, count, repeats) in [
        ("absent", 4, 1),
        (matrix.name.as_str(), 3, 1),
        (matrix.name.as_str(), 4, 0),
        (matrix.name.as_str(), 4, 2),
    ] {
        let mut candidate = engine(&matrix, 0);
        assert!(candidate.run(name, &inputs[..count], repeats).is_err());
        assert_eq!(candidate.macs_reserved(), 0);
        assert_eq!(candidate.macs_evaluated(), 0);
        assert!(candidate.run(&matrix.name, &inputs, 1).is_err());
    }
    for part in [0, 1, 2] {
        let source = loaded(std::slice::from_ref(&matrix), SYNTHETIC_SHA256, 8, part);
        let mut candidate = native::Engine::from_loaded_with_budget(source, 16).unwrap();
        assert_eq!(
            (candidate.macs_reserved(), candidate.macs_evaluated()),
            (0, 0)
        );
        let first = candidate.run(&matrix.name, &inputs, 1).unwrap();
        let second = candidate.run(&matrix.name, &inputs, 1).unwrap();
        assert_eq!(bits(&first.output), bits(&second.output));
        assert_eq!(first.logical_macs_reserved, 8);
        assert_eq!(second.cumulative_logical_macs_reserved, 16);
        assert_eq!(second.cumulative_macs, if part == 0 { 16 } else { 8 });
        assert!(candidate.run(&matrix.name, &inputs, 1).is_err());
        assert_eq!(candidate.macs_reserved(), 16);
        assert_eq!(candidate.macs_evaluated(), second.cumulative_macs);
        assert!(candidate.run(&matrix.name, &inputs, 1).is_err());
    }
    for cap in [0, native::MAX_ENGINE_MACS + 1, usize::MAX] {
        assert!(native::Engine::from_loaded_with_budget(
            loaded(std::slice::from_ref(&matrix), SYNTHETIC_SHA256, 8, 0),
            cap
        )
        .is_err());
    }
}
