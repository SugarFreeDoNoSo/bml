//! Local contracts for identity-bound block initialization of diagnostic workers.
//! Loading/reassembly here is not graph execution, model parity or a benchmark.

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
#[path = "support/fragment_compute_probe.rs"]
mod probe;

use admission::{Prepared, Request};
use blocks::{Block, Loaded, Manifest, Plan, Receiver};
use probe::Matrix;
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

const FIXTURE_SHA256: &str = "9e5087b0970864516daf076ef39b8536391d510c8311b1caff13617d3c951d96";
const SYNTHETIC_SOURCE_SHA256: &str =
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

fn request(path: &Path) -> Request {
    Request {
        model_path: path.to_owned(),
        sha256: format!("{:x}", Sha256::digest(fs::read(path).unwrap())),
        prompts: ["AB".into(), "BA".into()],
        context: 8,
        generated_tokens: 2,
    }
}

fn rejected<T>(result: Result<T, String>) -> String {
    match result {
        Ok(_) => panic!("invalid initialization was accepted"),
        Err(error) => error,
    }
}

fn receiver(plan: &Plan) -> Receiver {
    Receiver::new(
        plan.manifest.clone(),
        &plan.digest,
        &plan.manifest.source_sha256,
        plan.manifest.context,
        plan.manifest.part,
    )
    .unwrap()
}

fn load(plan: &Plan) -> Loaded {
    let mut receiver = receiver(plan);
    for block in &plan.blocks {
        receiver.accept_block(block.clone()).unwrap();
    }
    receiver.finish().unwrap()
}

fn small_matrix() -> Matrix {
    Matrix {
        name: "projection".into(),
        rows: 65,
        cols: 4,
        weights: (0..260)
            .map(|index| (index % 11) as f64 / 16.0 - 0.25)
            .collect(),
    }
}

fn small_plan() -> Plan {
    Plan::from_matrices(&[small_matrix()], SYNTHETIC_SOURCE_SHA256, 8, 0).unwrap()
}

fn assert_reassembled(loaded: &Loaded, originals: &[Matrix]) {
    assert_eq!(loaded.manifest.matrices.len(), originals.len());
    for (index, (spec, original)) in loaded.manifest.matrices.iter().zip(originals).enumerate() {
        assert_eq!(spec.name, original.name);
        assert_eq!((spec.rows, spec.cols), (original.rows, original.cols));
        let expected_range = match loaded.manifest.part {
            0 => (0, original.rows),
            1 => (0, original.rows / 2),
            2 => (original.rows / 2, original.rows),
            _ => panic!("invalid part was admitted"),
        };
        assert_eq!((spec.row_start, spec.row_end), expected_range);
        let actual: Vec<_> = loaded
            .blocks
            .iter()
            .filter(|block| block.matrix_index == index)
            .flat_map(|block| block.weights_bits.iter().copied())
            .collect();
        let expected: Vec<_> = original.weights
            [expected_range.0 * original.cols..expected_range.1 * original.cols]
            .iter()
            .map(|value| value.to_bits())
            .collect();
        assert_eq!(actual, expected, "row-major values for {}", spec.name);
    }
}

fn assert_rejected_manifest(manifest: Manifest) {
    // The digest is deliberately recalculated, so this tests semantic admission
    // independently of the separate check against a trusted expected digest.
    let digest = blocks::manifest_digest(&manifest).unwrap();
    assert!(Receiver::new(
        manifest.clone(),
        &digest,
        &manifest.source_sha256,
        manifest.context,
        manifest.part,
    )
    .is_err());
}

fn assert_poisoned_after_block(plan: &Plan, block: Block) {
    let mut receiver = receiver(plan);
    assert!(receiver.accept_block(block).is_err());
    assert!(receiver.is_invalidated());
    assert!(receiver.accept_block(plan.blocks[0].clone()).is_err());
    assert!(receiver.finish().is_err());
}

#[test]
fn external_f32_fixture_preserves_full_and_partitioned_head_row_coverage() {
    let source = fixture::fixture_layers(0.25, 2);
    let request = request(&source.0);
    assert_eq!(request.sha256, FIXTURE_SHA256);
    let prepared = Prepared::open_blocked(request).unwrap();
    assert_eq!(prepared.matrices.len(), 15);
    let head_index = prepared
        .matrices
        .iter()
        .position(|matrix| matrix.name == prepared.model.output_weight_name())
        .unwrap();
    assert_eq!(
        (
            prepared.matrices[head_index].rows,
            prepared.matrices[head_index].cols
        ),
        (260, 4)
    );
    for part in [0, 1, 2] {
        let plan = Plan::from_matrices(&prepared.matrices, FIXTURE_SHA256, 8, part).unwrap();
        assert_eq!(
            plan.digest,
            blocks::manifest_digest(&plan.manifest).unwrap()
        );
        let head_blocks: Vec<_> = plan
            .blocks
            .iter()
            .filter(|block| block.matrix_index == head_index)
            .collect();
        assert_eq!(head_blocks.len(), if part == 0 { 9 } else { 5 });
        assert!(head_blocks.iter().all(|block| block.rows <= 32));
        assert_reassembled(&load(&plan), &prepared.matrices);
    }
}

#[test]
fn external_f32_projection_above_legacy_matrix_cap_loads_only_as_bounded_blocks() {
    // The existing generator provides embedding=256 and FFN=400: gate/up/down
    // contain 102400 values each. This test initializes; it never builds Engine.
    let source = fixture::fixture_gqa_custom(1, 2, 1, 128, 400, true);
    let selection = request(&source.0);
    assert!(rejected(Prepared::open(selection.clone())).contains("projection budget"));
    let prepared = Prepared::open_blocked(selection.clone()).unwrap();
    assert!(prepared
        .matrices
        .iter()
        .any(|matrix| matrix.weights.len() > 100_000));
    assert!(probe::validate_initialization(&prepared.matrices).is_err());
    let plan = Plan::from_matrices(&prepared.matrices, &selection.sha256, 8, 0).unwrap();
    for block in &plan.blocks {
        assert!(block.rows <= 32);
        assert!(block.weights_bits.len() <= 100_000);
        assert!(blocks::block_frame_bytes(block).unwrap() <= probe::MAX_FRAME);
    }
    assert_reassembled(&load(&plan), &prepared.matrices);
}

#[test]
fn negative_zero_and_finite_boundary_payload_bits_survive_initialization() {
    let tiny = f64::from_bits(1);
    let matrix = Matrix {
        name: "bit-patterns".into(),
        rows: 4,
        cols: 2,
        weights: vec![-0.0, 0.0, tiny, -tiny, 4.0, -4.0, 1.0, -1.0],
    };
    for part in [0, 1, 2] {
        let plan = Plan::from_matrices(
            std::slice::from_ref(&matrix),
            SYNTHETIC_SOURCE_SHA256,
            8,
            part,
        )
        .unwrap();
        assert_reassembled(&load(&plan), std::slice::from_ref(&matrix));
    }
}

#[test]
fn legacy_joint_frame_limit_remains_while_each_block_frame_is_independently_bounded() {
    let first = Matrix {
        name: "first".into(),
        rows: 100,
        cols: 1000,
        weights: vec![3.0; 100_000],
    };
    let second = Matrix {
        name: "second".into(),
        ..first.clone()
    };
    assert!(probe::validate_initialization(std::slice::from_ref(&first)).is_ok());
    let matrices = [first, second];
    assert!(rejected(probe::validate_initialization(&matrices)).contains("frame exceeds 2 MiB"));
    let plan = Plan::from_matrices(&matrices, SYNTHETIC_SOURCE_SHA256, 8, 0).unwrap();
    let total_wire_bytes: usize = plan
        .blocks
        .iter()
        .map(|block| {
            let body = serde_json::to_vec(block).unwrap();
            assert_eq!(blocks::block_frame_bytes(block).unwrap(), body.len());
            assert!(body.len() <= probe::MAX_FRAME);
            body.len() + 4
        })
        .sum();
    assert!(total_wire_bytes > probe::MAX_FRAME);
    assert_eq!(plan.manifest.total_block_frame_bytes, total_wire_bytes);
    assert_reassembled(&load(&plan), &matrices);
}

#[test]
fn a_single_row_that_exceeds_frame_budget_is_not_admitted_by_raising_limits() {
    let matrix = Matrix {
        name: "one-row-does-not-fit".into(),
        rows: 2,
        cols: 100_000,
        weights: vec![-4.0; 200_000],
    };
    // Each u64 negative-weight bit pattern needs 20 decimal digits. Even one
    // legal 100000-value row cannot fit the fixed 2MiB JSON frame.
    assert!(Plan::from_matrices(&[matrix], SYNTHETIC_SOURCE_SHA256, 8, 0).is_err());
}

#[test]
fn expected_source_manifest_digest_context_and_part_are_independent_bindings() {
    let plan = small_plan();
    let wrong = "b".repeat(64);
    assert!(Receiver::new(plan.manifest.clone(), &wrong, SYNTHETIC_SOURCE_SHA256, 8, 0).is_err());
    assert!(Receiver::new(plan.manifest.clone(), &plan.digest, &wrong, 8, 0).is_err());
    assert!(Receiver::new(
        plan.manifest.clone(),
        &plan.digest,
        SYNTHETIC_SOURCE_SHA256,
        7,
        0
    )
    .is_err());
    assert!(Receiver::new(
        plan.manifest.clone(),
        &plan.digest,
        SYNTHETIC_SOURCE_SHA256,
        8,
        1
    )
    .is_err());
    for part in [1, 2] {
        let partition =
            Plan::from_matrices(&[small_matrix()], SYNTHETIC_SOURCE_SHA256, 8, part).unwrap();
        assert!(Receiver::new(
            partition.manifest,
            &plan.digest,
            SYNTHETIC_SOURCE_SHA256,
            8,
            part
        )
        .is_err());
    }
}

#[test]
fn invalid_identity_context_part_and_numeric_inputs_are_rejected_by_planner() {
    let matrix = small_matrix();
    for source in ["".into(), "a".repeat(63), "A".repeat(64), "g".repeat(64)] {
        assert!(Plan::from_matrices(std::slice::from_ref(&matrix), &source, 8, 0).is_err());
    }
    for (context, part) in [(0, 0), (9, 0), (8, 3)] {
        assert!(Plan::from_matrices(
            std::slice::from_ref(&matrix),
            SYNTHETIC_SOURCE_SHA256,
            context,
            part
        )
        .is_err());
    }
    for value in [f64::NAN, f64::INFINITY, 4.0001, -4.0001] {
        let mut invalid = matrix.clone();
        invalid.weights[0] = value;
        assert!(Plan::from_matrices(&[invalid], SYNTHETIC_SOURCE_SHA256, 8, 0).is_err());
    }
}

#[test]
fn canonical_coverage_rejects_gaps_overlaps_and_wrong_partition_ranges() {
    let plan = small_plan();
    let mut gap = plan.manifest.clone();
    gap.blocks[1].row_start += 1;
    assert_rejected_manifest(gap);
    let mut overlap = plan.manifest.clone();
    overlap.blocks[1].row_start -= 1;
    assert_rejected_manifest(overlap);
    let mut wrong_start = plan.manifest.clone();
    wrong_start.matrices[0].row_start = 1;
    assert_rejected_manifest(wrong_start);
    let mut wrong_end = plan.manifest.clone();
    wrong_end.matrices[0].row_end -= 1;
    assert_rejected_manifest(wrong_end);
    let mut short_last = plan.manifest.clone();
    short_last.blocks.last_mut().unwrap().rows = 0;
    assert_rejected_manifest(short_last);
    let split = Plan::from_matrices(&[small_matrix()], SYNTHETIC_SOURCE_SHA256, 8, 1).unwrap();
    let mut wrong_part = split.manifest;
    wrong_part.part = 2;
    assert_rejected_manifest(wrong_part);
}

#[test]
fn canonical_block_indices_and_matrix_ownership_reject_reordering_or_duplicates() {
    let plan = small_plan();
    let mut reordered = plan.manifest.clone();
    reordered.blocks.swap(0, 1);
    assert_rejected_manifest(reordered);
    let mut duplicate = plan.manifest.clone();
    duplicate.blocks[1] = duplicate.blocks[0].clone();
    assert_rejected_manifest(duplicate);
    let mut wrong_index = plan.manifest.clone();
    wrong_index.blocks[0].index = 9;
    assert_rejected_manifest(wrong_index);
    let mut wrong_matrix = plan.manifest.clone();
    wrong_matrix.blocks[0].matrix_index = 1;
    assert_rejected_manifest(wrong_matrix);
}

#[test]
fn manifest_accounting_rejects_forged_totals_and_block_lengths() {
    let plan = small_plan();
    let mut values = plan.manifest.clone();
    values.total_values += 1;
    assert_rejected_manifest(values);
    let mut logical = plan.manifest.clone();
    logical.total_logical_values += 1;
    assert_rejected_manifest(logical);
    let mut payload = plan.manifest.clone();
    payload.total_payload_bytes += 8;
    assert_rejected_manifest(payload);
    let mut wire = plan.manifest.clone();
    wire.total_block_frame_bytes += 4;
    assert_rejected_manifest(wire);
    let mut count = plan.manifest.clone();
    count.blocks[0].value_count += 1;
    assert_rejected_manifest(count);
    let mut frame = plan.manifest.clone();
    frame.blocks[0].frame_bytes = probe::MAX_FRAME + 1;
    assert_rejected_manifest(frame);
}

#[test]
fn manifest_size_count_and_global_budget_claims_are_rejected_before_payloads() {
    let plan = small_plan();
    let mut too_many = plan.manifest.clone();
    too_many.blocks = vec![too_many.blocks[0].clone(); 4097];
    assert_rejected_manifest(too_many);
    let mut total_values = plan.manifest.clone();
    total_values.total_logical_values = 32 * 1024 * 1024 + 1;
    assert_rejected_manifest(total_values);
    let mut total_wire = plan.manifest.clone();
    total_wire.total_block_frame_bytes = 768 * 1024 * 1024 + 1;
    assert_rejected_manifest(total_wire);
    let mut oversized = plan.manifest;
    oversized.matrices[0].name = "x".repeat(1024 * 1024);
    assert!(blocks::manifest_digest(&oversized).is_err());
}

#[test]
fn out_of_order_or_duplicate_payload_invalidates_the_receiver() {
    let plan = small_plan();
    assert!(plan.blocks.len() > 1);
    assert_poisoned_after_block(&plan, plan.blocks[1].clone());
    let mut receiver = receiver(&plan);
    receiver.accept_block(plan.blocks[0].clone()).unwrap();
    assert!(receiver.accept_block(plan.blocks[0].clone()).is_err());
    assert!(receiver.is_invalidated());
    assert!(receiver.accept_block(plan.blocks[1].clone()).is_err());
    assert!(receiver.finish().is_err());
}

#[test]
fn corrupt_payload_metadata_lengths_or_bits_invalidate_the_receiver() {
    let plan = small_plan();
    let mut bad_index = plan.blocks[0].clone();
    bad_index.index += 1;
    assert_poisoned_after_block(&plan, bad_index);
    let mut bad_matrix = plan.blocks[0].clone();
    bad_matrix.matrix_index += 1;
    assert_poisoned_after_block(&plan, bad_matrix);
    let mut bad_start = plan.blocks[0].clone();
    bad_start.row_start += 1;
    assert_poisoned_after_block(&plan, bad_start);
    let mut bad_rows = plan.blocks[0].clone();
    bad_rows.rows -= 1;
    assert_poisoned_after_block(&plan, bad_rows);
    let mut missing = plan.blocks[0].clone();
    missing.weights_bits.pop();
    assert_poisoned_after_block(&plan, missing);
    let mut corrupt = plan.blocks[0].clone();
    corrupt.weights_bits[0] ^= 1;
    assert_poisoned_after_block(&plan, corrupt);
    for value in [f64::NAN, f64::INFINITY, 4.25] {
        let mut invalid = plan.blocks[0].clone();
        invalid.weights_bits[0] = value.to_bits();
        assert_poisoned_after_block(&plan, invalid);
    }
}

#[test]
fn authenticated_payload_still_cannot_exceed_the_finite_numeric_domain() {
    for value in [f64::NAN, f64::INFINITY, 4.25, -4.25] {
        let mut plan = small_plan();
        let mut bad = plan.blocks[0].clone();
        bad.weights_bits[0] = value.to_bits();
        // Commit deliberately malformed numeric content, so the payload digest
        // succeeds and the receiver must independently enforce the same domain.
        let mut digest = Sha256::new();
        digest.update(b"BML diagnostic F64 weight block v1\0");
        for bits in &bad.weights_bits {
            digest.update(bits.to_le_bytes());
        }
        plan.manifest.blocks[0].payload_sha256 = format!("{:x}", digest.finalize());
        plan.manifest.blocks[0].frame_bytes = blocks::block_frame_bytes(&bad).unwrap();
        plan.manifest.total_block_frame_bytes = plan
            .manifest
            .blocks
            .iter()
            .map(|spec| spec.frame_bytes + 4)
            .sum();
        plan.digest = blocks::manifest_digest(&plan.manifest).unwrap();
        let mut receiver = receiver(&plan);
        let error = rejected(receiver.accept_block(bad));
        assert!(error.contains("finite magnitude bound 4"), "{error}");
        assert!(receiver.is_invalidated());
        assert!(receiver.accept_block(plan.blocks[0].clone()).is_err());
        assert!(receiver.finish().is_err());
    }
}

#[test]
fn manifest_version_digest_syntax_and_shape_overflow_are_rejected() {
    let plan = small_plan();
    let mut version = plan.manifest.clone();
    version.version += 1;
    assert_rejected_manifest(version);
    for digest in ["f".repeat(63), "G".repeat(64), "A".repeat(64)] {
        let mut invalid = plan.manifest.clone();
        invalid.blocks[0].payload_sha256 = digest;
        assert_rejected_manifest(invalid);
    }
    let mut overflow = plan.manifest.clone();
    overflow.matrices[0].rows = usize::MAX;
    overflow.matrices[0].cols = 2;
    assert_rejected_manifest(overflow);
    let mut zero = plan.manifest.clone();
    zero.matrices[0].cols = 0;
    assert_rejected_manifest(zero);
    let mut extra = serde_json::to_value(&plan.blocks[0]).unwrap();
    extra["ignore_integrity"] = true.into();
    assert!(serde_json::from_value::<Block>(extra).is_err());
}

#[test]
fn frame_shape_and_size_are_checked_without_allowing_a_wide_payload() {
    let plan = small_plan();
    let mut too_many_values = plan.blocks[0].clone();
    too_many_values.weights_bits = vec![0; 100_001];
    assert!(blocks::block_frame_bytes(&too_many_values).is_err());
    assert_poisoned_after_block(&plan, too_many_values);
    let mut too_many_rows = plan.blocks[0].clone();
    too_many_rows.rows = 33;
    assert!(blocks::block_frame_bytes(&too_many_rows).is_err());
    assert_poisoned_after_block(&plan, too_many_rows);
    let wide = Block {
        index: 0,
        matrix_index: 0,
        row_start: 0,
        rows: 1,
        weights_bits: vec![(-4.0f64).to_bits(); 100_000],
    };
    assert!(blocks::block_frame_bytes(&wide).is_err());
    assert_poisoned_after_block(&plan, wide);
}

#[test]
fn incomplete_initialization_cannot_be_finished_or_resumed_after_failure() {
    let plan = small_plan();
    for count in [0, plan.blocks.len() - 1] {
        let mut receiver = receiver(&plan);
        for block in plan.blocks.iter().take(count) {
            receiver.accept_block(block.clone()).unwrap();
        }
        assert!(receiver.finish().is_err());
        assert!(receiver.is_invalidated());
        assert!(receiver.accept_block(plan.blocks[count].clone()).is_err());
        assert!(receiver.finish().is_err());
    }
}

#[test]
fn completed_initialization_cannot_be_finished_twice_or_accept_more_blocks() {
    let plan = small_plan();
    let mut receiver = receiver(&plan);
    for block in &plan.blocks {
        receiver.accept_block(block.clone()).unwrap();
    }
    let loaded = receiver.finish().unwrap();
    assert_reassembled(&loaded, &[small_matrix()]);
    assert!(receiver.finish().is_err());
    assert!(receiver.is_invalidated());
    assert!(receiver.accept_block(plan.blocks[0].clone()).is_err());
}

#[test]
fn unchanged_graph_and_projection_budgets_reject_supplied_stories_sized_work() {
    use bml_compiler::{
        op_fragments::{compile_matmul_fragment_checked, MatmulBounds},
        BmlGraph, RpnOp,
    };
    use bml_runtime::graph::{GraphError, GraphLimits, ValidatedGraph};

    // This is graph construction/preflight from supplied dimensions, without
    // model weights or graph execution. It is not Stories15M inference evidence.
    fn one_row(columns: u32) -> Result<ValidatedGraph, GraphError> {
        let slot_size = columns + 8;
        let checked = compile_matmul_fragment_checked(
            "static-budget-row",
            0,
            2,
            slot_size,
            1,
            columns,
            MatmulBounds {
                input: 4.0,
                weight: 4.0,
            },
        )
        .unwrap();
        let mut fragment = checked.operation().fragment.clone();
        fragment.ops.push(RpnOp::One);
        ValidatedGraph::new(
            BmlGraph {
                fragments: vec![fragment],
                const_pool: checked.constants().to_vec(),
                threshold: 32768,
            },
            0,
            3,
            slot_size as usize,
            GraphLimits::default(),
        )
    }

    let graph = one_row(288).unwrap();
    assert_eq!(graph.execution_steps(), 549_516);
    assert_eq!(one_row(768).err(), Some(GraphError::Limit));
    let whole_head_steps = graph.execution_steps().checked_mul(32_000).unwrap();
    assert_eq!(whole_head_steps, 17_584_512_000);
    assert!(whole_head_steps > probe::MAX_SAMPLE_STEPS);
    let half_head_steps = graph.execution_steps().checked_mul(16_000).unwrap();
    assert!(half_head_steps > probe::MAX_SAMPLE_STEPS);
}
