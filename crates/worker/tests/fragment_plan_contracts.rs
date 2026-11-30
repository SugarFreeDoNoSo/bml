//! Contracts for the opt-in parameterized BML diagnostic plan.
//! Synthetic matrices only: no model loading, trained-model parity or throughput
//! claim. The independent oracle retains every original BML dot-step node.

#[allow(dead_code)]
#[path = "support/fragment_block_initialization.rs"]
mod blocks;
#[allow(dead_code)]
#[path = "support/fragment_parameterized_plan.rs"]
mod plan;
#[allow(dead_code)]
#[path = "support/fragment_compute_probe.rs"]
mod probe;
#[allow(dead_code)]
#[path = "support/fragment_bounded_scheduler.rs"]
mod scheduler;

use bml_compiler::{linearize, BmlGraph, Fragment};
use bml_domain::{
    symbolic::Basis, transformer::BoundedOpConfig, BMLTransformer, NodeKind, NodeSoA,
};
use bml_runtime::graph::{GraphLimits, ValidatedGraph};
use probe::Matrix;

const SOURCE_SHA256: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn rejected<T>(result: Result<T, String>) -> String {
    match result {
        Ok(_) => panic!("invalid parameterized execution was accepted"),
        Err(error) => error,
    }
}

fn loaded(matrix: &Matrix, context: u32, part: u8) -> blocks::Loaded {
    let source =
        blocks::Plan::from_matrices(std::slice::from_ref(matrix), SOURCE_SHA256, context, part)
            .unwrap();
    let mut receiver = blocks::Receiver::new(
        source.manifest.clone(),
        &source.digest,
        SOURCE_SHA256,
        context,
        part,
    )
    .unwrap();
    for block in source.blocks {
        receiver.accept_block(block).unwrap();
    }
    receiver.finish().unwrap()
}

fn engine(matrix: &Matrix, part: u8) -> plan::Engine {
    plan::Engine::from_loaded(loaded(matrix, 8, part)).unwrap()
}

struct OriginalStep {
    config: BoundedOpConfig,
    dag: NodeSoA,
    root: u32,
    steps: usize,
}

impl OriginalStep {
    fn new() -> Self {
        // Independently build the unchanged compiler template. The candidate's
        // dependency masks, shared graph and numerical helpers are not consulted.
        let config = BoundedOpConfig::dot_step(4.0, 4.0).unwrap();
        let mut builder = BMLTransformer::new();
        let variables = [builder.var(0), builder.var(1), builder.var(2)];
        let root = builder.operation_bounded(&variables, &[], &config).unwrap()[0];
        let dag = builder.into_soa();
        let program = linearize(&dag, root);
        let validated = ValidatedGraph::new(
            BmlGraph {
                fragments: vec![Fragment { ops: program.ops }],
                const_pool: dag.const_pool.clone(),
                threshold: 32768,
            },
            3,
            0,
            0,
            GraphLimits::default(),
        )
        .unwrap();
        let steps = validated.execution_steps();
        assert_eq!(steps, 1899);
        Self {
            config,
            dag,
            root,
            steps,
        }
    }

    fn project(&self, matrix: &Matrix, inputs: &[f64]) -> Result<Vec<f64>, String> {
        assert_eq!(inputs.len(), matrix.cols);
        assert_eq!(
            matrix.rows.checked_mul(matrix.cols),
            Some(matrix.weights.len())
        );
        assert!(self
            .steps
            .checked_mul(matrix.weights.len())
            .is_some_and(|steps| steps <= probe::MAX_SAMPLE_STEPS));
        let mut scratch = vec![0.0; self.dag.len()];
        let mut output = Vec::with_capacity(matrix.rows);
        for row in 0..matrix.rows {
            let mut accumulator = 0.0;
            for (column, &input) in inputs.iter().enumerate() {
                let operands = [
                    accumulator,
                    input,
                    matrix.weights[row * matrix.cols + column],
                ];
                self.config
                    .validate_values(&operands, &[])
                    .map_err(|error| format!("original row {row}, column {column}: {error}"))?;
                for (index, kind) in self.dag.kinds.iter().enumerate() {
                    scratch[index] = match *kind {
                        NodeKind::One => 1.0,
                        NodeKind::Zero => 0.0,
                        NodeKind::Var(id) => operands[id as usize],
                        NodeKind::Const(id) => self.dag.const_pool[id as usize],
                        NodeKind::Bml => Basis::Bml
                            .apply_real(
                                scratch[self.dag.lefts[index] as usize],
                                scratch[self.dag.rights[index] as usize],
                            )
                            .map_err(|error| {
                                format!(
                                    "original row {row}, column {column}, node {index}: {error}"
                                )
                            })?,
                    };
                }
                accumulator = scratch[self.root as usize];
            }
            output.push(accumulator);
        }
        Ok(output)
    }
}

fn dense_case(rows: usize, cols: usize) -> (Matrix, Vec<f64>) {
    let pattern = [0.25, -0.5, 0.75, -0.125, 0.0625, -0.25, 0.5, -0.75];
    let inputs = (0..cols)
        .map(|column| pattern[column % pattern.len()])
        .collect();
    let weights = (0..rows)
        .flat_map(|row| (0..cols).map(move |column| ((column + row * 3) % 9) as f64 / 32.0 - 0.125))
        .collect();
    (
        Matrix {
            name: format!("plan-dense-{rows}x{cols}"),
            rows,
            cols,
            weights,
        },
        inputs,
    )
}

fn assert_owned_parity(matrix: &Matrix, inputs: &[f64]) {
    let expected = OriginalStep::new().project(matrix, inputs).unwrap();
    let mut parts = Vec::new();
    let mut accounting = Vec::new();
    for part in [0, 1, 2] {
        let start = if part == 2 { matrix.rows / 2 } else { 0 };
        let end = if part == 1 {
            matrix.rows / 2
        } else {
            matrix.rows
        };
        let mut candidate = engine(matrix, part);
        let outcome = candidate.run(&matrix.name, inputs, 1).unwrap();
        assert_eq!(bits(&outcome.output), bits(&expected[start..end]));
        assert_eq!(outcome.rows, end - start);
        assert_eq!(outcome.macs, (end - start) * matrix.cols);
        assert_eq!(
            outcome.bml_evaluations,
            48 * matrix.cols + 112 * outcome.macs
        );
        assert_eq!(
            outcome.work_budget_reserved,
            31 + 96 * matrix.cols + 112 * matrix.rows * matrix.cols
        );
        assert!(outcome.bml_evaluations < outcome.work_budget_reserved);
        assert_eq!(
            outcome.cumulative_bml_evaluations,
            31 + outcome.bml_evaluations
        );
        assert_eq!(
            outcome.cumulative_work_reserved,
            31 + outcome.work_budget_reserved
        );
        let mut next_row = start;
        for progress in &outcome.progress {
            assert_eq!(progress.row_start, next_row);
            assert!(progress.row_end > progress.row_start);
            assert!(progress.row_end - progress.row_start <= blocks::MAX_BLOCK_ROWS);
            assert_eq!(progress.repeat_count, 1);
            next_row = progress.row_end;
            assert_eq!(progress.cumulative_macs, (next_row - start) * matrix.cols);
            assert_eq!(
                progress.bml_evaluations,
                48 * matrix.cols + 112 * progress.cumulative_macs
            );
        }
        assert_eq!(next_row, end);
        assert_eq!(outcome.blocks, outcome.progress.len());
        accounting.push((
            outcome.cumulative_bml_evaluations,
            outcome.cumulative_work_reserved,
        ));
        parts.push(outcome.output);
    }
    let mut combined = parts[1].clone();
    combined.extend_from_slice(&parts[2]);
    assert_eq!(bits(&parts[0]), bits(&combined));
    // All roles reserve enough for both workers' independent constants and input
    // hoists. Count actual calls separately so this overhead cannot disappear.
    assert_eq!(accounting[0].1, accounting[1].0 + accounting[2].0);
    assert_eq!(accounting[0].1, accounting[1].1);
    assert_eq!(accounting[0].1, accounting[2].1);
}

#[test]
fn parameterized_dense_controls_match_original_bml_bits_and_owned_rows() {
    for (rows, cols) in [(3, 768), (6, 288)] {
        let (matrix, inputs) = dense_case(rows, cols);
        assert_owned_parity(&matrix, &inputs);
    }
}

#[test]
fn parameterized_35_by_288_preserves_bits_and_progress_across_transport_blocks() {
    let (matrix, inputs) = dense_case(35, 288);
    assert_eq!(loaded(&matrix, 8, 0).blocks.len(), 2);
    assert_owned_parity(&matrix, &inputs);
}

#[test]
fn parameterized_signs_zero_cancellation_and_near_bounds_match_original_bits() {
    let cols = 32;
    let near_four = f64::from_bits(4.0f64.to_bits() - 1);
    let mut weights = vec![0.0; 4 * cols];
    for column in 0..cols {
        weights[column] = if column < 15 { near_four } else { -0.0 };
        weights[cols + column] = if column < 15 { -near_four } else { 0.0 };
        weights[2 * cols + column] = if column % 2 == 0 {
            near_four
        } else {
            -near_four
        };
        weights[3 * cols + column] = if column % 2 == 0 { -0.0 } else { 0.0 };
    }
    let matrix = Matrix {
        name: "plan-boundaries".into(),
        rows: 4,
        cols,
        weights,
    };
    assert_owned_parity(&matrix, &vec![near_four; cols]);
    let zeros: Vec<_> = (0..cols)
        .map(|index| if index % 2 == 0 { -0.0 } else { 0.0 })
        .collect();
    let expected = OriginalStep::new().project(&matrix, &zeros).unwrap();
    assert_eq!(
        bits(
            &engine(&matrix, 0)
                .run(&matrix.name, &zeros, 1)
                .unwrap()
                .output
        ),
        bits(&expected)
    );
}

#[test]
fn dependency_counts_and_complete_shape_profiles_keep_cost_units_explicit() {
    let mut reports = Vec::new();
    for (rows, cols, cold_evaluations, partitioned_budget, admitted) in [
        (288, 288, 9_303_583usize, 9_317_438usize, true),
        (768, 288, 24_786_463, 24_800_318, true),
        (288, 768, 24_809_503, 24_846_398, true),
        (32_000, 288, 1_032_205_855, 1_032_219_710, false),
    ] {
        let profile = plan::profile(rows, cols).unwrap();
        assert_eq!(profile.plan_nodes, 204);
        assert_eq!(
            profile.bml_nodes_by_dependency_mask,
            [31, 5, 48, 0, 34, 0, 70, 3]
        );
        assert_eq!(
            profile.nodes_by_dependency_mask,
            [41, 6, 49, 0, 35, 0, 70, 3]
        );
        assert_eq!(profile.constant_bml_evals, 31);
        assert_eq!(profile.input_bml_evals_per_col, 48);
        assert_eq!(profile.dynamic_bml_evals_per_mac, 112);
        assert_eq!(profile.cold_bml_evaluations, cold_evaluations);
        assert_eq!(profile.partitioned_bml_budget, partitioned_budget);
        assert_eq!(profile.plan_admitted, admitted);
        assert_eq!(profile.first_error.is_none(), admitted);
        if admitted {
            assert_eq!(profile.run_budget(1).unwrap() + 31, partitioned_budget);
        } else {
            assert!(profile.run_budget(1).is_err());
        }
        reports.push(profile);
    }
    // RPN work and BML evaluations are different accounting units/backends.
    // The original scheduler's unchanged head rejection remains observable.
    let legacy = scheduler::shape_profile(32_000, 288).unwrap();
    assert_eq!(legacy.budget_steps, 9_225_600_000);
    assert!(legacy.first_error.is_some());
    println!(
        "{}",
        serde_json::json!({
            "scope":"synthetic shape planning; no GGUF or complete projection executed",
            "parameterized_profiles":reports,
            "legacy_head_rpn_budget":legacy.budget_steps,
            "legacy_head_error":legacy.first_error,
        })
    );
}

#[test]
fn partition_admission_accounts_for_both_workers_even_when_monolithic_cost_fits() {
    // No weights or projection are allocated/executed: the constructor for
    // every role must admit the full logical profile before taking owned rows.
    let profile = plan::profile(1162, 768).unwrap();
    let half = plan::profile(581, 768).unwrap();
    assert_eq!(profile.cold_bml_evaluations, 99_987_487);
    assert!(profile.cold_bml_evaluations <= plan::MAX_PROJECTION_BML_EVALS);
    assert_eq!(profile.partitioned_bml_budget, 100_024_382);
    assert_eq!(
        2 * half.cold_bml_evaluations,
        profile.partitioned_bml_budget
    );
    assert!(profile.partitioned_bml_budget > plan::MAX_PROJECTION_BML_EVALS);
    assert!(!profile.plan_admitted);
    assert!(profile.first_error.is_some());
    let error = rejected(profile.run_budget(1));
    assert!(error.contains("100024382"), "{error}");
}

#[test]
fn input_cache_is_recomputed_between_calls_with_context_and_ownership_fixed() {
    let (matrix, first_inputs) = dense_case(3, 8);
    let second_inputs: Vec<_> = first_inputs.iter().map(|value| -value / 2.0).collect();
    let oracle = OriginalStep::new();
    let expected_first = oracle.project(&matrix, &first_inputs).unwrap();
    let expected_second = oracle.project(&matrix, &second_inputs).unwrap();
    assert_ne!(bits(&expected_first), bits(&expected_second));
    for context in [1, 8] {
        let mut candidate = plan::Engine::from_loaded(loaded(&matrix, context, 2)).unwrap();
        let first = candidate.run(&matrix.name, &first_inputs, 1).unwrap();
        let second = candidate.run(&matrix.name, &second_inputs, 1).unwrap();
        assert_eq!(bits(&first.output), bits(&expected_first[1..]));
        assert_eq!(bits(&second.output), bits(&expected_second[1..]));
        assert_eq!(
            second.cumulative_work_reserved,
            31 + first.work_budget_reserved + second.work_budget_reserved
        );
        assert_eq!(
            second.cumulative_bml_evaluations,
            31 + first.bml_evaluations + second.bml_evaluations
        );
        assert_eq!(candidate.stats()["context"], context);
        assert_eq!(candidate.stats()["part"], 2);
    }
}

#[test]
fn altered_payload_context_or_ownership_cannot_enter_the_plan_engine() {
    let (matrix, _) = dense_case(3, 8);
    for variant in 0..8 {
        let mut source = loaded(&matrix, 8, 0);
        match variant {
            0 => source.blocks[0].weights_bits[0] ^= 1,
            1 => source.manifest.blocks[0].payload_sha256 = "0".repeat(64),
            2 => source.manifest.context = blocks::MAX_CONTEXT + 1,
            3 => source.manifest.part = 3,
            4 => source.manifest.matrices[0].row_end -= 1,
            5 => {
                source.blocks.pop();
            }
            6 => source.manifest.blocks[0].frame_bytes = probe::MAX_FRAME + 1,
            7 => source.blocks[0].rows = blocks::MAX_BLOCK_ROWS + 1,
            _ => unreachable!(),
        }
        assert!(
            plan::Engine::from_loaded(source).is_err(),
            "variant {variant}"
        );
    }
    for (rows, cols) in [
        (0, 1),
        (1, 0),
        (usize::MAX, 2),
        (2, usize::MAX),
        (1, 100_001),
        (blocks::MAX_TOTAL_VALUES + 1, 1),
    ] {
        assert!(plan::profile(rows, cols).is_err(), "{rows}x{cols}");
    }
    let widest = plan::profile(2, plan::MAX_COLUMNS).unwrap();
    assert_eq!(widest.scratch_bytes, 204 * 32 * 8);
    assert!(widest.scratch_bytes <= plan::MAX_SCRATCH_BYTES);
    assert_eq!(widest.input_cache_bytes, 204 * plan::MAX_COLUMNS * 8);
    assert!(widest.input_cache_bytes <= plan::MAX_INPUT_CACHE_BYTES);
    assert!(plan::profile(2, plan::MAX_COLUMNS + 1).is_err());
    let most_rows = plan::MAX_OUTPUT_BYTES / 8;
    assert_eq!(
        plan::profile(most_rows, 1).unwrap().output_bytes,
        plan::MAX_OUTPUT_BYTES
    );
    assert!(plan::profile(most_rows + 1, 1).is_err());
}

#[test]
fn numerical_domain_and_input_errors_produce_no_partial_result_and_invalidate() {
    let (matrix, inputs) = dense_case(2, 8);
    for bad in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(4.0f64.to_bits() + 1),
    ] {
        let mut candidate = engine(&matrix, 0);
        let mut invalid = inputs.clone();
        invalid[7] = bad;
        assert!(candidate.run(&matrix.name, &invalid, 1).is_err());
        assert!(candidate.run(&matrix.name, &inputs, 1).is_err());
    }
    for (name, count, repeats) in [
        ("absent", 8, 1),
        (matrix.name.as_str(), 7, 1),
        (matrix.name.as_str(), 8, 0),
    ] {
        let mut candidate = engine(&matrix, 0);
        assert!(candidate.run(name, &inputs[..count], repeats).is_err());
        assert!(candidate.run(&matrix.name, &inputs, 1).is_err());
    }
    let mut weights = vec![0.0; 36];
    weights[18..].fill(4.0);
    let matrix = Matrix {
        name: "plan-late-domain-error".into(),
        rows: 2,
        cols: 18,
        weights,
    };
    let expected_error = OriginalStep::new()
        .project(&matrix, &[4.0; 18])
        .unwrap_err();
    let coordinates = expected_error
        .strip_prefix("original ")
        .unwrap()
        .split(", node")
        .next()
        .unwrap()
        .split(':')
        .next()
        .unwrap();
    let mut candidate = engine(&matrix, 0);
    let actual_error = rejected(candidate.run(&matrix.name, &[4.0; 18], 1));
    assert!(
        actual_error.contains(coordinates),
        "expected {coordinates}: {actual_error}"
    );
    assert!(candidate.run(&matrix.name, &[0.0; 18], 1).is_err());
}

#[test]
fn repeated_work_charges_the_whole_projection_before_either_partition_executes() {
    let (matrix, inputs) = dense_case(6, 288);
    let full = plan::profile(6, 288).unwrap();
    let half = plan::profile(3, 288).unwrap();
    assert!(full.run_budget(517).is_err());
    assert_eq!(half.run_budget(517).unwrap(), 50_056_735);
    for part in [0, 1, 2] {
        let mut candidate = engine(&matrix, part);
        assert_eq!(candidate.work_budget_reserved(), 31);
        assert_eq!(candidate.bml_evaluations(), 31);
        assert!(candidate.run(&matrix.name, &inputs, 517).is_err());
        assert_eq!(candidate.work_budget_reserved(), 31);
        assert_eq!(candidate.bml_evaluations(), 31);
        assert!(candidate.run(&matrix.name, &inputs, 1).is_err());
    }
}

#[test]
fn lifetime_budget_accumulates_across_calls_and_cannot_be_raised_or_reset_by_part() {
    let (matrix, inputs) = dense_case(2, 4);
    let per_run = plan::profile(2, 4).unwrap().run_budget(1).unwrap();
    assert_eq!(per_run, 1311);
    // The explicit test cap only narrows the production-independent diagnostic
    // default. It exercises real engine exhaustion with a few thousand BML ops.
    let cap = 31 + 2 * per_run;
    for part in [0, 1, 2] {
        let mut candidate =
            plan::Engine::from_loaded_with_budget(loaded(&matrix, 8, part), cap).unwrap();
        let first = candidate.run(&matrix.name, &inputs, 1).unwrap();
        let second = candidate.run(&matrix.name, &inputs, 1).unwrap();
        assert_eq!(bits(&first.output), bits(&second.output));
        assert_eq!(first.bml_evaluations, if part == 0 { 1088 } else { 640 });
        assert_eq!(second.bml_evaluations, first.bml_evaluations);
        assert_eq!(first.cumulative_work_reserved, 31 + per_run);
        assert_eq!(second.cumulative_work_reserved, cap);
        assert_eq!(candidate.work_budget_reserved(), cap);
        let before = candidate.bml_evaluations();
        assert!(candidate.run(&matrix.name, &inputs, 1).is_err());
        assert_eq!(candidate.work_budget_reserved(), cap);
        assert_eq!(candidate.bml_evaluations(), before);
        assert!(candidate.run(&matrix.name, &inputs, 1).is_err());
    }
    assert_eq!(plan::MAX_ENGINE_BML_EVALS, 100_000_000);
    assert_eq!(plan::MAX_PROJECTION_BML_EVALS, 100_000_000);
    for invalid_cap in [0, plan::MAX_ENGINE_BML_EVALS + 1, usize::MAX] {
        assert!(plan::Engine::from_loaded_with_budget(loaded(&matrix, 8, 0), invalid_cap).is_err());
    }
}
