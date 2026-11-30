//! Deterministic contracts for the diagnostic-only, structurally shared scheduler.
//! These synthetic projections are neither trained-model inference nor a timing
//! benchmark. The reference preserves the original BML dot-step recurrence;
//! neither reference nor candidate raises GraphLimits or the logical work quota.

#[allow(dead_code)]
#[path = "support/fragment_block_initialization.rs"]
mod blocks;
#[allow(dead_code)]
#[path = "support/fragment_compute_probe.rs"]
mod probe;
#[allow(dead_code)]
#[path = "support/fragment_bounded_scheduler.rs"]
mod scheduler;

use bml_compiler::{
    linearize,
    op_fragments::{compile_matmul_fragment_checked, MatmulBounds},
    BmlGraph, Fragment, RpnOp,
};
use bml_domain::{
    symbolic::Basis, transformer::BoundedOpConfig, BMLTransformer, NodeKind, NodeSoA,
};
use bml_runtime::graph::{GraphError, GraphLimits, ValidatedGraph};
use probe::Matrix;

const SOURCE_SHA256: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn rejected<T>(result: Result<T, String>) -> String {
    match result {
        Ok(_) => panic!("invalid scheduled execution was accepted"),
        Err(error) => error,
    }
}

fn loaded(matrix: &Matrix, part: u8) -> blocks::Loaded {
    let plan =
        blocks::Plan::from_matrices(std::slice::from_ref(matrix), SOURCE_SHA256, 8, part).unwrap();
    let mut receiver =
        blocks::Receiver::new(plan.manifest.clone(), &plan.digest, SOURCE_SHA256, 8, part).unwrap();
    for block in plan.blocks {
        receiver.accept_block(block).unwrap();
    }
    receiver.finish().unwrap()
}

fn engine(matrix: &Matrix, part: u8) -> scheduler::Engine {
    scheduler::Engine::from_loaded(loaded(matrix, part)).unwrap()
}

fn evaluate_dag(dag: &NodeSoA, root: u32, inputs: &[f64]) -> Result<f64, String> {
    let mut values = vec![0.0; dag.len()];
    for (index, kind) in dag.kinds.iter().enumerate() {
        values[index] = match *kind {
            NodeKind::One => 1.0,
            NodeKind::Zero => 0.0,
            NodeKind::Var(id) => inputs[id as usize],
            NodeKind::Const(id) => dag.const_pool[id as usize],
            NodeKind::Bml => Basis::Bml
                .apply_real(
                    values[dag.lefts[index] as usize],
                    values[dag.rights[index] as usize],
                )
                .map_err(|error| format!("original BML node {index}: {error}"))?,
        };
    }
    Ok(values[root as usize])
}

struct OriginalStep {
    config: BoundedOpConfig,
    dag: NodeSoA,
    root: u32,
    steps: usize,
}

impl OriginalStep {
    fn new() -> Self {
        // Build independently of the candidate's structural_dot_step helper.
        // This is the original compiler template, without structural CSE.
        let config = BoundedOpConfig::dot_step(4.0, 4.0).unwrap();
        let mut builder = BMLTransformer::new();
        let variables = [builder.var(0), builder.var(1), builder.var(2)];
        let root = builder.operation_bounded(&variables, &[], &config).unwrap()[0];
        let dag = builder.into_soa();
        let program = linearize(&dag, root);
        let graph = ValidatedGraph::new(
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
        let steps = graph.execution_steps();
        assert_eq!(steps, 1899, "original scalar reference changed");
        Self {
            config,
            dag,
            root,
            steps,
        }
    }

    fn step(&self, operands: &[f64; 3]) -> Result<f64, String> {
        self.config
            .validate_values(operands, &[])
            .map_err(|error| error.to_string())?;
        evaluate_dag(&self.dag, self.root, operands)
    }

    fn project(&self, matrix: &Matrix, inputs: &[f64]) -> Result<Vec<f64>, String> {
        assert_eq!(matrix.cols, inputs.len());
        assert_eq!(
            matrix.rows.checked_mul(matrix.cols),
            Some(matrix.weights.len())
        );
        assert!(self
            .steps
            .checked_mul(matrix.weights.len())
            .is_some_and(|steps| steps <= probe::MAX_SAMPLE_STEPS));
        let mut output = Vec::with_capacity(matrix.rows);
        for row in 0..matrix.rows {
            let mut accumulator = 0.0;
            for (column, &input) in inputs.iter().enumerate() {
                accumulator = self
                    .step(&[
                        accumulator,
                        input,
                        matrix.weights[row * matrix.cols + column],
                    ])
                    .map_err(|error| format!("original row {row}, column {column}: {error}"))?;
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
            name: format!("dense-{rows}x{cols}"),
            rows,
            cols,
            weights,
        },
        inputs,
    )
}

fn assert_full_and_partitioned_parity(matrix: &Matrix, inputs: &[f64]) {
    let expected = OriginalStep::new().project(matrix, inputs).unwrap();
    let mut full = engine(matrix, 0);
    let actual = full.run(&matrix.name, inputs, 1).unwrap();
    assert_eq!(
        bits(&actual.output),
        bits(&expected),
        "original BML recurrence"
    );
    assert!(actual.execution_steps_per_repeat <= probe::MAX_SAMPLE_STEPS);
    assert!(actual.chunks > 0);

    let mut first = engine(matrix, 1);
    let mut second = engine(matrix, 2);
    let left = first.run(&matrix.name, inputs, 1).unwrap();
    let right = second.run(&matrix.name, inputs, 1).unwrap();
    assert_eq!(left.output.len(), matrix.rows / 2);
    assert_eq!(right.output.len(), matrix.rows - matrix.rows / 2);
    let mut combined = left.output;
    combined.extend(right.output);
    assert_eq!(
        bits(&combined),
        bits(&expected),
        "ordered owned-row recombination"
    );

    let repeated = full.run(&matrix.name, inputs, 2).unwrap();
    assert_eq!(bits(&repeated.output), bits(&expected));
    assert_eq!(repeated.repeats, 2);
}

#[test]
fn dense_3_by_768_matches_original_bml_bits_full_and_owned_partitions() {
    let (matrix, inputs) = dense_case(3, 768);
    assert_full_and_partitioned_parity(&matrix, &inputs);
}

#[test]
fn dense_6_by_288_matches_original_bml_bits_full_and_owned_partitions() {
    let (matrix, inputs) = dense_case(6, 288);
    assert_full_and_partitioned_parity(&matrix, &inputs);
}

#[test]
fn dense_35_by_288_preserves_bits_across_block_and_kernel_boundaries() {
    // A full transport block has 32 rows, whereas the scheduler admits only
    // three 288-wide rows per graph. Both the full and split plans cross block
    // or tail boundaries that are absent from the smaller dense controls.
    let (matrix, inputs) = dense_case(35, 288);
    assert_full_and_partitioned_parity(&matrix, &inputs);
}

#[test]
fn signs_zero_cancellation_and_near_bounds_preserve_original_bits() {
    let cols = 128;
    let mut weights = vec![0.0; 4 * cols];
    let below_four = f64::from_bits(4.0f64.to_bits() - 1);
    for column in 0..cols {
        weights[column] = if column < 15 { below_four } else { -0.0 };
        weights[cols + column] = if column < 15 { -below_four } else { 0.0 };
        weights[2 * cols + column] = if column % 2 == 0 {
            below_four
        } else {
            -below_four
        };
        weights[3 * cols + column] = if column % 2 == 0 { -0.0 } else { 0.0 };
    }
    let matrix = Matrix {
        name: "bounds-and-cancellation".into(),
        rows: 4,
        cols,
        weights,
    };
    assert_full_and_partitioned_parity(&matrix, &vec![below_four; cols]);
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
fn structural_sharing_preserves_original_step_for_varying_operands() {
    let original = OriginalStep::new();
    let (dag, root, compact, compact_root) = scheduler::structural_dot_step().unwrap();
    assert_eq!(dag.kinds, original.dag.kinds);
    assert_eq!(dag.lefts, original.dag.lefts);
    assert_eq!(dag.rights, original.dag.rights);
    assert_eq!(bits(&dag.const_pool), bits(&original.dag.const_pool));
    assert_eq!(root, original.root);
    assert!(compact.len() < dag.len());
    let near_four = f64::from_bits(4.0f64.to_bits() - 1);
    for operands in [
        [0.0, 0.0, 0.0],
        [0.0, -0.0, 4.0],
        [0.0, near_four, -near_four],
        [240.0, 4.0, 3.75],
        [240.0, -4.0, 4.0],
        [-240.0, 0.25, -0.25],
    ] {
        let expected = original.step(&operands).unwrap();
        let actual = evaluate_dag(&compact, compact_root, &operands).unwrap();
        assert_eq!(actual.to_bits(), expected.to_bits(), "{operands:?}");
    }
}

#[test]
fn structural_sharing_deduplicates_equal_nodes_without_constant_folding() {
    let mut original = NodeSoA::new();
    let first = original.push_one();
    let second = original.push_one();
    let root = original.push_bml(first, second);
    let (compact, root) = scheduler::structural_cse(&original, root).unwrap();
    assert_eq!(compact.len(), 2);
    assert_eq!(compact.kinds[root as usize], NodeKind::Bml);
    assert_eq!(compact.lefts[root as usize], compact.rights[root as usize]);
    assert!(
        compact.const_pool.is_empty(),
        "closed BML must not become a numeric literal"
    );
    assert_eq!(
        evaluate_dag(&compact, root, &[]).unwrap().to_bits(),
        2.0f64.to_bits()
    );

    let mut original = NodeSoA::new();
    let first = original.push_var(0);
    let second = original.push_var(0);
    let root = original.push_bml(first, second);
    let (compact, root) = scheduler::structural_cse(&original, root).unwrap();
    assert_eq!(compact.len(), 2);
    assert_eq!(compact.kinds[root as usize], NodeKind::Bml);
    assert_eq!(compact.lefts[root as usize], compact.rights[root as usize]);
}

#[test]
fn structural_sharing_keeps_constant_identity_and_operand_order() {
    let mut original = NodeSoA::new();
    original.const_pool = vec![2.0, 2.0];
    let first = original.push_const(0);
    let second = original.push_const(1);
    let root = original.push_bml(first, second);
    let (compact, root) = scheduler::structural_cse(&original, root).unwrap();
    assert_eq!(
        compact.len(),
        3,
        "equal values do not merge distinct Const IDs"
    );
    assert_eq!(
        compact.kinds[compact.lefts[root as usize] as usize],
        NodeKind::Const(0)
    );
    assert_eq!(
        compact.kinds[compact.rights[root as usize] as usize],
        NodeKind::Const(1)
    );
    assert_eq!(bits(&compact.const_pool), bits(&original.const_pool));

    let mut original = NodeSoA::new();
    let variable = original.push_var(0);
    let one = original.push_one();
    let left = original.push_bml(variable, one);
    let right = original.push_bml(one, variable);
    let root = original.push_bml(left, right);
    let (compact, root) = scheduler::structural_cse(&original, root).unwrap();
    assert_eq!(compact.len(), 5, "BML operands are ordered");
    assert_ne!(compact.lefts[root as usize], compact.rights[root as usize]);
    for input in [1.0, 2.0, 3.0] {
        assert_eq!(
            evaluate_dag(&compact, root, &[input]).unwrap().to_bits(),
            evaluate_dag(&original, 4, &[input]).unwrap().to_bits()
        );
    }
}

#[test]
fn adaptive_schedule_admits_768_columns_with_unchanged_default_graph_limits() {
    let cols = 768u32;
    let slot_size = cols + 8;
    let original = compile_matmul_fragment_checked(
        "original-one-row",
        0,
        2,
        slot_size,
        1,
        cols,
        MatmulBounds {
            input: 4.0,
            weight: 4.0,
        },
    )
    .unwrap();
    let mut fragment = original.operation().fragment.clone();
    fragment.ops.push(RpnOp::One);
    assert_eq!(
        ValidatedGraph::new(
            BmlGraph {
                fragments: vec![fragment],
                const_pool: original.constants().to_vec(),
                threshold: 32768
            },
            0,
            3,
            slot_size as usize,
            GraphLimits::default(),
        )
        .err(),
        Some(GraphError::Limit)
    );
    for cols in [1, 128, 288, 768] {
        let profile = scheduler::shape_profile(6, cols).unwrap();
        assert!(
            profile.first_error.is_none(),
            "{cols}: {:?}",
            profile.first_error
        );
        assert!(profile.compact_step_ops < profile.original_step_ops);
        assert!(profile.rows_per_graph > 0 && profile.rows_per_graph <= 32);
        assert!(profile.budget_steps <= probe::MAX_SAMPLE_STEPS);
    }
    let (matrix, inputs) = dense_case(3, 768);
    let outcome = engine(&matrix, 0).run(&matrix.name, &inputs, 1).unwrap();
    assert!(
        outcome.chunks >= 3,
        "two 768-wide rows cannot share a default graph"
    );
}

#[test]
fn invalid_shapes_overflow_and_a_row_over_graph_budget_are_rejected() {
    for (rows, cols) in [
        (0, 1),
        (1, 0),
        (usize::MAX, 2),
        (2, usize::MAX),
        (1, 100_001),
        (blocks::MAX_TOTAL_VALUES + 1, 1),
    ] {
        assert!(
            scheduler::shape_profile(rows, cols).is_err(),
            "{rows}x{cols}"
        );
    }
    let profile = scheduler::shape_profile(2, 1000).unwrap();
    assert!(profile.first_error.is_some());
    let matrix = Matrix {
        name: "too-wide-row".into(),
        rows: 2,
        cols: 1000,
        weights: vec![0.0; 2000],
    };
    assert!(scheduler::Engine::from_loaded(loaded(&matrix, 0)).is_err());
}

#[test]
fn whole_projection_budget_cannot_be_reset_by_worker_partitioning() {
    let half = scheduler::shape_profile(15_000, 4).unwrap();
    assert!(half.first_error.is_none());
    assert!(half.budget_steps <= probe::MAX_SAMPLE_STEPS);
    let full = scheduler::shape_profile(30_000, 4).unwrap();
    assert!(full.budget_steps > probe::MAX_SAMPLE_STEPS);
    assert!(full.first_error.is_some());
    let matrix = Matrix {
        name: "whole-budget".into(),
        rows: 30_000,
        cols: 4,
        weights: vec![0.0; 120_000],
    };
    // Initialization is permitted, but even a worker holding only half the rows
    // must reject execution from the complete logical shape before running it.
    for part in [0, 1, 2] {
        let error = rejected(scheduler::Engine::from_loaded(loaded(&matrix, part)));
        assert!(
            error.contains("100000000") || error.contains("budget") || error.contains("quota"),
            "{error}"
        );
    }
}

#[test]
fn numerical_failure_after_a_valid_row_returns_no_partial_measurement_and_invalidates() {
    let cols = 18;
    let mut weights = vec![0.0; 2 * cols];
    weights[cols..].fill(4.0);
    let matrix = Matrix {
        name: "late-numerical-failure".into(),
        rows: 2,
        cols,
        weights,
    };
    let inputs = vec![4.0; cols];
    assert!(OriginalStep::new().project(&matrix, &inputs).is_err());
    let mut candidate = engine(&matrix, 0);
    assert!(candidate.run(&matrix.name, &inputs, 1).is_err());
    let error = rejected(candidate.run(&matrix.name, &vec![0.0; cols], 1));
    assert!(error.contains("invalid"), "{error}");
}

#[test]
fn invalid_inputs_names_and_repetition_budget_fail_closed() {
    let (matrix, inputs) = dense_case(2, 128);
    for bad in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(4.0f64.to_bits() + 1),
    ] {
        let mut candidate = engine(&matrix, 0);
        let mut invalid = inputs.clone();
        invalid[127] = bad;
        assert!(candidate.run(&matrix.name, &invalid, 1).is_err());
        assert!(candidate.run(&matrix.name, &inputs, 1).is_err());
    }
    for (name, operand_count, repeats) in [
        ("absent", 128, 1),
        (matrix.name.as_str(), 127, 1),
        (matrix.name.as_str(), 128, 0),
        (matrix.name.as_str(), 128, u32::MAX),
    ] {
        let mut candidate = engine(&matrix, 0);
        assert!(candidate
            .run(name, &inputs[..operand_count], repeats)
            .is_err());
        assert!(candidate.run(&matrix.name, &inputs, 1).is_err());
    }

    // A permitted positive repeat count must use the complete logical shape,
    // even when either worker's owned half would fit the execution-work quota.
    let (matrix, inputs) = dense_case(6, 288);
    let full = scheduler::shape_profile(6, 288).unwrap();
    let half = scheduler::shape_profile(3, 288).unwrap();
    assert_eq!(full.budget_steps * 58, 100_328_400);
    assert_eq!(half.budget_steps * 58, 50_164_200);
    assert!(half.budget_steps * 58 <= probe::MAX_SAMPLE_STEPS);
    for part in [0, 1, 2] {
        let mut candidate = engine(&matrix, part);
        let error = rejected(candidate.run(&matrix.name, &inputs, 58));
        assert!(error.contains("full logical projection"), "{error}");
        assert!(error.contains("100M step budget"), "{error}");
        let error = rejected(candidate.run(&matrix.name, &inputs, 1));
        assert!(error.contains("invalidated"), "{error}");
    }
}

#[test]
fn stories_dimensions_have_explicit_full_projection_budgets_without_inference() {
    // Dimension-only planning: no GGUF is opened and no complete projection is
    // executed. These numbers describe synthetic shapes, not model admission.
    let expected = [
        (288usize, 288usize, 83_030_400u64),
        (768, 288, 221_414_400),
        (288, 768, 221_408_640),
        (32_000, 288, 9_225_600_000),
    ];
    let mut profiles = Vec::new();
    for (rows, cols, budget) in expected {
        let profile = scheduler::shape_profile(rows, cols).unwrap();
        assert_eq!(profile.budget_steps as u64, budget, "{rows}x{cols}");
        assert_eq!(profile.rows_per_graph, if cols == 288 { 3 } else { 1 });
        assert!(profile.budget_steps >= profile.full_schedule_steps);
        assert!(profile.budget_steps >= profile.split_schedule_steps);
        assert_eq!(
            profile.first_error.is_some(),
            budget > probe::MAX_SAMPLE_STEPS as u64,
            "{rows}x{cols}"
        );
        profiles.push(profile);
    }

    // Reproduce the original fixed 32-row graph's rejection using the actual
    // compiler and unchanged default validator, without allocating its weights.
    let slot_size = 32 * 288 + 8;
    let original = compile_matmul_fragment_checked(
        "original-32x288",
        0,
        2,
        slot_size,
        32,
        288,
        MatmulBounds {
            input: 4.0,
            weight: 4.0,
        },
    )
    .unwrap();
    let mut fragment = original.operation().fragment.clone();
    fragment.ops.push(RpnOp::One);
    let original_error = ValidatedGraph::new(
        BmlGraph {
            fragments: vec![fragment],
            const_pool: original.constants().to_vec(),
            threshold: 32768,
        },
        0,
        3,
        slot_size as usize,
        GraphLimits::default(),
    )
    .err();
    assert_eq!(original_error, Some(GraphError::Limit));

    // This single zero-filled synthetic FFN matrix occupies 1,769,472 bytes.
    // The legacy entry point must reject its unchanged 100k-value limit before
    // compiling kernels; zeros do not grant an exception to the shape quota.
    let synthetic_ffn = Matrix {
        name: "synthetic-ffn-768x288".into(),
        rows: 768,
        cols: 288,
        weights: vec![0.0; 768 * 288],
    };
    let payload_bytes = synthetic_ffn.weights.len() * std::mem::size_of::<f64>();
    assert_eq!(payload_bytes, 1_769_472);
    let legacy_error = rejected(probe::Engine::try_new(&[synthetic_ffn]));
    assert!(
        legacy_error.contains("matrix shape/payload budget"),
        "{legacy_error}"
    );

    println!(
        "{}",
        serde_json::json!({
            "scope": "synthetic dimension-only scheduler planning and legacy admission rejection",
            "profiles": profiles,
            "logical_projection_limit": probe::MAX_SAMPLE_STEPS,
            "original_32x288_graph_error": original_error.unwrap().to_string(),
            "legacy_ffn_admission_error": legacy_error,
            "synthetic_ffn_payload_bytes": payload_bytes,
            "gguf_opened": false,
            "projections_executed": false,
            "trained_model_parity_claim": false,
        })
    );
}
