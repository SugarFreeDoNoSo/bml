//! Reproducible sublinear Hash Consing scaling measurement (OpenSpec 2.8).
//!
//! Measures evaluation latency across two dynamic pure-BML structural repetition
//! families (zero constant folding) comparing direct unshared scalar evaluation,
//! unshared RPN, and Hash-Consed RPN. Construction/linearization timing is
//! recorded separately and never hidden.

#[path = "../benches/support/hash_cons_family.rs"]
mod family;

use bml_domain::EvalContext;
use family::{
    binary_logical_bml_ops, binary_oracle, build_binary_program, build_square_program,
    eval_binary_direct_unshared, eval_square_direct_unshared, square_logical_bml_ops,
    square_oracle, BuiltCase,
};
use serde::Serialize;
use std::hint::black_box;
use std::time::Instant;

const SAMPLES: usize = 11;
const TARGET_BATCH_NS: u128 = 12_000_000; // >= 12 ms per sample to avoid timer noise

#[derive(Serialize)]
struct CaseRecord {
    family: &'static str,
    parameter: usize,
    logical_bml_ops: usize,
    variant: &'static str,
    unique_bml_nodes: usize,
    total_dag_nodes: usize,
    rpn_ops: usize,
    const_pool_len: usize,
    build_ns: u64,
    evals_per_sample: usize,
    oracle_x1_bits: u64,
    oracle_x2_bits: u64,
    sample_ns_per_eval: Vec<f64>,
}

fn calibrate_and_measure<F: FnMut(f64) -> f64>(mut eval: F) -> (usize, Vec<f64>) {
    // Warmup
    let mut sink = 0.0f64;
    for i in 0..8usize {
        sink += eval(if i.is_multiple_of(2) { 1.0 } else { 2.0 });
    }
    black_box(sink);

    // Calibrate inner loop count so each timed batch is >= TARGET_BATCH_NS.
    let mut batch = 1usize;
    loop {
        let start = Instant::now();
        let mut acc = 0.0f64;
        for i in 0..batch {
            let x = if i.is_multiple_of(2) { 1.0 } else { 2.0 };
            acc += eval(black_box(x));
        }
        black_box(acc);
        let elapsed = start.elapsed().as_nanos();
        if elapsed >= TARGET_BATCH_NS || batch >= 1_000_000 {
            break;
        }
        let scale = (TARGET_BATCH_NS / elapsed.max(1)).clamp(2, 16) as usize;
        batch = batch.saturating_mul(scale).min(1_000_000);
    }

    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let start = Instant::now();
        let mut acc = 0.0f64;
        for i in 0..batch {
            let x = if i.is_multiple_of(2) { 1.0 } else { 2.0 };
            acc += eval(black_box(x));
        }
        black_box(acc);
        let elapsed = start.elapsed().as_nanos() as f64;
        samples.push(elapsed / batch as f64);
    }
    (batch, samples)
}

fn verify_rpn(case: &BuiltCase, expected_x1: f64, expected_x2: f64) {
    assert!(
        case.program.const_pool.is_empty(),
        "constant folding must not trigger on dynamic input"
    );
    assert_ne!(
        expected_x1.to_bits(),
        expected_x2.to_bits(),
        "distinct dynamic inputs must produce distinct oracle outputs"
    );
    for (x, expected) in [(1.0f64, expected_x1), (2.0f64, expected_x2)] {
        let inputs = [x];
        let ctx = EvalContext::new(&inputs, &case.program.const_pool);
        let actual = case.program.evaluate_with_ctx(&ctx);
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "RPN output mismatch for x={x}: got {actual}, expected {expected}"
        );
    }
}

fn record_rpn(
    family: &'static str,
    parameter: usize,
    variant: &'static str,
    case: &BuiltCase,
    x1: f64,
    x2: f64,
) -> CaseRecord {
    verify_rpn(case, x1, x2);
    let (evals_per_sample, sample_ns_per_eval) = calibrate_and_measure(|x| {
        let inputs = [x];
        let ctx = EvalContext::new(&inputs, black_box(&case.program.const_pool));
        black_box(case.program.evaluate_with_ctx(&ctx))
    });
    CaseRecord {
        family,
        parameter,
        logical_bml_ops: case.logical_bml_ops,
        variant,
        unique_bml_nodes: case.unique_bml_nodes,
        total_dag_nodes: case.total_dag_nodes,
        rpn_ops: case.rpn_ops,
        const_pool_len: case.program.const_pool.len(),
        build_ns: case.build_ns,
        evals_per_sample,
        oracle_x1_bits: x1.to_bits(),
        oracle_x2_bits: x2.to_bits(),
        sample_ns_per_eval,
    }
}

fn main() {
    let mut records = Vec::new();

    for &s in &[4usize, 8, 16, 32, 64, 128] {
        let x1 = square_oracle(s, 1.0);
        let x2 = square_oracle(s, 2.0);
        assert_eq!(eval_square_direct_unshared(s, 1.0).to_bits(), x1.to_bits());
        assert_eq!(eval_square_direct_unshared(s, 2.0).to_bits(), x2.to_bits());

        let cons = build_square_program(s, true);
        let raw = build_square_program(s, false);
        assert_eq!(cons.unique_bml_nodes, 2 * s);
        assert_eq!(raw.unique_bml_nodes, square_logical_bml_ops(s));

        let (direct_batch, direct_samples) =
            calibrate_and_measure(|x| black_box(eval_square_direct_unshared(black_box(s), x)));
        records.push(CaseRecord {
            family: "square_repeated_chain",
            parameter: s,
            logical_bml_ops: square_logical_bml_ops(s),
            variant: "direct_unshared",
            unique_bml_nodes: square_logical_bml_ops(s),
            total_dag_nodes: square_logical_bml_ops(s),
            rpn_ops: 0,
            const_pool_len: 0,
            build_ns: 0,
            evals_per_sample: direct_batch,
            oracle_x1_bits: x1.to_bits(),
            oracle_x2_bits: x2.to_bits(),
            sample_ns_per_eval: direct_samples,
        });
        records.push(record_rpn(
            "square_repeated_chain",
            s,
            "rpn_unshared",
            &raw,
            x1,
            x2,
        ));
        records.push(record_rpn(
            "square_repeated_chain",
            s,
            "rpn_hash_cons",
            &cons,
            x1,
            x2,
        ));
    }

    for &d in &[2usize, 4, 6, 8, 10, 12] {
        let x1 = binary_oracle(d, 1.0);
        let x2 = binary_oracle(d, 2.0);
        assert_eq!(eval_binary_direct_unshared(d, 1.0).to_bits(), x1.to_bits());
        assert_eq!(eval_binary_direct_unshared(d, 2.0).to_bits(), x2.to_bits());

        let cons = build_binary_program(d, true);
        let raw = build_binary_program(d, false);
        assert_eq!(cons.unique_bml_nodes, 3 * d);
        assert_eq!(raw.unique_bml_nodes, binary_logical_bml_ops(d));

        let (direct_batch, direct_samples) =
            calibrate_and_measure(|x| black_box(eval_binary_direct_unshared(black_box(d), x)));
        records.push(CaseRecord {
            family: "binary_repeated_tree",
            parameter: d,
            logical_bml_ops: binary_logical_bml_ops(d),
            variant: "direct_unshared",
            unique_bml_nodes: binary_logical_bml_ops(d),
            total_dag_nodes: binary_logical_bml_ops(d),
            rpn_ops: 0,
            const_pool_len: 0,
            build_ns: 0,
            evals_per_sample: direct_batch,
            oracle_x1_bits: x1.to_bits(),
            oracle_x2_bits: x2.to_bits(),
            sample_ns_per_eval: direct_samples,
        });
        records.push(record_rpn(
            "binary_repeated_tree",
            d,
            "rpn_unshared",
            &raw,
            x1,
            x2,
        ));
        records.push(record_rpn(
            "binary_repeated_tree",
            d,
            "rpn_hash_cons",
            &cons,
            x1,
            x2,
        ));
    }

    println!("{}", serde_json::to_string_pretty(&records).unwrap());
}
