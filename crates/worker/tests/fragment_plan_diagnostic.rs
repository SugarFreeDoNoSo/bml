//! Explicit, bounded synthetic dimension control for a diagnostic backend.
//! No GGUF, trained weights, complete head, throughput or full-DAG claim.

#[allow(dead_code)]
#[path = "support/fragment_block_initialization.rs"]
mod blocks;
#[allow(dead_code)]
#[path = "support/fragment_parameterized_plan.rs"]
mod parameterized;
#[allow(dead_code)]
#[path = "support/fragment_compute_probe.rs"]
mod probe;
#[allow(dead_code)]
#[path = "support/fragment_bounded_scheduler.rs"]
mod scheduler;

use sha2::{Digest, Sha256};
use std::{fs::OpenOptions, io::Write, path::PathBuf, time::Instant};

fn source_identity(matrices: &[probe::Matrix]) -> String {
    let mut hash = Sha256::new();
    hash.update(b"synthetic repeated dense row patterns; not a GGUF\0");
    for matrix in matrices {
        hash.update(matrix.name.as_bytes());
        hash.update((matrix.rows as u64).to_le_bytes());
        hash.update((matrix.cols as u64).to_le_bytes());
        for value in &matrix.weights {
            hash.update(value.to_bits().to_le_bytes());
        }
    }
    format!("{:x}", hash.finalize())
}

fn matrices() -> Vec<probe::Matrix> {
    [
        ("synthetic_ffn_gate_up", 768, 288),
        ("synthetic_ffn_down", 288, 768),
        ("synthetic_head_prefix_only", 1024, 288),
    ]
    .into_iter()
    .map(|(name, rows, cols)| probe::Matrix {
        name: name.into(),
        rows,
        cols,
        weights: (0..rows)
            .flat_map(|row| {
                (0..cols).map(move |column| {
                    let sign = if (row % 8 + column) % 2 == 0 {
                        1.0
                    } else {
                        -1.0
                    };
                    sign * (((row % 8) * 7 + column * 5) % 17 + 1) as f64 / 256.0
                })
            })
            .collect(),
    })
    .collect()
}

fn inputs(columns: usize) -> Vec<f64> {
    (0..columns)
        .map(|column| {
            let sign = if column % 3 == 0 { -1.0 } else { 1.0 };
            sign * (column % 7 + 1) as f64 / 64.0
        })
        .collect()
}

fn own_memory_status() -> serde_json::Value {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    serde_json::json!({
        "VmRSS":status.lines().find(|line| line.starts_with("VmRSS:")),
        "VmHWM":status.lines().find(|line| line.starts_with("VmHWM:")),
        "scope":"whole test process, including source, plan, oracle and reports; not backend-only memory"
    })
}

fn save_report(report: &serde_json::Value) {
    let root = PathBuf::from(
        std::env::var_os("BML_PROBE_OUTPUT_DIR").expect("new output directory required"),
    );
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(root.join("parameterized-real-dimensions.json"))
        .expect("fresh report path");
    serde_json::to_writer_pretty(&mut file, report).unwrap();
    file.write_all(b"\n").unwrap();
}

#[test]
#[ignore = "bounded CPU synthetic FFN shapes and cropped head; no model or throughput benchmark"]
fn parameterized_dense_ffn_and_head_prefix_match_original_bml() {
    let before = own_memory_status();
    let started = Instant::now();
    let outcome = std::panic::catch_unwind(|| -> Result<serde_json::Value, String> {
        let matrices = matrices();
        let source = source_identity(&matrices);
        let full_head = parameterized::profile(32000, 288)?;
        assert!(!full_head.plan_admitted);
        assert!(!full_head.reference_graph_admitted);
        let plan = blocks::Plan::from_matrices(&matrices, &source, 8, 0)?;
        let mut receiver =
            blocks::Receiver::new(plan.manifest.clone(), &plan.digest, &source, 8, 0)?;
        for block in plan.blocks {
            receiver.accept_block(block)?;
        }
        let mut engine = parameterized::Engine::from_loaded(receiver.finish()?)?;
        let prepared_stats = engine.stats();
        let mut results = Vec::new();
        for matrix in &matrices {
            let input = inputs(matrix.cols);
            // Eight independently evaluated original BML rows cover every
            // repeated weight pattern. The candidate must still execute and
            // account for all rows; this is not row-cache performance evidence.
            let oracle = scheduler::original_matmul_reference(
                8,
                matrix.cols,
                &input,
                &matrix.weights[..8 * matrix.cols],
            )?;
            let actual = engine.run(&matrix.name, &input, 1)?;
            assert_eq!(actual.output.len(), matrix.rows);
            assert_eq!(actual.macs, matrix.rows * matrix.cols);
            assert_eq!(
                actual.bml_evaluations,
                48 * matrix.cols + 112 * matrix.rows * matrix.cols
            );
            assert_eq!(
                actual.work_budget_reserved,
                parameterized::profile(matrix.rows, matrix.cols)?.run_budget(1)?
            );
            assert_eq!(actual.blocks, matrix.rows.div_ceil(32));
            let mut next_row = 0;
            for progress in &actual.progress {
                assert_eq!(progress.row_start, next_row);
                assert!(
                    progress.row_end > progress.row_start
                        && progress.row_end - progress.row_start <= 32
                );
                assert_eq!(progress.repeat_count, 1);
                assert_eq!(progress.cumulative_macs, progress.row_end * matrix.cols);
                assert_eq!(
                    progress.bml_evaluations,
                    48 * matrix.cols + 112 * progress.cumulative_macs
                );
                next_row = progress.row_end;
            }
            assert_eq!(next_row, matrix.rows);
            for (row, value) in actual.output.iter().enumerate() {
                assert_eq!(
                    value.to_bits(),
                    oracle[row % 8].to_bits(),
                    "{} row {row}",
                    matrix.name
                );
            }
            eprintln!(
                "completed {} rows={} columns={}",
                matrix.name, matrix.rows, matrix.cols
            );
            results.push(serde_json::json!({
                "name":matrix.name,"rows":matrix.rows,"columns":matrix.cols,
                "profile":parameterized::profile(matrix.rows,matrix.cols)?,
                "oracle_row_bits":oracle.iter().map(|v|v.to_bits()).collect::<Vec<_>>(),
                "measurement":actual,"every_output_bit_matches":true,
                "synthetic_row_patterns":8,"full_logical_head":false
            }));
        }
        assert_eq!(engine.bml_evaluations(), 82_639_903);
        assert_eq!(engine.work_budget_reserved(), 82_704_508);
        Ok(
            serde_json::json!({"source_sha256":source,"source_kind":"synthetic matrices, not GGUF",
            "full_head_rejected_profile":full_head,"prepared_stats":prepared_stats,
            "final_stats":engine.stats(),"results":results}),
        )
    })
    .unwrap_or_else(|payload| {
        let error = payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| payload.downcast_ref::<&str>().copied())
            .unwrap_or("non-string panic");
        Err(format!("bounded dimension control failed: {error}"))
    });
    save_report(&serde_json::json!({
        "kind":"opt-in parameterized checked BML diagnostic",
        "result":outcome,"elapsed_ns":started.elapsed().as_nanos(),
        "process_memory_before":before,"process_memory_after":own_memory_status(),
        "trained_model_loaded":false,"full_head_executed":false,
        "full_generation":false,"throughput_claim":false,"full_DAG_8_6_claim":false,
        "legacy_graph_budget_changed":false,"production_changed":false
    }));
    outcome.expect("dimension control failed; preserved report includes failure");
}
