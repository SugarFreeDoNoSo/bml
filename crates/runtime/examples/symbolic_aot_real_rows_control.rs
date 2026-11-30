//! Offline recipe: real native first-Q input, four authenticated rows, bounded BML comparison.
//! This executable only accepts the pinned Stories15M model. Tests use a labelled fixture.
#[path = "support/aot_dot_memo.rs"]
mod consumer;
use bml_compiler::{
    gguf_compiler::InferenceCompiler,
    symbolic_artifact::{checked_identity, load_directory},
    HashConsedKV,
};
use bml_model_weights::Digest;
use consumer::{Budgets, Consumer, MAX_AUX_BYTES, MAX_LOGICAL_STEPS, WIDTH};
use serde_json::json;
use std::{path::Path, time::Instant};

const STORIES_SHA: &str = "61b50d457809a5194818fd22e6724b456cd7bb9a6264c52c8110684c53f3704a";
const STORIES_BYTES: u64 = 98_357_920;
const TENSOR: &str = "blk.0.attn_q.weight";
const STOP: &str = "BML_DIAGNOSTIC_FOUR_Q_ROWS_CAPTURED_V1";
const CAPTURE_ALLOWANCE: usize = 64 * 1024;

struct Capture {
    activation: Vec<f64>,
    rows: Vec<Vec<f32>>,
    token: u32,
}
fn capture_first_q(model: &InferenceCompiler, token: u32) -> Result<Capture, String> {
    if model.config().n_embd as usize != WIDTH
        || model.config().n_layers == 0
        || model.tensor_dims().get(TENSOR) != Some(&(WIDTH, WIDTH))
    {
        return Err("capture requires a Dot288 first-Q matrix".into());
    }
    // A small explicit cache is only used to verify that capture precedes writes.
    let mut kv = HashConsedKV::try_new(
        model.config().n_layers,
        model.n_kv_heads(),
        model.head_dim(),
        1,
        16 * 1024,
    )?;
    let mut capture = Capture {
        activation: Vec::new(),
        rows: Vec::new(),
        token,
    };
    let mut projections = 0;
    let result = model.forward_cached_with_projection(&[token], &mut kv, &mut |x, name| {
        projections += 1;
        if projections != 1 || name != TENSOR || x.len() != WIDTH {
            return Err("unexpected capture projection order".into());
        }
        capture.activation = x.to_vec();
        model.project_rows(x, name, |input, row| {
            if row.len() != WIDTH
                || capture.rows.len() >= 4
                || input.iter().chain(x).any(|v| !v.is_finite())
                || row.iter().any(|v| !v.is_finite())
            {
                return Err("invalid capture row".into());
            }
            capture.rows.push(row.to_vec());
            if capture.rows.len() == 4 {
                return Err(STOP.into());
            }
            // Exactly the current native projection callback, for three rows
            // only. Partial outputs are discarded when the fourth row aborts.
            Ok(input
                .iter()
                .zip(row)
                .fold(0.0, |sum, (&x, &w)| sum + x * f64::from(w)))
        })
    });
    if !matches!(&result, Err(error) if error == STOP)
        || projections != 1
        || capture.rows.len() != 4
        || kv.current_pos() != 0
        || kv.k_stats().0 != 0
        || kv.v_stats().0 != 0
    {
        return Err(format!(
            "capture did not stop at the required boundary: {:?}",
            result.err()
        ));
    }
    Ok(capture)
}
fn packets(capture: &Capture) -> (Vec<u8>, Vec<u8>, Vec<Vec<f64>>) {
    let activation = capture
        .activation
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let rows = capture
        .rows
        .iter()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let decoded = capture
        .rows
        .iter()
        .map(|r| r.iter().copied().map(f64::from).collect())
        .collect();
    (activation, rows, decoded)
}
fn capture_payload(
    c: &Capture,
    activation: &Vec<u8>,
    row_bytes: &Vec<u8>,
    rows: &[Vec<f64>],
) -> usize {
    // All shapes are fixed before capture. Reserve remaining allowance for
    // headers, JSON (max16KiB), row decode/embedding scratch and the <=16KiB KV.
    c.activation.capacity() * 8
        + c.rows.capacity() * std::mem::size_of::<Vec<f32>>()
        + c.rows.iter().map(|r| r.capacity() * 4).sum::<usize>()
        + activation.capacity()
        + row_bytes.capacity()
        + rows.iter().map(|r| r.capacity() * 8).sum::<usize>()
        + 16 * 1024
        + 16 * 1024
        + 4096
}

fn write_report(output: &Path, report: &serde_json::Value) -> Result<(), String> {
    let encoded = serde_json::to_vec_pretty(report).map_err(|e| e.to_string())?;
    if encoded.len() > 16 * 1024 {
        return Err("report byte budget exceeded".into());
    }
    std::fs::write(output.join("report.json"), encoded).map_err(|e| e.to_string())
}

fn main() -> Result<(), String> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [artifact, source, pin, output] = args.as_slice() else {
        return Err("usage: symbolic_aot_real_rows_control ARTIFACT STORIES_GGUF TRUSTED_MANIFEST_SHA256 NEW_OUTPUT_DIRECTORY; wrap in timeout20s".into());
    };
    let source = Path::new(source);
    if std::fs::metadata(source).map_err(|e| e.to_string())?.len() != STORIES_BYTES {
        return Err("requires the exact 98357920-byte Stories15M F32 source".into());
    }
    let artifact = Path::new(artifact);
    if checked_identity(artifact, Some(source))? != *pin {
        return Err("trusted manifest pin mismatch".into());
    }
    let loaded = load_directory(artifact, Some(source))?;
    if loaded.manifest.source_sha256 != STORIES_SHA {
        return Err("requires the exact Stories15M F32 SHA256".into());
    }
    let token = loaded.compiler.vocab().bos_token_id;
    let capture = capture_first_q(&loaded.compiler, token)?;
    let (activation_bytes, row_bytes, rows) = packets(&capture);
    let extra = capture_payload(&capture, &activation_bytes, &row_bytes, &rows);
    if extra > CAPTURE_ALLOWANCE || activation_bytes.len() != 2304 || row_bytes.len() != 4608 {
        return Err("capture payload exceeds explicit allowance".into());
    }
    drop(loaded);
    let consumer = Consumer::open(
        artifact,
        pin,
        Budgets {
            logical_steps: MAX_LOGICAL_STEPS,
            aux_bytes: MAX_AUX_BYTES - CAPTURE_ALLOWANCE,
        },
    )?;
    let output = Path::new(output);
    std::fs::create_dir(output).map_err(|e| e.to_string())?;
    std::fs::write(output.join("activation.f64le"), &activation_bytes)
        .map_err(|e| e.to_string())?;
    std::fs::write(output.join("rows.f32le"), &row_bytes).map_err(|e| e.to_string())?;
    let mut report = json!({
        "status":"captured_pending_comparison", "model_sha256":STORIES_SHA,"model_bytes":STORIES_BYTES,
        "artifact_identity":consumer.identity(),"dot_program_sha256":consumer.program_digest(),
        "token_ids":[capture.token],"position":0,"tensor":TENSOR,"rows":[0,1,2,3],
        "layout":"GGML [288,288], axis0 contiguous; four decoded F32 rows; f64::from for evaluation",
        "activation_origin":"canonical native embedding + first attention RMSNorm; not a symbolic-forward activation",
        "capture_boundary":{"projection_callbacks":1,"row_callbacks":4,"native_scalar_dots":3,"kv_writes":0,"committed_position":0},
        "activation":{"file":"activation.f64le","bytes":activation_bytes.len(),"sha256":Digest::of(&activation_bytes).to_string()},
        "weights":{"file":"rows.f32le","bytes":row_bytes.len(),"sha256":Digest::of(&row_bytes).to_string()},
        "logical_steps_per_comparison_arm":MAX_LOGICAL_STEPS,
        "capture_payload_allowance_bytes":CAPTURE_ALLOWANCE,"capture_payload_accounted_bytes":extra,
        "scope":"four real rows with frozen native input; no complete Q, logits, tokens or symbolic forward"
    });
    // A killed/rejected run leaves an explicitly pending record, never a pass.
    write_report(output, &report)?;
    let now = Instant::now();
    let baseline = consumer.baseline(&capture.activation, &rows);
    let baseline_seconds = now.elapsed().as_secs_f64();
    let now = Instant::now();
    let candidate = consumer.run(&capture.activation, &rows, true);
    let candidate_seconds = now.elapsed().as_secs_f64();
    report["seconds"] = json!({"canonical_rpn":baseline_seconds,"memo":candidate_seconds,"scope":"single descriptive sample; capture/authentication/serialization excluded"});
    let outcome = match (baseline, candidate) {
        (Ok(a), Ok(b)) => {
            let expected = a.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            let observed = b.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            report["rpn_bits"] = json!(expected);
            report["memo_bits"] = json!(observed);
            report["logical_steps"] = json!(b.stats.logical_steps);
            report["bml_evaluated"] = json!(b.stats.bml_evaluated);
            report["cache_hits"] = json!(b.stats.cache_hits);
            report["auxiliary_payload_bound_bytes"] = json!(b.aux_bytes + CAPTURE_ALLOWANCE);
            report["cache_payload_bytes"] = json!(b.cache_bytes);
            report["nodes_visited"] = json!(b.stats.nodes_visited);
            if expected != observed
                || b.stats.logical_steps != MAX_LOGICAL_STEPS
                || b.aux_bytes + CAPTURE_ALLOWANCE > MAX_AUX_BYTES
            {
                Err("real row parity/resource mismatch".to_owned())
            } else {
                Ok(())
            }
        }
        (a, b) => {
            report["baseline_error"] = json!(a.err());
            report["candidate_error"] = json!(b.err().map(|e|json!({"message":e.message,"row":e.row,"column":e.column,"instruction":e.instruction,"logical_steps":e.stats.logical_steps})));
            Err("row comparison rejected; captured original input and errors preserved".into())
        }
    };
    report["status"] = json!(if outcome.is_ok() {
        "four_rows_bitwise_equal"
    } else {
        "rejected"
    });
    write_report(output, &report)?;
    outcome
}

#[cfg(test)]
#[path = "../tests/support/symbolic_fixture.rs"]
#[allow(dead_code)]
mod fixture;
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn offline_capture_recipe_uses_real_fixture_path_and_stops_before_kv() {
        let file = fixture::fixture_gqa_custom(1, 6, 6, 48, 4, true);
        let model = InferenceCompiler::open_mapped(&file.0).unwrap();
        let capture = capture_first_q(&model, 69).unwrap();
        assert!(capture.activation.iter().any(|v| *v != 0.0));
        let (a, w, decoded) = packets(&capture);
        assert_eq!(a.len(), 2304);
        assert_eq!(w.len(), 4608);
        assert!(capture_payload(&capture, &a, &w, &decoded) <= CAPTURE_ALLOWANCE);
        assert_eq!(Digest::of(&a).to_string().len(), 64);
        for (i, bytes) in a.chunks_exact(8).enumerate() {
            assert_eq!(
                f64::from_le_bytes(bytes.try_into().unwrap()).to_bits(),
                capture.activation[i].to_bits()
            );
        }
        for (i, bytes) in w.chunks_exact(4).enumerate() {
            let value = f32::from_le_bytes(bytes.try_into().unwrap());
            assert_eq!(
                value.to_bits(),
                capture.rows[i / WIDTH][i % WIDTH].to_bits()
            );
            assert_eq!(
                f64::from(value).to_bits(),
                decoded[i / WIDTH][i % WIDTH].to_bits()
            );
        }
        // Test the offline capture-to-consumer path with synthetic provenance,
        // without making the executable accept a substitute for Stories15M.
        let directory = file.0.with_extension("capture-aot");
        bml_compiler::symbolic_artifact::compile_directory_bounded(
            &file.0,
            &directory,
            1,
            bml_compiler::symbolic_bounded::BoundedProfile::default(),
            bml_compiler::symbolic_kernels::KernelLimits::default(),
        )
        .unwrap();
        let identity = checked_identity(&directory, Some(&file.0)).unwrap();
        let consumer = Consumer::open(
            &directory,
            &identity,
            Budgets {
                logical_steps: MAX_LOGICAL_STEPS,
                aux_bytes: MAX_AUX_BYTES - CAPTURE_ALLOWANCE,
            },
        )
        .unwrap();
        let expected = consumer.baseline(&capture.activation, &decoded).unwrap();
        let observed = consumer.run(&capture.activation, &decoded, true).unwrap();
        assert_eq!(
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            observed
                .values
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(observed.stats.logical_steps, MAX_LOGICAL_STEPS);
        assert!(observed.aux_bytes + CAPTURE_ALLOWANCE <= MAX_AUX_BYTES);
        std::fs::remove_dir_all(directory).unwrap();
        assert!(capture_first_q(&model, u32::MAX).is_err());
        let small = fixture::fixture(0.5);
        assert!(capture_first_q(&InferenceCompiler::open_mapped(&small.0).unwrap(), 69).is_err());
    }
}
