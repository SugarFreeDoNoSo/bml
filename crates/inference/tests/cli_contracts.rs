//! Black-box CLI contracts with a tiny self-contained, quantized GGUF model.
//! The ordinary suite never invokes a Rust build for AOT or external models.

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

static NEXT: AtomicU64 = AtomicU64::new(0);

struct Files(PathBuf);

impl Files {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "bml_cli_{}_{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn source(&self) -> PathBuf {
        let path = self.path("source modelo ñ.gguf");
        std::fs::write(&path, fixture()).unwrap();
        path
    }

    fn command(&self, action: &str, model: &Path) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_bml-model"));
        command
            .arg(action)
            .arg("--model")
            .arg(model)
            .current_dir(&self.0);
        command
    }

    fn run(&self, model: &Path, args: &[&str]) -> Output {
        self.command("run", model).args(args).output().unwrap()
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn json(output: &Output) -> Value {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.stderr.is_empty(),
        "unexpected stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("CLI must emit exactly one JSON document")
}

fn rejected(output: &Output) -> String {
    assert!(
        !output.status.success(),
        "unexpected success: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(
        output.stdout.is_empty(),
        "failed commands must not emit partial JSON"
    );
    let message = String::from_utf8(output.stderr.clone()).unwrap();
    assert!(!message.is_empty());
    assert!(!message.contains("panicked"), "{message}");
    message
}

fn without_times(mut value: Value) -> Value {
    value.as_object_mut().unwrap().remove("prefill_ms");
    value.as_object_mut().unwrap().remove("decode_ms");
    value
}

#[path = "support/gguf_fixture.rs"]
mod gguf_fixture;
use gguf_fixture::{fixture, string};

#[test]
fn gguf_export_inspection_and_execution_preserve_the_same_model() {
    let files = Files::new();
    let source = files.source();
    let destination = files.path("normalized modelo ñ.bmlres");
    let manifest = json(
        &files
            .command("export", &source)
            .arg("--output")
            .arg(&destination)
            .output()
            .unwrap(),
    );
    assert!(destination.is_file());
    assert_eq!(manifest["config"]["embedding_length"], 32);
    assert_eq!(manifest["config"]["vocab_size"], 260);
    let original = json(&files.command("inspect", &source).output().unwrap());
    let normalized = json(&files.command("inspect", &destination).output().unwrap());
    assert_eq!(original, normalized);
    assert_eq!(original["config"]["head_count"], 4);
    assert_eq!(original["config"]["head_count_kv"], 2);
    assert!(original["plan"].as_array().unwrap().len() > 10);
    let args = [
        "--tokens",
        "1,3,69",
        "--context",
        "8",
        "--predict",
        "2",
        "--logits",
    ];
    let direct = without_times(json(&files.run(&source, &args)));
    let exported = without_times(json(&files.run(&destination, &args)));
    assert_eq!(direct, exported);
    assert_eq!(direct["prompt_tokens"], serde_json::json!([1, 3, 69]));
    assert_eq!(direct["tokens"], serde_json::json!([0, 0]));
    assert_eq!(direct["context"], 8);
    assert_eq!(direct["kv_bytes"], 1024);
    let logits = direct["logits"].as_array().unwrap();
    assert_eq!(logits.len(), 3);
    // Each token has sixteen -3 and sixteen +2 embedding components.
    // Zero projections preserve the residual; final RMSNorm and tied logits
    // therefore equal 208 / sqrt(208/32 + epsilon) for every vocabulary row.
    let expected = 208.0_f64 / (6.5_f64 + 1e-5).sqrt();
    for row in logits {
        let values = row.as_array().unwrap();
        assert_eq!(values.len(), 260);
        for value in values {
            assert!((value.as_f64().unwrap() - expected).abs() < 1e-4);
        }
    }
}

#[test]
fn prompt_and_explicit_ids_are_equivalent_and_predict_zero_is_supported() {
    let files = Files::new();
    let source = files.source();
    let prompted = without_times(json(
        &files.run(&source, &["--prompt", "A", "--predict", "0", "--logits"]),
    ));
    let explicit = without_times(json(&files.run(
        &source,
        &["--tokens", "1,3,69", "--predict", "0", "--logits"],
    )));
    assert_eq!(prompted, explicit);
    assert_eq!(prompted["tokens"], serde_json::json!([]));
    assert_eq!(prompted["logits"].as_array().unwrap().len(), 1);
    assert_eq!(prompted["text"], "");
    let without = json(&files.run(&source, &["--tokens", "259", "--predict", "0"]));
    assert!(without.get("logits").is_none());
    assert_eq!(without["prompt_tokens"], serde_json::json!([259]));
    let unicode = json(&files.run(&source, &["--prompt", "é", "--predict", "0"]));
    assert_eq!(
        unicode["prompt_tokens"],
        serde_json::json!([1, 3, 199, 173])
    );
}

#[test]
fn native_projection_selection_reports_scalar_without_changing_f32_results() {
    let files = Files::new();
    let source = files.path("f32-control.gguf");
    std::fs::write(&source, gguf_fixture::fixture_with_encoding(true)).unwrap();
    let args = [
        "--tokens",
        "1,3,69",
        "--context",
        "8",
        "--predict",
        "2",
        "--logits",
    ];
    let original = without_times(json(&files.run(&source, &args)));
    assert!(original.get("projection_backend").is_none());
    // The F32 and existing Q4 fixtures encode identical exact weights.
    assert_eq!(
        original,
        without_times(json(&files.run(&files.source(), &args)))
    );
    let normalized = files.path("f32-control.bmlres");
    json(
        &files
            .command("export", &source)
            .arg("--output")
            .arg(&normalized)
            .output()
            .unwrap(),
    );
    let mut choices = vec!["auto", "scalar"];
    if bml_inference::model::F32ProjectionBackend::Avx.available() {
        choices.push("avx");
    }
    for model in [&source, &normalized] {
        for &requested in &choices {
            let mut selected_args = args.to_vec();
            selected_args.extend(["--projection-backend", requested]);
            let mut selected = without_times(json(&files.run(model, &selected_args)));
            let info = selected
                .as_object_mut()
                .unwrap()
                .remove("projection_backend")
                .unwrap();
            assert_eq!(info["requested"], requested);
            assert_eq!(
                info["selected"],
                if requested == "avx" { "avx" } else { "scalar" }
            );
            assert!(info["implemented"]
                .as_array()
                .unwrap()
                .contains(&serde_json::json!("scalar")));
            assert_eq!(
                info["work"]["avx_vector_groups"],
                if requested == "avx" { 445 } else { 0 }
            );
            assert_eq!(info["work"]["scalar_tail_rows"], 0);
            assert_eq!(info["work"]["non_f32_fallback_calls"], 0);
            assert_eq!(info["instruction_evidence"], "not-inspected");
            assert_eq!(info["arithmetic"], "f32-inputs-f64-ordered-sum-f32-output");
            assert!(info["cpu_os_avx"].is_boolean());
            assert!(info["cpu_os_avx2"].is_boolean());
            assert_eq!(selected, original); // All logits, IDs, context and KV bytes.
            let bits = |value: &Value| -> Vec<u32> {
                let logits: Vec<Vec<f32>> =
                    serde_json::from_value(value["logits"].clone()).unwrap();
                logits.into_iter().flatten().map(f32::to_bits).collect()
            };
            assert_eq!(bits(&selected), bits(&original));
        }
    }
}

#[test]
fn native_projection_missing_or_invalid_variants_fail_without_partial_json() {
    let files = Files::new();
    let source = files.source();
    let message = rejected(&files.run(&source, &["--tokens", "1", "--projection-backend", "avx2"]));
    assert!(
        message.contains("backend avx2 is not implemented"),
        "{message}"
    );
    if !bml_inference::model::F32ProjectionBackend::Avx.available() {
        assert!(
            rejected(&files.run(&source, &["--tokens", "1", "--projection-backend", "avx"]))
                .contains("unavailable")
        );
    }
    for args in [
        vec!["--tokens", "1", "--projection-backend", "fma"],
        vec!["--tokens", "1", "--projection-backend", "SCALAR"],
        vec!["--tokens", "1", "--projection-backend"],
        vec![
            "--tokens",
            "1",
            "--projection-backend",
            "auto",
            "--projection-backend",
            "scalar",
        ],
    ] {
        rejected(&files.run(&source, &args));
    }
    rejected(
        &files
            .command("inspect", &source)
            .args(["--projection-backend", "scalar"])
            .output()
            .unwrap(),
    );
}

#[test]
fn native_projection_cli_preserves_signed_zero_cancellation_and_cast_oracles() {
    let files = Files::new();
    let source = files.path("projection-oracle.gguf");
    let a = 2.0f32.powi(54);
    let b = 2.0f32.powi(24);
    let half = 2.0f32.powi(-24);
    let rows = [
        vec![-0.0; 32],
        vec![a, 1.0, -a],
        vec![a, -a, 1.0],
        vec![b, 1.0, -b],
        vec![1.0, half],
        vec![1.0, 3.0 * half],
        vec![1.0, half, 2.0f32.powi(-50)],
        vec![f32::from_bits(1)],
        vec![-1.0, -half],
        vec![1.0, half, 2.0f32.powi(-53)],
    ];
    std::fs::write(
        &source,
        gguf_fixture::fixture_with_encoding_and_head(true, Some(&rows)),
    )
    .unwrap();
    // Zero FFNs preserve unit embeddings. Final RMS sqrt(1+3)=2 and learned
    // norm weight2 yield exact unit input: these are independent head oracles.
    let expected = [
        0x80000000, 0, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800002, 0x3f800001, 1, 0xbf800000,
        0x3f800000,
    ];
    let mut selections = vec![None, Some("auto"), Some("scalar")];
    if bml_inference::model::F32ProjectionBackend::Avx.available() {
        selections.push(Some("avx"));
    }
    for selection in selections {
        let mut args = vec![
            "--tokens",
            "1,3",
            "--context",
            "4",
            "--predict",
            "1",
            "--logits",
        ];
        if let Some(backend) = selection {
            args.extend(["--projection-backend", backend]);
        }
        let output = json(&files.run(&source, &args));
        if selection == Some("avx") {
            assert_eq!(
                output["projection_backend"]["work"]["avx_vector_groups"],
                267
            );
        }
        assert_eq!(output["tokens"], serde_json::json!([5]));
        let logits: Vec<Vec<f32>> = serde_json::from_value(output["logits"].clone()).unwrap();
        assert_eq!(logits.len(), 2); // Prefill and one decode, not a benchmark.
        for step in logits {
            assert_eq!(step.len(), 260);
            assert_eq!(
                step[..expected.len()]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                expected
            );
            assert!(step[expected.len()..].iter().all(|v| v.to_bits() == 0));
        }
    }
}

#[test]
fn cli_head_pack_bytes_enforces_eligibility_budget_and_bit_parity() {
    let files = Files::new();
    let f32_source = files.path("f32-pack.gguf");
    std::fs::write(&f32_source, gguf_fixture::fixture_with_encoding(true)).unwrap();
    let q4_source = files.source();
    let required_bytes = 260 * 32 * 4;
    let required_text = required_bytes.to_string();
    let short_text = (required_bytes - 1).to_string();

    // Packing without explicit AVX is always rejected before evaluation.
    for extra in [
        vec!["--head-pack-bytes", required_text.as_str()],
        vec![
            "--projection-backend",
            "scalar",
            "--head-pack-bytes",
            required_text.as_str(),
        ],
        vec![
            "--projection-backend",
            "auto",
            "--head-pack-bytes",
            required_text.as_str(),
        ],
    ] {
        let mut args = vec!["--tokens", "1", "--predict", "0"];
        args.extend(extra);
        let msg = rejected(&files.run(&f32_source, &args));
        assert!(msg.contains("AVX"), "{msg}");
    }

    if !bml_inference::model::F32ProjectionBackend::Avx.available() {
        let msg = rejected(&files.run(
            &f32_source,
            &[
                "--tokens",
                "1",
                "--predict",
                "0",
                "--projection-backend",
                "avx",
                "--head-pack-bytes",
                &required_text,
            ],
        ));
        assert!(msg.contains("unavailable"), "{msg}");
        return;
    }

    // Quantized head and one-byte-short budget must fail cleanly before execution.
    let q_msg = rejected(&files.run(
        &q4_source,
        &[
            "--tokens",
            "1",
            "--predict",
            "0",
            "--projection-backend",
            "avx",
            "--head-pack-bytes",
            &required_text,
        ],
    ));
    assert!(q_msg.contains("F32"), "{q_msg}");
    let short_msg = rejected(&files.run(
        &f32_source,
        &[
            "--tokens",
            "1",
            "--predict",
            "0",
            "--projection-backend",
            "avx",
            "--head-pack-bytes",
            &short_text,
        ],
    ));
    assert!(short_msg.contains("budget"), "{short_msg}");

    let base_args = [
        "--tokens",
        "1,3,69",
        "--context",
        "8",
        "--predict",
        "2",
        "--logits",
    ];
    let baseline = without_times(json(&files.run(&f32_source, &base_args)));
    let mut packed_args = base_args.to_vec();
    packed_args.extend([
        "--projection-backend",
        "avx",
        "--head-pack-bytes",
        &required_text,
    ]);
    let mut packed = without_times(json(&files.run(&f32_source, &packed_args)));
    let head_layout = packed
        .as_object_mut()
        .unwrap()
        .remove("head_layout")
        .unwrap();
    let backend = packed
        .as_object_mut()
        .unwrap()
        .remove("projection_backend")
        .unwrap();
    assert_eq!(head_layout["selected"], "packed-four-rows");
    assert_eq!(head_layout["budget_bytes"], required_bytes);
    assert_eq!(head_layout["allocated_bytes"], required_bytes);
    assert!(head_layout["preparation_ms"].as_f64().unwrap() >= 0.0);
    assert_eq!(backend["selected"], "avx");
    assert_eq!(backend["work"]["avx_vector_groups"], 445);
    assert_eq!(packed, baseline);
    let bits = |value: &Value| -> Vec<u32> {
        let logits: Vec<Vec<f32>> = serde_json::from_value(value["logits"].clone()).unwrap();
        logits.into_iter().flatten().map(f32::to_bits).collect()
    };
    assert_eq!(bits(&packed), bits(&baseline));
}

#[test]
fn avx_selection_reports_quantized_fallback_without_claiming_vector_work() {
    if !bml_inference::model::F32ProjectionBackend::Avx.available() {
        return;
    }
    let files = Files::new();
    let source = files.source();
    let args = [
        "--tokens",
        "1",
        "--context",
        "3",
        "--predict",
        "1",
        "--logits",
    ];
    let reference = without_times(json(&files.run(&source, &args)));
    let mut selected_args = args.to_vec();
    selected_args.extend(["--projection-backend", "avx"]);
    let mut selected = without_times(json(&files.run(&source, &selected_args)));
    let report = selected
        .as_object_mut()
        .unwrap()
        .remove("projection_backend")
        .unwrap();
    assert_eq!(report["selected"], "avx");
    assert_eq!(report["work"]["avx_vector_groups"], 0);
    assert_eq!(report["work"]["scalar_tail_rows"], 0);
    assert_eq!(report["work"]["non_f32_fallback_calls"], 8);
    assert_eq!(selected, reference);
}

#[test]
fn malformed_and_repeated_arguments_are_errors_without_partial_output() {
    let files = Files::new();
    let source = files.source();
    let invalid = vec![
        vec!["--tokens", "1", "--predict", "0", "--logits", "--logits"],
        vec![
            "--tokens",
            "1",
            "--predict",
            "0",
            "--logits",
            "--logits",
            "ignored",
        ],
        vec!["--tokens", "1", "--predict", "0", "--predict", "0"],
        vec!["--tokens", "1", "--predict", "0", "--model", "ignored"],
        vec!["--tokens", "1", "--predict", "0", "--logits", "true"],
        vec!["--tokens", "1", "--prompt", "A", "--predict", "0"],
        vec!["--tokens", "1", "--predict", "0", "--unknown", "value"],
        vec!["--tokens", "1", "--predict"],
        vec!["--tokens"],
        vec!["--predict", "0"],
        vec!["--tokens", "1", "--predict", "-1"],
        vec!["--tokens", "1", "--predict", "0", "--context", "NaN"],
        vec!["--tokens", "1", "--predict", "0", "--context", "-1"],
    ];
    for args in invalid {
        rejected(&files.run(&source, &args));
    }
    rejected(
        &files
            .command("inspect", &source)
            .arg("--logits")
            .output()
            .unwrap(),
    );
    rejected(&files.command("unknown-command", &source).output().unwrap());
    rejected(
        &Command::new(env!("CARGO_BIN_EXE_bml-model"))
            .arg("inspect")
            .output()
            .unwrap(),
    );
}

#[test]
fn invalid_token_lists_and_context_boundaries_fail_before_generation() {
    let files = Files::new();
    let source = files.source();
    for tokens in [
        "",
        "-1",
        "4294967296",
        "260",
        "1,260",
        "1,",
        ",1",
        "1,,2",
        "NaN",
        "1, 3",
    ] {
        rejected(&files.run(&source, &["--tokens", tokens, "--predict", "0"]));
    }
    for (tokens, predict, context) in [
        ("1", "0", "0"),
        ("1", "0", "9"),
        ("1,3", "0", "1"),
        ("1", "8", "8"),
        ("1", "18446744073709551615", "8"),
        ("1", "0", "18446744073709551615"),
    ] {
        rejected(&files.run(
            &source,
            &[
                "--tokens",
                tokens,
                "--predict",
                predict,
                "--context",
                context,
            ],
        ));
    }
    let boundary = json(&files.run(
        &source,
        &["--tokens", "1", "--predict", "1", "--context", "2"],
    ));
    assert_eq!(boundary["tokens"].as_array().unwrap().len(), 1);
}

#[test]
fn export_and_compile_never_overwrite_an_existing_output() {
    let files = Files::new();
    let source = files.source();
    let destination = files.path("existing file");
    let sentinel = b"an existing unrelated file must remain intact";
    std::fs::write(&destination, sentinel).unwrap();
    for command in ["export", "compile"] {
        let output = files
            .command(command, &source)
            .arg("--output")
            .arg(&destination)
            .output()
            .unwrap();
        rejected(&output);
        assert_eq!(std::fs::read(&destination).unwrap(), sentinel);
    }
    let source_before = std::fs::read(&source).unwrap();
    rejected(
        &files
            .command("export", &source)
            .arg("--output")
            .arg(&source)
            .output()
            .unwrap(),
    );
    assert_eq!(std::fs::read(&source).unwrap(), source_before);
}

#[test]
fn fragment_scope_admission_is_explicit_and_never_stages_invalid_models() {
    let files = Files::new();
    let source = files.source();
    let destination = files.path("fragment-output");
    let target = files.path("fragment-build-cache");
    let run = |scope: &[&str]| {
        files
            .command("compile-fragments", &source)
            .arg("--output")
            .arg(&destination)
            .arg("--target")
            .arg(&target)
            .args(scope)
            .output()
            .unwrap()
    };
    // This existing fixture has a quantized tied output head. Both accepted
    // scopes must retain the F32 restriction and reject before cargo or files.
    let expected = if cfg!(all(
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu"
    )) {
        "F32"
    } else {
        "Linux x86_64 GNU"
    };
    let default_message = rejected(&run(&[]));
    assert!(default_message.contains(expected), "{default_message}");
    assert_eq!(rejected(&run(&["--scope", "head"])), default_message);
    let extended_message = rejected(&run(&["--scope", "head-ffn-down"]));
    assert!(extended_message.contains(expected), "{extended_message}");
    for scope in ["", "ffn-down", "Head", "head-ffn-up", "all"] {
        let message = rejected(&run(&["--scope", scope]));
        assert!(message.contains("scope"), "{scope:?}: {message}");
        assert!(!destination.exists());
        assert!(!target.exists());
    }
    rejected(&run(&["--scope"]));
    rejected(&run(&["--scope", "head", "--scope", "head-ffn-down"]));
    assert!(!destination.exists());
    assert!(!target.exists());
}

#[test]
fn invalid_models_leave_no_output_artifact_or_success_json() {
    let files = Files::new();
    for (index, contents) in [
        Vec::new(),
        b"GGUF".to_vec(),
        b"not a model".to_vec(),
        fixture()[..100].to_vec(),
        unsupported_architecture_fixture(),
        corrupt_head_count_fixture(),
    ]
    .into_iter()
    .enumerate()
    {
        let source = files.path(&format!("invalid-{index}.gguf"));
        std::fs::write(&source, contents).unwrap();
        for command in ["export", "compile"] {
            let destination = files.path(&format!("must-not-exist-{index}-{command}"));
            rejected(
                &files
                    .command(command, &source)
                    .arg("--output")
                    .arg(&destination)
                    .output()
                    .unwrap(),
            );
            assert!(!destination.exists());
        }
        rejected(&files.command("inspect", &source).output().unwrap());
        rejected(&files.run(&source, &["--tokens", "1", "--predict", "0"]));
    }
}

fn unsupported_architecture_fixture() -> Vec<u8> {
    let mut bytes = fixture();
    let encoded = string("llama");
    let start = bytes
        .windows(encoded.len())
        .position(|window| window == encoded)
        .unwrap();
    bytes[start + 8..start + encoded.len()].copy_from_slice(b"gemma");
    bytes
}

fn replace_u32_metadata(bytes: &mut [u8], name: &str, old: u32, new: u32) {
    let mut encoded = string(name);
    encoded.extend(4_u32.to_le_bytes());
    encoded.extend(old.to_le_bytes());
    let start = bytes
        .windows(encoded.len())
        .position(|window| window == encoded)
        .unwrap();
    bytes[start + encoded.len() - 4..start + encoded.len()].copy_from_slice(&new.to_le_bytes());
}

fn corrupt_head_count_fixture() -> Vec<u8> {
    let mut bytes = fixture();
    replace_u32_metadata(&mut bytes, "llama.attention.head_count", 4, 0);
    bytes
}

#[test]
fn diagnostic_logit_budget_is_checked_before_expensive_generation() {
    let files = Files::new();
    let source = files.path("large-context.gguf");
    let mut bytes = fixture();
    replace_u32_metadata(&mut bytes, "llama.context_length", 8, 70_000);
    std::fs::write(&source, bytes).unwrap();
    // 65,537 x 260 x 4 bytes exceeds the 64 MiB diagnostic limit while the
    // tiny model's KV allocation still fits the ordinary session budget.
    let mut child = files
        .command("run", &source)
        .args([
            "--tokens",
            "1",
            "--predict",
            "65536",
            "--context",
            "70000",
            "--logits",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let start = Instant::now();
    loop {
        if child.try_wait().unwrap().is_some() {
            let output = child.wait_with_output().unwrap();
            let error = rejected(&output);
            assert!(
                error.contains("logits") || error.contains("diagnostic"),
                "{error}"
            );
            break;
        }
        if start.elapsed() > Duration::from_secs(4) {
            child.kill().unwrap();
            child.wait().unwrap();
            panic!("CLI began generating instead of rejecting oversized diagnostic output");
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[cfg(unix)]
#[test]
fn non_utf8_arguments_are_rejected_without_panicking() {
    use std::os::unix::ffi::OsStringExt;
    let invalid = std::ffi::OsString::from_vec(vec![0xff]);
    let output = Command::new(env!("CARGO_BIN_EXE_bml-model"))
        .args(["inspect", "--model"])
        .arg(invalid)
        .output()
        .unwrap();
    rejected(&output);
}

#[cfg(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
mod native_orchestration {
    use super::*;
    use bml_inference::resources::Artifact;
    use sha2::{Digest, Sha256};
    use std::os::unix::fs::PermissionsExt;

    // This subprocess substitutes the Cargo protocol only. It copies this
    // already-built test ELF; native lowering itself has a separate real gate.
    const STUB: &str = r#"#!/usr/bin/env python3
import json, os, pathlib, shutil, sys
phase = sys.argv[1]
manifest = pathlib.Path(sys.argv[sys.argv.index('--manifest-path') + 1])
name = json.loads(next(line.split('=', 1)[1].strip() for line in manifest.read_text().splitlines() if line.startswith('name = ')))
target = pathlib.Path(os.environ['CARGO_TARGET_DIR']) / 'release' / name
record = {'arguments': sys.argv[1:], 'manifest': str(manifest), 'launcher': str(target), 'rustflags': os.environ.get('RUSTFLAGS'), 'encoded_rustflags': os.environ.get('CARGO_ENCODED_RUSTFLAGS')}
with open(os.environ['BML_STUB_RECORD'], 'a') as output:
    output.write(json.dumps(record) + '\n')
assert phase in ('metadata', 'build')
if os.environ.get('BML_STUB_FAIL') == phase:
    sys.exit(17)
if phase == 'build' and os.environ.get('BML_STUB_FAIL') != 'missing-launcher':
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(os.environ['BML_STUB_LAUNCHER'], target)
"#;

    struct CompilerStub {
        executable: PathBuf,
        record: PathBuf,
    }

    impl CompilerStub {
        fn new(files: &Files) -> Self {
            let executable = files.path("cargo protocol stub.py");
            std::fs::write(&executable, STUB).unwrap();
            std::fs::set_permissions(&executable, std::fs::Permissions::from_mode(0o700)).unwrap();
            Self {
                executable,
                record: files.path("cargo-invocations.jsonl"),
            }
        }

        fn command(&self, files: &Files, source: &Path, output: &Path) -> Command {
            let mut command = files.command("compile", source);
            command
                .arg("--output")
                .arg(output)
                .env("CARGO", &self.executable)
                .env("BML_STUB_RECORD", &self.record)
                .env("BML_STUB_LAUNCHER", std::env::current_exe().unwrap());
            command
        }

        fn records(&self) -> Vec<Value> {
            std::fs::read_to_string(&self.record)
                .unwrap_or_default()
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect()
        }
    }

    impl Drop for CompilerStub {
        fn drop(&mut self) {
            // Generated build names are unique; remove only paths recorded by
            // this test's subprocess, including when an assertion fails.
            for record in self.records() {
                if let Some(launcher) = record["launcher"].as_str() {
                    let _ = std::fs::remove_file(launcher);
                }
                if let Some(manifest) = record["manifest"].as_str() {
                    if let Some(build) = Path::new(manifest).parent() {
                        let _ = std::fs::remove_dir_all(build);
                    }
                }
            }
        }
    }

    fn hash_file(path: &Path) -> String {
        format!("{:x}", Sha256::digest(std::fs::read(path).unwrap()))
    }

    #[test]
    fn native_build_orchestration_binds_source_resources_lock_and_target() {
        let files = Files::new();
        let source = files.source();
        let output = files.path("compiled model");
        let stub = CompilerStub::new(&files);
        let report = json(&stub.command(&files, &source, &output).output().unwrap());
        let records = stub.records();
        assert_eq!(records.len(), 2);
        let manifest_path = records[0]["manifest"].as_str().unwrap();
        assert_eq!(
            records[0]["arguments"],
            serde_json::json!([
                "metadata",
                "--offline",
                "--format-version",
                "1",
                "--manifest-path",
                manifest_path
            ])
        );
        assert_eq!(
            records[1]["arguments"],
            serde_json::json!([
                "build",
                "--release",
                "--locked",
                "--offline",
                "--manifest-path",
                manifest_path
            ])
        );
        for invocation in &records {
            assert_eq!(invocation["rustflags"], "");
            assert_eq!(invocation["encoded_rustflags"], "-Ctarget-cpu=x86-64");
        }
        assert_eq!(report["output"], output.to_str().unwrap());
        assert_eq!(report["sha256"], hash_file(&output));
        assert_eq!(report["source_sha256"], hash_file(&source));
        assert_eq!(report["bytes"], std::fs::metadata(&output).unwrap().len());
        assert_eq!(report["target"], "x86_64-unknown-linux-gnu");
        assert_eq!(report["cpu"], "x86-64");
        assert_eq!(
            report["build_flags"],
            serde_json::json!(["--release", "--locked", "--offline", "-Ctarget-cpu=x86-64"])
        );
        assert!(report["rustc_version"]
            .as_str()
            .unwrap()
            .starts_with("rustc "));
        assert!(report["elapsed_ms"].as_f64().unwrap() > 0.0);
        let build = Path::new(manifest_path).parent().unwrap();
        assert_eq!(report["build_directory"], build.to_str().unwrap());
        assert_eq!(
            report["generated_source_sha256"],
            hash_file(&build.join("src/main.rs"))
        );
        let workspace = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        assert_eq!(
            report["generated_lock_sha256"],
            hash_file(&workspace.join("Cargo.lock"))
        );
        assert_eq!(
            std::fs::read(build.join("rust-toolchain.toml")).unwrap(),
            std::fs::read(workspace.join("rust-toolchain.toml")).unwrap()
        );
        let artifact = Artifact::open(&output).unwrap();
        let model = artifact.model().unwrap();
        assert_eq!(model.config().block_count, 1);
        assert_eq!(model.config().head_count_kv, 2);
        let generated = std::fs::read_to_string(build.join("src/main.rs")).unwrap();
        assert!(generated.contains(&format!("{:?}", artifact.resource_sha256())));
        assert!(generated.contains("session.begin_token(token)?"));
        assert!(generated.contains("let step = step.layer(0)?;"));
        assert!(!generated.contains("step.layer(1)"));
        assert!(generated.contains("step.finish()"));
        for operation in model.plan() {
            assert!(generated.contains(&format!("Operation::{operation:?}")));
        }
        let expected = 208.0_f64 / (6.5_f64 + 1e-5).sqrt();
        for logit in model.session(2).unwrap().decode(69).unwrap() {
            assert!((f64::from(logit) - expected).abs() < 1e-4);
        }
    }

    #[test]
    fn failed_compiler_phases_and_missing_launcher_leave_no_output() {
        for failure in ["metadata", "build", "missing-launcher"] {
            let files = Files::new();
            let source = files.source();
            let output = files.path("never-created");
            let stub = CompilerStub::new(&files);
            let result = stub
                .command(&files, &source, &output)
                .env("BML_STUB_FAIL", failure)
                .output()
                .unwrap();
            let message = rejected(&result);
            assert!(!output.exists());
            if failure != "missing-launcher" {
                assert!(message.contains("native compilation failed"));
            }
            assert_eq!(
                stub.records().len(),
                if failure == "metadata" { 1 } else { 2 }
            );
        }
    }
}

#[test]
fn layer_worker_process_serves_real_causal_logits_and_exits_cleanly() {
    use bml_gguf::GgufReader;
    use bml_inference::model::Model;
    use bml_inference::remote::{LayerClient, RemoteLimits};
    use std::io::BufRead;
    struct Worker(std::process::Child);
    impl Drop for Worker {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let files = Files::new();
    let path = files.source();
    let reader = GgufReader::open(&path).unwrap();
    let model = Model::from_gguf(&reader).unwrap();
    // The framing quota is inclusive. This configures the largest permitted
    // limit while the actual handshake and hidden states remain tiny.
    let maximum_frame_bytes = u32::MAX.to_string();
    let mut worker = Worker(
        Command::new(env!("CARGO_BIN_EXE_bml-layer-worker"))
            .args([
                "--model",
                path.to_str().unwrap(),
                "--layers",
                "0:1",
                "--listen",
                "127.0.0.1:0",
                "--once",
                "--max-sessions",
                "1",
                "--context",
                "4",
                "--frame-bytes",
                maximum_frame_bytes.as_str(),
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let stdout = worker.0.stdout.take().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let output = std::thread::spawn(move || {
        let mut line = String::new();
        std::io::BufReader::new(stdout)
            .read_line(&mut line)
            .unwrap();
        let _ = tx.send(line);
    });
    let ready: Value =
        serde_json::from_str(&rx.recv_timeout(Duration::from_secs(10)).unwrap()).unwrap();
    let address = ready["listening"].as_str().unwrap();
    assert_eq!(ready["protocol"], 2);
    let mut remote =
        LayerClient::connect(address, 4, model.fingerprint(), RemoteLimits::default()).unwrap();
    let mut local = model.session(4).unwrap();
    for (position, token) in [1, 4, 5].into_iter().enumerate() {
        let hidden = remote
            .forward(position, &model.embed_token(token).unwrap())
            .unwrap();
        assert_eq!(
            model.final_logits(&hidden).unwrap(),
            local.decode(token).unwrap()
        );
    }
    remote.close().unwrap();
    let start = Instant::now();
    loop {
        if let Some(status) = worker.0.try_wait().unwrap() {
            assert!(status.success());
            break;
        }
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "worker did not exit after --once"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    output.join().unwrap();
}

fn run_worker_expecting_exit(command: &mut Command, timeout: Duration) -> std::process::Output {
    use std::io::Read;
    let mut child = command
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut out = child.stdout.take().unwrap();
    let mut err = child.stderr.take().unwrap();
    let stdout_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = out.read_to_end(&mut buf);
        buf
    });
    let stderr_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = err.read_to_end(&mut buf);
        buf
    });
    let deadline = Instant::now() + timeout;
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            let stdout = stdout_thread.join().unwrap_or_default();
            let stderr = stderr_thread.join().unwrap_or_default();
            panic!(
                "bml-layer-worker did not exit within {:?}; stdout={}; stderr={}",
                timeout,
                String::from_utf8_lossy(&stdout),
                String::from_utf8_lossy(&stderr),
            );
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    std::process::Output {
        status,
        stdout: stdout_thread.join().unwrap(),
        stderr: stderr_thread.join().unwrap(),
    }
}

#[test]
fn layer_worker_cli_rejects_missing_and_invalid_limits() {
    let mut help_cmd = Command::new(env!("CARGO_BIN_EXE_bml-layer-worker"));
    help_cmd.arg("--help");
    let help = run_worker_expecting_exit(&mut help_cmd, Duration::from_secs(10));
    assert!(help.status.success());
    assert!(String::from_utf8(help.stdout).unwrap().contains("--layers"));
    let files = Files::new();
    let model = files.source();
    for extra in [
        vec![],
        vec!["--layers", "0:0"],
        vec!["--layers", "0:2"],
        vec!["--layers", "0:1", "--max-sessions", "0"],
        vec!["--layers", "0:1", "--timeout-ms", "0"],
    ] {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_bml-layer-worker"));
        cmd.arg("--model")
            .arg(&model)
            .args(["--listen", "127.0.0.1:0", "--once"])
            .args(extra);
        let result = run_worker_expecting_exit(&mut cmd, Duration::from_secs(10));
        assert!(!result.status.success());
    }
}

#[test]
fn native_f32_kv_and_logits_parity_matches_scalar_avx_and_packed_bits() {
    use bml_gguf::GgufReader;
    use bml_inference::model::{F32ProjectionBackend, Model};

    let files = Files::new();
    let f32_source = files.path("f32-kv-parity.gguf");
    std::fs::write(&f32_source, gguf_fixture::fixture_with_encoding(true)).unwrap();
    let reader = GgufReader::open(&f32_source).unwrap();

    let run_variant = |backend: F32ProjectionBackend, pack: bool| {
        let mut model = Model::from_gguf(&reader).unwrap();
        model.set_projection_backend(backend).unwrap();
        if pack {
            let head_bytes = model.output_tensor().data.len();
            assert_eq!(model.prepare_head(head_bytes).unwrap(), head_bytes);
        } else {
            model.clear_head_layout();
        }
        let mut session = model.session(8).unwrap();
        assert_eq!(session.kv_layer(0), Some((&[][..], &[][..])));
        assert_eq!(session.kv_layer(model.config().block_count), None);
        let mut logits = vec![session.prefill(&[1, 3, 69]).unwrap()];
        for _ in 0..2 {
            let last = logits.last().unwrap();
            let next = last
                .iter()
                .enumerate()
                .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
                .map(|(i, _)| i as u32)
                .unwrap();
            logits.push(session.decode(next).unwrap());
        }
        let mut keys = Vec::new();
        let mut values = Vec::new();
        for layer in 0..model.config().block_count {
            let (k, v) = session.kv_layer(layer).unwrap();
            assert_eq!(
                k.len(),
                session.position() * model.config().head_dimension() * model.config().head_count_kv
            );
            assert_eq!(v.len(), k.len());
            keys.push(k.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
            values.push(v.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        }
        let logit_bits: Vec<Vec<u32>> = logits
            .iter()
            .map(|row| row.iter().map(|x| x.to_bits()).collect())
            .collect();
        (
            session.position(),
            logit_bits,
            keys,
            values,
            model.projection_work(),
        )
    };

    let (s_pos, s_logits, s_k, s_v, s_work) = run_variant(F32ProjectionBackend::Scalar, false);
    assert_eq!(s_pos, 5);
    assert_eq!(s_work.avx_vector_groups, 0);

    if F32ProjectionBackend::Avx.available() {
        for pack in [false, true] {
            let (pos, logits, k, v, work) = run_variant(F32ProjectionBackend::Avx, pack);
            assert_eq!(pos, s_pos);
            assert!(work.avx_vector_groups > 0);
            assert_eq!(logits, s_logits);
            assert_eq!(k, s_k);
            assert_eq!(v, s_v);
        }
    }
}
