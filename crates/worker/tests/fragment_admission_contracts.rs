//! Pure admission contracts for external F32 diagnostic inputs.
//! These tests use generated local GGUF fixtures; no worker process is started.

#[allow(dead_code)]
#[path = "support/fragment_model_admission.rs"]
mod admission;
#[allow(dead_code)]
#[path = "../../runtime/tests/support/symbolic_fixture.rs"]
mod fixture;
#[allow(dead_code)]
#[path = "support/fragment_compute_probe.rs"]
mod probe;

use admission::{Prepared, Request};
use bml_compiler::HashConsedKV;
use bml_gguf::GgufReader;
use probe::Matrix;
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

const TWO_LAYER_SHA256: &str = "9e5087b0970864516daf076ef39b8536391d510c8311b1caff13617d3c951d96";

fn digest(path: &Path) -> String {
    format!("{:x}", Sha256::digest(fs::read(path).unwrap()))
}

fn request(path: &Path) -> Request {
    Request {
        model_path: path.to_owned(),
        sha256: digest(path),
        prompts: ["AB".into(), "BA".into()],
        context: 8,
        generated_tokens: 2,
    }
}

fn rejected<T>(result: Result<T, String>) -> String {
    match result {
        Ok(_) => panic!("input was incorrectly admitted"),
        Err(error) => error,
    }
}

fn logits(prepared: &Prepared) -> Vec<u64> {
    let model = &prepared.model;
    let ids = model.vocab().encode("AB").unwrap();
    let mut cache = HashConsedKV::try_new(
        model.config().n_layers,
        model.n_kv_heads(),
        model.head_dim(),
        prepared.request.context,
        1 << 20,
    )
    .unwrap();
    model
        .forward_cached(&ids, &mut cache)
        .unwrap()
        .into_iter()
        .map(f64::to_bits)
        .collect()
}

fn first_weight_offset(path: &Path, name: &str) -> usize {
    // Both pointers belong to the same live mapped file. Return only an offset;
    // the reader is dropped before the caller changes any bytes of the fixture.
    let reader = GgufReader::open(path).unwrap();
    let tensor = reader.find_tensor(name).unwrap();
    let data = reader.tensor_data(tensor).unwrap();
    assert!(data.len() >= 4);
    data.as_ptr() as usize - reader.bytes().as_ptr() as usize
}

#[test]
fn pinned_external_fixture_derives_shapes_prompt_ids_and_transport_size() {
    let source = fixture::fixture_layers(0.25, 2);
    assert_eq!(digest(&source.0), TWO_LAYER_SHA256);
    let mut selection = request(&source.0);
    selection.sha256 = TWO_LAYER_SHA256.into();
    let prepared = Prepared::open(selection).unwrap();
    assert_eq!(prepared.model.config().n_layers, 2);
    assert_eq!(prepared.model.config().n_embd, 4);
    assert_eq!(prepared.model.n_kv_heads(), 1);
    assert_eq!(prepared.matrices.len(), 15);
    let head = prepared
        .matrices
        .iter()
        .find(|matrix| matrix.name == prepared.model.output_weight_name())
        .unwrap();
    assert_eq!((head.rows, head.cols), (260, 4));
    assert_eq!(
        prepared.report["prompt_ids"],
        serde_json::json!([[1, 3, 69, 70], [1, 3, 70, 69]])
    );
    assert_eq!(prepared.report["source_sha256"], TWO_LAYER_SHA256);
    assert_eq!(prepared.report["kv_payload_bytes_per_session"], 256);
    let actual_frame = serde_json::to_vec(&prepared.matrices).unwrap();
    assert_eq!(
        prepared.report["initialization_frame_bytes"],
        actual_frame.len()
    );
    assert!(actual_frame.len() < probe::MAX_FRAME);
    assert_eq!(prepared.report["workers_started"], false);
    assert_eq!(prepared.report["inference_executed"], false);
    assert_eq!(prepared.report["numeric_parity_claim"], false);
}

#[test]
fn third_layer_changes_projection_count_and_snapshot_survives_source_replacement() {
    let source = fixture::fixture_layers(0.25, 3);
    let prepared = Prepared::open(request(&source.0)).unwrap();
    assert_eq!(prepared.model.config().n_layers, 3);
    assert_eq!(prepared.matrices.len(), 22);
    assert!(prepared
        .matrices
        .iter()
        .any(|matrix| matrix.name == "blk.2.ffn_down.weight"));
    let before = logits(&prepared);
    assert!(before
        .iter()
        .copied()
        .map(f64::from_bits)
        .all(f64::is_finite));
    let admitted_digest = prepared.request.sha256.clone();
    fs::write(
        &source.0,
        b"caller replaced its original GGUF after admission",
    )
    .unwrap();
    assert_ne!(digest(&source.0), admitted_digest);
    assert_eq!(logits(&prepared), before);
    assert_eq!(prepared.report["source_file_reopened_by_compiler"], false);
}

#[test]
fn identity_is_required_before_parse_and_missing_sources_are_errors() {
    let directory = tempfile::tempdir().unwrap();
    let invalid = directory.path().join("invalid.gguf");
    fs::write(
        &invalid,
        b"not a GGUF, must not be parsed under another identity",
    )
    .unwrap();
    let mut selection = request(&invalid);
    selection.sha256 = "0".repeat(64);
    assert!(rejected(Prepared::open(selection.clone())).starts_with("identity:"));
    selection.sha256 = digest(&invalid);
    assert!(rejected(Prepared::open(selection.clone())).starts_with("GGUF snapshot:"));
    selection.model_path = directory.path().join("absent.gguf");
    assert!(rejected(Prepared::open(selection)).starts_with("source open:"));
}

#[test]
fn malformed_identity_configuration_and_context_are_rejected() {
    let source = fixture::fixture_layers(0.25, 2);
    let valid = request(&source.0);
    for hash in ["".into(), "f".repeat(63), "G".repeat(64), "A".repeat(64)] {
        let mut selection = valid.clone();
        selection.sha256 = hash;
        assert!(rejected(Prepared::open(selection)).starts_with("identity:"));
    }
    for context in [0, 9] {
        let mut selection = valid.clone();
        selection.context = context;
        assert!(rejected(Prepared::open(selection)).starts_with("context:"));
    }
    for generated_tokens in [0, 3] {
        let mut selection = valid.clone();
        selection.generated_tokens = generated_tokens;
        assert!(rejected(Prepared::open(selection)).starts_with("generation:"));
    }
    let mut selection = valid.clone();
    selection.context = 4;
    assert!(rejected(Prepared::open(selection)).contains("confirmed positions"));
    let mut selection = valid;
    selection.prompts[0] = "A".repeat(admission::MAX_PROMPT_BYTES + 1);
    assert!(rejected(Prepared::open(selection)).starts_with("prompt 0:"));
}

#[test]
fn json_selection_rejects_unknown_fields_and_oversized_config_or_source() {
    let source = fixture::fixture_layers(0.25, 2);
    let valid = request(&source.0);
    let directory = tempfile::tempdir().unwrap();
    let config = directory.path().join("config.json");
    fs::write(&config, serde_json::to_vec(&valid).unwrap()).unwrap();
    let parsed = Request::from_path(&config).unwrap();
    assert_eq!(parsed.sha256, TWO_LAYER_SHA256);
    assert_eq!(parsed.prompts, ["AB", "BA"]);
    let mut json = serde_json::to_value(&valid).unwrap();
    json["ignore_identity"] = true.into();
    fs::write(&config, serde_json::to_vec(&json).unwrap()).unwrap();
    assert!(rejected(Request::from_path(&config)).contains("unknown field"));
    fs::write(&config, vec![b' '; admission::MAX_CONFIG_BYTES + 1]).unwrap();
    assert!(rejected(Request::from_path(&config)).contains("byte budget"));

    let sparse = directory.path().join("over-budget.gguf");
    fs::File::create(&sparse)
        .unwrap()
        .set_len(admission::MAX_SOURCE_BYTES as u64 + 1)
        .unwrap();
    let mut selection = valid;
    selection.model_path = sparse;
    assert!(rejected(Prepared::open(selection)).contains("source: file exceeds"));
}

#[test]
fn non_f32_tensor_is_rejected_even_when_file_identity_matches() {
    let source = fixture::fixture_layers(0.25, 2);
    let mut bytes = fs::read(&source.0).unwrap();
    let name = b"token_embd.weight";
    let positions: Vec<_> = bytes
        .windows(name.len())
        .enumerate()
        .filter_map(|(offset, value)| (value == name).then_some(offset))
        .collect();
    assert_eq!(positions.len(), 1, "fixture tensor header must be unique");
    let after_name = positions[0] + name.len();
    let ndims = u32::from_le_bytes(bytes[after_name..after_name + 4].try_into().unwrap());
    assert_eq!(ndims, 2);
    let dtype = after_name + 4 + ndims as usize * 8;
    assert_eq!(&bytes[dtype..dtype + 4], &0u32.to_le_bytes());
    bytes[dtype..dtype + 4].copy_from_slice(&1u32.to_le_bytes()); // GGML F16.
    fs::write(&source.0, bytes).unwrap();
    let error = rejected(Prepared::open(request(&source.0)));
    assert!(error.starts_with("dtype:"), "{error}");
    assert!(error.contains("requires every tensor to be F32"));
}

#[test]
fn nonfinite_and_out_of_domain_projection_weights_are_rejected() {
    for value in [f32::NAN, f32::INFINITY, 4.25] {
        let source = fixture::fixture_layers(0.25, 2);
        let offset = first_weight_offset(&source.0, "blk.0.attn_q.weight");
        let mut bytes = fs::read(&source.0).unwrap();
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        fs::write(&source.0, bytes).unwrap();
        let error = rejected(Prepared::open(request(&source.0)));
        if value.is_finite() {
            assert!(error.starts_with("numeric domain:"), "{error}");
        } else {
            assert!(
                error.starts_with("model profile:") || error.starts_with("numeric domain:"),
                "{error}"
            );
        }
    }
}

#[test]
fn projection_shape_limits_and_checked_overflow_are_preserved() {
    assert_eq!(
        admission::validate_projection_shape("edge", 2, 50_000).unwrap(),
        100_000
    );
    for (rows, cols) in [(2, 50_001), (1, 8), (2, 0), (usize::MAX, 2)] {
        assert!(admission::validate_projection_shape("invalid", rows, cols).is_err());
    }
}

#[test]
fn joint_initialization_frame_is_bounded_without_weakening_individual_shapes() {
    let first = Matrix {
        name: "first".into(),
        rows: 100,
        cols: 1000,
        weights: vec![3.0; 100_000],
    };
    let first_bytes = serde_json::to_vec(std::slice::from_ref(&first)).unwrap();
    assert!(first_bytes.len() < probe::MAX_FRAME);
    assert_eq!(
        probe::validate_initialization(std::slice::from_ref(&first)).unwrap(),
        first_bytes.len()
    );
    let second = Matrix {
        name: "second".into(),
        ..first.clone()
    };
    let both = [first, second];
    assert!(serde_json::to_vec(&both).unwrap().len() > probe::MAX_FRAME);
    assert!(probe::validate_initialization(&both)
        .unwrap_err()
        .contains("frame exceeds 2 MiB"));
}

#[test]
fn initialization_rejects_duplicate_names_shapes_and_invalid_weight_domain() {
    let matrix = Matrix {
        name: "valid".into(),
        rows: 2,
        cols: 2,
        weights: vec![0.25; 4],
    };
    assert!(
        probe::validate_initialization(&[matrix.clone(), matrix.clone()])
            .unwrap_err()
            .contains("duplicate matrix name")
    );
    let mut invalid = matrix.clone();
    invalid.weights.pop();
    assert!(probe::validate_initialization(&[invalid]).is_err());
    for value in [f64::NAN, f64::INFINITY, 4.0001, -4.0001] {
        let mut invalid = matrix.clone();
        invalid.weights[0] = value;
        assert!(probe::validate_initialization(&[invalid])
            .unwrap_err()
            .contains("weight bound 4"));
    }
}

#[test]
fn graph_budget_rejection_precedes_any_execution_or_worker_launch() {
    let matrix = Matrix {
        name: "large-step-count".into(),
        rows: 32,
        cols: 128,
        weights: vec![0.25; 32 * 128],
    };
    assert!(probe::validate_initialization(std::slice::from_ref(&matrix)).is_ok());
    let error = rejected(probe::Engine::try_new(&[matrix]));
    assert!(error.contains("unchanged graph limits"), "{error}");
}

#[test]
fn nonregular_fifo_is_rejected_without_waiting_for_a_writer() {
    use std::os::unix::ffi::OsStrExt;
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("source-fifo");
    let c_path = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
    // The NUL-terminated path is owned and live; mkfifo creates only our isolated
    // test input with owner-only permissions. No process or external file is used.
    assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
    let selection = Request {
        model_path: path.clone(),
        sha256: "0".repeat(64),
        prompts: ["AB".into(), "BA".into()],
        context: 8,
        generated_tokens: 2,
    };
    assert!(rejected(Prepared::open(selection)).contains("expected a regular file"));
    assert!(rejected(Request::from_path(path)).contains("expected a regular file"));
}
