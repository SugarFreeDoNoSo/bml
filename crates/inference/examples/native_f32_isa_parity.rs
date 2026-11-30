#![forbid(unsafe_code)]
//! Full bit-exact logits, KV cache, and token ID parity verifier for native F32 ISA backends.
//!
//! Runs the same validated GGUF model and prompt/token sequence under `scalar`,
//! opt-in `avx` (row-major), and opt-in `avx-packed` (when AVX is available),
//! comparing every F32 logit bit, every committed K/V cache bit across all layers
//! and positions, and every generated token ID/byte. Emits a single JSON object.

use bml_gguf::GgufReader;
use bml_inference::model::{F32ProjectionBackend, Model, ProjectionWork};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::time::Instant;

struct Options {
    model: PathBuf,
    prompt: Option<String>,
    tokens: Option<Vec<u32>>,
    predict: usize,
    context: usize,
    head_pack_bytes: Option<usize>,
    require_avx: bool,
}

fn parse_args() -> Result<Options, String> {
    let mut args = std::env::args().skip(1);
    let mut model = None;
    let mut prompt = None;
    let mut tokens = None;
    let mut predict = 16usize;
    let mut context = 128usize;
    let mut head_pack_bytes = None;
    let mut require_avx = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" => {
                let value = args.next().ok_or("missing value for --model")?;
                model = Some(PathBuf::from(value));
            }
            "--prompt" => {
                prompt = Some(args.next().ok_or("missing value for --prompt")?);
            }
            "--tokens" => {
                let raw = args.next().ok_or("missing value for --tokens")?;
                let parsed = raw
                    .split(',')
                    .map(|part| {
                        part.parse::<u32>()
                            .map_err(|_| format!("invalid token id: {part}"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                tokens = Some(parsed);
            }
            "--predict" => {
                let raw = args.next().ok_or("missing value for --predict")?;
                predict = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --predict: {raw}"))?;
            }
            "--context" => {
                let raw = args.next().ok_or("missing value for --context")?;
                context = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --context: {raw}"))?;
            }
            "--head-pack-bytes" => {
                let raw = args.next().ok_or("missing value for --head-pack-bytes")?;
                if raw != "auto" {
                    let parsed = raw
                        .parse::<usize>()
                        .map_err(|_| format!("invalid --head-pack-bytes: {raw}"))?;
                    head_pack_bytes = Some(parsed);
                }
            }
            "--require-avx" => {
                require_avx = true;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    let model = model.ok_or("required argument: --model")?;
    if prompt.is_some() == tokens.is_some() {
        return Err("specify exactly one of --prompt or --tokens".into());
    }

    Ok(Options {
        model,
        prompt,
        tokens,
        predict,
        context,
        head_pack_bytes,
        require_avx,
    })
}

fn sha256_f32_slices(slices: &[&[f32]]) -> String {
    let mut hasher = Sha256::new();
    for slice in slices {
        for &v in *slice {
            hasher.update(v.to_bits().to_le_bytes());
        }
    }
    format!("{:x}", hasher.finalize())
}

struct CapturedRun {
    summary: VariantSummary,
    logits: Vec<Vec<f32>>,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

#[derive(Serialize)]
struct VariantSummary {
    variant: &'static str,
    selected_backend: &'static str,
    head_packed: bool,
    head_allocated_bytes: usize,
    head_preparation_ms: f64,
    prompt_tokens: Vec<u32>,
    tokens: Vec<u32>,
    eos_id: u32,
    eos_generated: bool,
    sustained_decode_tokens: usize,
    text: String,
    bytes: Vec<u8>,
    committed_positions: usize,
    kv_layers: usize,
    kv_elements_per_tensor: usize,
    kv_bytes: usize,
    total_logit_values: usize,
    logits_bits_sha256: String,
    k_bits_sha256: String,
    v_bits_sha256: String,
    prefill_ms: f64,
    decode_ms: f64,
    per_token_decode_ms: Vec<f64>,
    work: ProjectionWork,
}

#[derive(Serialize)]
struct ParityCheck {
    variant: &'static str,
    against: &'static str,
    prompt_tokens_equal: bool,
    tokens_equal: bool,
    eos_id_equal: bool,
    bytes_equal: bool,
    committed_positions_equal: bool,
    logits_checked: usize,
    logits_differing_bits: usize,
    k_elements_checked: usize,
    k_differing_bits: usize,
    v_elements_checked: usize,
    v_differing_bits: usize,
    bit_exact: bool,
}

#[derive(Serialize)]
struct ParityReport {
    schema_version: u32,
    arch: &'static str,
    cpu_os_avx: bool,
    cpu_os_avx2: bool,
    context: usize,
    predict: usize,
    vocab_size: usize,
    block_count: usize,
    embedding_length: usize,
    head_bytes: usize,
    variants: Vec<VariantSummary>,
    comparisons: Vec<ParityCheck>,
    all_bit_exact: bool,
}

fn execute_variant(
    reader: &GgufReader,
    variant: &'static str,
    backend: F32ProjectionBackend,
    pack_budget: Option<usize>,
    prompt_tokens: &[u32],
    predict: usize,
    context: usize,
) -> Result<CapturedRun, String> {
    let mut model = Model::from_gguf(reader).map_err(|e| e.to_string())?;
    model
        .set_projection_backend(backend)
        .map_err(|e| e.to_string())?;

    let (head_packed, head_allocated_bytes, head_preparation_ms) = if let Some(budget) = pack_budget
    {
        let start = Instant::now();
        let bytes = model.prepare_head(budget).map_err(|e| e.to_string())?;
        (true, bytes, start.elapsed().as_secs_f64() * 1000.0)
    } else {
        model.clear_head_layout();
        (false, 0, 0.0)
    };

    let mut session = model.session(context).map_err(|e| e.to_string())?;
    let prefill_start = Instant::now();
    let mut scores = session.prefill(prompt_tokens).map_err(|e| e.to_string())?;
    let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;

    let mut logits = vec![scores.clone()];
    let mut tokens = Vec::with_capacity(predict);
    let mut bytes = Vec::new();
    let mut per_token_decode_ms = Vec::with_capacity(predict);
    let eos_id = model.tokenizer().spec().eos_id;

    let decode_start = Instant::now();
    for _ in 0..predict {
        let mut selected = 0usize;
        for i in 1..scores.len() {
            if scores[i] > scores[selected] {
                selected = i;
            }
        }
        let token = u32::try_from(selected).map_err(|_| "selected token overflow")?;
        tokens.push(token);
        bytes.extend(
            model
                .tokenizer()
                .token_piece_bytes(token, true)
                .map_err(|e| e.to_string())?,
        );
        drop(scores);
        let step_start = Instant::now();
        scores = session.decode(token).map_err(|e| e.to_string())?;
        per_token_decode_ms.push(step_start.elapsed().as_secs_f64() * 1000.0);
        logits.push(scores.clone());
        if token == eos_id {
            break;
        }
    }
    let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;

    let block_count = model.config().block_count;
    let mut keys = Vec::with_capacity(block_count);
    let mut values = Vec::with_capacity(block_count);
    for layer in 0..block_count {
        let (k, v) = session
            .kv_layer(layer)
            .ok_or_else(|| format!("missing KV cache for layer {layer}"))?;
        keys.push(k.to_vec());
        values.push(v.to_vec());
    }

    let logit_slices: Vec<&[f32]> = logits.iter().map(Vec::as_slice).collect();
    let k_slices: Vec<&[f32]> = keys.iter().map(Vec::as_slice).collect();
    let v_slices: Vec<&[f32]> = values.iter().map(Vec::as_slice).collect();

    let total_logit_values: usize = logit_slices.iter().map(|s| s.len()).sum();
    let kv_elements_per_tensor: usize = k_slices.iter().map(|s| s.len()).sum();
    let eos_generated = tokens.contains(&eos_id);
    let sustained_decode_tokens = tokens.iter().filter(|&&t| t != eos_id).count();
    let selected_backend = match model.projection_backend() {
        F32ProjectionBackend::Avx => "avx",
        _ => "scalar",
    };

    let summary = VariantSummary {
        variant,
        selected_backend,
        head_packed,
        head_allocated_bytes,
        head_preparation_ms,
        prompt_tokens: prompt_tokens.to_vec(),
        tokens,
        eos_id,
        eos_generated,
        sustained_decode_tokens,
        text: String::from_utf8_lossy(&bytes).into_owned(),
        bytes,
        committed_positions: session.position(),
        kv_layers: block_count,
        kv_elements_per_tensor,
        kv_bytes: session.kv_bytes(),
        total_logit_values,
        logits_bits_sha256: sha256_f32_slices(&logit_slices),
        k_bits_sha256: sha256_f32_slices(&k_slices),
        v_bits_sha256: sha256_f32_slices(&v_slices),
        prefill_ms,
        decode_ms,
        per_token_decode_ms,
        work: model.projection_work(),
    };

    Ok(CapturedRun {
        summary,
        logits,
        keys,
        values,
    })
}

fn count_diff_bits(a: &[Vec<f32>], b: &[Vec<f32>]) -> (usize, usize) {
    if a.len() != b.len() {
        let total: usize = a
            .iter()
            .map(Vec::len)
            .sum::<usize>()
            .max(b.iter().map(Vec::len).sum());
        return (total, total.max(1));
    }
    let mut checked = 0usize;
    let mut differing = 0usize;
    for (left, right) in a.iter().zip(b.iter()) {
        if left.len() != right.len() {
            let max_len = left.len().max(right.len());
            checked += max_len;
            differing += max_len.max(1);
            continue;
        }
        checked += left.len();
        for (&x, &y) in left.iter().zip(right.iter()) {
            if x.to_bits() != y.to_bits() {
                differing += 1;
            }
        }
    }
    (checked, differing)
}

fn compare_runs(reference: &CapturedRun, candidate: &CapturedRun) -> ParityCheck {
    let prompt_tokens_equal = reference.summary.prompt_tokens == candidate.summary.prompt_tokens;
    let tokens_equal = reference.summary.tokens == candidate.summary.tokens;
    let eos_id_equal = reference.summary.eos_id == candidate.summary.eos_id;
    let bytes_equal = reference.summary.bytes == candidate.summary.bytes;
    let committed_positions_equal =
        reference.summary.committed_positions == candidate.summary.committed_positions;
    let (logits_checked, logits_differing_bits) =
        count_diff_bits(&reference.logits, &candidate.logits);
    let (k_elements_checked, k_differing_bits) = count_diff_bits(&reference.keys, &candidate.keys);
    let (v_elements_checked, v_differing_bits) =
        count_diff_bits(&reference.values, &candidate.values);
    let bit_exact = prompt_tokens_equal
        && tokens_equal
        && eos_id_equal
        && bytes_equal
        && committed_positions_equal
        && logits_differing_bits == 0
        && k_differing_bits == 0
        && v_differing_bits == 0;

    ParityCheck {
        variant: candidate.summary.variant,
        against: reference.summary.variant,
        prompt_tokens_equal,
        tokens_equal,
        eos_id_equal,
        bytes_equal,
        committed_positions_equal,
        logits_checked,
        logits_differing_bits,
        k_elements_checked,
        k_differing_bits,
        v_elements_checked,
        v_differing_bits,
        bit_exact,
    }
}

fn run() -> Result<(), String> {
    let opts = parse_args()?;
    let reader = GgufReader::open(&opts.model).map_err(|e| e.to_string())?;
    let probe = Model::from_gguf(&reader).map_err(|e| e.to_string())?;
    let config = probe.config().clone();
    let head_tensor = probe.output_tensor();
    let head_bytes = head_tensor.data.len();
    let prompt_tokens = match (&opts.prompt, &opts.tokens) {
        (Some(text), None) => probe
            .tokenizer()
            .encode(text, true)
            .map_err(|e| e.to_string())?,
        (None, Some(ids)) => ids.clone(),
        _ => unreachable!(),
    };
    drop(probe);

    if prompt_tokens.is_empty() || prompt_tokens.len() + opts.predict > opts.context {
        return Err("prompt plus requested generation exceeds context or is empty".into());
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let (cpu_os_avx, cpu_os_avx2) = (
        std::is_x86_feature_detected!("avx"),
        std::is_x86_feature_detected!("avx2"),
    );
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let (cpu_os_avx, cpu_os_avx2) = (false, false);

    if opts.require_avx && !F32ProjectionBackend::Avx.available() {
        return Err("--require-avx set, but AVX backend is unavailable on this host".into());
    }

    let scalar = execute_variant(
        &reader,
        "scalar",
        F32ProjectionBackend::Scalar,
        None,
        &prompt_tokens,
        opts.predict,
        opts.context,
    )?;

    let mut variants = Vec::new();
    let mut comparisons = Vec::new();

    if F32ProjectionBackend::Avx.available() {
        let avx = execute_variant(
            &reader,
            "avx",
            F32ProjectionBackend::Avx,
            None,
            &prompt_tokens,
            opts.predict,
            opts.context,
        )?;
        comparisons.push(compare_runs(&scalar, &avx));

        let pack_budget = opts.head_pack_bytes.unwrap_or(head_bytes);
        let avx_packed = execute_variant(
            &reader,
            "avx-packed",
            F32ProjectionBackend::Avx,
            Some(pack_budget),
            &prompt_tokens,
            opts.predict,
            opts.context,
        )?;
        comparisons.push(compare_runs(&scalar, &avx_packed));

        variants.push(scalar.summary);
        variants.push(avx.summary);
        variants.push(avx_packed.summary);
    } else {
        variants.push(scalar.summary);
    }

    let all_bit_exact = comparisons.iter().all(|c| c.bit_exact);
    let report = ParityReport {
        schema_version: 1,
        arch: std::env::consts::ARCH,
        cpu_os_avx,
        cpu_os_avx2,
        context: opts.context,
        predict: opts.predict,
        vocab_size: config.vocab_size,
        block_count: config.block_count,
        embedding_length: config.embedding_length,
        head_bytes,
        variants,
        comparisons,
        all_bit_exact,
    };

    let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    println!("{json}");
    if !all_bit_exact {
        return Err("bit-exact parity failed between scalar and AVX variants".into());
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("native_f32_isa_parity error: {error}");
        std::process::exit(1);
    }
}
