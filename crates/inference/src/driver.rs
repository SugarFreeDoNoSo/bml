//! Command-line entrypoints shared by the compiler and native model artifacts.

use crate::model::{F32ProjectionBackend, Model, Operation, ProjectionWork, Session};
use crate::resources::{append_to_executable, write_model, write_model_file, Artifact};
use crate::{Error, Result};
use bml_gguf::GgufReader;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

const USAGE: &str =
    "bml-model <inspect|run|export|compile|compile-fragments> --model FILE [options]\n\
run: --prompt TEXT | --tokens ID,ID  --predict N --context N --logits\n\
     [--head-pack-bytes N (requires explicit avx)] --projection-backend auto|scalar|avx (auto stays scalar; AVX2 not implemented)\n\
export/compile: --output FILE (must not exist)\n\
compile-fragments: --output NEW_DIRECTORY --target BUILD_DIRECTORY --workers 1..8 [--scope head|head-ffn-down]\n\
compile: requires this BML source distribution and the pinned Rust toolchain;\n\
the resulting Linux x86_64 executable requires neither at runtime.";

const MAX_DIAGNOSTIC_BYTES: usize = 64 * 1024 * 1024;

fn process_arguments() -> Result<std::vec::IntoIter<String>> {
    std::env::args_os()
        .skip(1)
        .map(|argument| {
            argument
                .into_string()
                .map_err(|_| Error("arguments must be valid UTF-8".into()))
        })
        .collect::<Result<Vec<_>>>()
        .map(Vec::into_iter)
}

#[derive(Default)]
struct Arguments {
    values: BTreeMap<String, String>,
    logits: bool,
}

impl Arguments {
    fn parse(args: impl Iterator<Item = String>, allowed: &[&str]) -> Result<Self> {
        let mut result = Self::default();
        let mut args = args.peekable();
        while let Some(key) = args.next() {
            if key == "--logits" && allowed.contains(&"--logits") {
                if result.logits {
                    return Err(Error("repeated argument: --logits".into()));
                }
                result.logits = true;
                continue;
            }
            if !allowed.contains(&key.as_str()) || result.values.contains_key(&key) {
                return Err(Error(format!("unknown or repeated argument: {key}")));
            }
            let value = args
                .next()
                .ok_or_else(|| Error(format!("missing value for {key}")))?;
            result.values.insert(key, value);
        }
        Ok(result)
    }

    fn required(&self, key: &str) -> Result<&str> {
        self.values
            .get(key)
            .map(String::as_str)
            .ok_or_else(|| Error(format!("required argument: {key}")))
    }

    fn number(&self, key: &str, default: usize) -> Result<usize> {
        self.values.get(key).map_or(Ok(default), |value| {
            value
                .parse()
                .map_err(|_| Error(format!("invalid nonnegative integer for {key}")))
        })
    }
}

#[derive(Serialize)]
struct ProjectionBackend {
    requested: String,
    selected: &'static str,
    implemented: Vec<&'static str>,
    cpu_os_avx: bool,
    cpu_os_avx2: bool,
    arithmetic: &'static str,
    instruction_evidence: &'static str,
    scope: &'static str,
    work: ProjectionWork,
}

impl ProjectionBackend {
    fn select(model: &mut Model<'_>, requested: &str) -> Result<Self> {
        let backend = match requested {
            "auto" => F32ProjectionBackend::Auto,
            "scalar" => F32ProjectionBackend::Scalar,
            "avx" => F32ProjectionBackend::Avx,
            "avx2" => {
                return Err(Error(format!(
                    "projection backend {requested} is not implemented in this build"
                )));
            }
            _ => return Err(Error(format!("unknown projection backend: {requested}"))),
        };
        model.set_projection_backend(backend)?;
        // These predicates include OS support for saving the vector state.
        // Capability is separate from the configured route and work counters.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let (cpu_os_avx, cpu_os_avx2) = (
            std::is_x86_feature_detected!("avx"),
            std::is_x86_feature_detected!("avx2"),
        );
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let (cpu_os_avx, cpu_os_avx2) = (false, false);
        Ok(Self {
            requested: requested.into(),
            selected: match model.projection_backend() {
                F32ProjectionBackend::Avx => "avx",
                _ => "scalar",
            },
            implemented: if cfg!(any(target_arch = "x86", target_arch = "x86_64")) {
                vec!["scalar", "avx"]
            } else {
                vec!["scalar"]
            },
            cpu_os_avx,
            cpu_os_avx2,
            arithmetic: "f32-inputs-f64-ordered-sum-f32-output",
            // Names describe source implementation, not disassembly or a trace
            // of instructions emitted by a caller's compiler flags.
            instruction_evidence: "not-inspected",
            scope: "F32 head/FFN; attention and non-F32 projections remain scalar",
            work: model.projection_work(),
        })
    }
}

#[derive(Serialize)]
struct RunOutput {
    prompt_tokens: Vec<u32>,
    tokens: Vec<u32>,
    eos_id: u32,
    text: String,
    bytes: Vec<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    logits: Option<Vec<Vec<f32>>>,
    context: usize,
    kv_bytes: usize,
    prefill_ms: f64,
    decode_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    projection_backend: Option<ProjectionBackend>,
    #[serde(skip_serializing_if = "Option::is_none")]
    head_layout: Option<HeadLayout>,
}

#[derive(Serialize)]
struct HeadLayout {
    selected: &'static str,
    budget_bytes: usize,
    allocated_bytes: usize,
    preparation_ms: f64,
}

/// A model-specific sequence of native token operations emitted by AOT.
pub type NativeToken = fn(&mut Session<'_>, u32) -> Result<Vec<f32>>;

type TokenEvaluator<'a> = dyn FnMut(&mut Session<'_>, u32) -> Result<Vec<f32>> + 'a;

fn execute(
    model: &mut Model<'_>,
    args: &Arguments,
    native: Option<NativeToken>,
) -> Result<RunOutput> {
    let mut projection_backend = args
        .values
        .get("--projection-backend")
        .map(|requested| ProjectionBackend::select(model, requested))
        .transpose()?;
    let head_layout = if args.values.contains_key("--head-pack-bytes") {
        let budget_bytes = args.number("--head-pack-bytes", 0)?;
        let start = Instant::now();
        let allocated_bytes = model.prepare_head(budget_bytes)?;
        Some(HeadLayout {
            selected: "packed-four-rows",
            budget_bytes,
            allocated_bytes,
            preparation_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    } else {
        model.clear_head_layout();
        None
    };
    let mut output = execute_with(model, args, native, None)?;
    if let Some(report) = &mut projection_backend {
        report.work = model.projection_work();
    }
    output.projection_backend = projection_backend;
    output.head_layout = head_layout;
    Ok(output)
}

struct PreparedRun<'a> {
    prompt_tokens: Vec<u32>,
    predict: usize,
    context: usize,
    include_logits: bool,
    session: Session<'a>,
}

fn execute_with(
    model: &Model<'_>,
    args: &Arguments,
    native: Option<NativeToken>,
    forward: Option<&mut TokenEvaluator<'_>>,
) -> Result<RunOutput> {
    execute_prepared(model, prepare_run(model, args)?, native, forward)
}

fn prepare_run<'a>(model: &'a Model<'a>, args: &Arguments) -> Result<PreparedRun<'a>> {
    if args.values.contains_key("--tokens") && args.values.contains_key("--prompt") {
        return Err(Error("use either --prompt or --tokens".into()));
    }
    let context = args.number("--context", model.config().context_length.min(512))?;
    let predict = args.number("--predict", 16)?;
    if args.logits
        && predict
            .checked_add(1)
            .and_then(|steps| steps.checked_mul(model.config().vocab_size))
            .and_then(|values| values.checked_mul(std::mem::size_of::<f32>()))
            .is_none_or(|bytes| bytes > MAX_DIAGNOSTIC_BYTES)
    {
        return Err(Error(
            "requested logits exceed the 64 MiB diagnostic limit".into(),
        ));
    }
    let prompt_tokens = if let Some(tokens) = args.values.get("--tokens") {
        tokens
            .split(',')
            .map(|id| {
                id.parse()
                    .map_err(|_| Error("invalid --tokens list".into()))
            })
            .collect::<Result<Vec<u32>>>()?
    } else {
        model.tokenizer().encode(args.required("--prompt")?, true)?
    };
    if prompt_tokens.is_empty()
        || prompt_tokens
            .len()
            .checked_add(predict)
            .is_none_or(|length| length > context)
    {
        return Err(Error(
            "prompt plus requested generation exceeds context or is empty".into(),
        ));
    }
    Ok(PreparedRun {
        prompt_tokens,
        predict,
        context,
        include_logits: args.logits,
        session: model.session(context)?,
    })
}

fn execute_prepared(
    model: &Model<'_>,
    prepared: PreparedRun<'_>,
    native: Option<NativeToken>,
    mut forward: Option<&mut TokenEvaluator<'_>>,
) -> Result<RunOutput> {
    let PreparedRun {
        prompt_tokens,
        predict,
        context,
        include_logits,
        mut session,
    } = prepared;
    let start = Instant::now();
    let mut scores = if let Some(evaluate) = forward.as_mut() {
        let mut scores = Vec::new();
        for &token in &prompt_tokens {
            drop(scores);
            scores = evaluate(&mut session, token)?;
        }
        scores
    } else if let Some(evaluate) = native {
        let mut scores = Vec::new();
        for &token in &prompt_tokens {
            drop(scores);
            scores = evaluate(&mut session, token)?;
        }
        scores
    } else {
        session.prefill(&prompt_tokens)?
    };
    let prefill_ms = start.elapsed().as_secs_f64() * 1000.0;
    let mut logits = include_logits.then(|| vec![scores.clone()]);
    let mut tokens = Vec::new();
    let mut bytes = Vec::new();
    let eos_id = model.tokenizer().spec().eos_id;
    let start = Instant::now();
    for _ in 0..predict {
        let mut selected = 0;
        for i in 1..scores.len() {
            if scores[i] > scores[selected] {
                selected = i;
            }
        }
        let token =
            u32::try_from(selected).map_err(|_| Error("selected token does not fit u32".into()))?;
        tokens.push(token);
        bytes.extend(model.tokenizer().token_piece_bytes(token, true)?);
        drop(scores);
        scores = if let Some(evaluate) = forward.as_mut() {
            evaluate(&mut session, token)?
        } else if let Some(evaluate) = native {
            evaluate(&mut session, token)?
        } else {
            session.decode(token)?
        };
        if let Some(logits) = &mut logits {
            logits.push(scores.clone());
        }
        if token == eos_id {
            break;
        }
    }
    let decode_ms = start.elapsed().as_secs_f64() * 1000.0;
    Ok(RunOutput {
        prompt_tokens,
        tokens,
        eos_id,
        text: String::from_utf8_lossy(&bytes).into_owned(),
        bytes,
        logits,
        context,
        kv_bytes: session.kv_bytes(),
        prefill_ms,
        decode_ms,
        projection_backend: None,
        head_layout: None,
    })
}

fn print_json(value: &impl Serialize) -> Result<()> {
    let stdout = std::io::stdout();
    let mut output = stdout.lock();
    serde_json::to_writer(&mut output, value)?;
    writeln!(output)?;
    Ok(())
}

/// Execute the model tools using command-line arguments from the process.
pub fn main_cli() -> Result<()> {
    let mut args = process_arguments()?;
    let Some(command) = args.next() else {
        println!("{USAGE}");
        return Ok(());
    };
    if command == "--help" || command == "-h" {
        println!("{USAGE}");
        return Ok(());
    }
    let allowed: &[&str] = match command.as_str() {
        "inspect" => &["--model"],
        "run" => &[
            "--model",
            "--prompt",
            "--tokens",
            "--predict",
            "--context",
            "--logits",
            "--projection-backend",
            "--head-pack-bytes",
        ],
        "export" | "compile" => &["--model", "--output"],
        "compile-fragments" => &["--model", "--output", "--target", "--workers", "--scope"],
        _ => return Err(Error(format!("unknown command: {command}\n{USAGE}"))),
    };
    let args = Arguments::parse(args, allowed)?;
    let path = Path::new(args.required("--model")?);
    if command == "compile-fragments" {
        let reader = GgufReader::open(path)?;
        return print_json(&crate::native_fragment_build::compile_with_scope(
            &reader,
            Path::new(args.required("--output")?),
            Path::new(args.required("--target")?),
            args.number("--workers", 2)?,
            args.values
                .get("--scope")
                .map(String::as_str)
                .unwrap_or("head"),
        )?);
    }
    if command == "export" || command == "compile" {
        let reader = GgufReader::open(path)?;
        let output = Path::new(args.required("--output")?);
        if command == "export" {
            let manifest = write_model_file(&reader, output)?;
            return print_json(&manifest);
        }
        return compile(&reader, output);
    }
    let mut prefix = [0; 4];
    File::open(path)?.read_exact(&mut prefix)?;
    if &prefix == b"GGUF" {
        let reader = GgufReader::open(path)?;
        handle_model(Model::from_gguf(&reader)?, &command, &args)
    } else {
        let artifact = Artifact::open(path)?;
        handle_model(artifact.model()?, &command, &args)
    }
}

fn handle_model(mut model: Model<'_>, command: &str, args: &Arguments) -> Result<()> {
    if command == "inspect" {
        print_json(&serde_json::json!({
            "config": model.config(),
            "plan": model.plan(),
            "memory": model.memory_plan(model.config().context_length)?,
        }))
    } else {
        print_json(&execute(&mut model, args, None)?)
    }
}

/// Entry point linked into generated native model executables.
///
/// Only the current executable's normalized resources are opened. Their full
/// digest and typed execution plan must match those bound at build time.
/// No subprocess, compiler, GGUF parser or network access is used in this path.
pub fn embedded_main(
    expected_resource_sha256: &str,
    expected_plan: &[Operation],
    evaluate: NativeToken,
) {
    let result = process_arguments().and_then(|args| {
        run_embedded_with_arguments(
            expected_resource_sha256,
            expected_plan,
            evaluate,
            &args.collect::<Vec<_>>(),
        )
    });
    if let Err(error) = result {
        eprintln!("bml-model: {error}");
        std::process::exit(1);
    }
}

/// Run the current executable's embedded model with explicitly supplied options.
///
/// This has the same hash, plan and context checks as [`embedded_main`], but
/// returns errors to the caller rather than terminating the process.
pub fn run_embedded_with_arguments(
    expected_resource_sha256: &str,
    expected_plan: &[Operation],
    evaluate: NativeToken,
    arguments: &[String],
) -> Result<()> {
    let args = Arguments::parse(
        arguments.iter().cloned(),
        &[
            "--prompt",
            "--tokens",
            "--predict",
            "--context",
            "--logits",
            "--projection-backend",
            "--head-pack-bytes",
        ],
    )?;
    let artifact = Artifact::open("/proc/self/exe")?;
    if artifact.resource_sha256() != expected_resource_sha256 {
        return Err(Error(
            "embedded resource identity differs from compiled model".into(),
        ));
    }
    let mut model = artifact.model()?;
    if model.plan() != expected_plan {
        return Err(Error(
            "embedded execution plan differs from compiled model".into(),
        ));
    }
    print_json(&execute(&mut model, &args, Some(evaluate))?)
}

/// Entry point of the opt-in generated coordinator, separate from monolithic ELF.
/// The default spawns only compiled, hash-bound sibling head-fragment executables.
/// `tcp-test` instead connects to separately launched workers on literal loopback.
pub fn fragmented_embedded_main(resource_sha256: &str, plan: &[Operation], fragments_json: &str) {
    fragmented_main(resource_sha256, plan, fragments_json, None)
}

/// Generated entry point for the explicit head plus every-layer FFN-down plan.
/// Local pipes are the default. Explicit `ffn-tcp-test` connects selected FFN
/// groups to loopback bridge processes; authentication belongs to their supervisor.
/// Local groups start and drop sequentially; selected remote groups persist
/// under the aggregate eight-ELF bound. Each ELF embeds only its own row range.
pub fn fragmented_layers_embedded_main(
    resource_sha256: &str,
    plan: &[Operation],
    fragments_json: &str,
    ffn_json: &str,
) {
    fragmented_main(resource_sha256, plan, fragments_json, Some(ffn_json))
}

fn ffn_route_option<'a>(
    mode: &str,
    extended: bool,
    args: &'a Arguments,
) -> Result<Option<&'a str>> {
    match (mode, args.values.get("--ffn-endpoints")) {
        ("ffn-tcp-test", _) if !extended => {
            Err(Error("FFN routes require a head-ffn-down artifact".into()))
        }
        ("ffn-tcp-test", Some(text)) => Ok(Some(text)),
        ("ffn-tcp-test", None) => Err(Error("ffn-tcp-test requires --ffn-endpoints".into())),
        (_, Some(_)) => Err(Error(
            "--ffn-endpoints requires explicit --mode ffn-tcp-test".into(),
        )),
        (_, None) => Ok(None),
    }
}

fn fragmented_main(
    resource_sha256: &str,
    plan: &[Operation],
    fragments_json: &str,
    ffn_json: Option<&str>,
) {
    let result = (|| {
        let args = Arguments::parse(
            process_arguments()?,
            &[
                "--prompt",
                "--tokens",
                "--predict",
                "--context",
                "--logits",
                "--mode",
                "--fragment-endpoints",
                "--ffn-endpoints",
            ],
        )?;
        let mode = args
            .values
            .get("--mode")
            .cloned()
            .unwrap_or_else(|| "fragments".into());
        if !matches!(
            mode.as_str(),
            "monolithic" | "fragments" | "tcp-test" | "ffn-tcp-test"
        ) {
            return Err(Error("invalid fragment execution mode".into()));
        }
        if ffn_json.is_some() && mode == "tcp-test" {
            return Err(Error(
                "head-ffn-down uses --mode ffn-tcp-test for explicit FFN routes".into(),
            ));
        }
        let route_text = ffn_route_option(&mode, ffn_json.is_some(), &args)?.map(str::to_owned);
        let endpoints = match (mode.as_str(), args.values.get("--fragment-endpoints")) {
            ("tcp-test", Some(addresses)) => {
                let values = addresses.split(',').collect::<Vec<_>>();
                if values.is_empty() || values.len() > 8 {
                    return Err(Error(
                        "tcp-test requires one to eight fragment endpoints".into(),
                    ));
                }
                values
                    .into_iter()
                    .map(|address| {
                        crate::native_fragment_tcp::parse_loopback_endpoint(address, false)
                    })
                    .collect::<Result<Vec<_>>>()?
            }
            ("tcp-test", None) => {
                return Err(Error("tcp-test requires --fragment-endpoints".into()))
            }
            (_, Some(_)) => {
                return Err(Error(
                    "--fragment-endpoints requires explicit --mode tcp-test".into(),
                ))
            }
            (_, None) => Vec::new(),
        };
        let artifact = Artifact::open("/proc/self/exe")?;
        if artifact.resource_sha256() != resource_sha256 {
            return Err(Error("coordinator resource identity mismatch".into()));
        }
        let model = artifact.model()?;
        if model.plan() != plan {
            return Err(Error("coordinator execution plan mismatch".into()));
        }
        let context = args.number("--context", model.config().context_length.min(256))?;
        if context == 0 || context > 256 {
            return Err(Error("fragment context must be in 1..256".into()));
        }
        let mut args = args;
        args.values.insert("--context".into(), context.to_string());
        let fragments: Vec<crate::native_fragments::FragmentExecutable> =
            serde_json::from_str(fragments_json)?;
        crate::native_fragments::layout(&fragments)?;
        let tensor = model.output_tensor();
        if tensor.dtype != bml_gguf::GgufDataType::F32 {
            return Err(Error(
                "fragment coordinator requires an F32 output tensor".into(),
            ));
        }
        for fragment in &fragments {
            let d = &fragment.descriptor;
            if d.source_sha256 != artifact.manifest().source_sha256
                || d.tensor_name != tensor.name
                || d.total_rows != model.config().vocab_size
                || d.cols != model.config().embedding_length
            {
                return Err(Error(
                    "fragment descriptor differs from coordinator model".into(),
                ));
            }
            let start = d
                .row_start
                .checked_mul(d.cols)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| Error("fragment byte offset overflow".into()))?;
            let end = d
                .row_end
                .checked_mul(d.cols)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| Error("fragment byte extent overflow".into()))?;
            d.validate(
                tensor
                    .data
                    .get(start..end)
                    .ok_or_else(|| Error("fragment row extent outside head".into()))?,
            )?;
        }
        let ffn_groups: Vec<crate::native_fragments::FeedForwardFragments> = match ffn_json {
            Some(json) => serde_json::from_str(json)?,
            None => Vec::new(),
        };
        if ffn_json.is_some() {
            crate::native_fragments::validate_group_plan(
                &fragments,
                &ffn_groups,
                model.config().block_count,
            )?;
            for (index, group) in ffn_groups.iter().enumerate() {
                crate::native_fragments::bind_tensor(
                    &group.fragments,
                    model.feed_forward_down_tensor(index)?,
                    &artifact.manifest().source_sha256,
                )?;
            }
        }
        let routes = if let Some(text) = route_text {
            crate::native_fragments::parse_ffn_routes(&text, ffn_groups.len(), fragments.len())?
        } else {
            vec![crate::native_fragments::FfnRoute::Local; ffn_groups.len()]
        };
        // Validate all request/diagnostic/KV quotas and allocate the local
        // session before consuming single-use TCP worker connections.
        let prepared = if matches!(mode.as_str(), "tcp-test" | "ffn-tcp-test") {
            let prepared = prepare_run(&model, &args)?;
            if prepared
                .prompt_tokens
                .iter()
                .any(|&token| token as usize >= model.config().vocab_size)
            {
                return Err(Error(format!("{mode} prompt token is outside vocabulary")));
            }
            Some(prepared)
        } else {
            None
        };
        let exe = std::env::current_exe()?;
        let directory = exe
            .parent()
            .ok_or_else(|| Error("coordinator directory unavailable".into()))?;
        if matches!(mode.as_str(), "fragments" | "ffn-tcp-test") && ffn_json.is_some() {
            // Admit the entire executable set before generation or any child.
            // Nested directories are fixed by index and must not be symlinks.
            for fragment in &fragments {
                crate::native_fragments::verify_elf(
                    &directory.join(&fragment.file_name),
                    &fragment.sha256,
                )?;
            }
            for ffn in &ffn_groups {
                if matches!(
                    routes[ffn.layer],
                    crate::native_fragments::FfnRoute::Loopback(_)
                ) {
                    continue; // Remote artifacts must not require a local executable copy.
                }
                let path = crate::native_fragments::group_directory(directory, ffn.layer)?;
                for fragment in &ffn.fragments {
                    crate::native_fragments::verify_elf(
                        &path.join(&fragment.file_name),
                        &fragment.sha256,
                    )?;
                }
            }
        }
        let mut group = if mode == "fragments" && ffn_json.is_none() {
            Some(crate::native_fragments::ProjectionGroup::spawn(
                directory, &fragments,
            )?)
        } else {
            None
        };
        let mut tcp_group = if mode == "tcp-test" {
            Some(crate::native_fragment_tcp::TcpProjectionGroup::connect(
                &endpoints, &fragments,
            )?)
        } else {
            None
        };
        // All route/model/request/local-ELF checks above precede any connection.
        // Each remote group persists across tokens; one failure drops the run.
        let mut remote_ffn = routes
            .iter()
            .zip(&ffn_groups)
            .map(|(route, spec)| match route {
                crate::native_fragments::FfnRoute::Local => Ok(None),
                crate::native_fragments::FfnRoute::Loopback(addresses) => {
                    crate::native_fragment_tcp::TcpProjectionGroup::connect(
                        addresses,
                        &spec.fragments,
                    )
                    .map(Some)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let mut all_logits_bits: Vec<Vec<u32>> = Vec::new();
        let mut forwarded_token_ids = Vec::new();
        let mut ffn_down_calls = vec![0usize; ffn_groups.len()];
        let mut ffn_down_worker_requests = vec![0usize; ffn_groups.len()];
        let mut ffn_down_remote_calls = vec![0usize; ffn_groups.len()];
        let mut ffn_down_local_calls = vec![0usize; ffn_groups.len()];
        let mut head_calls = 0usize;
        let mut head_worker_requests = 0usize;
        let mut forward = |session: &mut Session<'_>, token| {
            let mut step = session.begin_token(token)?;
            for layer in 0..model.config().block_count {
                if matches!(mode.as_str(), "fragments" | "ffn-tcp-test") && ffn_json.is_some() {
                    step = step.layer_with_down_projection(layer, |input| {
                        let spec = &ffn_groups[layer];
                        let values = if let Some(workers) = remote_ffn[layer].as_mut() {
                            let values = workers.project(input)?;
                            ffn_down_remote_calls[layer] += 1;
                            values
                        } else {
                            let path = crate::native_fragments::group_directory(directory, layer)?;
                            let mut workers = crate::native_fragments::ProjectionGroup::spawn(
                                &path,
                                &spec.fragments,
                            )?;
                            let values = workers.project(input)?;
                            ffn_down_local_calls[layer] += 1;
                            values
                        };
                        ffn_down_calls[layer] += 1;
                        ffn_down_worker_requests[layer] += spec.fragments.len();
                        Ok(values)
                    })?;
                } else {
                    step = step.layer(layer)?;
                }
            }
            let logits =
                if matches!(mode.as_str(), "fragments" | "ffn-tcp-test") && ffn_json.is_some() {
                    step.finish_with_output_projection(|input| {
                        let mut workers =
                            crate::native_fragments::ProjectionGroup::spawn(directory, &fragments)?;
                        let values = workers.project(input)?;
                        head_calls += 1;
                        head_worker_requests += fragments.len();
                        Ok(values)
                    })?
                } else if let Some(group) = group.as_mut() {
                    step.finish_with_output_projection(|input| {
                        let values = group.project(input)?;
                        head_calls += 1;
                        head_worker_requests += fragments.len();
                        Ok(values)
                    })?
                } else if let Some(group) = tcp_group.as_mut() {
                    step.finish_with_output_projection(|input| {
                        let values = group.project(input)?;
                        head_calls += 1;
                        head_worker_requests += fragments.len();
                        Ok(values)
                    })?
                } else {
                    step.finish()?
                };
            all_logits_bits.push(logits.iter().map(|v| v.to_bits()).collect());
            forwarded_token_ids.push(token);
            Ok(logits)
        };
        let run = if let Some(prepared) = prepared {
            execute_prepared(&model, prepared, None, Some(&mut forward))?
        } else {
            execute_with(&model, &args, None, Some(&mut forward))?
        };
        // Release sockets on success before the independently launched workers
        // wait for their next request; no external process is killed here.
        drop(tcp_group);
        drop(remote_ffn);
        let scope = if mode == "ffn-tcp-test" {
            "native-head-ffn-down-rows-v1; explicit local/loopback FFN routes; external mTLS bridge required for private transport; full coordinator resources retained"
        } else if ffn_json.is_some() {
            "native-head-ffn-down-rows-v1; sequential local process groups; full coordinator resources retained"
        } else if mode == "tcp-test" {
            "native-output-head-rows-v1; loopback-only TCP test; descriptor integrity, not peer authentication; full coordinator resources retained"
        } else {
            "native-output-head-rows-v1; local-processes; full coordinator resources retained"
        };
        print_json(
            &serde_json::json!({"mode":mode,"run":run,"all_logits_bits":all_logits_bits,
            "forwarded_token_ids":forwarded_token_ids,"source_sha256":artifact.manifest().source_sha256,
            "fragment_executables":fragments,"ffn_down_executables":ffn_groups,
            "ffn_down_calls":ffn_down_calls,"ffn_down_worker_requests":ffn_down_worker_requests,
            "ffn_down_remote_calls":ffn_down_remote_calls,"ffn_down_local_calls":ffn_down_local_calls,
            "ffn_down_routes":routes.iter().map(|route| match route {
                crate::native_fragments::FfnRoute::Local => "local",
                crate::native_fragments::FfnRoute::Loopback(_) => "loopback-proxy",
            }).collect::<Vec<_>>(),
            "head_calls":head_calls,"head_worker_requests":head_worker_requests,"scope":scope}),
        )
    })();
    if let Err(error) = result {
        eprintln!("bml-fragment-coordinator: {error}");
        std::process::exit(1);
    }
}

fn file_hash(path: &Path) -> Result<String> {
    let mut input = File::open(path)?;
    let mut hash = Sha256::new();
    let mut buffer = [0; 65536];
    loop {
        let count = input.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
    }
    Ok(format!("{:x}", hash.finalize()))
}

fn compile(reader: &GgufReader, output: &Path) -> Result<()> {
    let build_started = Instant::now();
    if !cfg!(all(
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu"
    )) {
        return Err(Error(
            "AOT target currently requires Linux x86_64 GNU".into(),
        ));
    }
    if output.exists() {
        return Err(Error("output already exists".into()));
    }
    let model = Model::from_gguf(reader)?;
    let library = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace = library
        .parent()
        .and_then(Path::parent)
        .ok_or_else(|| Error("BML source workspace is unavailable".into()))?;
    let build_root = workspace.join("target/bml-aot");
    fs::create_dir_all(&build_root)?;
    let build = build_root.join(format!(
        "build-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|e| Error(e.to_string()))?
            .as_nanos()
    ));
    fs::create_dir(&build)?;
    fs::create_dir(build.join("src"))?;
    let resource_path = build.join("model.bmlres");
    let mut resource = File::create(&resource_path)?;
    let manifest = write_model(reader, &mut resource)?;
    resource.sync_all()?;
    let plan = model
        .plan()
        .iter()
        .map(|op| format!("Operation::{op:?}"))
        .collect::<Vec<_>>()
        .join(",\n");
    let layers = (0..model.config().block_count)
        .map(|index| format!("let step = step.layer({index})?;\n"))
        .collect::<String>();
    let source = format!(
        "use bml_inference::model::{{Operation,Session}};\nconst PLAN: &[Operation] = &[{plan}];\n\
         fn evaluate(session: &mut Session<'_>, token:u32)->bml_inference::Result<Vec<f32>> {{\n\
         let step = session.begin_token(token)?;\n{layers}step.finish()\n}}\n\
         fn main() {{ bml_inference::driver::embedded_main({:?}, PLAN, evaluate); }}\n",
        file_hash(&resource_path)?,
    );
    fs::write(build.join("src/main.rs"), &source)?;
    let dependency_path = serde_json::to_string(&library.to_string_lossy())?;
    let binary_name = format!(
        "bml-native-{}",
        build.file_name().unwrap_or_default().to_string_lossy()
    );
    let cargo_manifest = format!(
        "[package]\nname = {binary_name:?}\nversion = \"1.0.0\"\nedition = \"2021\"\n[workspace]\n[dependencies]\nbml-inference = {{ path = {dependency_path} }}\n[profile.release]\nopt-level = 3\nstrip = true\npanic = \"abort\"\ncodegen-units = 1\n"
    );
    fs::write(build.join("Cargo.toml"), cargo_manifest)?;
    fs::copy(workspace.join("Cargo.lock"), build.join("Cargo.lock"))?;
    fs::copy(
        workspace.join("rust-toolchain.toml"),
        build.join("rust-toolchain.toml"),
    )?;
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let generated_manifest = build.join("Cargo.toml");
    let target = build_root.join("target");
    for arguments in [
        vec!["metadata", "--offline", "--format-version", "1"],
        vec!["build", "--release", "--locked", "--offline"],
    ] {
        let status = Command::new(&cargo)
            .args(arguments)
            .arg("--manifest-path")
            .arg(&generated_manifest)
            .env("CARGO_TARGET_DIR", &target)
            .env("RUSTFLAGS", "")
            .env("CARGO_ENCODED_RUSTFLAGS", "-Ctarget-cpu=x86-64")
            .stdout(Stdio::null())
            .status()?;
        if !status.success() {
            return Err(Error(format!(
                "native compilation failed; build files: {}",
                build.display()
            )));
        }
    }
    let launcher = target.join("release").join(binary_name);
    let rustc = Command::new("rustc")
        .arg("--version")
        .arg("--verbose")
        .current_dir(&build)
        .output()?;
    if !rustc.status.success() {
        return Err(Error("cannot record the native compiler version".into()));
    }
    append_to_executable(&launcher, &resource_path, output)?;
    print_json(&serde_json::json!({
        "output": output,
        "sha256": file_hash(output)?,
        "bytes": fs::metadata(output)?.len(),
        "target": manifest.target,
        "cpu": "x86-64",
        "rustc_version": String::from_utf8_lossy(&rustc.stdout),
        "elapsed_ms": build_started.elapsed().as_secs_f64() * 1000.0,
        "build_flags": ["--release", "--locked", "--offline", "-Ctarget-cpu=x86-64"],
        "source_sha256": manifest.source_sha256,
        "generated_source_sha256": format!("{:x}", Sha256::digest(source.as_bytes())),
        "generated_lock_sha256": file_hash(&build.join("Cargo.lock"))?,
        "build_directory": build,
    }))
}

#[cfg(test)]
mod fragment_route_tests {
    use super::*;

    #[test]
    fn ffn_route_argument_requires_the_explicit_extended_mode() {
        let mut args = Arguments::default();
        for mode in ["fragments", "monolithic", "tcp-test"] {
            assert_eq!(ffn_route_option(mode, true, &args).unwrap(), None);
        }
        assert!(ffn_route_option("ffn-tcp-test", true, &args).is_err());
        args.values
            .insert("--ffn-endpoints".into(), "local;127.0.0.1:201".into());
        assert_eq!(
            ffn_route_option("ffn-tcp-test", true, &args).unwrap(),
            Some("local;127.0.0.1:201")
        );
        assert!(ffn_route_option("ffn-tcp-test", false, &args).is_err());
        for mode in ["fragments", "monolithic", "tcp-test"] {
            assert!(ffn_route_option(mode, true, &args).is_err());
            assert!(ffn_route_option(mode, false, &args).is_err());
        }
    }
}
