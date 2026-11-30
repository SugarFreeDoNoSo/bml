//! Local test-process transport for authenticated, bounded weight initialization.
//! A loaded receipt does not mean the weights fit the separate execution profile.
//! The child receives its expected binding through its parent's process arguments
//! (environment), independently from the TCP manifest. No production protocol is
//! changed and only the child owned by this diagnostic is terminated on failure.

use super::{blocks, native, probe, scheduler};
use bml_compiler::{
    op_fragments::{compile_matmul_fragment_checked, MatmulBounds},
    BmlGraph, RpnOp,
};
use bml_runtime::graph::{GraphLimits, ValidatedGraph};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};

const TIMEOUT: Duration = Duration::from_secs(10);
const SCHEDULED_PROFILE: &str = "exact-cse-adaptive-rows-v1";
const NATIVE_PROFILE: &str = native::PROFILE;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Receipt {
    pub pid: u32,
    pub cpu: i32,
    pub affinity: String,
    pub source_sha256: String,
    pub manifest_digest: String,
    pub context: u32,
    pub part: u8,
    pub matrix_count: usize,
    pub block_count: usize,
    pub owned_values: usize,
    pub owned_payload_bytes: usize,
    pub payload_digest: String,
    pub matrices: Vec<blocks::MatrixSpec>,
    /// Includes both directions, prefixes, manifest, block ACKs and Commit.
    /// The receipt itself is checked against the same quota but not this count.
    pub wire_bytes_before_receipt: usize,
    pub execution_prepared: bool,
}

/// Successful preparation of the explicitly selected scheduler, not a claim
/// that inference or numerical parity has been evaluated.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScheduledReceipt {
    pub profile: String,
    pub source_sha256: String,
    pub manifest_digest: String,
    pub context: u32,
    pub part: u8,
    pub stats: serde_json::Value,
}

/// Explicit native preparation. The generation ID identifies this immutable
/// worker/backend instance; it is not a token, KV cache, or model session ID.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeReceipt {
    pub profile: String,
    pub source_sha256: String,
    pub manifest_digest: String,
    pub context: u32,
    pub part: u8,
    pub generation_id: String,
    pub engine_mac_limit: usize,
    pub projection_mac_limit: usize,
    pub stats: serde_json::Value,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Commit {
    manifest_digest: String,
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
enum Reply {
    Hello {
        pid: u32,
    },
    Accepted,
    BlockAccepted {
        index: usize,
    },
    Loaded {
        receipt: Receipt,
    },
    ExecutionPrepared,
    ScheduledExecutionPrepared {
        receipt: ScheduledReceipt,
    },
    NativeExecutionPrepared {
        receipt: NativeReceipt,
    },
    Measurement {
        measurement: probe::Measurement,
    },
    NativeMeasurement {
        generation_id: String,
        request_id: u64,
        measurement: native::NativeMeasurement,
    },
    Closed,
    Error {
        message: String,
    },
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
enum Request {
    PrepareExecution {
        context: u32,
        part: u8,
    },
    PrepareScheduledExecution {
        context: u32,
        part: u8,
    },
    PrepareNativeExecution {
        context: u32,
        part: u8,
    },
    Run {
        context: u32,
        part: u8,
        name: String,
        inputs_bits: Vec<u64>,
        repeats: u32,
    },
    RunNative {
        context: u32,
        part: u8,
        generation_id: String,
        request_id: u64,
        name: String,
        inputs_bits: Vec<u64>,
        repeats: u32,
    },
    Shutdown,
}

#[derive(Default)]
struct WireBudget(usize);

impl WireBudget {
    fn add(&mut self, body: usize) -> Result<(), String> {
        self.0 = self
            .0
            .checked_add(body)
            .and_then(|value| value.checked_add(4))
            .filter(|&value| value <= blocks::MAX_AGGREGATE_FRAME_BYTES)
            .ok_or("aggregate wire byte budget exceeded")?;
        Ok(())
    }
}

fn configure(stream: &TcpStream) -> Result<(), String> {
    stream.set_read_timeout(Some(TIMEOUT)).map_err(io_error)?;
    stream.set_write_timeout(Some(TIMEOUT)).map_err(io_error)?;
    stream.set_nodelay(true).map_err(io_error)
}

fn io_error(error: std::io::Error) -> String {
    format!("block transport: {error}")
}

fn encode<T: Serialize>(value: &T, limit: usize) -> Result<Vec<u8>, String> {
    // All callers supply already bounded descriptors or blocks. The writer also
    // bounds the serialized allocation so a rejected response cannot allocate
    // past the frame limit before reporting the error.
    struct Bounded(Vec<u8>, usize);
    impl Write for Bounded {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            let length = self
                .0
                .len()
                .checked_add(bytes.len())
                .ok_or_else(|| std::io::Error::other("frame length overflow"))?;
            if length > self.1 {
                return Err(std::io::Error::other("frame byte budget exceeded"));
            }
            self.0.extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut output = Bounded(Vec::new(), limit.min(probe::MAX_FRAME));
    serde_json::to_writer(&mut output, value)
        .map_err(|error| format!("encode bounded frame: {error}"))?;
    Ok(output.0)
}

fn send<T: Serialize>(
    stream: &mut impl Write,
    value: &T,
    budget: &mut WireBudget,
) -> Result<(), String> {
    let bytes = encode(value, probe::MAX_FRAME)?;
    budget.add(bytes.len())?;
    stream
        .write_all(&(bytes.len() as u32).to_le_bytes())
        .map_err(io_error)?;
    stream.write_all(&bytes).map_err(io_error)
}

fn receive<T: DeserializeOwned + Serialize>(
    stream: &mut impl Read,
    limit: usize,
    budget: &mut WireBudget,
) -> Result<T, String> {
    let mut header = [0; 4];
    stream.read_exact(&mut header).map_err(io_error)?;
    let length = u32::from_le_bytes(header) as usize;
    if length == 0 || length > limit.min(probe::MAX_FRAME) {
        return Err("frame length outside byte budget".into());
    }
    budget.add(length)?;
    let mut bytes = vec![0; length];
    stream.read_exact(&mut bytes).map_err(io_error)?;
    let value: T =
        serde_json::from_slice(&bytes).map_err(|error| format!("decode bounded frame: {error}"))?;
    if encode(&value, limit)? != bytes {
        return Err("frame must use the canonical JSON encoding".into());
    }
    Ok(value)
}

fn reply(stream: &mut TcpStream, budget: &mut WireBudget) -> Result<Reply, String> {
    let response = receive(stream, probe::MAX_FRAME, budget)?;
    match response {
        Reply::Error { message } => Err(message),
        value => Ok(value),
    }
}

/// Digest of the exact ordered F64 bits retained by the child. The independently
/// pinned manifest binds this order to source identity, tensor names and rows.
pub fn payload_digest(values: &[blocks::Block]) -> String {
    let mut digest = Sha256::new();
    digest.update(b"BML diagnostic loaded partition v1\0");
    for block in values {
        for value in &block.weights_bits {
            digest.update(value.to_le_bytes());
        }
    }
    format!("{:x}", digest.finalize())
}

/// Reconstruct only the assigned rows for the separate small execution control.
/// Reject large matrices before expanding F64 arrays; successful loading alone
/// does not enlarge the old execution-preparation quotas.
pub fn owned_matrices(loaded: &blocks::Loaded) -> Result<Vec<probe::Matrix>, String> {
    let mut matrices = Vec::with_capacity(loaded.manifest.matrices.len());
    for (index, spec) in loaded.manifest.matrices.iter().enumerate() {
        let rows = spec
            .row_end
            .checked_sub(spec.row_start)
            .ok_or("invalid owned range")?;
        let count = rows.checked_mul(spec.cols).ok_or("owned shape overflow")?;
        if rows == 0 || spec.cols == 0 || count > blocks::MAX_BLOCK_VALUES {
            return Err(format!(
                "execution preparation: {} exceeds unchanged 100k-value small-control matrix cap; loaded weights are not execution admission",
                spec.name
            ));
        }
        let mut weights = Vec::with_capacity(count);
        let mut next_row = spec.row_start;
        for block in loaded
            .blocks
            .iter()
            .filter(|block| block.matrix_index == index)
        {
            if block.row_start != next_row
                || block.rows.checked_mul(spec.cols) != Some(block.weights_bits.len())
            {
                return Err("owned block coverage mismatch".into());
            }
            next_row = next_row
                .checked_add(block.rows)
                .ok_or("owned row overflow")?;
            if next_row > spec.row_end {
                return Err("owned block exceeds assigned rows".into());
            }
            weights.extend(block.weights_bits.iter().copied().map(f64::from_bits));
        }
        if next_row != spec.row_end || weights.len() != count {
            return Err("owned block coverage incomplete".into());
        }
        matrices.push(probe::Matrix {
            name: spec.name.clone(),
            rows,
            cols: spec.cols,
            weights,
        });
    }
    Ok(matrices)
}

struct OwnedChild(Child);

impl Drop for OwnedChild {
    fn drop(&mut self) {
        // The Child handle was created here, never obtained from a PID supplied
        // by the socket. This cleanup cannot target another process tree.
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct NativeClient {
    receipt: NativeReceipt,
    next_request_id: u64,
    cumulative_macs: usize,
    cumulative_logical_macs: usize,
}

pub struct Remote {
    stream: TcpStream,
    child: OwnedChild,
    pub receipt: Receipt,
    prepared: bool,
    native: Option<NativeClient>,
    failed: bool,
}

impl Remote {
    pub fn spawn(plan: &blocks::Plan, cpu: usize) -> Result<Self, String> {
        // Check the externally expected manifest identity before launching a
        // process, while payload validation still happens independently in it.
        blocks::Receiver::new(
            plan.manifest.clone(),
            &plan.digest,
            &plan.manifest.source_sha256,
            plan.manifest.context,
            plan.manifest.part,
        )?;
        let listener = TcpListener::bind("127.0.0.1:0").map_err(io_error)?;
        listener.set_nonblocking(true).map_err(io_error)?;
        let address = listener.local_addr().map_err(io_error)?;
        let mut child = OwnedChild(
            Command::new("taskset")
                .args(["--cpu-list", &cpu.to_string()])
                .arg(std::env::current_exe().map_err(io_error)?)
                .args([
                    "--ignored",
                    "--exact",
                    "fragment_block_child",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env("BML_BLOCK_ADDR", address.to_string())
                .env("BML_BLOCK_DIGEST", &plan.digest)
                .env("BML_BLOCK_SOURCE", &plan.manifest.source_sha256)
                .env("BML_BLOCK_CONTEXT", plan.manifest.context.to_string())
                .env("BML_BLOCK_PART", plan.manifest.part.to_string())
                .stdout(Stdio::null())
                .stderr(Stdio::inherit())
                .spawn()
                .map_err(io_error)?,
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut stream = loop {
            if child.0.try_wait().map_err(io_error)?.is_some() {
                return Err("block child exited before connecting".into());
            }
            match listener.accept() {
                Ok((stream, peer)) if peer.ip().is_loopback() => break stream,
                Ok(_) => return Err("block child peer must be loopback".into()),
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    if Instant::now() >= deadline {
                        return Err("block child connect timeout".into());
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(error) => return Err(io_error(error)),
            }
        };
        configure(&stream)?;
        let mut budget = WireBudget::default();
        match reply(&mut stream, &mut budget)? {
            Reply::Hello { pid } if pid == child.0.id() => {}
            _ => return Err("block child PID handshake mismatch".into()),
        }
        send(&mut stream, &plan.manifest, &mut budget)?;
        if !matches!(reply(&mut stream, &mut budget)?, Reply::Accepted) {
            return Err("expected manifest acceptance".into());
        }
        for block in &plan.blocks {
            send(&mut stream, block, &mut budget)?;
            if !matches!(reply(&mut stream, &mut budget)?, Reply::BlockAccepted { index } if index == block.index)
            {
                return Err("block acknowledgement order mismatch".into());
            }
        }
        send(
            &mut stream,
            &Commit {
                manifest_digest: plan.digest.clone(),
            },
            &mut budget,
        )?;
        let before_receipt = budget.0;
        let receipt = match reply(&mut stream, &mut budget)? {
            Reply::Loaded { receipt } => receipt,
            _ => return Err("expected committed-weight receipt".into()),
        };
        if receipt.pid != child.0.id()
            || receipt.cpu != cpu as i32
            || receipt.affinity != cpu.to_string()
            || receipt.source_sha256 != plan.manifest.source_sha256
            || receipt.manifest_digest != plan.digest
            || receipt.context != plan.manifest.context
            || receipt.part != plan.manifest.part
            || receipt.matrix_count != plan.manifest.matrices.len()
            || receipt.block_count != plan.blocks.len()
            || receipt.owned_values != plan.manifest.total_values
            || receipt.owned_payload_bytes != plan.manifest.total_payload_bytes
            || receipt.matrices != plan.manifest.matrices
            || receipt.payload_digest != payload_digest(&plan.blocks)
            || receipt.wire_bytes_before_receipt != before_receipt
            || receipt.execution_prepared
        {
            return Err(
                "committed-weight receipt does not match expected ownership/binding".into(),
            );
        }
        if child.0.try_wait().map_err(io_error)?.is_some() {
            return Err("block child exited after loading".into());
        }
        Ok(Self {
            stream,
            child,
            receipt,
            prepared: false,
            native: None,
            failed: false,
        })
    }

    fn exchange(&mut self, request: Request) -> Result<Reply, String> {
        if self.failed {
            return Err("block worker connection is invalidated".into());
        }
        let mut budget = WireBudget::default();
        let outcome = send(&mut self.stream, &request, &mut budget)
            .and_then(|()| reply(&mut self.stream, &mut budget));
        if outcome.is_err() {
            self.failed = true;
        }
        outcome
    }

    pub fn prepare_execution(&mut self) -> Result<(), String> {
        match self.exchange(Request::PrepareExecution {
            context: self.receipt.context,
            part: self.receipt.part,
        })? {
            Reply::ExecutionPrepared => {
                self.prepared = true;
                Ok(())
            }
            _ => {
                self.failed = true;
                Err("expected execution-prepared acknowledgement".into())
            }
        }
    }

    /// Opt-in preparation; the legacy command remains the default. A legacy
    /// acknowledgement cannot make this method report scheduler readiness.
    pub fn prepare_scheduled_execution(&mut self) -> Result<ScheduledReceipt, String> {
        let response = self.exchange(Request::PrepareScheduledExecution {
            context: self.receipt.context,
            part: self.receipt.part,
        })?;
        match scheduled_ack(
            response,
            &self.receipt.source_sha256,
            &self.receipt.manifest_digest,
            self.receipt.context,
            self.receipt.part,
        ) {
            Ok(receipt) => {
                self.prepared = true;
                Ok(receipt)
            }
            Err(error) => {
                self.failed = true;
                Err(error)
            }
        }
    }

    pub fn prepare_native_execution(&mut self) -> Result<NativeReceipt, String> {
        let response = self.exchange(Request::PrepareNativeExecution {
            context: self.receipt.context,
            part: self.receipt.part,
        })?;
        match native_ack(
            response,
            &self.receipt.source_sha256,
            &self.receipt.manifest_digest,
            self.receipt.context,
            self.receipt.part,
        ) {
            Ok(receipt) => {
                self.native = Some(NativeClient {
                    receipt: receipt.clone(),
                    next_request_id: 0,
                    cumulative_macs: 0,
                    cumulative_logical_macs: 0,
                });
                self.prepared = true;
                Ok(receipt)
            }
            Err(error) => {
                self.failed = true;
                Err(error)
            }
        }
    }

    pub fn run(
        &mut self,
        name: &str,
        inputs: &[f64],
        repeats: u32,
    ) -> Result<probe::Measurement, String> {
        if !self.prepared || self.failed {
            self.failed = true;
            return Err("execution has not been prepared on a live connection".into());
        }
        if self.native.is_some() {
            self.failed = true;
            return Err("symbolic Run cannot use the native backend".into());
        }
        match self.exchange(Request::Run {
            context: self.receipt.context,
            part: self.receipt.part,
            name: name.into(),
            inputs_bits: inputs.iter().map(|value| value.to_bits()).collect(),
            repeats,
        })? {
            Reply::Measurement { measurement } => Ok(measurement),
            _ => {
                self.failed = true;
                Err("expected bounded projection measurement".into())
            }
        }
    }

    pub fn run_native(
        &mut self,
        name: &str,
        inputs: &[f64],
        repeats: u32,
    ) -> Result<native::NativeMeasurement, String> {
        let result = self.run_native_inner(name, inputs, repeats);
        if result.is_err() {
            self.failed = true;
        }
        result
    }

    fn run_native_inner(
        &mut self,
        name: &str,
        inputs: &[f64],
        repeats: u32,
    ) -> Result<native::NativeMeasurement, String> {
        native_run_guard(
            self.prepared && !self.failed && self.native.is_some(),
            repeats,
        )?;
        let state = self.native.as_ref().ok_or("native backend not prepared")?;
        let spec = self
            .receipt
            .matrices
            .iter()
            .find(|spec| spec.name == name)
            .ok_or("unknown native projection")?
            .clone();
        if inputs.len() != spec.cols || inputs.iter().any(|value| !value.is_finite()) {
            return Err("native input shape or finite-value contract rejected".into());
        }
        let request_id = state.next_request_id;
        let next_request = request_id
            .checked_add(1)
            .ok_or("native request ID exhausted")?;
        let generation_id = state.receipt.generation_id.clone();
        let owned_macs = spec
            .row_end
            .checked_sub(spec.row_start)
            .and_then(|rows| rows.checked_mul(spec.cols))
            .ok_or("native owned MAC overflow")?;
        let logical_macs = spec
            .rows
            .checked_mul(spec.cols)
            .ok_or("native logical MAC overflow")?;
        let next_owned = state
            .cumulative_macs
            .checked_add(owned_macs)
            .ok_or("native cumulative MAC overflow")?;
        let next_logical = state
            .cumulative_logical_macs
            .checked_add(logical_macs)
            .filter(|&value| value <= state.receipt.engine_mac_limit)
            .ok_or("native lifetime logical MAC budget exhausted")?;
        if logical_macs > state.receipt.projection_mac_limit {
            return Err("native complete projection MAC budget exceeded".into());
        }
        let response = self.exchange(Request::RunNative {
            context: self.receipt.context,
            part: self.receipt.part,
            generation_id: generation_id.clone(),
            request_id,
            name: name.into(),
            inputs_bits: inputs.iter().map(|value| value.to_bits()).collect(),
            repeats,
        })?;
        let measurement = match response {
            Reply::NativeMeasurement {
                generation_id: actual,
                request_id: actual_id,
                measurement,
            } => {
                native_request_binding(&actual, &generation_id, actual_id, request_id)?;
                measurement
            }
            _ => return Err("expected native measurement for this generation/request".into()),
        };
        validate_native_shape(&spec, &measurement)?;
        if measurement.name != name
            || measurement.source_sha256 != self.receipt.source_sha256
            || measurement.context != self.receipt.context
            || measurement.part != self.receipt.part
            || measurement.pid != self.receipt.pid
            || measurement.repeats != 1
            || measurement.cumulative_macs != next_owned
            || measurement.cumulative_logical_macs_reserved != next_logical
        {
            return Err("native measurement identity or cumulative MAC mismatch".into());
        }
        let state = self.native.as_mut().ok_or("native backend disappeared")?;
        state.next_request_id = next_request;
        state.cumulative_macs = next_owned;
        state.cumulative_logical_macs = next_logical;
        Ok(measurement)
    }

    pub fn finish(mut self) -> Result<(), String> {
        if !matches!(self.exchange(Request::Shutdown)?, Reply::Closed) {
            return Err("expected shutdown acknowledgement".into());
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(status) = self.child.0.try_wait().map_err(io_error)? {
                return if status.success() {
                    Ok(())
                } else {
                    Err(format!("block child failed: {status}"))
                };
            }
            if Instant::now() >= deadline {
                return Err("block child shutdown timeout".into());
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

fn binding(context: u32, part: u8, expected_context: u32, expected_part: u8) -> Result<(), String> {
    if context != expected_context || part != expected_part {
        return Err("execution request changed the fixed context or owned partition".into());
    }
    Ok(())
}

fn scheduled_ack(
    response: Reply,
    source: &str,
    digest: &str,
    context: u32,
    part: u8,
) -> Result<ScheduledReceipt, String> {
    match response {
        Reply::ScheduledExecutionPrepared { receipt }
            if receipt.profile == SCHEDULED_PROFILE
                && receipt.source_sha256 == source
                && receipt.manifest_digest == digest
                && receipt.context == context
                && receipt.part == part =>
        {
            Ok(receipt)
        }
        _ => Err("expected scheduler acknowledgement with the fixed profile and identity".into()),
    }
}

fn native_ack(
    response: Reply,
    source: &str,
    digest: &str,
    context: u32,
    part: u8,
) -> Result<NativeReceipt, String> {
    match response {
        Reply::NativeExecutionPrepared { receipt }
            if receipt.profile == NATIVE_PROFILE
                && receipt.source_sha256 == source
                && receipt.manifest_digest == digest
                && receipt.context == context
                && receipt.part == part
                && receipt.generation_id.len() == 64
                && receipt
                    .generation_id
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                && (1..=native::MAX_ENGINE_MACS).contains(&receipt.engine_mac_limit)
                && receipt.projection_mac_limit == native::MAX_PROJECTION_MACS
                && receipt.stats["profile"] == NATIVE_PROFILE
                && receipt.stats["source_sha256"] == source
                && receipt.stats["context"].as_u64() == Some(u64::from(context))
                && receipt.stats["part"].as_u64() == Some(u64::from(part))
                && receipt.stats["engine_mac_limit"].as_u64()
                    == Some(receipt.engine_mac_limit as u64)
                && receipt.stats["projection_mac_limit"].as_u64()
                    == Some(receipt.projection_mac_limit as u64)
                && receipt.stats["logical_macs_reserved"].as_u64() == Some(0)
                && receipt.stats["macs_evaluated"].as_u64() == Some(0)
                && receipt.stats["invalidated"] == false =>
        {
            Ok(receipt)
        }
        _ => Err(
            "expected native acknowledgement with fixed profile/identity and declared MAC limits"
                .into(),
        ),
    }
}

fn native_run_guard(native_selected: bool, repeats: u32) -> Result<(), String> {
    if !native_selected || repeats != 1 {
        return Err("native Run requires the live native backend and repeats exactly 1".into());
    }
    Ok(())
}

fn native_request_binding(
    actual_generation: &str,
    expected_generation: &str,
    actual_request: u64,
    expected_request: u64,
) -> Result<(), String> {
    if actual_generation != expected_generation || actual_request != expected_request {
        return Err("native generation or request sequence mismatch".into());
    }
    Ok(())
}

fn validate_native_shape(
    spec: &blocks::MatrixSpec,
    result: &native::NativeMeasurement,
) -> Result<(), String> {
    let rows = spec
        .row_end
        .checked_sub(spec.row_start)
        .ok_or("native owned range invalid")?;
    let macs = rows
        .checked_mul(spec.cols)
        .ok_or("native owned MAC overflow")?;
    let logical = spec
        .rows
        .checked_mul(spec.cols)
        .ok_or("native logical MAC overflow")?;
    if result.rows != rows
        || result.full_rows != spec.rows
        || result.cols != spec.cols
        || result.output.len() != rows
        || result.output.iter().any(|value| !value.is_finite())
        || result.macs != macs
        || result.logical_macs_reserved != logical
        || result.blocks == 0
        || result.blocks != result.progress.len()
        || result.blocks > blocks::MAX_BLOCKS
    {
        return Err("native measurement shape, finite output or MAC mismatch".into());
    }
    let mut cursor = spec.row_start;
    for progress in &result.progress {
        let count = progress
            .row_end
            .checked_sub(progress.row_start)
            .ok_or("native progress reversed rows")?;
        if progress.row_start != cursor
            || count == 0
            || count > blocks::MAX_BLOCK_ROWS
            || progress.row_end > spec.row_end
            || progress.cumulative_macs
                != (progress.row_end - spec.row_start)
                    .checked_mul(spec.cols)
                    .ok_or("native progress MAC overflow")?
        {
            return Err("native progress does not cover the owned rows in order".into());
        }
        cursor = progress.row_end;
    }
    if cursor != spec.row_end {
        return Err("native progress coverage incomplete".into());
    }
    Ok(())
}

fn native_generation_id(digest: &str, context: u32, part: u8) -> String {
    let mut hash = Sha256::new();
    hash.update(b"BML native diagnostic generation v1\0");
    hash.update(NATIVE_PROFILE.as_bytes());
    hash.update(digest.as_bytes());
    hash.update(std::process::id().to_le_bytes());
    hash.update(probe::mono_ns().to_le_bytes());
    hash.update(context.to_le_bytes());
    hash.update([part]);
    format!("{:x}", hash.finalize())
}

fn current_affinity() -> Result<String, String> {
    std::fs::read_to_string("/proc/thread-self/status")
        .map_err(io_error)?
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:").map(str::trim))
        .map(str::to_owned)
        .ok_or_else(|| "cannot read own worker affinity".into())
}

/// Validate the complete logical projection without reading another worker's
/// weights. This uses the same 32-row schedule and bytecode as the execution
/// control, including each graph's final One; slicing rows cannot reset it.
fn logical_shape_steps(rows: usize, cols: usize) -> Result<usize, String> {
    let values = rows.checked_mul(cols).ok_or("logical shape overflow")?;
    if rows < 2 || cols == 0 || values > blocks::MAX_BLOCK_VALUES {
        return Err("logical execution preparation exceeds unchanged 100k-value matrix cap".into());
    }
    const ROWS_PER_GRAPH: usize = 32;
    let complete = rows / ROWS_PER_GRAPH;
    let remainder = rows % ROWS_PER_GRAPH;
    let complete_steps = if complete == 0 {
        0
    } else {
        chunk_shape_steps(ROWS_PER_GRAPH, cols)?
            .checked_mul(complete)
            .ok_or("logical projection step count overflow")?
    };
    let tail_steps = if remainder == 0 {
        0
    } else {
        chunk_shape_steps(remainder, cols)?
    };
    let total = complete_steps
        .checked_add(tail_steps)
        .ok_or("logical projection step count overflow")?;
    if total > probe::MAX_SAMPLE_STEPS {
        return Err(format!(
            "complete logical projection requires {total} steps, exceeding unchanged {} limit before partitioning",
            probe::MAX_SAMPLE_STEPS
        ));
    }
    Ok(total)
}

fn chunk_shape_steps(rows: usize, cols: usize) -> Result<usize, String> {
    let values = rows
        .checked_mul(cols)
        .ok_or("logical chunk shape overflow")?;
    let slot_size = values
        .max(cols)
        .max(rows)
        .checked_add(8)
        .ok_or("logical chunk buffer overflow")?;
    let checked = compile_matmul_fragment_checked(
        "logical-budget-preflight",
        0,
        2,
        u32::try_from(slot_size).map_err(|_| "logical chunk slot size overflow")?,
        u32::try_from(rows).map_err(|_| "logical chunk row count overflow")?,
        u32::try_from(cols).map_err(|_| "logical chunk column count overflow")?,
        MatmulBounds {
            input: 4.0,
            weight: 4.0,
        },
    )
    .map_err(|error| format!("logical shape compilation: {error}"))?;
    let mut fragment = checked.operation().fragment.clone();
    fragment.ops.push(RpnOp::One);
    if fragment.byte_size() > 32_768 {
        return Err("logical chunk exceeds unchanged 32-KiB opcode budget".into());
    }
    let graph = ValidatedGraph::new(
        BmlGraph {
            fragments: vec![fragment],
            const_pool: checked.constants().to_vec(),
            threshold: 32_768,
        },
        0,
        3,
        slot_size,
        GraphLimits::default(),
    )
    .map_err(|error| format!("logical shape exceeds unchanged GraphLimits: {error}"))?;
    Ok(graph.execution_steps())
}

fn validate_repeated_logical_steps(steps: usize, repeats: u32) -> Result<(), String> {
    if !(1..=2048).contains(&repeats)
        || steps
            .checked_mul(repeats as usize)
            .is_none_or(|total| total > probe::MAX_SAMPLE_STEPS)
    {
        return Err(
            "repeated complete logical projection exceeds unchanged sample step budget".into(),
        );
    }
    Ok(())
}

enum Backend {
    Legacy {
        engine: probe::Engine,
        logical_steps: HashMap<String, usize>,
    },
    Scheduled(scheduler::Engine),
    Native {
        engine: native::Engine,
        generation_id: String,
        next_request_id: u64,
    },
}

fn serve(
    stream: &mut TcpStream,
    digest: &str,
    source: &str,
    context: u32,
    part: u8,
    budget: &mut WireBudget,
) -> Result<(), String> {
    send(
        stream,
        &Reply::Hello {
            pid: std::process::id(),
        },
        budget,
    )?;
    let manifest: blocks::Manifest = receive(stream, blocks::MAX_METADATA_BYTES, budget)?;
    let count = manifest.blocks.len();
    let mut receiver = blocks::Receiver::new(manifest, digest, source, context, part)?;
    send(stream, &Reply::Accepted, budget)?;
    for expected in 0..count {
        let block: blocks::Block = receive(stream, probe::MAX_FRAME, budget)?;
        receiver.accept_block(block)?;
        send(stream, &Reply::BlockAccepted { index: expected }, budget)?;
    }
    let commit: Commit = receive(stream, probe::MAX_FRAME, budget)?;
    if commit.manifest_digest != digest {
        return Err("Commit changed expected manifest digest".into());
    }
    let loaded = receiver.finish()?;
    // No pointers cross this synchronous libc call; -1 is an explicit error.
    let cpu = unsafe { libc::sched_getcpu() };
    if cpu < 0 {
        return Err("cannot query worker CPU".into());
    }
    let receipt = Receipt {
        pid: std::process::id(),
        cpu,
        affinity: current_affinity()?,
        source_sha256: source.into(),
        manifest_digest: digest.into(),
        context,
        part,
        matrix_count: loaded.manifest.matrices.len(),
        block_count: loaded.blocks.len(),
        owned_values: loaded.manifest.total_values,
        owned_payload_bytes: loaded.manifest.total_payload_bytes,
        payload_digest: payload_digest(&loaded.blocks),
        matrices: loaded.manifest.matrices.clone(),
        wire_bytes_before_receipt: budget.0,
        execution_prepared: false,
    };
    send(stream, &Reply::Loaded { receipt }, budget)?;
    let mut loaded = Some(loaded);
    let mut backend = None;
    loop {
        // Execution frames retain the frame cap. This layer checks complete
        // logical projection/repeat costs; Engine also checks the owned range.
        let mut budget = WireBudget::default();
        let request: Request = receive(stream, probe::MAX_FRAME, &mut budget)?;
        match request {
            Request::PrepareExecution {
                context: requested,
                part: owned,
            } => {
                binding(requested, owned, context, part)?;
                let weights = loaded.as_ref().ok_or("execution already prepared")?;
                let expected_steps: HashMap<_, _> = weights
                    .manifest
                    .matrices
                    .iter()
                    .map(|spec| {
                        logical_shape_steps(spec.rows, spec.cols)
                            .map(|steps| (spec.name.clone(), steps))
                    })
                    .collect::<Result<_, _>>()?;
                let matrices = owned_matrices(weights)?;
                let engine = terminal_panic_boundary(|| probe::Engine::try_new_owned(&matrices))??;
                loaded = None;
                backend = Some(Backend::Legacy {
                    engine,
                    logical_steps: expected_steps,
                });
                send(stream, &Reply::ExecutionPrepared, &mut budget)?;
            }
            Request::PrepareScheduledExecution {
                context: requested,
                part: owned,
            } => {
                binding(requested, owned, context, part)?;
                let weights = loaded.as_ref().ok_or("execution already prepared")?;
                // Inspect complete logical shapes before taking ownership. The
                // constructor then verifies the loaded package independently;
                // a failure consumes/drops its weights and closes this worker.
                // No clone, fallback, partial backend, or readiness ACK occurs.
                for matrix in &weights.manifest.matrices {
                    let profile = scheduler::shape_profile(matrix.rows, matrix.cols)?;
                    if let Some(error) = profile.first_error {
                        return Err(format!(
                            "scheduled logical projection {}: {error}",
                            matrix.name
                        ));
                    }
                }
                let weights = loaded.take().ok_or("execution already prepared")?;
                let engine = terminal_panic_boundary(|| scheduler::Engine::from_loaded(weights))??;
                let receipt = ScheduledReceipt {
                    profile: SCHEDULED_PROFILE.into(),
                    source_sha256: source.into(),
                    manifest_digest: digest.into(),
                    context,
                    part,
                    stats: engine.stats(),
                };
                backend = Some(Backend::Scheduled(engine));
                send(
                    stream,
                    &Reply::ScheduledExecutionPrepared { receipt },
                    &mut budget,
                )?;
            }
            Request::PrepareNativeExecution {
                context: requested,
                part: owned,
            } => {
                binding(requested, owned, context, part)?;
                let weights = loaded.as_ref().ok_or("execution already prepared")?;
                for matrix in &weights.manifest.matrices {
                    native::profile(matrix.rows, matrix.cols)?;
                }
                let weights = loaded.take().ok_or("execution already prepared")?;
                let engine = terminal_panic_boundary(|| native::Engine::from_loaded(weights))??;
                let stats = engine.stats();
                let engine_mac_limit = stats["engine_mac_limit"]
                    .as_u64()
                    .and_then(|value| usize::try_from(value).ok())
                    .ok_or("native constructor omitted its lifetime MAC limit")?;
                let projection_mac_limit = stats["projection_mac_limit"]
                    .as_u64()
                    .and_then(|value| usize::try_from(value).ok())
                    .ok_or("native constructor omitted its projection MAC limit")?;
                let generation_id = native_generation_id(digest, context, part);
                let receipt = NativeReceipt {
                    profile: NATIVE_PROFILE.into(),
                    source_sha256: source.into(),
                    manifest_digest: digest.into(),
                    context,
                    part,
                    generation_id: generation_id.clone(),
                    engine_mac_limit,
                    projection_mac_limit,
                    stats,
                };
                backend = Some(Backend::Native {
                    engine,
                    generation_id,
                    next_request_id: 0,
                });
                send(
                    stream,
                    &Reply::NativeExecutionPrepared { receipt },
                    &mut budget,
                )?;
            }
            Request::Run {
                context: requested,
                part: owned,
                name,
                inputs_bits,
                repeats,
            } => {
                binding(requested, owned, context, part)?;
                let backend = backend.as_mut().ok_or("Run before execution preparation")?;
                let inputs: Vec<_> = inputs_bits.into_iter().map(f64::from_bits).collect();
                // The legacy diagnostic evaluator reports invalid numeric inputs
                // and quotas through assertions. Convert only the error boundary
                // to a terminal transport failure; never retry or return outputs.
                let measurement = match backend {
                    Backend::Legacy {
                        engine,
                        logical_steps,
                    } => {
                        let steps = logical_steps
                            .get(&name)
                            .ok_or("unknown logical projection")?;
                        validate_repeated_logical_steps(*steps, repeats)?;
                        terminal_panic_boundary(|| engine.run(&name, 0, &inputs, repeats))?
                    }
                    Backend::Scheduled(engine) => {
                        terminal_panic_boundary(|| engine.run(&name, &inputs, repeats))??
                    }
                    Backend::Native { .. } => {
                        return Err("symbolic Run cannot use the native backend".into())
                    }
                };
                send(stream, &Reply::Measurement { measurement }, &mut budget)?;
            }
            Request::RunNative {
                context: requested,
                part: owned,
                generation_id: requested_generation,
                request_id,
                name,
                inputs_bits,
                repeats,
            } => {
                binding(requested, owned, context, part)?;
                let Some(Backend::Native {
                    engine,
                    generation_id,
                    next_request_id,
                }) = backend.as_mut()
                else {
                    return Err("native Run requires the explicitly prepared native backend".into());
                };
                native_run_guard(true, repeats)?;
                native_request_binding(
                    &requested_generation,
                    generation_id,
                    request_id,
                    *next_request_id,
                )?;
                let next = request_id
                    .checked_add(1)
                    .ok_or("native request ID exhausted")?;
                let inputs: Vec<_> = inputs_bits.into_iter().map(f64::from_bits).collect();
                let measurement = terminal_panic_boundary(|| engine.run(&name, &inputs, repeats))??;
                *next_request_id = next;
                send(
                    stream,
                    &Reply::NativeMeasurement {
                        generation_id: generation_id.clone(),
                        request_id,
                        measurement,
                    },
                    &mut budget,
                )?;
            }
            Request::Shutdown => {
                send(stream, &Reply::Closed, &mut budget)?;
                return Ok(());
            }
        }
    }
}

fn terminal_panic_boundary<T>(work: impl FnOnce() -> T) -> Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).map_err(|payload| {
        let message = payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| payload.downcast_ref::<&str>().copied())
            .unwrap_or("projection rejected");
        format!("bounded projection failed; worker invalidated: {message}")
    })
}

pub fn child_main() -> Result<(), String> {
    let variable = |key| std::env::var(key).map_err(|error| format!("{key}: {error}"));
    let address: std::net::SocketAddr = variable("BML_BLOCK_ADDR")?
        .parse()
        .map_err(|error| format!("block address: {error}"))?;
    if !address.ip().is_loopback() {
        return Err("block address must be loopback".into());
    }
    let digest = variable("BML_BLOCK_DIGEST")?;
    let source = variable("BML_BLOCK_SOURCE")?;
    let context: u32 = variable("BML_BLOCK_CONTEXT")?
        .parse()
        .map_err(|_| "invalid expected context")?;
    let part: u8 = variable("BML_BLOCK_PART")?
        .parse()
        .map_err(|_| "invalid expected partition")?;
    let mut stream =
        TcpStream::connect_timeout(&address, Duration::from_secs(5)).map_err(io_error)?;
    configure(&stream)?;
    let mut initialization_budget = WireBudget::default();
    let result = serve(
        &mut stream,
        &digest,
        &source,
        context,
        part,
        &mut initialization_budget,
    );
    if let Err(error) = &result {
        // One bounded terminal error response; close the connection immediately.
        // An exhausted quota never enables another receive/Run attempt.
        let _ = send(
            &mut stream,
            &Reply::Error {
                message: error.clone(),
            },
            &mut initialization_budget,
        );
    }
    result
}

#[cfg(test)]
mod wire_contracts {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn oversized_header_rejects_before_reading_a_body() {
        let header = ((probe::MAX_FRAME + 1) as u32).to_le_bytes();
        let mut bytes = Cursor::new(header);
        let result: Result<Commit, _> =
            receive(&mut bytes, probe::MAX_FRAME, &mut WireBudget::default());
        assert!(result.err().unwrap().contains("frame length"));
        assert_eq!(bytes.position(), 4);
    }

    #[test]
    fn canonical_wire_and_aggregate_budget_are_enforced() {
        let body = br#"{ "manifest_digest": "unchanged" }"#;
        let mut bytes = (body.len() as u32).to_le_bytes().to_vec();
        bytes.extend_from_slice(body);
        let result: Result<Commit, _> = receive(
            &mut Cursor::new(bytes),
            probe::MAX_FRAME,
            &mut WireBudget::default(),
        );
        assert!(result.err().unwrap().contains("canonical JSON"));
        let mut budget = WireBudget(blocks::MAX_AGGREGATE_FRAME_BYTES - 4);
        assert!(budget.add(1).is_err());
    }

    #[test]
    fn fixed_context_and_partition_cannot_be_changed_for_execution() {
        assert!(binding(8, 1, 8, 1).is_ok());
        assert!(binding(7, 1, 8, 1).is_err());
        assert!(binding(8, 2, 8, 1).is_err());
    }

    #[test]
    fn run_cannot_replace_the_commit_phase() {
        let request = Request::Run {
            context: 8,
            part: 1,
            name: "projection".into(),
            inputs_bits: vec![1.0f64.to_bits()],
            repeats: 1,
        };
        let mut wire = Vec::new();
        send(&mut wire, &request, &mut WireBudget::default()).unwrap();
        let result: Result<Commit, _> = receive(
            &mut Cursor::new(wire),
            probe::MAX_FRAME,
            &mut WireBudget::default(),
        );
        assert!(result.err().unwrap().contains("decode bounded frame"));
    }

    #[test]
    fn logical_projection_budget_cannot_be_split_between_workers() {
        assert!(logical_shape_steps(2, 4).unwrap() < probe::MAX_SAMPLE_STEPS);
        let half = logical_shape_steps(8_000, 4).unwrap();
        assert_eq!(half, 61_136_500);
        let error = logical_shape_steps(16_000, 4).unwrap_err();
        assert!(error.contains("122273000"), "{error}");
        assert!(error.contains("before partitioning"), "{error}");
        // Repeats use the complete logical cost, not this worker's smaller range.
        assert!(validate_repeated_logical_steps(half, 1).is_ok());
        assert!(validate_repeated_logical_steps(half, 2).is_err());
        assert!(validate_repeated_logical_steps(half, 0).is_err());
        assert!(validate_repeated_logical_steps(usize::MAX, 2).is_err());
    }

    #[test]
    fn scheduler_ack_requires_explicit_profile_and_fixed_binding() {
        let source = "0".repeat(64);
        let digest = "1".repeat(64);
        assert_eq!(
            encode(&Reply::ExecutionPrepared, probe::MAX_FRAME).unwrap(),
            br#"{"kind":"ExecutionPrepared"}"#
        );
        assert!(scheduled_ack(Reply::ExecutionPrepared, &source, &digest, 8, 1).is_err());
        let valid = ScheduledReceipt {
            profile: SCHEDULED_PROFILE.into(),
            source_sha256: source.clone(),
            manifest_digest: digest.clone(),
            context: 8,
            part: 1,
            stats: serde_json::json!({"inference_executed": false}),
        };
        assert!(scheduled_ack(
            Reply::ScheduledExecutionPrepared {
                receipt: valid.clone()
            },
            &source,
            &digest,
            8,
            1
        )
        .is_ok());
        for index in 0..5 {
            let mut invalid = valid.clone();
            match index {
                0 => invalid.profile = "legacy".into(),
                1 => invalid.source_sha256 = "2".repeat(64),
                2 => invalid.manifest_digest = "3".repeat(64),
                3 => invalid.context = 7,
                _ => invalid.part = 2,
            }
            assert!(scheduled_ack(
                Reply::ScheduledExecutionPrepared { receipt: invalid },
                &source,
                &digest,
                8,
                1
            )
            .is_err());
        }
    }

    fn native_receipt_fixture() -> NativeReceipt {
        NativeReceipt {
            profile: NATIVE_PROFILE.into(),
            source_sha256: "0".repeat(64),
            manifest_digest: "1".repeat(64),
            context: 8,
            part: 2,
            generation_id: "2".repeat(64),
            engine_mac_limit: native::MAX_ENGINE_MACS,
            projection_mac_limit: native::MAX_PROJECTION_MACS,
            stats: serde_json::json!({"profile":NATIVE_PROFILE,"source_sha256":"0".repeat(64),
                "context":8,"part":2,"engine_mac_limit":native::MAX_ENGINE_MACS,
                "projection_mac_limit":native::MAX_PROJECTION_MACS,"logical_macs_reserved":0,
                "macs_evaluated":0,"invalidated":false}),
        }
    }

    #[test]
    fn native_ack_is_distinct_and_requires_bound_profile_identity_and_limits() {
        let valid = native_receipt_fixture();
        let check = |reply| native_ack(reply, &valid.source_sha256, &valid.manifest_digest, 8, 2);
        assert!(check(Reply::ExecutionPrepared).is_err());
        assert!(check(Reply::ScheduledExecutionPrepared {
            receipt: ScheduledReceipt {
                profile: SCHEDULED_PROFILE.into(),
                source_sha256: valid.source_sha256.clone(),
                manifest_digest: valid.manifest_digest.clone(),
                context: 8,
                part: 2,
                stats: serde_json::json!({}),
            }
        })
        .is_err());
        assert!(check(Reply::NativeExecutionPrepared {
            receipt: valid.clone()
        })
        .is_ok());
        for index in 0..9 {
            let mut invalid = valid.clone();
            match index {
                0 => invalid.profile = SCHEDULED_PROFILE.into(),
                1 => invalid.source_sha256 = "3".repeat(64),
                2 => invalid.manifest_digest = "4".repeat(64),
                3 => invalid.context = 7,
                4 => invalid.part = 1,
                5 => invalid.generation_id = "invalid".into(),
                6 => invalid.engine_mac_limit = native::MAX_ENGINE_MACS + 1,
                7 => invalid.projection_mac_limit = native::MAX_PROJECTION_MACS + 1,
                _ => invalid.stats["macs_evaluated"] = 1.into(),
            }
            assert!(check(Reply::NativeExecutionPrepared { receipt: invalid }).is_err());
        }
    }

    #[test]
    fn native_run_requires_native_backend_single_repeat_and_matching_sequence() {
        assert!(native_run_guard(true, 1).is_ok());
        assert!(native_run_guard(false, 1).is_err());
        for repeats in [0, 2, 2048] {
            assert!(native_run_guard(true, repeats).is_err());
        }
        assert!(native_request_binding("generation", "generation", 2, 2).is_ok());
        assert!(native_request_binding("other", "generation", 2, 2).is_err());
        assert!(native_request_binding("generation", "generation", 1, 2).is_err());
        assert!(native_request_binding("generation", "generation", 3, 2).is_err());
    }

    #[test]
    fn native_measurement_rejects_wrong_rows_nonfinite_bits_and_mac_accounting() {
        let spec = blocks::MatrixSpec {
            name: "p".into(),
            rows: 4,
            cols: 2,
            row_start: 2,
            row_end: 4,
        };
        let valid = native::NativeMeasurement {
            output: vec![1.0, -0.0],
            name: "p".into(),
            source_sha256: "0".repeat(64),
            context: 8,
            part: 2,
            full_rows: 4,
            cols: 2,
            rows: 2,
            blocks: 1,
            repeats: 1,
            macs: 4,
            logical_macs_reserved: 8,
            cumulative_macs: 4,
            cumulative_logical_macs_reserved: 8,
            pid: 123,
            cpu_start: 0,
            cpu_end: 0,
            cpu_ns: 1,
            wall_start_ns: 1,
            wall_end_ns: 2,
            wall_ns: 1,
            progress: vec![native::BlockProgress {
                row_start: 2,
                row_end: 4,
                cumulative_macs: 4,
            }],
        };
        assert!(validate_native_shape(&spec, &valid).is_ok());
        for index in 0..7 {
            let mut invalid = valid.clone();
            match index {
                0 => {
                    invalid.output.pop();
                }
                1 => invalid.output[0] = f64::NAN,
                2 => invalid.rows = 3,
                3 => invalid.logical_macs_reserved = 4,
                4 => invalid.macs = 8,
                5 => invalid.progress[0].row_start = 1,
                _ => invalid.progress[0].cumulative_macs = 2,
            }
            assert!(validate_native_shape(&spec, &invalid).is_err());
        }
    }
}
