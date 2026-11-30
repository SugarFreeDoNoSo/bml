//! Test-only persistent workers around the production graph evaluator.
//! This protocol is diagnostic TCP, not the production bml-worker daemon.
//! CLOCK_MONOTONIC is shared by processes on this Linux host; thread CPU time
//! measures only the calling evaluator thread. Neither clock is a PMU counter.

#[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
compile_error!("fragment compute diagnostics require 64-bit Linux");

use bml_compiler::op_fragments::{
    compile_matmul_fragment_checked, CheckedMatmulFragment, MatmulBounds,
};
use bml_compiler::{BmlGraph, RpnOp};
use bml_runtime::{
    buffer::ResultBuffer,
    graph::{GraphLimits, ValidatedGraph},
};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::{
    collections::HashMap,
    ffi::{c_int, c_long},
    hint::black_box,
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};

pub const MAX_FRAME: usize = 2 * 1024 * 1024;
const MAX_REPEATS: u32 = 2048;
pub const MAX_SAMPLE_STEPS: usize = 100_000_000;
const CHUNK_ROWS: usize = 32;

mod f64_bits {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(values: &[f64], serializer: S) -> Result<S::Ok, S::Error> {
        values
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
            .serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<f64>, D::Error> {
        Ok(Vec::<u64>::deserialize(deserializer)?
            .into_iter()
            .map(f64::from_bits)
            .collect())
    }
}

#[repr(C)]
struct Timespec {
    seconds: c_long,
    nanoseconds: c_long,
}

unsafe extern "C" {
    fn clock_gettime(clock: c_int, time: *mut Timespec) -> c_int;
    fn clock_getres(clock: c_int, time: *mut Timespec) -> c_int;
    fn sched_getcpu() -> c_int;
}

fn clock_ns(clock: c_int, resolution: bool) -> u64 {
    let mut time = Timespec {
        seconds: 0,
        nanoseconds: 0,
    };
    // Linux 64-bit timespec has two signed long fields. The initialized object
    // is live and writable for the complete synchronous libc call.
    let status = unsafe {
        if resolution {
            clock_getres(clock, &mut time)
        } else {
            clock_gettime(clock, &mut time)
        }
    };
    assert_eq!(
        status,
        0,
        "clock query failed: {}",
        std::io::Error::last_os_error()
    );
    assert!(time.seconds >= 0 && (0..1_000_000_000).contains(&time.nanoseconds));
    (time.seconds as u64)
        .checked_mul(1_000_000_000)
        .and_then(|value| value.checked_add(time.nanoseconds as u64))
        .expect("clock overflow")
}

pub fn mono_ns() -> u64 {
    clock_ns(1, false)
}

fn current_cpu() -> i32 {
    // No pointers are involved; a negative return is an explicit error.
    let cpu = unsafe { sched_getcpu() };
    assert!(cpu >= 0, "sched_getcpu failed");
    cpu
}

fn affinity() -> String {
    // thread-self reports the measuring test thread rather than an unrelated
    // libtest management thread. Only this process's scheduling metadata is read.
    std::fs::read_to_string("/proc/thread-self/status")
        .expect("cannot read own affinity")
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:").map(str::trim))
        .expect("missing own affinity")
        .to_owned()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Matrix {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    #[serde(rename = "weights_bits", with = "f64_bits")]
    pub weights: Vec<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Measurement {
    #[serde(rename = "output_bits", with = "f64_bits")]
    pub output: Vec<f64>,
    pub pid: u32,
    pub cpu_start: i32,
    pub cpu_end: i32,
    pub wall_start_ns: u64,
    pub wall_end_ns: u64,
    pub cpu_ns: u64,
    pub validation_ns: u64,
    pub buffer_fill_ns: u64,
    pub output_copy_ns: u64,
    pub preservation_check_ns: u64,
    pub repeats: u32,
    pub chunks: usize,
    pub execution_steps_per_repeat: usize,
}

/// Validate the same finite matrix and joint-frame limits before worker launch.
/// The counting writer rejects at the cap without building an oversized JSON Vec.
pub fn validate_initialization(matrices: &[Matrix]) -> Result<usize, String> {
    validate_initialization_inner(matrices, 2)
}

fn validate_initialization_inner(
    matrices: &[Matrix],
    minimum_rows: usize,
) -> Result<usize, String> {
    if matrices.is_empty() || matrices.len() > 128 {
        return Err("matrix count outside 1..=128".into());
    }
    let mut names = std::collections::HashSet::new();
    for matrix in matrices {
        if matrix.name.is_empty() || matrix.name.len() > 256 || !names.insert(&matrix.name) {
            return Err("invalid or duplicate matrix name".into());
        }
        let count = matrix
            .rows
            .checked_mul(matrix.cols)
            .ok_or("matrix dimension overflow")?;
        if matrix.rows < minimum_rows
            || matrix.cols == 0
            || count > 100_000
            || count != matrix.weights.len()
        {
            return Err(format!(
                "{} exceeds matrix shape/payload budget",
                matrix.name
            ));
        }
        if matrix
            .weights
            .iter()
            .any(|value| !value.is_finite() || value.abs() > 4.0)
        {
            return Err(format!(
                "{} exceeds unchanged finite weight bound 4",
                matrix.name
            ));
        }
    }
    struct Counter(usize);
    impl Write for Counter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 = self
                .0
                .checked_add(bytes.len())
                .filter(|&count| count <= MAX_FRAME)
                .ok_or_else(|| std::io::Error::other("initialization frame exceeds 2 MiB"))?;
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut counter = Counter(0);
    serde_json::to_writer(&mut counter, matrices).map_err(|error| error.to_string())?;
    Ok(counter.0)
}

struct Chunk {
    checked: CheckedMatmulFragment,
    graph: ValidatedGraph,
    buffer: ResultBuffer,
    weights: Vec<f64>,
    rows: usize,
    cols: usize,
    opcode_bytes: usize,
}

pub struct Engine {
    plans: HashMap<(String, u8), Vec<Chunk>>,
    pub matrix_count: usize,
    pub graph_count: usize,
    pub max_execution_steps: usize,
    pub max_opcode_bytes: usize,
}

impl Engine {
    pub fn new(matrices: &[Matrix]) -> Self {
        Self::try_new(matrices).expect("bounded projection preflight")
    }

    pub fn try_new(matrices: &[Matrix]) -> Result<Self, String> {
        validate_initialization(matrices)?;
        Self::build(matrices, false)
    }

    /// Small execution control after authenticated loading. Only the assigned
    /// rows are present, and only their full projection is compiled. This retains
    /// the legacy 100k-value / 2-MiB preparation caps; it does not admit large
    /// blocked models for execution or reset their projection step budget.
    pub fn try_new_owned(matrices: &[Matrix]) -> Result<Self, String> {
        validate_initialization_inner(matrices, 1)?;
        Self::build(matrices, true)
    }

    fn build(matrices: &[Matrix], owned: bool) -> Result<Self, String> {
        let mut plans = HashMap::new();
        for matrix in matrices {
            // Shape, finiteness and unchanged bounds were checked before graph creation.
            let split = matrix.rows / 2;
            let ranges = if owned {
                vec![(0, 0..matrix.rows)]
            } else {
                vec![(0, 0..matrix.rows), (1, 0..split), (2, split..matrix.rows)]
            };
            for (part, range) in ranges {
                let mut chunks = Vec::new();
                for start in (range.start..range.end).step_by(CHUNK_ROWS) {
                    let end = (start + CHUNK_ROWS).min(range.end);
                    let rows = end - start;
                    let weights = matrix.weights[start * matrix.cols..end * matrix.cols].to_vec();
                    let slot_size = weights.len().max(matrix.cols).max(rows) + 8;
                    let checked = compile_matmul_fragment_checked(
                        &matrix.name,
                        0,
                        2,
                        u32::try_from(slot_size).unwrap(),
                        u32::try_from(rows).unwrap(),
                        u32::try_from(matrix.cols).unwrap(),
                        MatmulBounds {
                            input: 4.0,
                            weight: 4.0,
                        },
                    )
                    .map_err(|error| format!("compile {}: {error}", matrix.name))?;
                    let mut fragment = checked.operation().fragment.clone();
                    fragment.ops.push(RpnOp::One);
                    let opcode_bytes = fragment.byte_size();
                    if opcode_bytes > 32768 {
                        return Err(format!("{} opcode bytes exceed 32768", matrix.name));
                    }
                    let graph = ValidatedGraph::new(
                        BmlGraph {
                            fragments: vec![fragment],
                            const_pool: checked.constants().to_vec(),
                            threshold: 32768,
                        },
                        0,
                        3,
                        slot_size,
                        GraphLimits::default(),
                    )
                    .map_err(|error| {
                        format!("{} exceeds unchanged graph limits: {error}", matrix.name)
                    })?;
                    let mut buffer =
                        ResultBuffer::from_vec(3, slot_size, vec![-999.0; 3 * slot_size]).unwrap();
                    buffer.slot_mut(1)[..weights.len()].copy_from_slice(&weights);
                    chunks.push(Chunk {
                        checked,
                        graph,
                        buffer,
                        weights,
                        rows,
                        cols: matrix.cols,
                        opcode_bytes,
                    });
                }
                let steps = chunks
                    .iter()
                    .try_fold(0usize, |total, chunk| {
                        total.checked_add(chunk.graph.execution_steps())
                    })
                    .ok_or("projection step count overflow")?;
                if steps > MAX_SAMPLE_STEPS {
                    return Err(format!(
                        "{} part {part} exceeds unchanged sample steps",
                        matrix.name
                    ));
                }
                if plans.insert((matrix.name.clone(), part), chunks).is_some() {
                    return Err("duplicate matrix name".into());
                }
            }
        }
        let graph_count = plans.values().map(Vec::len).sum();
        let max_execution_steps = plans
            .values()
            .flatten()
            .map(|chunk| chunk.graph.execution_steps())
            .max()
            .unwrap();
        let max_opcode_bytes = plans
            .values()
            .flatten()
            .map(|chunk| chunk.opcode_bytes)
            .max()
            .unwrap();
        Ok(Self {
            plans,
            matrix_count: matrices.len(),
            graph_count,
            max_execution_steps,
            max_opcode_bytes,
        })
    }

    pub fn run(&mut self, name: &str, part: u8, inputs: &[f64], repeats: u32) -> Measurement {
        assert!((1..=MAX_REPEATS).contains(&repeats));
        let chunks = self
            .plans
            .get_mut(&(name.to_owned(), part))
            .expect("unknown projection/part");
        let execution_steps_per_repeat: usize = chunks
            .iter()
            .map(|chunk| chunk.graph.execution_steps())
            .sum();
        assert!(
            execution_steps_per_repeat
                .checked_mul(repeats as usize)
                .unwrap()
                <= MAX_SAMPLE_STEPS,
            "diagnostic sample exceeds bounded CPU work"
        );
        let started = mono_ns();
        for chunk in chunks.iter() {
            assert_eq!(inputs.len(), chunk.cols);
            chunk
                .checked
                .validate_values(inputs, &chunk.weights)
                .expect("fixture numerical preflight");
        }
        let validation_ns = mono_ns() - started;
        let started = mono_ns();
        for chunk in chunks.iter_mut() {
            chunk.buffer.slot_mut(0)[..inputs.len()].copy_from_slice(inputs);
        }
        let buffer_fill_ns = mono_ns() - started;
        let cpu_start = current_cpu();
        // The thread-CPU interval is wholly enclosed by the common-clock wall
        // interval. Bookkeeping and execute's runtime allocations remain inside.
        let wall_start_ns = mono_ns();
        let cpu_begin = clock_ns(3, false);
        for _ in 0..repeats {
            for chunk in chunks.iter_mut() {
                let scalar = chunk
                    .graph
                    .execute(&[], &mut chunk.buffer)
                    .expect("validated graph execution");
                black_box(scalar);
            }
        }
        let cpu_ns = clock_ns(3, false) - cpu_begin;
        let wall_end_ns = mono_ns();
        let cpu_end = current_cpu();
        let started = mono_ns();
        let output: Vec<f64> = chunks
            .iter()
            .flat_map(|chunk| chunk.buffer.slot(2)[..chunk.rows].iter().copied())
            .collect();
        let output_copy_ns = mono_ns() - started;
        let started = mono_ns();
        for chunk in chunks.iter() {
            for (actual, expected) in chunk.buffer.slot(0)[..inputs.len()].iter().zip(inputs) {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
            for (actual, expected) in chunk.buffer.slot(1)[..chunk.weights.len()]
                .iter()
                .zip(&chunk.weights)
            {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
            assert!(chunk.buffer.slot(0)[inputs.len()..]
                .iter()
                .all(|value| *value == -999.0));
            assert!(chunk.buffer.slot(1)[chunk.weights.len()..]
                .iter()
                .all(|value| *value == -999.0));
            assert!(chunk.buffer.slot(2)[chunk.rows..]
                .iter()
                .all(|value| *value == -999.0));
        }
        let preservation_check_ns = mono_ns() - started;
        Measurement {
            output,
            pid: std::process::id(),
            cpu_start,
            cpu_end,
            wall_start_ns,
            wall_end_ns,
            cpu_ns,
            validation_ns,
            buffer_fill_ns,
            output_copy_ns,
            preservation_check_ns,
            repeats,
            chunks: chunks.len(),
            execution_steps_per_repeat,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Ready {
    pub pid: u32,
    pub affinity: String,
    pub cpu: i32,
    pub monotonic_resolution_ns: u64,
    pub thread_cpu_resolution_ns: u64,
    pub matrix_count: usize,
    pub graph_count: usize,
    pub max_execution_steps: usize,
    pub max_opcode_bytes: usize,
}

#[derive(Serialize, Deserialize)]
struct Request {
    name: String,
    part: u8,
    #[serde(rename = "inputs_bits", with = "f64_bits")]
    inputs: Vec<f64>,
    repeats: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Exchange {
    pub measurement: Measurement,
    pub request_pack_ns: u64,
    /// JSON encoding of the child measurement; fixed framing is outside this span.
    pub response_pack_ns: u64,
    pub request_start_ns: u64,
    pub response_end_ns: u64,
    /// Framed send/receive, including child validation and compute; excludes
    /// request JSON encoding and response JSON decoding measured separately.
    pub roundtrip_ns: u64,
    pub response_decode_ns: u64,
    pub request_bytes: usize,
    pub response_bytes: usize,
}

fn configure(stream: &TcpStream) {
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    stream
        .set_write_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    stream.set_nodelay(true).unwrap();
}

fn encode<T: Serialize>(value: &T) -> Vec<u8> {
    let bytes = serde_json::to_vec(value).expect("encode diagnostic frame");
    assert!(bytes.len() <= MAX_FRAME, "diagnostic frame too large");
    bytes
}

fn write_frame(stream: &mut TcpStream, bytes: &[u8]) {
    assert!(bytes.len() <= MAX_FRAME);
    stream
        .write_all(&(bytes.len() as u32).to_le_bytes())
        .expect("write frame length");
    stream.write_all(bytes).expect("write frame body");
}

fn read_frame(stream: &mut TcpStream) -> Vec<u8> {
    let mut header = [0; 4];
    stream.read_exact(&mut header).expect("read frame length");
    let length = u32::from_le_bytes(header) as usize;
    assert!(length <= MAX_FRAME, "diagnostic frame too large");
    let mut bytes = vec![0; length];
    stream.read_exact(&mut bytes).expect("read frame body");
    bytes
}

fn decode<T: DeserializeOwned>(bytes: &[u8]) -> T {
    serde_json::from_slice(bytes).expect("decode diagnostic frame")
}

struct OwnedChild(Child);
impl Drop for OwnedChild {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

pub struct Remote {
    stream: TcpStream,
    _child: OwnedChild,
    pub ready: Ready,
}

impl Remote {
    pub fn spawn(matrices: &[Matrix], cpu: usize) -> Self {
        validate_initialization(matrices).expect("initialization preflight before worker launch");
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let address = listener.local_addr().unwrap();
        let mut child = OwnedChild(
            Command::new("taskset")
                .args(["--cpu-list", &cpu.to_string()])
                .arg(std::env::current_exe().unwrap())
                .args([
                    "--ignored",
                    "--exact",
                    "fragment_compute_child",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env("BML_COMPUTE_PROBE_ADDR", address.to_string())
                .stdout(Stdio::null())
                .stderr(Stdio::inherit())
                .spawn()
                .expect("spawn diagnostic child with explicit affinity"),
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut stream = loop {
            assert!(
                child.0.try_wait().unwrap().is_none(),
                "diagnostic child exited before connect"
            );
            match listener.accept() {
                Ok((stream, peer)) => {
                    assert!(peer.ip().is_loopback());
                    break stream;
                }
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    assert!(
                        Instant::now() < deadline,
                        "diagnostic child connect timeout"
                    );
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(error) => panic!("diagnostic accept failed: {error}"),
            }
        };
        configure(&stream);
        let pid: u32 = decode(&read_frame(&mut stream));
        assert_eq!(pid, child.0.id(), "connection must be from our own child");
        write_frame(&mut stream, &encode(&matrices));
        let ready: Ready = decode(&read_frame(&mut stream));
        assert_eq!(ready.pid, child.0.id());
        assert_eq!(
            ready.affinity,
            cpu.to_string(),
            "requested affinity was not applied"
        );
        assert_eq!(ready.cpu, cpu as i32);
        assert!(child.0.try_wait().unwrap().is_none());
        Self {
            stream,
            _child: child,
            ready,
        }
    }

    pub fn run(&mut self, name: &str, part: u8, inputs: &[f64], repeats: u32) -> Exchange {
        let started = mono_ns();
        let bytes = encode(&Request {
            name: name.to_owned(),
            part,
            inputs: inputs.to_vec(),
            repeats,
        });
        let request_pack_ns = mono_ns() - started;
        let request_start_ns = mono_ns();
        write_frame(&mut self.stream, &bytes);
        let mut packing = [0u8; 8];
        self.stream
            .read_exact(&mut packing)
            .expect("response packing metadata");
        let response_pack_ns = u64::from_le_bytes(packing);
        let response = read_frame(&mut self.stream);
        let response_end_ns = mono_ns();
        let roundtrip_ns = response_end_ns - request_start_ns;
        let started = mono_ns();
        let measurement: Measurement = decode(&response);
        let response_decode_ns = mono_ns() - started;
        assert!(measurement.wall_start_ns >= request_start_ns);
        assert!(measurement.wall_end_ns <= response_end_ns);
        Exchange {
            measurement,
            request_pack_ns,
            response_pack_ns,
            request_start_ns,
            response_end_ns,
            roundtrip_ns,
            response_decode_ns,
            request_bytes: bytes.len() + 4,
            response_bytes: response.len() + 12,
        }
    }
}

pub fn child_main() {
    let address =
        std::env::var("BML_COMPUTE_PROBE_ADDR").expect("only run as an explicit diagnostic child");
    let address: std::net::SocketAddr = address.parse().unwrap();
    assert!(address.ip().is_loopback());
    let mut stream = TcpStream::connect_timeout(&address, Duration::from_secs(5)).unwrap();
    configure(&stream);
    write_frame(&mut stream, &encode(&std::process::id()));
    let matrices: Vec<Matrix> = decode(&read_frame(&mut stream));
    let mut engine = Engine::new(&matrices);
    let ready = Ready {
        pid: std::process::id(),
        affinity: affinity(),
        cpu: current_cpu(),
        monotonic_resolution_ns: clock_ns(1, true),
        thread_cpu_resolution_ns: clock_ns(3, true),
        matrix_count: engine.matrix_count,
        graph_count: engine.graph_count,
        max_execution_steps: engine.max_execution_steps,
        max_opcode_bytes: engine.max_opcode_bytes,
    };
    write_frame(&mut stream, &encode(&ready));
    loop {
        let request: Request = decode(&read_frame(&mut stream));
        let result = engine.run(
            &request.name,
            request.part,
            &request.inputs,
            request.repeats,
        );
        let started = mono_ns();
        let encoded = encode(&result);
        let response_pack_ns = mono_ns() - started;
        stream
            .write_all(&response_pack_ns.to_le_bytes())
            .expect("response packing metadata");
        write_frame(&mut stream, &encoded);
    }
}
