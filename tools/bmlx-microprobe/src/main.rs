use aws_config::environment::credentials::EnvironmentVariableCredentialsProvider;
use aws_sdk_s3::{
    config::{retry::RetryConfig, Credentials, Region},
    Client,
};
use lambda_runtime::{service_fn, Error, LambdaEvent};
use serde::{Deserialize, Serialize};
use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        OnceLock,
    },
    time::Instant,
};

const GROUPS: usize = 1444;
const BLOCK: usize = 12 + 17 * GROUPS;
const TOTAL: usize = 8 * BLOCK;
const KEY: &str = "probe/v1/fixture.bmlx";
const LEVELS: [f64; 16] = [
    0., 0.5, 1., 1.5, 2., 3., 4., 6., -0., -0.5, -1., -1.5, -2., -3., -4., -6.,
];
static SEQUENCE: AtomicUsize = AtomicUsize::new(0);
static INSTANCE: OnceLock<String> = OnceLock::new();

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Slice {
    first: usize,
    count: usize,
}

#[derive(Serialize)]
struct Sample {
    first: usize,
    count: usize,
    sequence: usize,
    first_in_process: bool,
    instance: String,
    request_id: String,
    bytes: usize,
    get_us: u128,
    compute_us: u128,
    partials: Vec<f64>,
}

fn bounds(s: &Slice) -> Result<(usize, usize), Error> {
    if !(1..=8).contains(&s.count) || s.first > 8 - s.count {
        return Err("invalid fixture slice".into());
    }
    Ok((s.first * BLOCK, (s.first + s.count) * BLOCK - 1))
}

fn partial(block: &[u8]) -> Result<f64, Error> {
    if block.len() != BLOCK
        || &block[..8] != b"BMLX\x01\0\0\0"
        || block[8..12] != (GROUPS as u32).to_le_bytes()
    {
        return Err("invalid fixture record".into());
    }
    let mut total = 0.;
    for g in block[12..].as_chunks::<17>().0 {
        if g[16] == 255 {
            return Err("invalid scale".into());
        }
        let mut dot = 0.;
        for &b in &g[..16] {
            dot += LEVELS[usize::from(b & 15)] - LEVELS[usize::from(b >> 4)];
        }
        total += dot * f64::from_bits((u64::from(g[16]) + 896) << 52);
    }
    if !total.is_finite() {
        return Err("nonfinite result".into());
    }
    Ok(total)
}

async fn handler(
    client: &Client,
    bucket: &str,
    event: LambdaEvent<Slice>,
) -> Result<Sample, Error> {
    let sequence = SEQUENCE.fetch_add(1, Ordering::SeqCst);
    let request_id = event.context.request_id;
    let instance = INSTANCE.get_or_init(|| request_id.clone()).clone();
    let s = event.payload;
    let (lo, hi) = bounds(&s)?;
    let expected = hi - lo + 1;
    let start = Instant::now();
    let mut result = client
        .get_object()
        .bucket(bucket)
        .key(KEY)
        .range(format!("bytes={lo}-{hi}"))
        .send()
        .await?;
    let range = format!("bytes {lo}-{hi}/{TOTAL}");
    if result.content_range() != Some(range.as_str())
        || result.content_length() != Some(expected as i64)
    {
        return Err("unexpected S3 range metadata".into());
    }
    let mut bytes = Vec::with_capacity(expected);
    while let Some(chunk) = result.body.next().await {
        let chunk = chunk?;
        if chunk.len() > expected - bytes.len() {
            return Err("oversize body".into());
        }
        bytes.extend_from_slice(&chunk);
    }
    if bytes.len() != expected {
        return Err("short body".into());
    }
    let get_us = start.elapsed().as_micros();
    let tick = Instant::now();
    let partials = bytes
        .as_chunks::<BLOCK>()
        .0
        .iter()
        .map(|b| partial(b))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Sample {
        first: s.first,
        count: s.count,
        sequence,
        first_in_process: sequence == 0,
        instance,
        request_id,
        bytes: expected,
        get_us,
        compute_us: tick.elapsed().as_micros(),
        partials,
    })
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Error> {
    let mut cfg = aws_sdk_s3::Config::builder()
        .behavior_version_latest()
        .region(Region::new("us-east-2"))
        .retry_config(RetryConfig::disabled());
    let bucket = std::env::var("PROBE_BUCKET")?;
    if std::env::args().nth(1).as_deref() == Some("--offline") {
        let port = std::env::var("MOCK_S3_PORT")?.parse::<u16>()?;
        cfg = cfg
            .endpoint_url(format!("http://127.0.0.1:{port}"))
            .force_path_style(true)
            .credentials_provider(Credentials::new(
                "offline",
                "synthetic",
                None,
                None,
                "offline fixture",
            ));
    } else {
        cfg = cfg.credentials_provider(EnvironmentVariableCredentialsProvider::new());
    }
    let client = Client::from_conf(cfg.build());
    lambda_runtime::run(service_fn(|event| handler(&client, &bucket, event))).await
}
