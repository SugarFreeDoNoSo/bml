//! Local resident-block comparator for the distributed BMLX pilot.
use serde::Deserialize;
use serde_json::{json, Value};
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::mpsc;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const LEVEL: [f64; 16] = [
    0., 0.5, 1., 1.5, 2., 3., 4., 6., -0., -0.5, -1., -1.5, -2., -3., -4., -6.,
];
#[derive(Deserialize)]
struct Entry {
    tensor: String,
    expert: usize,
    first: usize,
    groups: usize,
    groups_per_row: usize,
    offset: u64,
    length: usize,
    source: String,
}
struct Block {
    first: usize,
    data: Vec<u8>,
}

fn load(path: &Path, tensor: &str, expert: usize, width: usize, rows: usize) -> Result<Vec<Block>> {
    let index = BufReader::new(File::open(path.join("index.jsonl"))?);
    let mut file = File::open(path.join("blocks.bmlx"))?;
    let mut blocks = Vec::new();
    let mut group = 0usize;
    let mut origin = None;
    for line in index.lines() {
        let e: Entry = serde_json::from_str(&line?)?;
        if e.tensor != tensor || e.expert != expert {
            continue;
        }
        if e.first != group
            || e.groups_per_row != width
            || !(1..=1444).contains(&e.groups)
            || e.length != 12 + 17 * e.groups
            || e.length > 24576
            || origin.as_ref().is_some_and(|s| s != &e.source)
        {
            return Err("inconsistent block index".into());
        }
        origin = Some(e.source);
        file.seek(SeekFrom::Start(e.offset))?;
        let mut data = vec![0; e.length];
        file.read_exact(&mut data)?;
        if &data[..8] != b"BMLX\x01\0\0\0"
            || data[8..12] != (e.groups as u32).to_le_bytes()
            || data[12..].as_chunks::<17>().0.iter().any(|g| g[16] == 255)
        {
            return Err("invalid block payload".into());
        }
        blocks.push(Block {
            first: e.first,
            data,
        });
        group = group.checked_add(e.groups).ok_or("group count overflow")?;
    }
    if rows.checked_mul(width) != Some(group) || blocks.is_empty() {
        return Err("missing projection rows".into());
    }
    Ok(blocks)
}

fn kernel(b: &Block, x: &[f64]) -> Vec<f64> {
    let width = x.len() / 32;
    let mut out = Vec::new();
    for (j, g) in b.data[12..].as_chunks::<17>().0.iter().enumerate() {
        let pos = b.first + j;
        let row = pos / width - b.first / width;
        if row == out.len() {
            out.push(0.);
        }
        let input = &x[(pos % width) * 32..];
        let mut dot = 0.;
        for (i, &v) in g[..16].iter().enumerate() {
            dot += input[2 * i] * LEVEL[usize::from(v & 15)]
                + input[2 * i + 1] * LEVEL[usize::from(v >> 4)];
        }
        let scale = f64::from_bits((u64::from(g[16]) + 896) << 52);
        out[row] += dot * scale;
    }
    out
}

fn dispatch(
    blocks: &[Block],
    x: &[f64],
    rows: usize,
    batch: usize,
    cached: Option<&[Vec<f64>]>,
) -> Vec<f64> {
    std::thread::scope(|scope| {
        let (jobs, queue) = mpsc::channel::<std::ops::Range<usize>>();
        let (done, replies) = mpsc::channel();
        scope.spawn(move || {
            for range in queue {
                let first = range.start;
                let partials: Vec<_> = range
                    .map(|i| match cached {
                        Some(p) => p[i].clone(),
                        None => kernel(&blocks[i], x),
                    })
                    .collect();
                done.send((first, partials)).expect("collector alive");
            }
        });
        for first in (0..blocks.len()).step_by(batch) {
            jobs.send(first..(first + batch).min(blocks.len()))
                .expect("worker alive");
        }
        drop(jobs);
        let mut out = vec![0.; rows];
        let mut cursor = 0;
        for (first, partials) in replies {
            assert_eq!(first, cursor);
            for partial in partials {
                let row = blocks[cursor].first / (x.len() / 32);
                for (dst, p) in out[row..].iter_mut().zip(partial) {
                    *dst += p;
                }
                cursor += 1;
            }
        }
        assert_eq!(cursor, blocks.len());
        out
    })
}

fn measure<T>(f: impl FnOnce() -> T) -> (T, u128) {
    let start = Instant::now();
    let result = f();
    (result, start.elapsed().as_nanos())
}
fn execute() -> Result<Value> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 5 {
        return Err("expected PACK TENSOR EXPERT ROWS and activation JSON on stdin".into());
    }
    let x: Vec<f64> = serde_json::from_reader(std::io::stdin())?;
    if x.is_empty() || !x.len().is_multiple_of(32) || x.iter().any(|v| !v.is_finite()) {
        return Err("invalid activation".into());
    }
    let rows = args[4].parse()?;
    let blocks = load(
        Path::new(&args[1]),
        &args[2],
        args[3].parse()?,
        x.len() / 32,
        rows,
    )?;
    let compute = || blocks.iter().map(|b| kernel(b, &x)).collect::<Vec<_>>();
    let cached = compute();
    let baseline = dispatch(&blocks, &x, rows, 1, Some(&cached));
    if baseline.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite projection".into());
    }
    let mut samples = Vec::new();
    for round in 0..6 {
        let (_, hot) = measure(|| std::hint::black_box(compute()));
        for batch in if round % 2 == 0 { [1, 8] } else { [8, 1] } {
            let (control, transport) =
                measure(|| dispatch(&blocks, &x, rows, batch, Some(&cached)));
            let (output, combined) = measure(|| dispatch(&blocks, &x, rows, batch, None));
            for v in [&control, &output] {
                if !v
                    .iter()
                    .zip(&baseline)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
                {
                    return Err("grouping changed output".into());
                }
            }
            if round > 0 {
                samples.push(
                    json!({"round":round,"group":batch,"hot_ns":hot,"dispatch_gather_ns":transport,
                "combined_ns":combined,"dispatches":blocks.len().div_ceil(batch)}),
                );
            }
        }
    }
    Ok(json!({"output":baseline,"samples":samples,"blocks":blocks.len()}))
}
fn main() -> Result<()> {
    println!("{}", execute()?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_cross_block_row_sums_for_both_dispatch_sizes() {
        let blocks: Vec<_> = (0..12)
            .map(|first| {
                let mut data = vec![0; 12];
                data.extend([0x91; 16]);
                data.push(128);
                Block { first, data }
            })
            .collect();
        let input = [1., -2.].repeat(32);
        for batch in [1, 8] {
            assert_eq!(dispatch(&blocks, &input, 6, batch, None), vec![96.; 6]);
        }
    }

    #[test]
    fn rejects_truncated_range() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path();
        std::fs::write(path.join("blocks.bmlx"), [0; 28]).unwrap();
        let entry = json!({"tensor":"w","expert":0,"first":0,"groups":1,"groups_per_row":1,
                           "length":29,"offset":0,"source":"test"});
        std::fs::write(path.join("index.jsonl"), entry.to_string()).unwrap();
        assert!(load(path, "w", 0, 1, 1).is_err());
    }
}
