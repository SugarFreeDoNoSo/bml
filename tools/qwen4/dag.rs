//! Offline Qwen4 text graph compiler. Input is BMLXQ4G1, never a source model.
//! Register 0 means absent. A register may contain both a tensor and its HC gate.
#![forbid(unsafe_code)]
use std::collections::BTreeSet;
use std::io::{self, Read, Write};
use std::{env, fs::File};

const LAYERS: usize = 40;
const CHUNK: u64 = 256 << 20;
const PAGE: u64 = 4096;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn ensure(ok: bool, msg: &'static str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(msg.into())
    }
}
struct Input<'a>(&'a [u8]);
impl<'a> Input<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        ensure(n <= self.0.len(), "truncated image index")?;
        let (s, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(s)
    }
    fn num(&mut self) -> Result<usize> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?) as usize)
    }
    fn wide(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn string(&mut self) -> Result<&'a str> {
        let n = self.num()?;
        Ok(std::str::from_utf8(self.take(n)?)?)
    }
    fn field(&mut self) -> Result<()> {
        self.string()?;
        let code = self.num()?;
        let n = self.num()?;
        ensure(n <= 1 << 23 && (code & 256 != 0 || n == 1), "field count")?;
        match code & !256 {
            8 => {
                for _ in 0..n {
                    self.string()?;
                }
            }
            k => {
                let sizes = [1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8];
                ensure(k < sizes.len() && sizes[k] != 0, "field type")?;
                self.take(n * sizes[k])?;
            }
        }
        Ok(())
    }
}
#[derive(Debug, PartialEq)]
struct Op {
    kind: char,
    layer: usize,
    inputs: [usize; 3],
}
#[derive(Default)]
struct Dag(Vec<Op>);
impl Dag {
    fn push(&mut self, kind: char, layer: usize, inputs: [usize; 3]) -> usize {
        assert!(inputs.iter().all(|&r| r <= self.0.len()));
        self.0.push(Op {
            kind,
            layer,
            inputs,
        });
        self.0.len()
    }
    fn compile(names: &BTreeSet<String>) -> Result<Self> {
        let mut dag = Dag::default();
        let mut state = dag.push('E', 0, [0; 3]);
        for i in 0..LAYERS {
            let has = |s: &str| names.contains(&format!("blk.{i}.{s}.weight"));
            let linear = has("ssm_conv1d");
            ensure(
                linear != has("attn_q_norm") && has("ffn_gate_inp"),
                "ambiguous or incomplete layer",
            )?;
            if has("ple_key") {
                ensure(linear, "PLE requires a recurrent layer")?;
                state = dag.push('P', i, [state, 0, 0]);
            }
            let mix = dag.push('M', i, [state, 0, 0]);
            let attn = dag.push(if linear { 'L' } else { 'Q' }, i, [mix, 0, 0]);
            state = dag.push('R', i, [state, attn, mix]);
            let mix = dag.push('F', i, [state, 0, 0]);
            let moe = dag.push('X', i, [mix, 0, 0]);
            state = dag.push('T', i, [state, moe, mix]);
        }
        dag.push('H', LAYERS - 1, [state, 0, 0]);
        Ok(dag)
    }
}
fn owner(name: &str, cut: usize, ple: usize) -> Result<u8> {
    if let Some(t) = name.strip_prefix("blk.") {
        let i: usize = t.split_once('.').ok_or("tensor name")?.0.parse()?;
        return Ok(if i >= LAYERS {
            3
        } else if i < cut {
            1
        } else {
            2
        });
    }
    Ok(match name {
        "output.weight" => 2,
        _ if name.starts_with("per_layer_token_embd") => {
            if ple < cut {
                1
            } else {
                2
            }
        }
        _ if name.starts_with("hc_head_") => 2,
        _ => 3,
    })
}
fn mark(parts: &mut [u8], start: u64, end: u64, mask: u8) -> Result<()> {
    ensure(
        start < end && (end - 1) / CHUNK < parts.len() as u64,
        "range",
    )?;
    for b in &mut parts[(start / CHUNK) as usize..=((end - 1) / CHUNK) as usize] {
        *b |= mask;
    }
    Ok(())
}
fn run() -> Result<()> {
    let args: Vec<_> = env::args().collect();
    ensure(args.len() == 3, "usage: bmlx-dag core.bmlx cut-layer")?;
    let cut = args[2].parse()?;
    ensure(cut > 0 && cut < LAYERS, "cut")?;
    let mut f = File::open(&args[1])?;
    let mut header = [0; 96];
    f.read_exact(&mut header)?;
    let mut h = Input(&header);
    ensure(h.take(8)? == b"BMLXQ4G1", "signature")?;
    let keys = h.num()?;
    let count = h.num()?;
    let data = h.wide()?;
    let size = h.wide()?;
    let bank = std::str::from_utf8(h.take(64)?)?;
    ensure(
        bank.bytes().all(|b| b.is_ascii_hexdigit())
            && keys <= 65536
            && count <= 65536
            && (PAGE..=128 << 20).contains(&data)
            && data % PAGE == 0
            && data < size
            && size <= 128 << 30
            && size == f.metadata()?.len(),
        "bounds",
    )?;
    let mut buf = vec![0; data as usize - 96];
    f.read_exact(&mut buf)?;
    let mut input = Input(&buf);
    for _ in 0..keys {
        input.field()?;
    }
    let mut names = BTreeSet::new();
    let mut spans = Vec::new();
    let mut next = data;
    for _ in 0..count {
        let name = input.string()?;
        ensure(names.insert(name.to_owned()), "duplicate tensor")?;
        input.take(36)?;
        let off = input.wide()?;
        let len = input.wide()?;
        ensure(
            off == next - data && len > 0 && len <= size - next,
            "tensor bounds",
        )?;
        spans.push((name, next, next + len));
        next = (next + len).next_multiple_of(PAGE);
        ensure(next <= size, "aligned extent")?;
    }
    ensure(next == size && input.0.len() < 4096, "image extent")?;
    let dag = Dag::compile(&names)?;
    let ple = dag
        .0
        .iter()
        .find(|op| op.kind == 'P')
        .map_or(0, |op| op.layer);
    let mut parts = vec![0; size.div_ceil(CHUNK) as usize];
    mark(&mut parts, 0, data, 3)?;
    if let Some(path) = env::var_os("BMLX_AUDIT_SPANS") {
        let mut audit = io::BufWriter::new(File::create_new(path)?);
        writeln!(audit, "3 0 {data} index")?;
        for &(name, start, end) in &spans {
            let mask = owner(name, cut, ple)?;
            let limit = end.next_multiple_of(PAGE);
            writeln!(audit, "{mask} {start} {limit} {name}")?;
        }
        audit.flush()?;
    }
    for (name, start, end) in spans {
        mark(&mut parts, start, end, owner(name, cut, ple)?)?;
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "BMLXDAG1 {bank} {size} {cut} {} {}",
        dag.0.len(),
        parts.len()
    )?;
    for op in dag.0 {
        let [a, b, c] = op.inputs;
        writeln!(out, "{} {} {a} {b} {c}", op.kind, op.layer)?;
    }
    for mask in parts {
        ensure(mask > 0, "unassigned part")?;
        writeln!(out, "{mask}")?;
    }
    out.flush()?;
    Ok(())
}
fn main() -> Result<()> {
    run()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn topology_and_residuals() {
        let mut names = BTreeSet::new();
        for i in 0..LAYERS {
            let attention = if i % 4 == 3 {
                "attn_q_norm"
            } else {
                "ssm_conv1d"
            };
            for k in [attention, "ffn_gate_inp"] {
                names.insert(format!("blk.{i}.{k}.weight"));
            }
        }
        names.insert("blk.0.ple_key.weight".to_string());
        let graph = Dag::compile(&names).unwrap();
        assert_eq!(graph.0.len(), 243);
        assert_eq!(graph.0[4].inputs, [2, 4, 3]);
        assert_eq!(graph.0.iter().filter(|op| op.kind == 'Q').count(), 10);
        names.insert("blk.0.attn_q_norm.weight".to_string());
        assert!(Dag::compile(&names).is_err());
        names.remove("blk.0.attn_q_norm.weight");
        names.remove("blk.39.ffn_gate_inp.weight");
        assert!(Dag::compile(&names).is_err());
    }
    #[test]
    fn crossing_and_shared_parts() {
        let mut p = [0; 3];
        mark(&mut p, 0, CHUNK + 123, 1).unwrap();
        mark(&mut p, CHUNK + 123, CHUNK * 3, 2).unwrap();
        assert_eq!(p, [1, 3, 2]);
        assert!(mark(&mut p, 1, CHUNK * 3 + 1, 2).is_err());
        assert!(Input(&[1, 2]).num().is_err());
        assert_eq!(owner("blk.20.x", 20, 0).unwrap(), 2);
    }
}
