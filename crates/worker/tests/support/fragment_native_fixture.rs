//! Synthetic full-vocabulary Llama fixture for native projection diagnostics.
//! No trained model data: all F32 weights are small, exact binary fractions.

use std::{
    fs::{File, OpenOptions},
    io::{self, BufWriter, Seek, Write},
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

const EMBEDDING: usize = 288;
const FEED_FORWARD: usize = 768;
const VOCABULARY: usize = 32_000;
const ALIGNMENT: u64 = 32;
const BUFFER_BYTES: usize = 64 * 1024;
const MAX_SOURCE_BYTES: u64 = 128 * 1024 * 1024;

/// Keep this guard alive until every mapping of its file has been dropped.
pub struct Fixture(pub PathBuf);

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Exact F32 value at GGML output row `row`, contiguous input column `column`.
/// All 32,000 rows are stored in full; eight repeating patterns do not reduce
/// the number of rows that a full-vocabulary projection must visit.
pub fn expected_weight(row: usize, column: usize) -> f32 {
    assert!(row < VOCABULARY && column < EMBEDDING);
    let bias = (row % 8) as i32 - 4;
    let variation = signed_pattern(column * 5);
    // Numerators lie in [-136, 104], never zero. Division by 256 is exact.
    (bias * 32 + variation) as f32 / 256.0
}

fn signed_pattern(index: usize) -> i32 {
    let value = (index % 16) as i32;
    if value < 8 {
        value - 8
    } else {
        value - 7
    }
}

#[derive(Clone, Copy)]
enum Weights {
    Embedding,
    Head,
    Norm,
    Projection(usize),
}

struct TensorSpec {
    name: &'static str,
    columns: usize,
    rows: usize,
    weights: Weights,
}

impl TensorSpec {
    fn bytes(&self) -> u64 {
        (self.columns * self.rows * std::mem::size_of::<f32>()) as u64
    }

    fn weight(&self, row: usize, column: usize) -> f32 {
        match self.weights {
            Weights::Embedding => signed_pattern(row * 3 + column * 5) as f32 / 64.0,
            Weights::Head => expected_weight(row, column),
            Weights::Norm => 1.0,
            Weights::Projection(salt) => {
                signed_pattern(row * 5 + column * 3 + salt) as f32 / 1024.0
            }
        }
    }
}

fn string(writer: &mut impl Write, value: &str) -> io::Result<()> {
    writer.write_all(&(value.len() as u64).to_le_bytes())?;
    writer.write_all(value.as_bytes())
}

fn key(writer: &mut impl Write, name: &str, kind: u32) -> io::Result<()> {
    string(writer, name)?;
    writer.write_all(&kind.to_le_bytes())
}

fn array(writer: &mut impl Write, name: &str, element_kind: u32) -> io::Result<()> {
    key(writer, name, 9)?;
    writer.write_all(&element_kind.to_le_bytes())?;
    writer.write_all(&(VOCABULARY as u64).to_le_bytes())
}

fn padding(writer: &mut impl Write, bytes: u64) -> io::Result<()> {
    assert!(bytes < ALIGNMENT);
    writer.write_all(&[0u8; ALIGNMENT as usize][..bytes as usize])
}

fn align(value: u64) -> u64 {
    value.div_ceil(ALIGNMENT) * ALIGNMENT
}

fn write_payload(writer: &mut impl Write, tensor: &TensorSpec) -> io::Result<()> {
    // One bounded serialization block; never allocate a full weight matrix.
    let mut bytes = [0u8; BUFFER_BYTES];
    let elements = tensor.columns * tensor.rows;
    for start in (0..elements).step_by(BUFFER_BYTES / 4) {
        let count = (elements - start).min(BUFFER_BYTES / 4);
        for index in 0..count {
            let flat = start + index;
            let value = tensor.weight(flat / tensor.columns, flat % tensor.columns);
            debug_assert!(value.is_finite() && value.abs() <= 4.0);
            bytes[index * 4..index * 4 + 4].copy_from_slice(&value.to_le_bytes());
        }
        writer.write_all(&bytes[..count * 4])?;
    }
    Ok(())
}

fn write_gguf(writer: &mut BufWriter<File>) -> io::Result<()> {
    let tensors = [
        TensorSpec {
            name: "token_embd.weight",
            columns: EMBEDDING,
            rows: VOCABULARY,
            weights: Weights::Embedding,
        },
        TensorSpec {
            name: "output.weight",
            columns: EMBEDDING,
            rows: VOCABULARY,
            weights: Weights::Head,
        },
        TensorSpec {
            name: "output_norm.weight",
            columns: EMBEDDING,
            rows: 1,
            weights: Weights::Norm,
        },
        TensorSpec {
            name: "blk.0.attn_norm.weight",
            columns: EMBEDDING,
            rows: 1,
            weights: Weights::Norm,
        },
        TensorSpec {
            name: "blk.0.ffn_norm.weight",
            columns: EMBEDDING,
            rows: 1,
            weights: Weights::Norm,
        },
        TensorSpec {
            name: "blk.0.attn_q.weight",
            columns: EMBEDDING,
            rows: EMBEDDING,
            weights: Weights::Projection(1),
        },
        TensorSpec {
            name: "blk.0.attn_k.weight",
            columns: EMBEDDING,
            rows: EMBEDDING,
            weights: Weights::Projection(3),
        },
        TensorSpec {
            name: "blk.0.attn_v.weight",
            columns: EMBEDDING,
            rows: EMBEDDING,
            weights: Weights::Projection(5),
        },
        TensorSpec {
            name: "blk.0.attn_output.weight",
            columns: EMBEDDING,
            rows: EMBEDDING,
            weights: Weights::Projection(7),
        },
        TensorSpec {
            name: "blk.0.ffn_gate.weight",
            columns: EMBEDDING,
            rows: FEED_FORWARD,
            weights: Weights::Projection(9),
        },
        TensorSpec {
            name: "blk.0.ffn_up.weight",
            columns: EMBEDDING,
            rows: FEED_FORWARD,
            weights: Weights::Projection(11),
        },
        TensorSpec {
            name: "blk.0.ffn_down.weight",
            columns: FEED_FORWARD,
            rows: EMBEDDING,
            weights: Weights::Projection(13),
        },
    ];
    let integers = [
        ("general.alignment", ALIGNMENT as u32),
        ("llama.block_count", 1),
        ("llama.attention.head_count", 6),
        ("llama.attention.head_count_kv", 6),
        ("llama.embedding_length", EMBEDDING as u32),
        ("llama.feed_forward_length", FEED_FORWARD as u32),
        ("llama.context_length", 8),
        ("llama.rope.dimension_count", 48),
        ("llama.vocab_size", VOCABULARY as u32),
        ("tokenizer.ggml.bos_token_id", 1),
        ("tokenizer.ggml.eos_token_id", 2),
        ("tokenizer.ggml.unknown_token_id", 0),
    ];
    writer.write_all(b"GGUF")?;
    writer.write_all(&3u32.to_le_bytes())?;
    writer.write_all(&(tensors.len() as u64).to_le_bytes())?;
    // Twelve integer fields, two strings, two floats and three arrays.
    writer.write_all(&((integers.len() + 7) as u64).to_le_bytes())?;
    for (name, value) in [
        ("general.architecture", "llama"),
        ("tokenizer.ggml.model", "llama"),
    ] {
        key(writer, name, 8)?;
        string(writer, value)?;
    }
    for (name, value) in integers {
        key(writer, name, 4)?;
        writer.write_all(&value.to_le_bytes())?;
    }
    for (name, value) in [
        ("llama.attention.layer_norm_rms_epsilon", 0.5f32),
        ("llama.rope.freq_base", 16.0f32),
    ] {
        key(writer, name, 6)?;
        writer.write_all(&value.to_le_bytes())?;
    }
    array(writer, "tokenizer.ggml.tokens", 8)?;
    for id in 0..VOCABULARY {
        let token = match id {
            0 => "<unk>".to_owned(),
            1 => "<s>".to_owned(),
            2 => "</s>".to_owned(),
            3 => "▁".to_owned(),
            4..=259 => format!("<0x{:02X}>", id - 4),
            _ => format!("▁synthetic_{id:05}"),
        };
        string(writer, &token)?;
    }
    array(writer, "tokenizer.ggml.scores", 6)?;
    for _ in 0..VOCABULARY {
        writer.write_all(&(-1.0f32).to_le_bytes())?;
    }
    array(writer, "tokenizer.ggml.token_type", 5)?;
    for id in 0..VOCABULARY {
        let kind: i32 = match id {
            0 => 2,
            1 | 2 => 3,
            4..=259 => 6,
            _ => 1,
        };
        writer.write_all(&kind.to_le_bytes())?;
    }

    let mut offsets = [0u64; 12];
    let mut data_bytes = 0;
    for (index, tensor) in tensors.iter().enumerate() {
        offsets[index] = align(data_bytes);
        data_bytes = offsets[index] + tensor.bytes();
        string(writer, tensor.name)?;
        let rank = if matches!(tensor.weights, Weights::Norm) {
            1u32
        } else {
            2
        };
        writer.write_all(&rank.to_le_bytes())?;
        writer.write_all(&(tensor.columns as u64).to_le_bytes())?;
        if rank == 2 {
            writer.write_all(&(tensor.rows as u64).to_le_bytes())?;
        }
        writer.write_all(&0u32.to_le_bytes())?; // GGML F32.
        writer.write_all(&offsets[index].to_le_bytes())?;
    }
    let header_bytes = writer.stream_position()?;
    let data_start = align(header_bytes);
    assert!(data_start + data_bytes < MAX_SOURCE_BYTES);
    padding(writer, data_start - header_bytes)?;
    let mut written = 0;
    for (index, tensor) in tensors.iter().enumerate() {
        padding(writer, offsets[index] - written)?;
        write_payload(writer, tensor)?;
        written = offsets[index] + tensor.bytes();
    }
    writer.flush()?;
    assert_eq!(writer.stream_position()?, data_start + data_bytes);
    Ok(())
}

/// Write a one-layer 288/768, 6-query/6-KV-head, context-8 GGUF in the temp dir.
/// The 12 tensors contain 77,712,768 payload bytes plus small streamed metadata.
/// Only a 64 KiB I/O buffer, a 64 KiB payload block and one token string are held.
/// This creates a synthetic diagnostic input, not model/inference evidence.
pub fn full_head_fixture() -> Fixture {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let (fixture, file) = loop {
        let path = std::env::temp_dir().join(format!(
            "bml_fragment_native_full_head_{}_{}.gguf",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(file) => break (Fixture(path), file),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => panic!("create synthetic full-head GGUF: {error}"),
        }
    };
    // Construct the guard before writing, so unwinding also removes a partial file.
    let mut writer = BufWriter::with_capacity(BUFFER_BYTES, file);
    write_gguf(&mut writer).expect("write synthetic full-head GGUF");
    drop(writer);
    fixture
}
