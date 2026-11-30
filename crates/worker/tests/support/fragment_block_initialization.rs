//! Bounded, authenticated weight initialization for diagnostic worker processes.
//!
//! This is a separate blocked profile: the legacy one-frame initializer and its
//! 100k-values-per-matrix contract are unchanged. Blocks carry at most 32 rows and
//! 100k F64 values; the sum of complete logical matrices is capped before taking
//! a worker partition. Initialization does not compile or execute BML graphs.
//! GraphLimits, opcode and per-logical-projection execution quotas must still be
//! checked by the caller before execution; splitting never resets those quotas.

use super::probe::{Matrix, MAX_FRAME};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::HashSet, io::Write};

pub const MAX_LOGICAL_MATRICES: usize = 128;
pub const MAX_TOTAL_VALUES: usize = 32 * 1024 * 1024;
pub const MAX_BLOCK_VALUES: usize = 100_000;
pub const MAX_BLOCK_ROWS: usize = 32;
pub const MAX_BLOCKS: usize = 4096;
pub const MAX_METADATA_BYTES: usize = 1024 * 1024;
pub const MAX_AGGREGATE_FRAME_BYTES: usize = 768 * 1024 * 1024;
pub const MAX_CONTEXT: u32 = 8;
const VERSION: u32 = 1;
// A serialized u64 needs at most 20 decimal digits plus one separator. Reserve
// headroom for the bounded block descriptor and any outer diagnostic envelope.
// Actual serialized body sizes are checked independently for every block.
const SAFE_VALUES_PER_FRAME: usize = (MAX_FRAME - 4096) / 21;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MatrixSpec {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub row_start: usize,
    pub row_end: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlockSpec {
    pub index: usize,
    pub matrix_index: usize,
    pub row_start: usize,
    pub rows: usize,
    pub value_count: usize,
    pub payload_sha256: String,
    /// Canonical JSON body bytes, excluding the four-byte length prefix.
    pub frame_bytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub version: u32,
    pub source_sha256: String,
    pub context: u32,
    pub part: u8,
    pub matrices: Vec<MatrixSpec>,
    pub blocks: Vec<BlockSpec>,
    /// Sum over complete matrices, including rows assigned to the other worker.
    pub total_logical_values: usize,
    /// Values carried by this worker's selected partition.
    pub total_values: usize,
    pub total_payload_bytes: usize,
    /// Sum of canonical block JSON body bytes plus four-byte frame prefixes.
    pub total_block_frame_bytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Block {
    pub index: usize,
    pub matrix_index: usize,
    pub row_start: usize,
    pub rows: usize,
    pub weights_bits: Vec<u64>,
}

#[derive(Clone, Debug)]
pub struct Plan {
    pub manifest: Manifest,
    pub blocks: Vec<Block>,
    pub digest: String,
}

impl Plan {
    pub fn from_matrices(
        matrices: &[Matrix],
        source_sha256: &str,
        context: u32,
        part: u8,
    ) -> Result<Self, String> {
        validate_identity(source_sha256, context, part)?;
        if matrices.is_empty() || matrices.len() > MAX_LOGICAL_MATRICES {
            return Err("logical matrix count outside 1..=128".into());
        }
        let mut names = HashSet::new();
        let mut specs = Vec::with_capacity(matrices.len());
        let mut total_logical_values = 0usize;
        let mut total_values = 0usize;
        for matrix in matrices {
            validate_name(&matrix.name, &mut names)?;
            let values = logical_values(matrix.rows, matrix.cols)?;
            if values != matrix.weights.len() {
                return Err(format!(
                    "{}: logical matrix payload length mismatch",
                    matrix.name
                ));
            }
            total_logical_values = add_capped_values(total_logical_values, values)?;
            if matrix
                .weights
                .iter()
                .any(|value| !value.is_finite() || value.abs() > 4.0)
            {
                return Err(format!(
                    "{}: weights exceed unchanged finite magnitude bound 4",
                    matrix.name
                ));
            }
            let (row_start, row_end) = assigned_rows(matrix.rows, part);
            let selected = (row_end - row_start)
                .checked_mul(matrix.cols)
                .ok_or("partition value count overflow")?;
            total_values = add_capped_values(total_values, selected)?;
            specs.push(MatrixSpec {
                name: matrix.name.clone(),
                rows: matrix.rows,
                cols: matrix.cols,
                row_start,
                row_end,
            });
        }

        let mut blocks = Vec::new();
        let mut block_specs = Vec::new();
        let mut total_block_frame_bytes = 0usize;
        for (matrix_index, (matrix, spec)) in matrices.iter().zip(&specs).enumerate() {
            let rows_per_block = MAX_BLOCK_ROWS
                .min(MAX_BLOCK_VALUES / matrix.cols)
                .min(SAFE_VALUES_PER_FRAME / matrix.cols);
            if rows_per_block == 0 {
                return Err(format!(
                    "{}: one row exceeds blocked transport budget; column slicing is not implemented",
                    matrix.name
                ));
            }
            for row_start in (spec.row_start..spec.row_end).step_by(rows_per_block) {
                if blocks.len() == MAX_BLOCKS {
                    return Err("blocked initialization exceeds 4096 blocks".into());
                }
                let rows = rows_per_block.min(spec.row_end - row_start);
                let start = row_start
                    .checked_mul(matrix.cols)
                    .ok_or("block payload offset overflow")?;
                let values = rows
                    .checked_mul(matrix.cols)
                    .ok_or("block payload size overflow")?;
                let end = start
                    .checked_add(values)
                    .ok_or("block payload end overflow")?;
                let block = Block {
                    index: blocks.len(),
                    matrix_index,
                    row_start,
                    rows,
                    weights_bits: matrix.weights[start..end]
                        .iter()
                        .map(|value| value.to_bits())
                        .collect(),
                };
                let frame_bytes = block_frame_bytes(&block)?;
                total_block_frame_bytes = add_frame_bytes(total_block_frame_bytes, frame_bytes)?;
                block_specs.push(BlockSpec {
                    index: block.index,
                    matrix_index,
                    row_start,
                    rows,
                    value_count: values,
                    payload_sha256: payload_digest(&block.weights_bits),
                    frame_bytes,
                });
                blocks.push(block);
            }
        }
        let manifest = Manifest {
            version: VERSION,
            source_sha256: source_sha256.to_owned(),
            context,
            part,
            matrices: specs,
            blocks: block_specs,
            total_logical_values,
            total_values,
            total_payload_bytes: total_values
                .checked_mul(8)
                .ok_or("payload byte count overflow")?,
            total_block_frame_bytes,
        };
        validate_manifest(&manifest)?;
        let digest = manifest_digest(&manifest)?;
        Ok(Self {
            manifest,
            blocks,
            digest,
        })
    }
}

/// Canonical manifest commitment, including each descriptor's payload SHA-256.
/// This deliberately does not perform semantic validation: receivers validate
/// identity, shape, coverage and budget rules independently of digest equality.
pub fn manifest_digest(manifest: &Manifest) -> Result<String, String> {
    let bytes = manifest_bytes(manifest)?;
    let mut digest = Sha256::new();
    digest.update(b"BML diagnostic blocked initialization manifest v1\0");
    digest.update(&bytes);
    Ok(format!("{:x}", digest.finalize()))
}

/// JSON body size, excluding transport framing/envelopes. The transport caller
/// must also cap actual incoming bytes, including whitespace and its envelope.
pub fn block_frame_bytes(block: &Block) -> Result<usize, String> {
    if block.rows == 0 || block.rows > MAX_BLOCK_ROWS {
        return Err("block row count outside 1..=32".into());
    }
    if block.weights_bits.is_empty() || block.weights_bits.len() > MAX_BLOCK_VALUES {
        return Err("block values outside 1..=100000".into());
    }
    encoded_len(block, MAX_FRAME, "block JSON frame")
}

/// Fully authenticated, committed weight data. This is not a compiled graph or
/// an execution READY proof. Only the selected partition's weights are retained.
#[derive(Debug)]
pub struct Loaded {
    pub manifest: Manifest,
    pub blocks: Vec<Block>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Loading,
    Committed,
    Invalid,
}

pub struct Receiver {
    manifest: Manifest,
    blocks: Vec<Block>,
    received_values: usize,
    received_frame_bytes: usize,
    state: State,
}

impl Receiver {
    pub fn new(
        manifest: Manifest,
        expected_digest: &str,
        source_sha256: &str,
        context: u32,
        part: u8,
    ) -> Result<Self, String> {
        validate_identity(source_sha256, context, part)?;
        if !valid_sha256(expected_digest) {
            return Err("invalid expected manifest digest".into());
        }
        if manifest.source_sha256 != source_sha256
            || manifest.context != context
            || manifest.part != part
        {
            return Err("manifest source/context/part identity mismatch".into());
        }
        if manifest_digest(&manifest)? != expected_digest {
            return Err("manifest digest mismatch".into());
        }
        validate_manifest(&manifest)?;
        Ok(Self {
            manifest,
            blocks: Vec::new(),
            received_values: 0,
            received_frame_bytes: 0,
            state: State::Loading,
        })
    }

    pub fn accept_block(&mut self, block: Block) -> Result<(), String> {
        let result = self.accept_inner(block);
        if result.is_err() {
            self.invalidate();
        }
        result
    }

    fn accept_inner(&mut self, block: Block) -> Result<(), String> {
        if self.state != State::Loading {
            return Err("blocked initializer is not loading".into());
        }
        let expected = self
            .manifest
            .blocks
            .get(self.blocks.len())
            .ok_or("unexpected extra block")?;
        if block.index != expected.index
            || block.matrix_index != expected.matrix_index
            || block.row_start != expected.row_start
            || block.rows != expected.rows
            || block.weights_bits.len() != expected.value_count
        {
            return Err("block order/descriptor/coverage mismatch".into());
        }
        let frame_bytes = block_frame_bytes(&block)?;
        if frame_bytes != expected.frame_bytes {
            return Err("block canonical frame byte count mismatch".into());
        }
        if payload_digest(&block.weights_bits) != expected.payload_sha256 {
            return Err("block payload digest mismatch".into());
        }
        if block.weights_bits.iter().any(|&bits| {
            let value = f64::from_bits(bits);
            !value.is_finite() || value.abs() > 4.0
        }) {
            return Err("block weights exceed unchanged finite magnitude bound 4".into());
        }
        self.received_values = add_capped_values(self.received_values, block.weights_bits.len())?;
        self.received_frame_bytes = add_frame_bytes(self.received_frame_bytes, frame_bytes)?;
        if self.received_values > self.manifest.total_values
            || self.received_frame_bytes > self.manifest.total_block_frame_bytes
        {
            return Err("block stream exceeds committed aggregate budget".into());
        }
        self.blocks.push(block);
        Ok(())
    }

    /// Commit is successful only after the entire ordered stream. A failed or
    /// repeated commit invalidates this receiver; no partial Loaded can escape.
    pub fn finish(&mut self) -> Result<Loaded, String> {
        if self.state != State::Loading
            || self.blocks.len() != self.manifest.blocks.len()
            || self.received_values != self.manifest.total_values
            || self.received_frame_bytes != self.manifest.total_block_frame_bytes
        {
            self.invalidate();
            return Err("blocked initialization commit is incomplete or invalidated".into());
        }
        self.state = State::Committed;
        Ok(Loaded {
            manifest: self.manifest.clone(),
            blocks: std::mem::take(&mut self.blocks),
        })
    }

    pub fn is_invalidated(&self) -> bool {
        self.state == State::Invalid
    }

    fn invalidate(&mut self) {
        self.blocks.clear();
        self.received_values = 0;
        self.received_frame_bytes = 0;
        self.state = State::Invalid;
    }
}

fn validate_manifest(manifest: &Manifest) -> Result<(), String> {
    validate_identity(&manifest.source_sha256, manifest.context, manifest.part)?;
    if manifest.version != VERSION {
        return Err("unsupported blocked manifest version".into());
    }
    if manifest.matrices.is_empty() || manifest.matrices.len() > MAX_LOGICAL_MATRICES {
        return Err("logical matrix count outside 1..=128".into());
    }
    if manifest.blocks.is_empty() || manifest.blocks.len() > MAX_BLOCKS {
        return Err("blocked manifest block count outside 1..=4096".into());
    }
    let metadata_bytes = encoded_len(manifest, MAX_METADATA_BYTES, "manifest metadata")?;
    let mut names = HashSet::new();
    let mut logical_total = 0usize;
    let mut selected_total = 0usize;
    let mut frame_total = 0usize;
    let mut cursor = 0usize;
    for (matrix_index, matrix) in manifest.matrices.iter().enumerate() {
        validate_name(&matrix.name, &mut names)?;
        let values = logical_values(matrix.rows, matrix.cols)?;
        logical_total = add_capped_values(logical_total, values)?;
        if (matrix.row_start, matrix.row_end) != assigned_rows(matrix.rows, manifest.part) {
            return Err("logical matrix partition coverage mismatch".into());
        }
        let selected = (matrix.row_end - matrix.row_start)
            .checked_mul(matrix.cols)
            .ok_or("partition value count overflow")?;
        selected_total = add_capped_values(selected_total, selected)?;
        let mut next_row = matrix.row_start;
        while cursor < manifest.blocks.len() && manifest.blocks[cursor].matrix_index == matrix_index
        {
            let block = &manifest.blocks[cursor];
            if block.index != cursor
                || block.row_start != next_row
                || block.rows == 0
                || block.rows > MAX_BLOCK_ROWS
            {
                return Err("manifest block order or row coverage mismatch".into());
            }
            let count = block
                .rows
                .checked_mul(matrix.cols)
                .ok_or("block value count overflow")?;
            if count == 0 || count > MAX_BLOCK_VALUES || count != block.value_count {
                return Err(
                    "manifest block value count exceeds budget or disagrees with shape".into(),
                );
            }
            next_row = next_row
                .checked_add(block.rows)
                .ok_or("block row range overflow")?;
            if next_row > matrix.row_end {
                return Err("manifest block rows overlap or escape assigned partition".into());
            }
            if !valid_sha256(&block.payload_sha256) {
                return Err("invalid block payload digest".into());
            }
            if block.frame_bytes == 0 || block.frame_bytes > MAX_FRAME {
                return Err("manifest block frame exceeds unchanged 2 MiB limit".into());
            }
            frame_total = add_frame_bytes(frame_total, block.frame_bytes)?;
            cursor += 1;
        }
        if next_row != matrix.row_end {
            return Err("manifest block coverage has a gap or reordered matrix".into());
        }
    }
    if cursor != manifest.blocks.len() {
        return Err("manifest contains blocks outside logical matrix coverage".into());
    }
    if logical_total != manifest.total_logical_values
        || selected_total != manifest.total_values
        || selected_total.checked_mul(8) != Some(manifest.total_payload_bytes)
        || frame_total != manifest.total_block_frame_bytes
    {
        return Err("manifest aggregate value/byte budget mismatch".into());
    }
    frame_total
        .checked_add(metadata_bytes)
        .and_then(|value| value.checked_add(4))
        .filter(|&value| value <= MAX_AGGREGATE_FRAME_BYTES)
        .ok_or("manifest plus block frames exceed aggregate byte budget")?;
    Ok(())
}

fn manifest_bytes(manifest: &Manifest) -> Result<Vec<u8>, String> {
    encoded_len(manifest, MAX_METADATA_BYTES, "manifest metadata")?;
    serde_json::to_vec(manifest).map_err(|error| format!("manifest serialization: {error}"))
}

fn encoded_len(value: &impl Serialize, maximum: usize, kind: &str) -> Result<usize, String> {
    struct Counter {
        count: usize,
        maximum: usize,
    }
    impl Write for Counter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.count = self
                .count
                .checked_add(bytes.len())
                .filter(|&value| value <= self.maximum)
                .ok_or_else(|| std::io::Error::other("serialized byte budget exceeded"))?;
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut counter = Counter { count: 0, maximum };
    serde_json::to_writer(&mut counter, value).map_err(|error| format!("{kind}: {error}"))?;
    Ok(counter.count)
}

fn payload_digest(bits: &[u64]) -> String {
    let mut digest = Sha256::new();
    digest.update(b"BML diagnostic F64 weight block v1\0");
    for value in bits {
        digest.update(value.to_le_bytes());
    }
    format!("{:x}", digest.finalize())
}

fn validate_identity(source_sha256: &str, context: u32, part: u8) -> Result<(), String> {
    if !valid_sha256(source_sha256) {
        return Err("source SHA-256 must contain 64 lowercase hex digits".into());
    }
    if !(1..=MAX_CONTEXT).contains(&context) || part > 2 {
        return Err("blocked initialization requires context 1..=8 and part 0/1/2".into());
    }
    Ok(())
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn validate_name<'a>(name: &'a str, names: &mut HashSet<&'a str>) -> Result<(), String> {
    if name.is_empty() || name.len() > 256 || !names.insert(name) {
        return Err("invalid or duplicate logical matrix name".into());
    }
    Ok(())
}

fn logical_values(rows: usize, cols: usize) -> Result<usize, String> {
    if rows < 2 || cols == 0 {
        return Err("logical matrix requires rows>=2 and cols>0".into());
    }
    rows.checked_mul(cols)
        .ok_or_else(|| "logical matrix value count overflow".into())
}

fn assigned_rows(rows: usize, part: u8) -> (usize, usize) {
    match part {
        0 => (0, rows),
        1 => (0, rows / 2),
        2 => (rows / 2, rows),
        _ => unreachable!("part validated before partition calculation"),
    }
}

fn add_capped_values(current: usize, additional: usize) -> Result<usize, String> {
    current
        .checked_add(additional)
        .filter(|&value| value <= MAX_TOTAL_VALUES)
        .ok_or_else(|| "complete logical/selected matrices exceed 32 Mi F64 value budget".into())
}

fn add_frame_bytes(current: usize, body_bytes: usize) -> Result<usize, String> {
    current
        .checked_add(body_bytes)
        .and_then(|value| value.checked_add(4))
        .filter(|&value| value <= MAX_AGGREGATE_FRAME_BYTES)
        .ok_or_else(|| "aggregate block frames exceed 768 MiB byte budget".into())
}
