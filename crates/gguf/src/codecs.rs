//! Explicit little-endian tensor decoding, independent of inference.

use crate::{GgufDataType, GgufError};

/// Decode exactly `elements` stored values into a new `f32` buffer.
///
/// Supports F32, F16, Q4_0, Q8_0 and Q6_K. Quantized data must contain complete
/// blocks (256 elements for Q6_K, 32 otherwise). Q4_0 stores low nibbles first.
/// The input must have exactly the expected length: neither trailing bytes
/// nor truncated blocks are accepted. Empty input with zero elements is valid.
///
/// This is an explicit allocation and, for quantized types, dequantization.
/// F32 values retain their bits. F16 values widen exactly, including signed
/// zero, infinities and NaN sign/payload bits. Quantized multiplication follows
/// ordinary IEEE `f32` arithmetic, including non-finite scales.
///
/// # Errors
///
/// Returns a typed error for unsupported types, incomplete block element
/// counts, length arithmetic overflow, an incorrect byte length or allocation
/// failure. No partial output is returned.
pub fn decode_f32(
    data_type: GgufDataType,
    data: &[u8],
    elements: usize,
) -> Result<Vec<f32>, GgufError> {
    let (block_elements, block_bytes) = match data_type {
        GgufDataType::F32 => (1, 4),
        GgufDataType::F16 => (1, 2),
        GgufDataType::Q4_0 => (32, 18),
        GgufDataType::Q8_0 => (32, 34),
        GgufDataType::Q6_K => (256, 210),
        _ => return Err(GgufError::UnsupportedDataType(data_type)),
    };
    if !elements.is_multiple_of(block_elements) {
        return Err(GgufError::InvalidBlockElements {
            data_type,
            elements,
            block_elements,
        });
    }
    let expected = (elements / block_elements)
        .checked_mul(block_bytes)
        .ok_or(GgufError::SizeOverflow)?;
    if data.len() != expected {
        return Err(GgufError::InvalidDataLength {
            expected,
            actual: data.len(),
        });
    }

    let mut values = Vec::new();
    values
        .try_reserve_exact(elements)
        .map_err(|_| GgufError::Allocation)?;
    match data_type {
        GgufDataType::F32 => {
            values.extend(
                data.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            );
        }
        GgufDataType::F16 => {
            values.extend(
                data.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]]))),
            );
        }
        GgufDataType::Q4_0 => {
            for block in data.as_chunks::<18>().0 {
                let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                for shift in [0, 4] {
                    values.extend(
                        block[2..]
                            .iter()
                            .map(|byte| (((byte >> shift) & 15) as i32 - 8) as f32 * scale),
                    );
                }
            }
        }
        GgufDataType::Q8_0 => {
            for block in data.as_chunks::<34>().0 {
                let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                values.extend(block[2..].iter().map(|&q| q as i8 as f32 * scale));
            }
        }
        GgufDataType::Q6_K => {
            for block in data.as_chunks::<210>().0 {
                let scale = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));
                for index in 0..256 {
                    let half = index / 128;
                    let quarter = (index % 128) / 32;
                    let lane = index % 32;
                    let low =
                        (block[half * 64 + (quarter % 2) * 32 + lane] >> (4 * (quarter / 2))) & 15;
                    let high = (block[128 + half * 32 + lane] >> (2 * quarter)) & 3;
                    let quant = i32::from(low + 16 * high) - 32;
                    let subscale = block[192 + index / 16] as i8;
                    // Keep GGML's multiplication order, including IEEE signed zero.
                    values.push((scale * f32::from(subscale)) * quant as f32);
                }
            }
        }
        _ => unreachable!("the data type was validated before allocation"),
    }
    Ok(values)
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = (bits >> 10) & 0x1f;
    let mantissa = u32::from(bits & 0x03ff);
    let magnitude = match exponent {
        // All binary16 subnormals widen exactly; this multiplication cannot
        // underflow f32 and also handles zero without losing its sign.
        0 => ((mantissa as f32) * f32::from_bits(0x3380_0000)).to_bits(),
        31 => 0x7f80_0000 + (mantissa << 13),
        _ => ((u32::from(exponent) + 112) << 23) + (mantissa << 13),
    };
    // Sign, exponent and mantissa occupy disjoint fields; adding them is exact.
    f32::from_bits(sign + magnitude)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_dequantize_q6_k_block(block: &[u8; 210]) -> [f32; 256] {
        let mut out = [0.0_f32; 256];
        let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));
        let ql = &block[0..128];
        let qh = &block[128..192];
        let sc = &block[192..208];
        for n in (0..256).step_by(128) {
            let ql_n = &ql[n / 2..];
            let qh_n = &qh[n / 4..];
            let sc_n = &sc[n / 16..];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql_n[l] & 0xF) | ((qh_n[l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql_n[l + 32] & 0xF) | (((qh_n[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql_n[l] >> 4) | (((qh_n[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql_n[l + 32] >> 4) | (((qh_n[l] >> 6) & 3) << 4)) as i32 - 32;
                out[n + l] = (d * f32::from(sc_n[is] as i8)) * q1 as f32;
                out[n + l + 32] = (d * f32::from(sc_n[is + 2] as i8)) * q2 as f32;
                out[n + l + 64] = (d * f32::from(sc_n[is + 4] as i8)) * q3 as f32;
                out[n + l + 96] = (d * f32::from(sc_n[is + 6] as i8)) * q4 as f32;
            }
        }
        out
    }

    #[test]
    fn q6_k_decodes_all_halves_quarters_lanes_and_subscales() {
        let mut block_a = [0u8; 210];
        for (i, byte) in block_a[..128].iter_mut().enumerate() {
            *byte = ((i * 17 + 5) & 0xFF) as u8;
        }
        for (i, byte) in block_a[128..192].iter_mut().enumerate() {
            *byte = ((i * 37 + 0b11_10_01_00) & 0xFF) as u8;
        }
        let scales: [i8; 16] = [-3, 2, -1, 5, 4, -2, 7, -6, 3, -4, 1, -5, 6, -7, 2, -3];
        for (byte, &s) in block_a[192..208].iter_mut().zip(&scales) {
            *byte = s as u8;
        }
        // f16 0.5 = 0x3800
        block_a[208..210].copy_from_slice(&0x3800_u16.to_le_bytes());

        // Second block exercises signed zero when quant == 0 (low=0, high=2 => 32-32=0) and scale*subscale < 0.
        let mut block_b = [0u8; 210];
        block_b[128..192].fill(0b10_10_10_10);
        block_b[192..208].fill((-2_i8) as u8);
        block_b[208..210].copy_from_slice(&0x3800_u16.to_le_bytes());

        let mut payload = Vec::with_capacity(420);
        payload.extend_from_slice(&block_a);
        payload.extend_from_slice(&block_b);

        let decoded = decode_f32(GgufDataType::Q6_K, &payload, 512).unwrap();
        let expected_a = reference_dequantize_q6_k_block(&block_a);
        let expected_b = reference_dequantize_q6_k_block(&block_b);

        for (i, (&got, &want)) in decoded[..256].iter().zip(&expected_a).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "Q6_K block_a mismatch at index {i}: got={got}, want={want}"
            );
        }
        for (i, (&got, &want)) in decoded[256..].iter().zip(&expected_b).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "Q6_K block_b mismatch at index {i}: got={got}, want={want}"
            );
            assert_eq!(got.to_bits(), (-0.0_f32).to_bits());
        }
    }
}
