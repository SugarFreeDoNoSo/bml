//! Independent scalar-oracle regressions for the validated Llama CPU profile.
//!
//! Golden values below were calculated in f64 by a separate full-sequence
//! Python implementation: dense causal attention matrices for every layer,
//! rather than the production incremental KV algorithm. Power-of-two fixture
//! coefficients have exact f32 representations. The residual-only case also
//! has a closed-form result derived directly from the embedding and head.

use bml_gguf::GgufDataType;
use bml_inference::model::{project_f32_rows, Config, Model, NativeToken, Operation, Session};
use bml_inference::tokenizer::TokenizerSpec;
use bml_inference::{Result, Tensor};

const VOCAB: usize = 262;
const TOKENS: [u32; 3] = [259, 260, 261];

#[test]
fn q6_output_rows_stay_quantized_and_match_a_closed_form_projection() {
    let mut fixture = Fixture::empty_projections(256, 4, 2, 256);
    fixture.weight("token_embd.weight").bytes = bytes(&vec![1.0; 256 * VOCAB]);
    let mut encoded = Vec::new();
    for token in 0..VOCAB {
        let mut block = [0u8; 210];
        block[192..208].fill((token as i32 % 7 - 3) as i8 as u8);
        block[208..].copy_from_slice(&0x3800u16.to_le_bytes());
        encoded.extend(block);
    }
    let output = fixture.weight("output.weight");
    output.dtype = GgufDataType::Q6_K;
    output.bytes = encoded;
    let pointer = output.bytes.as_ptr();
    let model = fixture.model().unwrap();
    let stored = model
        .tensors()
        .iter()
        .find(|t| t.name == "output.weight")
        .unwrap();
    assert_eq!(stored.data.as_ptr(), pointer);
    assert_eq!(stored.data.len(), 210 * VOCAB);
    let logits = model.session(2).unwrap().decode(TOKENS[0]).unwrap();
    for (token, &actual) in logits.iter().enumerate() {
        let expected = -16.0 * (token as i32 % 7 - 3) as f64 * 256.0 / 1.125f64.sqrt();
        assert!(
            (f64::from(actual) - expected).abs() < 0.002,
            "token {token}: {actual} vs {expected}"
        );
    }
}

struct Weight {
    name: String,
    dims: Vec<u64>,
    dtype: GgufDataType,
    bytes: Vec<u8>,
}

struct Fixture {
    config: Config,
    weights: Vec<Weight>,
}

fn vocabulary() -> TokenizerSpec {
    let mut tokens = vec!["<unk>".into(), "<s>".into(), "</s>".into()];
    let mut token_types = vec![2, 3, 3];
    for byte in 0..256 {
        tokens.push(format!("<0x{byte:02X}>"));
        token_types.push(6);
    }
    tokens.extend(["▁one".into(), "▁two".into(), "▁three".into()]);
    token_types.extend([1, 1, 1]);
    TokenizerSpec {
        scores: vec![-1.0; tokens.len()],
        tokens,
        token_types,
        bos_id: 1,
        eos_id: 2,
        unk_id: 0,
        add_bos: true,
        add_eos: false,
        add_space_prefix: true,
    }
}

impl Fixture {
    fn model(&self) -> Result<Model<'_>> {
        Model::from_tensors(
            self.config.clone(),
            vocabulary(),
            self.weights
                .iter()
                .map(|weight| Tensor {
                    name: weight.name.clone(),
                    dims: weight.dims.clone(),
                    dtype: weight.dtype,
                    data: &weight.bytes,
                })
                .collect(),
        )
    }

    fn add(&mut self, name: &str, dims: &[usize], values: Vec<f32>) {
        assert_eq!(dims.iter().product::<usize>(), values.len());
        self.weights.push(Weight {
            name: name.into(),
            dims: dims.iter().map(|&n| n as u64).collect(),
            dtype: GgufDataType::F32,
            bytes: values.into_iter().flat_map(f32::to_le_bytes).collect(),
        });
    }

    fn weight(&mut self, name: &str) -> &mut Weight {
        self.weights.iter_mut().find(|w| w.name == name).unwrap()
    }

    fn empty_projections(width: usize, heads: usize, kv_heads: usize, ff: usize) -> Self {
        let mut fixture = Self {
            config: Config {
                embedding_length: width,
                block_count: 2,
                head_count: heads,
                head_count_kv: kv_heads,
                feed_forward_length: ff,
                context_length: 8,
                vocab_size: VOCAB,
                rope_dimension_count: width / heads,
                rope_freq_base: 16.0,
                rms_norm_eps: 0.125,
            },
            weights: Vec::new(),
        };
        fixture.add(
            "token_embd.weight",
            &[width, VOCAB],
            vec![0.0; width * VOCAB],
        );
        fixture.add("output.weight", &[width, VOCAB], vec![0.0; width * VOCAB]);
        fixture.add("output_norm.weight", &[width], vec![1.0; width]);
        let kv_width = width / heads * kv_heads;
        for layer in 0..2 {
            for role in ["attn_norm", "ffn_norm"] {
                fixture.add(
                    &format!("blk.{layer}.{role}.weight"),
                    &[width],
                    vec![1.0; width],
                );
            }
            for (role, input, output) in [
                ("attn_q", width, width),
                ("attn_k", width, kv_width),
                ("attn_v", width, kv_width),
                ("attn_output", width, width),
                ("ffn_gate", width, ff),
                ("ffn_up", width, ff),
                ("ffn_down", ff, width),
            ] {
                fixture.add(
                    &format!("blk.{layer}.{role}.weight"),
                    &[input, output],
                    vec![0.0; input * output],
                );
            }
        }
        fixture
    }

    fn tiny(heads: usize, kv_heads: usize, residual_only: bool) -> Self {
        let mut fixture = Self::empty_projections(4, heads, kv_heads, 3);
        let mut embeddings = vec![0.0; 4 * VOCAB];
        embeddings[259 * 4..].copy_from_slice(&[
            0.5, -1.0, 1.5, 2.0, -1.5, 0.25, 2.0, -0.75, 1.0, 0.5, -0.25, -2.0,
        ]);
        fixture.weight("token_embd.weight").bytes = bytes(&embeddings);
        let mut output = vec![0.0; 4 * VOCAB];
        output[259 * 4..].copy_from_slice(&[
            -0.5, 0.25, 1.0, -0.75, 1.0, -2.0, 0.5, 0.25, -1.0, 0.75, -0.25, 1.5,
        ]);
        fixture.weight("output.weight").bytes = bytes(&output);
        fixture.weight("output_norm.weight").bytes = bytes(&[1.25, 0.75, 0.5, 1.5]);
        for layer in 0..2 {
            fixture
                .weight(&format!("blk.{layer}.attn_norm.weight"))
                .bytes = bytes(&[1.0, 0.75, 1.25, 0.5]);
            fixture
                .weight(&format!("blk.{layer}.ffn_norm.weight"))
                .bytes = bytes(&[0.875, 1.125, 1.0, 1.25]);
            if !residual_only {
                for (role, seed) in [
                    ("attn_q", 1),
                    ("attn_k", 2),
                    ("attn_v", 3),
                    ("attn_output", 4),
                    ("ffn_gate", 5),
                    ("ffn_up", 6),
                    ("ffn_down", 7),
                ] {
                    let weight = fixture.weight(&format!("blk.{layer}.{role}.weight"));
                    let values: Vec<_> = (0..weight.bytes.len() / 4)
                        .map(|index| ((index * 7 + seed + layer * 3) % 17) as f32 / 16.0 - 0.5)
                        .collect();
                    weight.bytes = bytes(&values);
                }
            }
        }
        fixture
    }
}

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn assert_logits(logits: &[f32], expected: [f64; 3]) {
    assert_eq!(logits.len(), VOCAB);
    assert!(logits[..259].iter().all(|&value| value == 0.0));
    for (&actual, expected) in logits[259..].iter().zip(expected) {
        assert!(
            (f64::from(actual) - expected).abs() < 2e-5,
            "{actual} != {expected}"
        );
    }
}

#[test]
fn residuals_final_norm_and_untied_head_match_closed_form() {
    let fixture = Fixture::tiny(2, 1, true);
    let model = fixture.model().unwrap();
    // Zero attention/MLP outputs must leave [0.5,-1,1.5,2] untouched.
    // mean square + epsilon = 7.5/4 + 0.125 = 2.
    // Learned final norm and the separate head give these exact dot products.
    let sqrt_two = 2.0_f64.sqrt();
    let logits = model.session(4).unwrap().decode(TOKENS[0]).unwrap();
    assert_logits(
        &logits,
        [-2.0 / sqrt_two, 3.25 / sqrt_two, 3.125 / sqrt_two],
    );
}

#[test]
fn absent_output_head_uses_tied_embedding_after_final_norm() {
    let mut fixture = Fixture::tiny(2, 1, true);
    fixture.weights.retain(|w| w.name != "output.weight");
    let model = fixture.model().unwrap();
    let logits = model.session(4).unwrap().decode(TOKENS[0]).unwrap();
    let root = 2.0_f64.sqrt();
    assert_logits(&logits, [8.1875 / root, -1.875 / root, -5.9375 / root]);
}

#[test]
fn two_layer_gqa_matches_independent_full_sequence_oracle() {
    let fixture = Fixture::tiny(2, 1, false);
    let model = fixture.model().unwrap();
    let expected = [
        [-1.746476876880815, 2.5002479441475693, 2.3770837468960226],
        [0.6890248253978942, 0.8892841969402803, 0.0987847915851895],
        [0.7962413170399363, 1.0211478582351188, -4.582839687788002],
    ];
    let mut incremental = model.session(4).unwrap();
    assert_eq!(incremental.context(), 4);
    for (index, &token) in TOKENS.iter().enumerate() {
        let decoded = incremental.decode(token).unwrap();
        assert_logits(&decoded, expected[index]);
        let batched = model
            .session(4)
            .unwrap()
            .prefill(&TOKENS[..=index])
            .unwrap();
        assert_eq!(decoded, batched);
    }
    assert_eq!(incremental.position(), 3);
    assert_eq!(incremental.kv_bytes(), 2 * 2 * 4 * 2 * 4);
    let memory = model.memory_plan(4).unwrap();
    assert_eq!(
        memory.encoded_weight_bytes,
        fixture
            .weights
            .iter()
            .map(|weight| weight.bytes.len())
            .sum::<usize>()
    );
    assert_eq!(memory.kv_bytes, incremental.kv_bytes());
    assert_eq!(memory.decoded_row_bytes, 16);
    assert!(memory.scratch_bytes_upper_bound >= VOCAB * 4);
    assert_eq!(model.plan().first(), Some(&Operation::Embedding));
    assert_eq!(model.plan().last(), Some(&Operation::Logits));
}

#[test]
fn rotary_frequencies_honor_nondefault_base_and_position() {
    // A four-dimensional head has a second pair with angle pos/sqrt(16).
    // Interleaving heads, using base 10000, or skipping positions changes this.
    let fixture = Fixture::tiny(1, 1, false);
    let model = fixture.model().unwrap();
    let logits = model.session(4).unwrap().prefill(&TOKENS).unwrap();
    assert_logits(
        &logits,
        [1.1293451437293034, -0.002498090084058855, -4.50064472264914],
    );
}

#[test]
fn session_rejects_overflow_and_invalid_batches_without_committing_tokens() {
    let fixture = Fixture::tiny(2, 1, false);
    let model = fixture.model().unwrap();
    assert!(model.session(0).is_err());
    assert!(model.session(9).is_err());
    let mut session = model.session(2).unwrap();
    session.decode(TOKENS[0]).unwrap();
    assert!(session.prefill(&TOKENS[1..]).is_err());
    assert!(session.prefill(&[u32::MAX]).is_err());
    assert!(session.prefill(&[]).is_err());
    assert_eq!(session.position(), 1);
    let final_logits = session.decode(TOKENS[1]).unwrap();
    let fresh = model.session(2).unwrap().prefill(&TOKENS[..2]).unwrap();
    assert_eq!(final_logits, fresh);
    assert!(session.decode(TOKENS[2]).is_err());
    session.reset();
    assert_eq!(session.position(), 0);
    let reset = session.decode(TOKENS[2]).unwrap();
    let fresh = model.session(2).unwrap().decode(TOKENS[2]).unwrap();
    assert_eq!(reset, fresh);
    let mut session = model.session(4).unwrap();
    assert!(session.prefill(&[TOKENS[0], u32::MAX]).is_err());
    assert_eq!(session.position(), 0);
}

#[test]
fn arithmetic_failure_rolls_back_the_whole_prefill_batch() {
    let mut fixture = Fixture::tiny(2, 1, true);
    fixture.weight("blk.0.ffn_gate.weight").bytes = bytes(&[f32::MAX; 12]);
    let model = fixture.model().unwrap();
    let mut session = model.session(4).unwrap();
    // Token zero has zero embeddings; the first token succeeds. The second
    // overflows a projection despite all stored weights being finite.
    assert!(session.prefill(&[0, TOKENS[0]]).is_err());
    assert_eq!(session.position(), 0);
    assert_eq!(
        session.decode(0).unwrap(),
        model.session(4).unwrap().decode(0).unwrap()
    );
    assert_eq!(session.position(), 1);
}

fn native_two_layers(session: &mut Session<'_>, token: u32) -> Result<Vec<f32>> {
    let step = session.begin_token(token)?;
    let step = step.layer(0)?;
    let step = step.layer(1)?;
    step.finish()
}

#[test]
fn fragment_projection_preserves_signed_zero_reduction_cast_and_tails() {
    let negative_zeros = project_f32_rows(&bytes(&[1.0; 15]), 3, 5, &[-0.0; 5]).unwrap();
    assert!(negative_zeros
        .iter()
        .all(|value| value.to_bits() == (-0.0f32).to_bits()));

    // F64 loses the middle unit at 2^54; cancellation before that unit retains
    // it. These two rows distinguish column order from a reassociated reduction.
    let huge = 2.0f32.powi(54);
    let ordered = project_f32_rows(
        &bytes(&[huge, 1.0, -huge, huge, -huge, 1.0]),
        2,
        3,
        &[1.0; 3],
    )
    .unwrap();
    assert_eq!(
        ordered.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        [0, 1.0f32.to_bits()]
    );

    // Products and accumulation stay F64 until the final F32 cast. Three
    // quarters of an F32 ulp round up; an exact half rounds to even.
    let rounded = project_f32_rows(
        &bytes(&[
            1.0,
            2.0f32.powi(-24),
            2.0f32.powi(-25),
            1.0,
            2.0f32.powi(-24),
            0.0,
        ]),
        2,
        3,
        &[1.0; 3],
    )
    .unwrap();
    assert_eq!(rounded[0].to_bits(), 1.0f32.to_bits() + 1);
    assert_eq!(rounded[1].to_bits(), 1.0f32.to_bits());

    let subnormal = f32::from_bits(1);
    assert_eq!(
        project_f32_rows(&bytes(&[1.0, 1.0]), 1, 2, &[subnormal; 2]).unwrap()[0].to_bits(),
        2
    );
    assert_eq!(
        project_f32_rows(&bytes(&[0.25]), 1, 1, &[-subnormal]).unwrap()[0].to_bits(),
        (-0.0f32).to_bits()
    );

    // Both dimensions have tails outside groups of four; the last column and
    // last row each contribute to the closed-form integer outputs.
    let tail = project_f32_rows(
        &bytes(&(1..=5).flat_map(|row| [row as f32; 5]).collect::<Vec<_>>()),
        5,
        5,
        &[1.0, 2.0, 3.0, 4.0, 5.0],
    )
    .unwrap();
    assert_eq!(tail, [15.0, 30.0, 45.0, 60.0, 75.0]);
}

#[test]
fn fragment_projection_rejects_invalid_sizes_nonfinite_values_and_overflow() {
    for (rows, cols, weights, input) in [
        (0, 1, vec![], vec![1.0]),
        (1, 0, vec![], vec![]),
        (1, 1, vec![0_u8; 3], vec![1.0]),
        (1, 1, vec![0_u8; 5], vec![1.0]),
        (1, 1, bytes(&[1.0]), vec![]),
        (usize::MAX, 2, vec![], vec![]),
        (1, usize::MAX, vec![], vec![]),
    ] {
        assert!(project_f32_rows(&weights, rows, cols, &input).is_err());
    }
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(project_f32_rows(&bytes(&[1.0]), 1, 1, &[invalid]).is_err());
        for input in [0.0, 1.0, -1.0] {
            assert!(project_f32_rows(&bytes(&[invalid]), 1, 1, &[input]).is_err());
        }
    }
    assert!(project_f32_rows(&bytes(&[f32::MAX]), 1, 1, &[2.0]).is_err());
}

#[test]
fn fragment_output_tensor_selects_the_validated_untied_or_tied_head() {
    let mut fixture = Fixture::tiny(2, 1, false);
    let expected = fixture.weight("output.weight").bytes.as_ptr();
    let model = fixture.model().unwrap();
    assert_eq!(model.output_tensor().name, "output.weight");
    assert_eq!(model.output_tensor().data.as_ptr(), expected);
    assert_eq!(model.output_tensor().dims, [4, VOCAB as u64]);
    drop(model);
    fixture
        .weights
        .retain(|weight| weight.name != "output.weight");
    let expected = fixture.weight("token_embd.weight").bytes.as_ptr();
    let model = fixture.model().unwrap();
    assert_eq!(model.output_tensor().name, "token_embd.weight");
    assert_eq!(model.output_tensor().data.as_ptr(), expected);
}

#[test]
fn fragment_output_projection_matches_monolithic_prefill_and_decode_bits() {
    let fixture = Fixture::tiny(2, 1, false);
    let model = fixture.model().unwrap();
    let mut session = model.session(4).unwrap();
    let mut ordinary = model.session(4).unwrap();
    let head = model.output_tensor();
    let cols = model.config().embedding_length;
    for (position, token) in TOKENS.into_iter().enumerate() {
        let logits = session
            .begin_token(token)
            .unwrap()
            .layer(0)
            .unwrap()
            .layer(1)
            .unwrap()
            .finish_with_output_projection(|normalized| {
                let mut joined = Vec::new();
                for rows in [0..1, 1..130, 130..VOCAB] {
                    joined.extend(project_f32_rows(
                        &head.data[rows.start * cols * 4..rows.end * cols * 4],
                        rows.len(),
                        cols,
                        normalized,
                    )?);
                }
                Ok(joined)
            })
            .unwrap();
        let expected = ordinary.decode(token).unwrap();
        assert_eq!(
            logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(session.position(), position + 1);
    }
}

#[test]
fn fragment_ffn_down_tensors_are_layer_specific_and_checked() {
    let fixture = Fixture::tiny(2, 1, false);
    let model = fixture.model().unwrap();
    for layer in 0..2 {
        let expected = fixture
            .weights
            .iter()
            .find(|weight| weight.name == format!("blk.{layer}.ffn_down.weight"))
            .unwrap();
        let tensor = model.feed_forward_down_tensor(layer).unwrap();
        assert_eq!(tensor.name, expected.name);
        assert_eq!(tensor.dtype, GgufDataType::F32);
        assert_eq!(tensor.dims, [3, 4]);
        assert_eq!(tensor.data.as_ptr(), expected.bytes.as_ptr());
    }
    assert_ne!(
        model.feed_forward_down_tensor(0).unwrap().data,
        model.feed_forward_down_tensor(1).unwrap().data
    );
    for invalid in [2, usize::MAX] {
        assert!(model.feed_forward_down_tensor(invalid).is_err());
    }
}

#[test]
fn fragment_ffn_down_projection_preserves_every_layer_and_causal_decode_bits() {
    let fixture = Fixture::tiny(2, 1, false);
    let model = fixture.model().unwrap();
    let mut fragmented = model.session(6).unwrap();
    let mut ordinary = model.session(6).unwrap();
    let mut calls = Vec::new();
    for (position, token) in TOKENS.into_iter().enumerate() {
        let mut step = fragmented.begin_token(token).unwrap();
        for layer in 0..2 {
            let tensor = model.feed_forward_down_tensor(layer).unwrap();
            step = step
                .layer_with_down_projection(layer, |activation| {
                    assert_eq!(activation.len(), 3);
                    assert!(activation.iter().any(|&value| value != 0.0));
                    calls.push((position, layer));
                    // Unequal ranges, three columns and a final single row
                    // exercise tails without reassociating a row's reduction.
                    let mut output = Vec::new();
                    for rows in [0..1, 1..3, 3..4] {
                        output.extend(project_f32_rows(
                            &tensor.data[rows.start * 3 * 4..rows.end * 3 * 4],
                            rows.len(),
                            3,
                            activation,
                        )?);
                    }
                    assert!(output.iter().all(|&value| value != 0.0));
                    Ok(output)
                })
                .unwrap();
        }
        let logits = step.finish().unwrap();
        let expected = ordinary.decode(token).unwrap();
        assert_eq!(
            logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(fragmented.position(), position + 1);
        assert_eq!(fragmented.kv_bytes(), ordinary.kv_bytes());
    }
    assert_eq!(calls, [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]);

    // The subsequent ordinary decode observes the KV prefix established by
    // all previous fragmented layers. This is causal parity, not a snapshot
    // assertion about private KV allocation bytes.
    let continuation = fragmented.decode(TOKENS[0]).unwrap();
    let expected = ordinary.decode(TOKENS[0]).unwrap();
    assert_eq!(
        continuation.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // A finite but wrong callback result must affect the returned logits;
    // calling a callback and discarding it is not valid delegation.
    let mut changed = model.session(2).unwrap();
    let changed_logits = changed
        .begin_token(TOKENS[0])
        .unwrap()
        .layer_with_down_projection(0, |_| Ok(vec![0.0; 4]))
        .unwrap()
        .layer_with_down_projection(1, |_| Ok(vec![0.0; 4]))
        .unwrap()
        .finish()
        .unwrap();
    let expected = model.session(2).unwrap().decode(TOKENS[0]).unwrap();
    assert_ne!(
        changed_logits
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

#[test]
fn fragment_ffn_down_failure_and_invalid_results_preserve_committed_prefix() {
    let fixture = Fixture::tiny(2, 1, false);
    let model = fixture.model().unwrap();
    for failed_layer in 0..2 {
        for invalid in [
            Err(bml_inference::Error("FFN projection peer failed".into())),
            Ok(vec![0.0; 3]),
            Ok(vec![0.0; 5]),
            Ok(vec![f32::NAN; 4]),
            Ok(vec![f32::INFINITY; 4]),
            Ok(vec![f32::NEG_INFINITY; 4]),
        ] {
            let mut session = model.session(4).unwrap();
            session.decode(TOKENS[0]).unwrap();
            let mut step = session.begin_token(TOKENS[1]).unwrap();
            for layer in 0..failed_layer {
                step = step.layer(layer).unwrap();
            }
            assert!(step
                .layer_with_down_projection(failed_layer, |_| invalid)
                .is_err());
            assert_eq!(session.position(), 1);
            let recovered = session.decode(TOKENS[2]).unwrap();
            let expected = model
                .session(4)
                .unwrap()
                .prefill(&[TOKENS[0], TOKENS[2]])
                .unwrap();
            assert_eq!(
                recovered.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(session.position(), 2);
        }
    }
}

#[test]
fn fragment_ffn_down_rejects_wrong_order_and_failed_activations_before_callback() {
    let mut fixture = Fixture::tiny(2, 1, false);
    let model = fixture.model().unwrap();
    let mut session = model.session(4).unwrap();
    for invalid in [1, 2, usize::MAX] {
        assert!(session
            .begin_token(TOKENS[0])
            .unwrap()
            .layer_with_down_projection(invalid, |_| panic!("wrong-order layer called projection"))
            .is_err());
        assert_eq!(session.position(), 0);
    }
    assert!(session
        .begin_token(TOKENS[0])
        .unwrap()
        .layer(0)
        .unwrap()
        .layer_with_down_projection(0, |_| panic!("repeated layer called projection"))
        .is_err());
    assert_eq!(session.position(), 0);
    drop(session);
    drop(model);

    // Stored weights are finite, but the gate projection overflows before
    // the down callback. Invalid activations must never cross this boundary.
    fixture = Fixture::tiny(2, 1, true);
    fixture.weight("blk.0.ffn_gate.weight").bytes = bytes(&[f32::MAX; 12]);
    let model = fixture.model().unwrap();
    let mut session = model.session(2).unwrap();
    assert!(session
        .begin_token(TOKENS[0])
        .unwrap()
        .layer_with_down_projection(0, |_| panic!("failed gate called projection"))
        .is_err());
    assert_eq!(session.position(), 0);
}

#[test]
fn fragment_output_projection_receives_the_original_final_normalization_once() {
    let fixture = Fixture::tiny(2, 1, true);
    let model = fixture.model().unwrap();
    let mut session = model.session(2).unwrap();
    session
        .begin_token(TOKENS[0])
        .unwrap()
        .layer(0)
        .unwrap()
        .layer(1)
        .unwrap()
        .finish_with_output_projection(|normalized| {
            // Empty layer projections preserve the embedding. Its squared mean
            // is 1.875 and epsilon is .125, hence the F32 scale is 1/sqrt(2).
            let scale = 2.0f64.sqrt().recip() as f32;
            let expected = [
                0.5 * scale * 1.25,
                -scale * 0.75,
                1.5 * scale * 0.5,
                2.0 * scale * 1.5,
            ];
            assert_eq!(
                normalized.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            project_f32_rows(model.output_tensor().data, VOCAB, 4, normalized)
        })
        .unwrap();
    assert_eq!(session.position(), 1);
}

#[test]
fn fragment_output_projection_failure_or_invalid_logits_preserves_committed_prefix() {
    let fixture = Fixture::tiny(2, 1, false);
    let model = fixture.model().unwrap();
    let mut session = model.session(4).unwrap();
    session.decode(TOKENS[0]).unwrap();
    for invalid in [
        Err(bml_inference::Error("projection peer failed".into())),
        Ok(vec![0.0; VOCAB - 1]),
        Ok(vec![0.0; VOCAB + 1]),
        Ok(vec![f32::NAN; VOCAB]),
        Ok(vec![f32::INFINITY; VOCAB]),
    ] {
        let result = session
            .begin_token(TOKENS[1])
            .unwrap()
            .layer(0)
            .unwrap()
            .layer(1)
            .unwrap()
            .finish_with_output_projection(|_| invalid);
        assert!(result.is_err());
        assert_eq!(session.position(), 1);
    }
    let recovered = session.decode(TOKENS[2]).unwrap();
    let expected = model
        .session(4)
        .unwrap()
        .prefill(&[TOKENS[0], TOKENS[2]])
        .unwrap();
    assert_eq!(
        recovered.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(session.position(), 2);
}

#[test]
fn fragment_output_projection_is_not_called_before_layers_or_failed_normalization() {
    let mut fixture = Fixture::tiny(2, 1, true);
    let model = fixture.model().unwrap();
    let mut session = model.session(2).unwrap();
    assert!(session
        .begin_token(TOKENS[0])
        .unwrap()
        .finish_with_output_projection(|_| panic!("incomplete layer plan called projection"))
        .is_err());
    assert_eq!(session.position(), 0);
    drop(session);
    drop(model);
    fixture.weight("output_norm.weight").bytes = bytes(&[f32::MAX; 4]);
    let model = fixture.model().unwrap();
    let mut session = model.session(2).unwrap();
    assert!(session
        .begin_token(TOKENS[0])
        .unwrap()
        .layer(0)
        .unwrap()
        .layer(1)
        .unwrap()
        .finish_with_output_projection(|_| panic!("failed normalization called projection"))
        .is_err());
    assert_eq!(session.position(), 0);
}

#[test]
fn emitted_native_layer_sequence_matches_regular_session_and_oracle() {
    let fixture = Fixture::tiny(2, 1, false);
    let model = fixture.model().unwrap();
    let native: NativeToken = native_two_layers;
    let mut session = model.session(4).unwrap();
    for (index, &token) in TOKENS.iter().enumerate() {
        let logits = native(&mut session, token).unwrap();
        let ordinary = model
            .session(4)
            .unwrap()
            .prefill(&TOKENS[..=index])
            .unwrap();
        assert_eq!(logits, ordinary);
        assert_eq!(session.position(), index + 1);
    }
}

#[test]
fn native_steps_reject_wrong_order_and_can_be_abandoned_without_commit() {
    let fixture = Fixture::tiny(2, 1, false);
    let model = fixture.model().unwrap();
    let mut session = model.session(2).unwrap();
    assert!(session.begin_token(u32::MAX).is_err());
    assert!(session
        .begin_token(TOKENS[0])
        .unwrap()
        .layer(usize::MAX)
        .is_err());
    assert!(session.begin_token(TOKENS[0]).unwrap().finish().is_err());
    assert!(session
        .begin_token(TOKENS[0])
        .unwrap()
        .layer(0)
        .unwrap()
        .layer(0)
        .is_err());
    assert!(session
        .begin_token(TOKENS[0])
        .unwrap()
        .layer(0)
        .unwrap()
        .finish()
        .is_err());
    drop(session.begin_token(TOKENS[0]).unwrap().layer(0).unwrap());
    assert_eq!(session.position(), 0);
    let logits = native_two_layers(&mut session, TOKENS[1]).unwrap();
    assert_eq!(logits, model.session(2).unwrap().decode(TOKENS[1]).unwrap());
    native_two_layers(&mut session, TOKENS[2]).unwrap();
    assert!(session.begin_token(TOKENS[0]).is_err());
    assert_eq!(session.position(), 2);
}

#[test]
fn native_kernel_failure_does_not_commit_an_incomplete_token() {
    let mut fixture = Fixture::tiny(2, 1, true);
    fixture.weight("blk.0.ffn_gate.weight").bytes = bytes(&[f32::MAX; 12]);
    let model = fixture.model().unwrap();
    let mut session = model.session(4).unwrap();
    native_two_layers(&mut session, 0).unwrap();
    assert!(native_two_layers(&mut session, TOKENS[0]).is_err());
    assert_eq!(session.position(), 1);
    let logits = native_two_layers(&mut session, 0).unwrap();
    assert_eq!(logits, model.session(4).unwrap().prefill(&[0, 0]).unwrap());
    assert_eq!(session.position(), 2);
}

#[test]
fn session_budget_rejects_large_allocations_before_reserving_kv() {
    let mut fixture = Fixture::tiny(2, 1, false);
    fixture.config.context_length = 100_000_000;
    let model = fixture.model().unwrap();
    assert!(model.session(100_000_000).is_err());
    assert!(model.session_with_memory_limit(2, 0).is_err());
    let plan = model.memory_plan(2).unwrap();
    let exact_limit = plan.kv_bytes + plan.scratch_bytes_upper_bound;
    assert!(model.session_with_memory_limit(2, exact_limit - 1).is_err());
    assert!(model.session_with_memory_limit(2, exact_limit).is_ok());
    let mut encoded = serde_json::to_value(&fixture.config).unwrap();
    encoded["rope_scaling"] = serde_json::json!("linear");
    assert!(serde_json::from_value::<Config>(encoded).is_err());
}

#[test]
fn untrusted_configuration_rejects_each_invalid_dimension_and_float_boundary() {
    let valid = Fixture::tiny(2, 1, false).config;
    for field in [
        "embedding_length",
        "block_count",
        "head_count",
        "head_count_kv",
        "feed_forward_length",
        "context_length",
        "vocab_size",
        "rope_dimension_count",
    ] {
        let mut serialized = serde_json::to_value(&valid).unwrap();
        serialized[field] = 0.into();
        let config: Config = serde_json::from_value(serialized).unwrap();
        assert!(config.validate().is_err(), "zero {field} was accepted");
    }
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0, 0.0] {
        let mut config = valid.clone();
        config.rms_norm_eps = value;
        assert!(config.validate().is_err(), "epsilon {value} was accepted");
        config = valid.clone();
        config.rope_freq_base = value;
        assert!(config.validate().is_err(), "RoPE base {value} was accepted");
    }
    for field in [
        "embedding_length",
        "block_count",
        "feed_forward_length",
        "context_length",
        "vocab_size",
    ] {
        let mut serialized = serde_json::to_value(&valid).unwrap();
        serialized[field] = serde_json::json!(usize::MAX - 1);
        let config: Config = serde_json::from_value(serialized).unwrap();
        assert!(
            config.validate().is_err(),
            "overflowing {field} was accepted"
        );
    }
    let mut config = valid.clone();
    config.embedding_length = 3;
    assert!(
        config.validate().is_err(),
        "fractional head width was accepted"
    );
    config.head_count = 1;
    config.rope_dimension_count = 3;
    assert!(
        config.validate().is_err(),
        "odd rotary head width was accepted"
    );
    config = valid;
    config.head_count = 0;
    assert_eq!(config.head_dimension(), 0);
}

#[test]
fn invalid_configurations_and_resources_are_rejected_before_execution() {
    for change in 0..7 {
        let mut fixture = Fixture::tiny(2, 1, false);
        match change {
            0 => fixture.config.head_count = 0,
            1 => fixture.config.head_count_kv = 3,
            2 => fixture.config.rope_dimension_count = 1,
            3 => fixture.config.rms_norm_eps = f32::NAN,
            4 => fixture.config.rope_freq_base = 0.0,
            5 => fixture.config.vocab_size -= 1,
            _ => fixture.config.context_length = usize::MAX,
        }
        assert!(fixture.model().is_err(), "config change {change}");
    }
    for change in 0..7 {
        let mut fixture = Fixture::tiny(2, 1, false);
        match change {
            0 => {
                fixture.weights.retain(|w| w.name != "output_norm.weight");
            }
            1 => fixture.weight("blk.0.attn_k.weight").dims.reverse(),
            2 => fixture.weight("token_embd.weight").bytes[0..4]
                .copy_from_slice(&f32::NAN.to_le_bytes()),
            3 => {
                fixture.weight("blk.0.ffn_gate.weight").bytes.pop();
            }
            4 => fixture.weight("blk.0.ffn_gate.weight").name = "blk.0.ffn_gate.bias".into(),
            5 => fixture.add("unknown.weight", &[1], vec![0.0]),
            _ => fixture.add("output_norm.weight", &[4], vec![1.0; 4]),
        }
        assert!(fixture.model().is_err(), "resource change {change}");
    }
}

#[test]
fn quantized_embedding_rows_remain_borrowed_and_use_signed_block_scales() {
    let mut fixture = Fixture::empty_projections(32, 4, 2, 32);
    let mut quantized = vec![0_u8; VOCAB * 18];
    for (token, scale) in [(259, 0x3800_u16), (260, 0xbc00_u16)] {
        let row = &mut quantized[token * 18..(token + 1) * 18];
        row[..2].copy_from_slice(&scale.to_le_bytes());
        for (index, byte) in row[2..].iter_mut().enumerate() {
            *byte = index as u8 | ((15 - index) as u8) << 4;
        }
    }
    let embedding = fixture.weight("token_embd.weight");
    embedding.dtype = GgufDataType::Q4_0;
    embedding.bytes = quantized;
    let pointer = embedding.bytes.as_ptr();
    let mut output = vec![0.0; 32 * VOCAB];
    output[259 * 32] = 1.0;
    output[260 * 32 + 16] = 1.0;
    output[261 * 32 + 31] = 1.0;
    fixture.weight("output.weight").bytes = bytes(&output);
    let model = fixture.model().unwrap();
    let stored = model
        .tensors()
        .iter()
        .find(|t| t.name == "token_embd.weight")
        .unwrap();
    assert_eq!(stored.dtype, GgufDataType::Q4_0);
    assert_eq!(stored.data.as_ptr(), pointer);
    assert_eq!(stored.data.len(), 18 * VOCAB);
    let logits = model.session(2).unwrap().decode(TOKENS[0]).unwrap();
    let denominator = 5.5_f64.sqrt(); // squared norm 172 / 32 + epsilon 0.125
    assert_logits(
        &logits,
        [-4.0 / denominator, 3.5 / denominator, -4.0 / denominator],
    );
    let logits = model.session(2).unwrap().decode(TOKENS[1]).unwrap();
    let denominator = 21.625_f64.sqrt(); // squared norm 688 / 32 + epsilon
    assert_logits(
        &logits,
        [8.0 / denominator, -7.0 / denominator, 8.0 / denominator],
    );
}

#[test]
fn half_precision_weights_match_the_full_sequence_oracle() {
    let mut fixture = Fixture::tiny(2, 1, false);
    for weight in &mut fixture.weights {
        let mut half = Vec::new();
        for bytes in weight.bytes.as_chunks::<4>().0 {
            let value = f32::from_le_bytes(*bytes);
            let bits = value.to_bits();
            // Every fixture coefficient is exactly representable in binary16.
            let encoded = if value == 0.0 {
                0
            } else {
                let exponent = ((bits >> 23) & 0xff) - 112;
                assert!((1..31).contains(&exponent));
                assert_eq!(bits & 0x1fff, 0);
                (((bits >> 16) & 0x8000) | (exponent << 10) | ((bits & 0x7fffff) >> 13)) as u16
            };
            half.extend_from_slice(&encoded.to_le_bytes());
        }
        weight.bytes = half;
        weight.dtype = GgufDataType::F16;
    }
    let model = fixture.model().unwrap();
    assert_logits(
        &model.session(3).unwrap().prefill(&TOKENS).unwrap(),
        [0.7962413170399363, 1.0211478582351188, -4.582839687788002],
    );
}

#[test]
fn signed_q8_output_rows_match_an_independent_closed_form() {
    let mut fixture = Fixture::empty_projections(32, 4, 2, 32);
    let mut embeddings = vec![0.0; VOCAB * 32];
    for pair in embeddings[259 * 32..260 * 32].as_chunks_mut::<2>().0 {
        pair.copy_from_slice(&[1.0, -2.0]);
    }
    fixture.weight("token_embd.weight").bytes = bytes(&embeddings);
    let mut quantized = vec![0_u8; VOCAB * 34];
    let first = &mut quantized[259 * 34..260 * 34];
    first[..2].copy_from_slice(&0x2400_u16.to_le_bytes()); // +1/64
    for group in first[2..].as_chunks_mut::<4>().0 {
        group.copy_from_slice(&[128, 255, 0, 127]);
    }
    let second = &mut quantized[260 * 34..261 * 34];
    second[..2].copy_from_slice(&0xb400_u16.to_le_bytes()); // -0.25
    second[2..].fill(1);
    let third = &mut quantized[261 * 34..262 * 34];
    third[..2].copy_from_slice(&0x3c00_u16.to_le_bytes()); // +1
    third[2..].fill(255);
    let output = fixture.weight("output.weight");
    output.dtype = GgufDataType::Q8_0;
    output.bytes = quantized;
    let model = fixture.model().unwrap();
    let denominator = 2.625_f64.sqrt();
    assert_logits(
        &model.session(1).unwrap().decode(TOKENS[0]).unwrap(),
        [-47.5 / denominator, 4.0 / denominator, 16.0 / denominator],
    );
}

#[test]
fn nonfinite_quantization_scale_is_rejected_at_import() {
    let mut fixture = Fixture::empty_projections(32, 4, 2, 32);
    let embedding = fixture.weight("token_embd.weight");
    embedding.dtype = GgufDataType::Q8_0;
    embedding.bytes = vec![0; VOCAB * 34];
    embedding.bytes[..2].copy_from_slice(&0x7c00_u16.to_le_bytes());
    assert!(fixture.model().is_err());
}

#[test]
fn staged_layer_sessions_match_causal_logits_across_tokens_and_requests() {
    let fixture = Fixture::tiny(2, 1, false);
    let model = fixture.model().unwrap();
    let budget = bml_inference::model::DEFAULT_SESSION_MEMORY_LIMIT;
    let mut first = model.layer_session(0..1, 4, budget).unwrap();
    let mut second = model.layer_session(1..2, 4, budget).unwrap();
    let mut other_first = model.layer_session(0..1, 4, budget).unwrap();
    let mut other_second = model.layer_session(1..2, 4, budget).unwrap();
    let mut local = model.session(4).unwrap();
    let mut other_local = model.session(4).unwrap();
    for (position, &token) in TOKENS.iter().enumerate() {
        let hidden = first
            .forward(position, &model.embed_token(token).unwrap())
            .unwrap();
        let hidden = second.forward(position, &hidden).unwrap();
        assert_eq!(
            model.final_logits(&hidden).unwrap(),
            local.decode(token).unwrap()
        );
        // Interleave a separate request with a different token order.
        let other = TOKENS[TOKENS.len() - 1 - position];
        let hidden = other_first
            .forward(position, &model.embed_token(other).unwrap())
            .unwrap();
        let hidden = other_second.forward(position, &hidden).unwrap();
        assert_eq!(
            model.final_logits(&hidden).unwrap(),
            other_local.decode(other).unwrap()
        );
    }
    assert_eq!(first.layers(), 0..1);
    assert_eq!(second.position(), TOKENS.len());
}

#[test]
fn staged_layers_reject_bad_positions_inputs_and_budgets_without_commit() {
    let fixture = Fixture::tiny(2, 1, false);
    let model = fixture.model().unwrap();
    let budget = bml_inference::model::DEFAULT_SESSION_MEMORY_LIMIT;
    assert!(model.layer_session(0..0, 2, budget).is_err());
    assert!(model.layer_session(0..3, 2, budget).is_err());
    assert!(model.layer_session(0..1, 2, 0).is_err());
    assert!(model.embed_token(u32::MAX).is_err());
    assert!(model.final_logits(&[]).is_err());
    let input = model.embed_token(TOKENS[0]).unwrap();
    let mut session = model.layer_session(0..2, 1, budget).unwrap();
    assert!(session.forward(1, &input).is_err());
    assert!(session.forward(0, &[]).is_err());
    let mut invalid = input.clone();
    invalid[0] = f32::NAN;
    assert!(session.forward(0, &invalid).is_err());
    assert_eq!(session.position(), 0);
    let output = session.forward(0, &input).unwrap();
    assert!(session.forward(0, &input).is_err());
    assert!(session.forward(1, &input).is_err());
    session.reset();
    assert_eq!(session.forward(0, &input).unwrap(), output);
    assert_eq!(session.kv_bytes(), model.session(1).unwrap().kv_bytes());
}

#[test]
fn staged_numerical_failure_does_not_commit_partial_layer_caches() {
    let mut fixture = Fixture::tiny(2, 1, true);
    fixture.weight("blk.1.ffn_gate.weight").bytes = bytes(&[f32::MAX; 12]);
    let model = fixture.model().unwrap();
    let budget = bml_inference::model::DEFAULT_SESSION_MEMORY_LIMIT;
    let mut session = model.layer_session(0..2, 4, budget).unwrap();
    assert!(session
        .forward(0, &model.embed_token(TOKENS[0]).unwrap())
        .is_err());
    assert_eq!(session.position(), 0);
    let zero = model.embed_token(0).unwrap();
    let retry = session.forward(0, &zero).unwrap();
    let mut fresh = model.layer_session(0..2, 4, budget).unwrap();
    assert_eq!(retry, fresh.forward(0, &zero).unwrap());
    assert_eq!(
        session.forward(1, &zero).unwrap(),
        fresh.forward(1, &zero).unwrap()
    );
}

fn accept_within(
    listener: &std::net::TcpListener,
    timeout: std::time::Duration,
) -> std::io::Result<std::net::TcpStream> {
    listener.set_nonblocking(true)?;
    let deadline = std::time::Instant::now() + timeout;
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                stream.set_nonblocking(false)?;
                return Ok(stream);
            }
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                if std::time::Instant::now() >= deadline {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        "test listener accept deadline exceeded",
                    ));
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Err(error) => return Err(error),
        }
    }
}

#[test]
fn tcp_layer_pipeline_matches_local_logits_and_preserves_causal_order() {
    use bml_inference::remote::{serve_layer_connection, LayerClient, RemoteLimits};
    use std::net::TcpListener;
    let fixture = Fixture::tiny(2, 1, false);
    let model = fixture.model().unwrap();
    let first = TcpListener::bind("127.0.0.1:0").unwrap();
    let second = TcpListener::bind("127.0.0.1:0").unwrap();
    let addresses = [first.local_addr().unwrap(), second.local_addr().unwrap()];
    let limits = RemoteLimits {
        timeout: std::time::Duration::from_secs(3),
        ..Default::default()
    };
    std::thread::scope(|scope| {
        let model_ref = &model;
        let a = scope.spawn(move || {
            let stream = accept_within(&first, std::time::Duration::from_secs(5))
                .map_err(|e| bml_inference::Error(e.to_string()))?;
            serve_layer_connection(model_ref, 0..1, stream, limits)
        });
        let b = scope.spawn(move || {
            let stream = accept_within(&second, std::time::Duration::from_secs(5))
                .map_err(|e| bml_inference::Error(e.to_string()))?;
            serve_layer_connection(model_ref, 1..2, stream, limits)
        });
        let mut first = LayerClient::connect(addresses[0], 4, model.fingerprint(), limits).unwrap();
        let mut second =
            LayerClient::connect(addresses[1], 4, model.fingerprint(), limits).unwrap();
        assert_eq!(first.layers(), 0..1);
        assert_eq!(second.layers(), 1..2);
        let mut local = model.session(4).unwrap();
        for (position, token) in TOKENS.into_iter().enumerate() {
            let input = model.embed_token(token).unwrap();
            assert!(first.forward(position + 1, &input).is_err());
            let hidden = first.forward(position, &input).unwrap();
            assert!(first.forward(position, &input).is_err());
            let hidden = second.forward(position, &hidden).unwrap();
            assert_eq!(
                model.final_logits(&hidden).unwrap(),
                local.decode(token).unwrap()
            );
        }
        first.reset().unwrap();
        second.reset().unwrap();
        local.reset();
        let hidden = first
            .forward(0, &model.embed_token(TOKENS[1]).unwrap())
            .unwrap();
        let hidden = second.forward(0, &hidden).unwrap();
        assert_eq!(
            model.final_logits(&hidden).unwrap(),
            local.decode(TOKENS[1]).unwrap()
        );
        first.close().unwrap();
        second.close().unwrap();
        a.join().unwrap().unwrap();
        b.join().unwrap().unwrap();
    });
}

#[test]
fn remote_layer_server_rejects_oversized_frame_before_payload_allocation() {
    use bml_inference::remote::{serve_layer_connection, RemoteLimits};
    use std::io::Write;
    use std::net::{TcpListener, TcpStream};
    let fixture = Fixture::tiny(2, 1, false);
    let model = fixture.model().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    std::thread::scope(|scope| {
        let server = scope.spawn(|| {
            let stream = accept_within(&listener, std::time::Duration::from_secs(5))
                .map_err(|e| bml_inference::Error(e.to_string()))?;
            serve_layer_connection(
                &model,
                0..1,
                stream,
                RemoteLimits {
                    frame_bytes: 128,
                    timeout: std::time::Duration::from_secs(3),
                    ..Default::default()
                },
            )
        });
        let mut client = TcpStream::connect(address).unwrap();
        client.write_all(&u32::MAX.to_le_bytes()).unwrap();
        assert!(server
            .join()
            .unwrap()
            .unwrap_err()
            .to_string()
            .contains("frame size"));
    });
}

#[test]
fn numerical_fingerprint_is_order_independent_and_detects_config_and_weights() {
    let fixture = Fixture::tiny(2, 1, false);
    let original = fixture.model().unwrap().fingerprint();
    let mut reordered = Fixture::tiny(2, 1, false);
    reordered.weights.reverse();
    let model = reordered.model().unwrap();
    assert_eq!(model.fingerprint(), original);
    assert_eq!(model.fingerprint(), original); // Cached identity is stable.
    let mut changed = Fixture::tiny(2, 1, false);
    changed.config.rope_freq_base *= 2.;
    assert_ne!(changed.model().unwrap().fingerprint(), original);
    let mut changed = Fixture::tiny(2, 1, false);
    changed.weight("blk.0.attn_norm.weight").bytes[..4].copy_from_slice(&2.0f32.to_le_bytes());
    assert_ne!(changed.model().unwrap().fingerprint(), original);
}

#[test]
fn remote_open_rejects_another_model_revision() {
    use bml_inference::remote::{serve_layer_connection, LayerClient, RemoteLimits};
    use std::net::TcpListener;
    let fixture = Fixture::tiny(2, 1, false);
    let model = fixture.model().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let limits = RemoteLimits {
        timeout: std::time::Duration::from_secs(3),
        ..Default::default()
    };
    std::thread::scope(|scope| {
        let server = scope.spawn(|| {
            let stream = accept_within(&listener, std::time::Duration::from_secs(5))
                .map_err(|e| bml_inference::Error(e.to_string()))?;
            serve_layer_connection(&model, 0..1, stream, limits)
        });
        let mut wrong = model.fingerprint();
        wrong[0] ^= 1;
        let error = LayerClient::connect(address, 4, wrong, RemoteLimits::default())
            .err()
            .unwrap();
        assert!(error.to_string().contains("model identity"));
        server.join().unwrap().unwrap();
    });
}

#[test]
fn remote_coordinator_validates_prompt_and_runs_full_layer_pipeline() {
    use bml_inference::remote::{serve_layer_connection, RemoteLimits, RemotePipeline};
    use std::net::TcpListener;
    let fixture = Fixture::tiny(2, 1, false);
    let model = fixture.model().unwrap();
    let listeners = [
        TcpListener::bind("127.0.0.1:0").unwrap(),
        TcpListener::bind("127.0.0.1:0").unwrap(),
    ];
    let addresses = listeners.each_ref().map(|l| l.local_addr().unwrap());
    let limits = RemoteLimits {
        timeout: std::time::Duration::from_secs(3),
        ..Default::default()
    };
    std::thread::scope(|scope| {
        let model_ref = &model;
        let servers: Vec<_> = listeners
            .into_iter()
            .enumerate()
            .map(|(i, listener)| {
                scope.spawn(move || {
                    let stream = accept_within(&listener, std::time::Duration::from_secs(5))
                        .map_err(|e| bml_inference::Error(e.to_string()))?;
                    serve_layer_connection(model_ref, i..i + 1, stream, limits)
                })
            })
            .collect();
        let mut pipeline = RemotePipeline::connect(&model, &addresses, 4, limits).unwrap();
        assert!(pipeline
            .prefill(&[])
            .unwrap_err()
            .to_string()
            .contains("invalid remote prompt"));
        assert_eq!(pipeline.position(), 0);
        assert!(pipeline.prefill(&[TOKENS[0], u32::MAX]).is_err());
        assert!(pipeline.decode(u32::MAX).is_err());
        assert_eq!(pipeline.position(), 0);
        assert_eq!(
            pipeline.prefill(&TOKENS).unwrap(),
            model.session(4).unwrap().prefill(&TOKENS).unwrap()
        );
        assert_eq!(pipeline.position(), 3);
        assert!(pipeline.prefill(&TOKENS).is_err());
        assert_eq!(
            pipeline.position(),
            3,
            "overflow must not consume the last slot"
        );
        // A rejected prompt leaves both remote KV sessions and the coordinator
        // healthy: prefill can still fill the exact remaining capacity.
        assert_eq!(
            pipeline.prefill(&[TOKENS[0]]).unwrap(),
            model
                .session(4)
                .unwrap()
                .prefill(&[TOKENS[0], TOKENS[1], TOKENS[2], TOKENS[0]])
                .unwrap()
        );
        assert_eq!(pipeline.position(), 4);
        pipeline.reset().unwrap();
        assert_eq!(
            pipeline.decode(TOKENS[2]).unwrap(),
            model.session(4).unwrap().decode(TOKENS[2]).unwrap()
        );
        pipeline.close().unwrap();
        for server in servers {
            server.join().unwrap().unwrap();
        }
    });
}

#[test]
fn remote_pipeline_context_admission_precedes_a_permissive_peer() {
    let fixture = Fixture::tiny(2, 1, false);
    let model = fixture.model().unwrap();
    assert_eq!(model.config().context_length, 8);
    for context in [8, 9] {
        let (result, received) = permissive_pipeline_admission(&model, context, (0, 2, 4));
        if context == 8 {
            result.unwrap();
            assert_eq!(received.unwrap()["Open"]["context"], 8);
        } else {
            assert_eq!(
                result.unwrap_err(),
                "invalid remote pipeline endpoints/context"
            );
            assert!(received.is_none(), "invalid context must not reach a peer");
        }
    }
}

#[test]
fn remote_pipeline_requires_a_complete_prefix_and_the_model_hidden_width() {
    let fixture = Fixture::tiny(2, 1, false);
    let model = fixture.model().unwrap();
    assert_eq!(model.config().block_count, 2);
    assert_eq!(model.config().embedding_length, 4);
    for (name, ready, admitted) in [
        ("complete", (0, 2, 4), true),
        ("missing-prefix", (1, 2, 4), false),
        ("wrong-width", (0, 2, 3), false),
    ] {
        let (result, received) = permissive_pipeline_admission(&model, 4, ready);
        assert_eq!(received.unwrap()["Open"]["context"], 4, "{name}");
        if admitted {
            result.unwrap();
        } else {
            assert_eq!(
                result.unwrap_err(),
                "remote layers must cover the model once in order",
                "{name}"
            );
        }
    }
}

/// Return exactly the supplied Ready metadata, independently of model policy.
/// Both a rejected connection and an accepted-then-dropped pipeline are bounded
/// and joined before the caller asserts its admission result.
fn permissive_pipeline_admission<'a>(
    model: &'a Model<'a>,
    context: usize,
    (start, end, width): (usize, usize, usize),
) -> (std::result::Result<(), String>, Option<serde_json::Value>) {
    use bml_inference::remote::{RemoteLimits, RemotePipeline};
    use std::{
        io::{Read, Write},
        net::TcpListener,
        sync::{
            atomic::{AtomicBool, Ordering},
            Arc,
        },
        time::{Duration, Instant},
    };
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();
    let finished = Arc::new(AtomicBool::new(false));
    let observed_finished = Arc::clone(&finished);
    let fingerprint = model.fingerprint();
    let server = std::thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(3);
        let mut stream = loop {
            match listener.accept() {
                Ok((stream, _)) => break stream,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    if observed_finished.load(Ordering::Acquire) {
                        return None;
                    }
                    assert!(Instant::now() < deadline, "peer accept deadline");
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(error) => panic!("peer accept: {error}"),
            }
        };
        stream.set_nonblocking(false).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        stream
            .set_write_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        let mut prefix = [0_u8; 4];
        stream.read_exact(&mut prefix).unwrap();
        let length = u32::from_le_bytes(prefix) as usize;
        assert!((1..=4096).contains(&length));
        let mut bytes = vec![0; length];
        stream.read_exact(&mut bytes).unwrap();
        let request: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(request["Open"]["version"], 2);
        assert_eq!(
            request["Open"]["fingerprint"],
            serde_json::json!(fingerprint)
        );
        // Deliberately do not validate the requested context or the advertised
        // coverage/width: those are the coordinator's admission contract.
        let response = serde_json::to_vec(&serde_json::json!({
            "Ready": {"start": start, "end": end, "width": width}
        }))
        .unwrap();
        stream
            .write_all(&(response.len() as u32).to_le_bytes())
            .unwrap();
        stream.write_all(&response).unwrap();
        let mut byte = [0_u8; 1];
        assert_eq!(stream.read(&mut byte).unwrap(), 0, "pipeline must close");
        Some(request)
    });
    let result = RemotePipeline::connect(
        model,
        &[address],
        context,
        RemoteLimits {
            frame_bytes: 4096,
            timeout: Duration::from_secs(3),
            ..RemoteLimits::default()
        },
    )
    .map(drop)
    .map_err(|error| error.to_string());
    finished.store(true, Ordering::Release);
    let received = server.join().unwrap();
    (result, received)
}

#[test]
fn remote_coordinator_rejects_an_incomplete_layer_plan() {
    use bml_inference::remote::{serve_layer_connection, RemoteLimits, RemotePipeline};
    use std::net::TcpListener;
    let fixture = Fixture::tiny(2, 1, false);
    let model = fixture.model().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let limits = RemoteLimits {
        timeout: std::time::Duration::from_secs(3),
        ..Default::default()
    };
    std::thread::scope(|scope| {
        let server = scope.spawn(|| {
            let stream = accept_within(&listener, std::time::Duration::from_secs(5))
                .map_err(|e| bml_inference::Error(e.to_string()))?;
            serve_layer_connection(&model, 0..1, stream, limits)
        });
        let error = RemotePipeline::connect(&model, &[address], 4, limits)
            .err()
            .unwrap();
        assert!(error.to_string().contains("every model layer"));
        // The failed coordinator drops the connection; no token was submitted.
        assert!(server.join().unwrap().is_err());
    });
}

#[test]
fn remote_coordinator_invalidates_all_stages_after_partial_commit() {
    use bml_inference::remote::{serve_layer_connection, RemoteLimits, RemotePipeline};
    use std::net::TcpListener;
    let mut fixture = Fixture::tiny(2, 1, true);
    fixture.weight("blk.1.ffn_gate.weight").bytes = bytes(&[f32::MAX; 12]);
    let model = fixture.model().unwrap();
    let listeners = [
        TcpListener::bind("127.0.0.1:0").unwrap(),
        TcpListener::bind("127.0.0.1:0").unwrap(),
    ];
    let addresses = listeners.each_ref().map(|l| l.local_addr().unwrap());
    let limits = RemoteLimits {
        timeout: std::time::Duration::from_secs(3),
        ..Default::default()
    };
    std::thread::scope(|scope| {
        let model_ref = &model;
        let servers: Vec<_> = listeners
            .into_iter()
            .enumerate()
            .map(|(i, listener)| {
                scope.spawn(move || {
                    let stream = accept_within(&listener, std::time::Duration::from_secs(5))
                        .map_err(|e| bml_inference::Error(e.to_string()))?;
                    serve_layer_connection(model_ref, i..i + 1, stream, limits)
                })
            })
            .collect();
        let mut pipeline = RemotePipeline::connect(&model, &addresses, 4, limits).unwrap();
        assert!(pipeline.decode(TOKENS[0]).is_err());
        assert_eq!(pipeline.position(), 0);
        assert!(pipeline
            .decode(0)
            .unwrap_err()
            .to_string()
            .contains("pipeline is invalid"));
        assert!(pipeline.reset().is_err());
        drop(pipeline);
        for server in servers {
            assert!(server.join().unwrap().is_err());
        }
    });
}

#[test]
fn native_token_plan_finish_rejects_incomplete_layer_execution() {
    let fixture = Fixture::empty_projections(8, 2, 2, 8);
    let model = fixture.model().unwrap();
    let mut session = model.session(2).unwrap();
    let plan = session.begin_token(TOKENS[0]).unwrap();
    let err = plan.finish().unwrap_err();
    assert!(
        err.to_string()
            .contains("native token plan ended before all layers executed"),
        "unexpected error: {err}"
    );
}
