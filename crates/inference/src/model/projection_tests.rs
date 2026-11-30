//! Independent bit oracles for the actual private projection, before SIMD.
//! All tensors enter through Model::from_tensors; no production API is widened.
use super::*;

const VOCAB: usize = 259;
const WIDTH: usize = 6;

struct Weight {
    name: String,
    dims: Vec<u64>,
    // A one-byte prefix deliberately removes any special F32/SIMD alignment.
    bytes: Vec<u8>,
}
struct Fixture {
    ff: usize,
    weights: Vec<Weight>,
}
impl Fixture {
    fn new(ff: usize) -> Self {
        let mut fixture = Self {
            ff,
            weights: Vec::new(),
        };
        for (name, cols, rows, value) in [
            ("token_embd.weight", WIDTH, VOCAB, 0.0),
            ("output.weight", WIDTH, VOCAB, 0.0),
            ("output_norm.weight", WIDTH, 1, 1.0),
            ("blk.0.attn_norm.weight", WIDTH, 1, 1.0),
            ("blk.0.ffn_norm.weight", WIDTH, 1, 1.0),
            ("blk.0.attn_q.weight", WIDTH, WIDTH, 0.0),
            ("blk.0.attn_k.weight", WIDTH, 2, 0.0),
            ("blk.0.attn_v.weight", WIDTH, 2, 0.0),
            ("blk.0.attn_output.weight", WIDTH, WIDTH, 0.0),
            ("blk.0.ffn_gate.weight", WIDTH, ff, 0.0),
            ("blk.0.ffn_up.weight", WIDTH, ff, 0.0),
            ("blk.0.ffn_down.weight", ff, WIDTH, 0.0),
        ] {
            let mut bytes = vec![0xa5];
            bytes.extend(std::iter::repeat_n(value, cols * rows).flat_map(f32::to_le_bytes));
            fixture.weights.push(Weight {
                name: name.into(),
                dims: if name.ends_with("norm.weight") {
                    vec![cols as u64]
                } else {
                    vec![cols as u64, rows as u64]
                },
                bytes,
            });
        }
        fixture
    }

    fn set(&mut self, name: &str, rows: &[Vec<f32>]) {
        let weight = self.weights.iter_mut().find(|w| w.name == name).unwrap();
        assert_eq!(rows.len(), weight.dims[1] as usize);
        assert!(rows.iter().all(|r| r.len() == weight.dims[0] as usize));
        weight.bytes.truncate(1);
        weight
            .bytes
            .extend(rows.iter().flatten().flat_map(|x| x.to_le_bytes()));
    }

    fn model(&self) -> Result<Model<'_>> {
        let mut tokens = vec!["<unk>".into(), "<s>".into(), "</s>".into()];
        tokens.extend((0..256).map(|byte| format!("<0x{byte:02X}>")));
        let mut token_types = vec![2, 3, 3];
        token_types.extend(std::iter::repeat_n(6, 256));
        Model::from_tensors(
            Config {
                embedding_length: WIDTH,
                block_count: 1,
                head_count: 3,
                head_count_kv: 1,
                feed_forward_length: self.ff,
                context_length: 2,
                vocab_size: VOCAB,
                rope_dimension_count: 2,
                rope_freq_base: 10000.0,
                rms_norm_eps: 0.125,
            },
            TokenizerSpec {
                tokens,
                scores: vec![-1.0; VOCAB],
                token_types,
                bos_id: 1,
                eos_id: 2,
                unk_id: 0,
                add_bos: true,
                add_eos: false,
                add_space_prefix: false,
            },
            self.weights
                .iter()
                .map(|w| Tensor {
                    name: w.name.clone(),
                    dims: w.dims.clone(),
                    dtype: GgufDataType::F32,
                    data: &w.bytes[1..],
                })
                .collect(),
        )
    }
}

fn project(fixture: &Fixture, name: &str, input: &[f32]) -> Result<Vec<f32>> {
    let mut model = fixture.model()?;
    let index = model.tensors.iter().position(|t| t.name == name).unwrap();
    let scalar = model.project(index, input);
    if F32ProjectionBackend::Avx.available() {
        model.set_projection_backend(F32ProjectionBackend::Avx)?;
        let avx = model.project(index, input);
        match (&scalar, &avx) {
            (Ok(a), Ok(b)) => {
                assert_eq!(
                    a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    b.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                );
                assert!(model.projection_work().avx_vector_groups > 0);
            }
            (Err(a), Err(b)) => assert_eq!(a.0, b.0),
            _ => panic!("scalar/AVX outcome mismatch"),
        }
    }
    scalar
}

fn down(input: &[f32], rows: &[Vec<f32>], expected: &[u32]) {
    let mut fixture = Fixture::new(input.len());
    fixture.set("blk.0.ffn_down.weight", rows);
    let actual = project(&fixture, "blk.0.ffn_down.weight", input).unwrap();
    assert_eq!(
        actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        expected
    );
}

#[test]
fn scalar_projection_signed_zero_uses_negative_seed() {
    down(
        &[1.0; 3],
        &[
            vec![-0.0; 3],
            vec![0.0; 3],
            vec![-0.0, 0.0, -0.0],
            vec![-1.0, 1.0, -0.0],
            vec![-0.0; 3],
            vec![0.0, -0.0, 0.0],
        ],
        &[0x80000000, 0, 0, 0, 0x80000000, 0],
    );
}

#[test]
fn scalar_projection_cancellation_pins_order_and_f64_accumulation() {
    // At 2^54, +1 is rounded away in F64. At 2^24 it survives in F64
    // but would be lost by premature F32 accumulation.
    let a = 2.0f32.powi(54);
    let b = 2.0f32.powi(24);
    down(
        &[1.0; 3],
        &[
            vec![a, 1.0, -a],
            vec![a, -a, 1.0],
            vec![b, 1.0, -b],
            vec![a, -a, -1.0],
            vec![a, 3.0, -a],
            vec![-b, -1.0, b],
        ],
        &[
            0, 0x3f800000, 0x3f800000, 0xbf800000, 0x40800000, 0xbf800000,
        ],
    );
}

#[test]
fn scalar_projection_widens_both_operands_before_multiplication() {
    // (1+2^-23)(1-2^-23)-1 = -2^-46 exactly in F64; F32 product gives 0.
    let u = 2.0f32.powi(-23);
    down(
        &[1.0 + u, 1.0, 0.0],
        &vec![vec![1.0 - u, -1.0, 0.0]; WIDTH],
        &[0xa8800000; WIDTH],
    );
}

#[test]
fn scalar_projection_subnormal_products_round_only_at_output() {
    let s = f32::from_bits(1);
    down(
        &[0.5, 0.5, 1.0, 1.0, 1.0],
        &[
            vec![s, 0.0, 0.0, 0.0, 0.0],
            vec![-s, 0.0, 0.0, 0.0, 0.0],
            vec![s, s, 0.0, 0.0, 0.0],
            vec![3.0 * s, 0.0, 0.0, 0.0, 0.0],
            vec![5.0 * s, 0.0, 0.0, 0.0, 0.0],
            vec![f32::MIN_POSITIVE, 0.0, 0.0, 0.0, 0.0],
        ],
        &[0, 0x80000000, 1, 2, 2, 0x00400000],
    );
}

#[test]
fn scalar_projection_cast_ties_and_f64_double_rounding_are_explicit() {
    let half = 2.0f32.powi(-24);
    down(
        &[1.0; 5],
        &[
            vec![1.0, half, 0.0, 0.0, 0.0],
            vec![1.0, 3.0 * half, 0.0, 0.0, 0.0],
            vec![-1.0, -half, 0.0, 0.0, 0.0],
            vec![-1.0, -3.0 * half, 0.0, 0.0, 0.0],
            vec![1.0, half, 2.0f32.powi(-50), 0.0, 0.0],
            // The +2^-53 tie first rounds to 1+2^-24 in F64, then to 1 in F32.
            // An exact-real sum with only one final rounding is a WRONG oracle.
            vec![1.0, half, 2.0f32.powi(-53), 0.0, 0.0],
        ],
        &[
            0x3f800000, 0x3f800002, 0xbf800000, 0xbf800002, 0x3f800001, 0x3f800000,
        ],
    );
}

#[test]
fn scalar_projection_keeps_last_column_last_row_and_unaligned_bytes() {
    let mut fixture = Fixture::new(5);
    // E=6 and FFN=5 are valid; gate has a fifth row, down a fifth column.
    let rows: Vec<_> = (0..5)
        .map(|r| vec![0.0, 0.0, 0.0, 0.0, 0.0, (r + 1) as f32])
        .collect();
    fixture.set("blk.0.ffn_gate.weight", &rows);
    fixture.set("blk.0.ffn_up.weight", &rows);
    for role in ["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"] {
        let result = project(&fixture, role, &[1.0; WIDTH]).unwrap();
        assert_eq!(
            result.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            [0x3f800000, 0x40000000, 0x40400000, 0x40800000, 0x40a00000]
        );
    }
    let row = vec![
        1.0,
        2.0f32.powi(-23),
        2.0f32.powi(-25),
        2.0f32.powi(-26),
        2.0f32.powi(-26),
    ];
    down(&[1.0; 5], &vec![row; WIDTH], &[0x3f800002; WIDTH]);
    let mut head = vec![vec![0.0; WIDTH]; VOCAB];
    head[VOCAB - 1][WIDTH - 1] = 7.0;
    fixture.set("output.weight", &head);
    let model = fixture.model().unwrap();
    let tensor = &model.tensors[model.output];
    assert_ne!(tensor.data.as_ptr() as usize % 4, 0);
    let result = project(&fixture, "output.weight", &[1.0; WIDTH]).unwrap();
    assert_eq!(result.len(), VOCAB);
    assert!(result[..VOCAB - 1].iter().all(|v| v.to_bits() == 0));
    assert_eq!(result[VOCAB - 1].to_bits(), 0x40e00000);
}

#[test]
fn scalar_projection_rejects_dimensions_nonfinite_values_and_output_overflow() {
    let mut fixture = Fixture::new(3);
    for input in [vec![], vec![1.0; 2], vec![1.0; 4]] {
        assert!(project(&fixture, "blk.0.ffn_down.weight", &input)
            .unwrap_err()
            .0
            .contains("shape mismatch"));
    }
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(
            project(&fixture, "blk.0.ffn_down.weight", &[invalid, 1.0, 1.0])
                .unwrap_err()
                .0
                .contains("non-finite")
        );
        fixture.set(
            "blk.0.ffn_down.weight",
            &vec![vec![invalid, 0.0, 0.0]; WIDTH],
        );
        assert!(fixture.model().err().unwrap().0.contains("non-finite"));
        fixture.set("blk.0.ffn_down.weight", &vec![vec![0.0; 3]; WIDTH]);
    }
    fixture.set(
        "blk.0.ffn_down.weight",
        &vec![vec![f32::MAX, 0.0, 0.0]; WIDTH],
    );
    assert!(project(&fixture, "blk.0.ffn_down.weight", &[2.0, 0.0, 0.0])
        .unwrap_err()
        .0
        .contains("non-finite"));
}

#[test]
fn avx_session_preserves_logits_kv_and_head_ffn_scope() {
    if !F32ProjectionBackend::Avx.available() {
        return;
    }
    let mut fixture = Fixture::new(5);
    for weight in &mut fixture.weights {
        if weight.dims.len() == 2 {
            let values =
                (0..(weight.bytes.len() - 1) / 4).map(|i| ((i % 7) as f32 - 3.0) * 0.03125);
            weight.bytes = std::iter::once(0xa5)
                .chain(values.flat_map(f32::to_le_bytes))
                .collect();
        }
    }
    let scalar = fixture.model().unwrap();
    let mut avx = fixture.model().unwrap();
    let identity = avx.fingerprint();
    avx.set_projection_backend(F32ProjectionBackend::Avx)
        .unwrap();
    assert_eq!(avx.fingerprint(), identity);
    let mut a = scalar.session(2).unwrap();
    let mut b = avx.session(2).unwrap();
    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(&a.prefill(&[1]).unwrap()),
        bits(&b.prefill(&[1]).unwrap())
    );
    assert_eq!(bits(&a.decode(2).unwrap()), bits(&b.decode(2).unwrap()));
    assert_eq!(a.position, b.position);
    for (x, y) in a
        .keys
        .iter()
        .chain(&a.values)
        .zip(b.keys.iter().chain(&b.values))
    {
        assert_eq!(bits(x), bits(y));
    }
    // Per token: gate/up 5rows each, down6, head259. Attention stays scalar.
    assert_eq!(
        avx.projection_work(),
        ProjectionWork {
            avx_vector_groups: 134,
            scalar_tail_rows: 14,
            non_f32_fallback_calls: 0,
        }
    );
    assert_eq!(scalar.projection_work(), ProjectionWork::default());
}

#[test]
fn packed_head_lifecycle_checks_budget_reuse_and_invalidation() {
    let fixture = Fixture::new(5);
    let mut model = fixture.model().unwrap();
    let required = VOCAB * WIDTH * std::mem::size_of::<f32>();
    assert!(model.prepare_head(required).is_err());
    if !F32ProjectionBackend::Avx.available() {
        assert!(model
            .set_projection_backend(F32ProjectionBackend::Avx)
            .is_err());
        return;
    }
    model
        .set_projection_backend(F32ProjectionBackend::Avx)
        .unwrap();
    assert!(model.prepare_head(required - 1).is_err());
    assert_eq!(model.prepare_head(required).unwrap(), required);
    // Repeated prepare_head reuses existing packed storage if budget fits, rejects smaller budget.
    assert_eq!(model.prepare_head(required).unwrap(), required);
    assert!(model.prepare_head(required - 1).is_err());

    let scalar_model = fixture.model().unwrap();
    let mut scalar_session = scalar_model.session(2).unwrap();
    let mut packed_session = model.session(2).unwrap();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(&scalar_session.prefill(&[1]).unwrap()),
        bits(&packed_session.prefill(&[1]).unwrap())
    );
    assert_eq!(
        bits(&scalar_session.decode(2).unwrap()),
        bits(&packed_session.decode(2).unwrap())
    );
    drop(packed_session);

    // Explicit clear and backend switch both release packed head storage.
    model.clear_head_layout();
    assert!(model.packed_head.is_none());
    assert_eq!(model.prepare_head(required).unwrap(), required);
    assert!(model.packed_head.is_some());
    model
        .set_projection_backend(F32ProjectionBackend::Scalar)
        .unwrap();
    assert!(model.packed_head.is_none());
}

#[test]
fn kv_layer_exposes_committed_prefix_and_matches_across_backends() {
    let mut fixture = Fixture::new(5);
    for (tensor_idx, weight) in fixture.weights.iter_mut().enumerate() {
        if weight.dims.len() == 2 {
            let values = (0..(weight.bytes.len() - 1) / 4)
                .map(|i| (((i * (tensor_idx + 1) + tensor_idx * 5) % 11) as f32 - 5.0) * 0.03125);
            weight.bytes = std::iter::once(0xa5)
                .chain(values.flat_map(f32::to_le_bytes))
                .collect();
        }
    }
    let scalar_model = fixture.model().unwrap();
    let kv_width = scalar_model.config().kv_width();
    assert_eq!(kv_width, 2);

    let mut scalar = scalar_model.session(2).unwrap();
    assert_eq!(scalar.kv_layer(0), Some((&[][..], &[][..])));
    assert_eq!(scalar.kv_layer(1), None);

    scalar.prefill(&[1]).unwrap();
    let (k1, v1) = scalar.kv_layer(0).unwrap();
    assert_eq!(k1.len(), kv_width);
    assert_eq!(v1.len(), kv_width);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(k1), bits(&scalar.keys[0][..kv_width]));
    assert_eq!(bits(v1), bits(&scalar.values[0][..kv_width]));
    assert_ne!(bits(k1), bits(v1));

    scalar.decode(2).unwrap();
    let (k2, v2) = scalar.kv_layer(0).unwrap();
    assert_eq!(k2.len(), 2 * kv_width);
    assert_eq!(v2.len(), 2 * kv_width);

    if F32ProjectionBackend::Avx.available() {
        let mut avx_model = fixture.model().unwrap();
        avx_model
            .set_projection_backend(F32ProjectionBackend::Avx)
            .unwrap();
        let required = VOCAB * WIDTH * std::mem::size_of::<f32>();
        avx_model.prepare_head(required).unwrap();
        let mut packed = avx_model.session(2).unwrap();
        packed.prefill(&[1]).unwrap();
        packed.decode(2).unwrap();
        let (pk, pv) = packed.kv_layer(0).unwrap();
        assert_eq!(bits(pk), bits(k2));
        assert_eq!(bits(pv), bits(v2));
    }
}
