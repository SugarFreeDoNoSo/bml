//! Tokenizer BPE — lee vocabulario del GGUF y tokeniza texto.
//!
//! Lee los metadatos `tokenizer.ggml.*` del GGUF:
//! - `tokenizer.ggml.tokens` → array de strings (vocabulario)
//! - `tokenizer.ggml.scores` → array de f32 (puntajes)
//! - `tokenizer.ggml.model` → tipo de modelo (ej. "llama")
//! - `tokenizer.ggml.bos_token_id` → begin-of-sequence ID
//! - `tokenizer.ggml.eos_token_id` → end-of-sequence ID

use bml_inference::tokenizer::{Tokenizer, TokenizerSpec};
use bml_parser::{GgufMetadataValue, GgufParser};
use std::collections::HashMap;
use std::sync::Arc;

/// Vocabulario del modelo.
#[derive(Debug, Clone)]
pub struct Vocabulary {
    /// ID de token → string.
    pub id_to_token: Vec<String>,
    /// String → ID de token.
    pub token_to_id: HashMap<String, u32>,
    /// Tipo de tokenizador (ej. "llama", "gpt2").
    pub model_type: String,
    /// Begin-of-sequence token ID.
    pub bos_token_id: u32,
    /// End-of-sequence token ID.
    pub eos_token_id: u32,
    /// None only for projection-only, zero-layer numerical fixtures.
    pub(crate) tokenizer: Option<Arc<Tokenizer>>,
}

impl Vocabulary {
    /// Carga el vocabulario desde un parser GGUF.
    pub fn from_gguf(parser: &GgufParser) -> Result<Self, String> {
        Self::from_spec(TokenizerSpec::from_gguf(parser).map_err(|error| error.to_string())?)
    }

    /// Validate and own the complete SentencePiece BPE metadata.
    pub fn from_spec(spec: TokenizerSpec) -> Result<Self, String> {
        let tokenizer = Tokenizer::new(spec).map_err(|error| error.to_string())?;
        let spec = tokenizer.spec();
        Ok(Self {
            id_to_token: spec.tokens.clone(),
            token_to_id: spec
                .tokens
                .iter()
                .enumerate()
                .map(|(id, token)| (token.clone(), id as u32))
                .collect(),
            model_type: "llama".into(),
            bos_token_id: spec.bos_id,
            eos_token_id: spec.eos_id,
            tokenizer: Some(Arc::new(tokenizer)),
        })
    }

    // These historical zero-layer fixtures exercise matrix projection, not text
    // generation. They intentionally cannot encode/decode through the BPE API.
    pub(crate) fn from_projection_fixture(parser: &GgufParser) -> Result<Self, String> {
        let model_type = parser
            .get_metadata("tokenizer.ggml.model")
            .and_then(|v| match v {
                GgufMetadataValue::String(s) => Some(s.clone()),
                _ => None,
            })
            .ok_or("tokenizer.ggml.model no encontrado")?;

        let tokens = parser
            .get_metadata("tokenizer.ggml.tokens")
            .and_then(|v| match v {
                GgufMetadataValue::Array(_, arr) => Some(arr.clone()),
                _ => None,
            })
            .ok_or("tokenizer.ggml.tokens no encontrado")?;

        let bos_token_id = parser
            .get_metadata("tokenizer.ggml.bos_token_id")
            .and_then(|v| match v {
                GgufMetadataValue::U32(id) => Some(*id),
                _ => None,
            })
            .unwrap_or(1);

        let eos_token_id = parser
            .get_metadata("tokenizer.ggml.eos_token_id")
            .and_then(|v| match v {
                GgufMetadataValue::U32(id) => Some(*id),
                _ => None,
            })
            .unwrap_or(2);

        let id_to_token: Vec<String> = tokens
            .iter()
            .map(|t| match t {
                GgufMetadataValue::String(s) => Ok(s.clone()),
                _ => Err("projection vocabulary contains a non-string token"),
            })
            .collect::<Result<_, _>>()?;

        let mut token_to_id = HashMap::new();
        for (i, token) in id_to_token.iter().enumerate() {
            token_to_id.insert(token.clone(), i as u32);
        }

        Ok(Self {
            id_to_token,
            token_to_id,
            model_type,
            bos_token_id,
            eos_token_id,
            tokenizer: None,
        })
    }

    /// Encode text with the validated GGUF policy, including configured BOS/EOS.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        self.validated()?
            .encode(text, true)
            .map_err(|error| error.to_string())
    }

    fn validated(&self) -> Result<&Tokenizer, String> {
        self.tokenizer
            .as_deref()
            .ok_or_else(|| "projection-only vocabulary has no validated tokenizer".into())
    }

    /// Decode a generated piece as bytes, preserving spaces and partial UTF-8.
    pub fn token_piece_bytes(&self, id: u32) -> Result<Vec<u8>, String> {
        self.validated()?
            .token_piece_bytes(id, true)
            .map_err(|error| error.to_string())
    }

    /// Raw vocabulary spelling for inspection; use `token_piece_bytes` for output.
    pub fn decode_single(&self, id: u32) -> &str {
        self.id_to_token
            .get(id as usize)
            .map(|s| s.as_str())
            .unwrap_or("<unk>")
    }

    /// Decode complete text, skipping control tokens and validating UTF-8.
    pub fn decode(&self, ids: &[u32]) -> Result<String, String> {
        self.validated()?
            .decode(ids, true)
            .map_err(|error| error.to_string())
    }

    /// Largo del vocabulario.
    pub fn len(&self) -> usize {
        self.id_to_token.len()
    }

    /// Retorna `true` si el vocabulario está vacío.
    pub fn is_empty(&self) -> bool {
        self.id_to_token.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires BML_TEST_GGUF pointing to a TinyLlama GGUF"]
    fn vocab_from_tinyllama_gguf() {
        let model_path = std::env::var("BML_TEST_GGUF").expect("set BML_TEST_GGUF");
        let path = model_path.as_str();
        let parser = GgufParser::open(path).expect("abrir gguf");
        let vocab = Vocabulary::from_gguf(&parser).expect("cargar vocab");
        assert!(vocab.len() > 0);
        assert!(!vocab.model_type.is_empty());
        println!(
            "Tokenizer: {} (vocab_size={})",
            vocab.model_type,
            vocab.len()
        );
        println!("BOS={}, EOS={}", vocab.bos_token_id, vocab.eos_token_id);
    }

    #[test]
    #[ignore = "requires BML_TEST_GGUF pointing to a TinyLlama GGUF"]
    fn encode_decode_roundtrip() {
        let model_path = std::env::var("BML_TEST_GGUF").expect("set BML_TEST_GGUF");
        let path = model_path.as_str();
        let parser = GgufParser::open(path).expect("abrir gguf");
        let vocab = Vocabulary::from_gguf(&parser).expect("cargar vocab");

        let text = "Hello";
        let ids = vocab.encode(text).unwrap();
        assert!(!ids.is_empty());
        println!("'{}' → {:?}", text, ids);
        let decoded = vocab.decode(&ids).unwrap();
        println!("Decoded: '{}'", decoded);
    }

    #[test]
    #[ignore = "requires BML_TEST_GGUF pointing to a TinyLlama GGUF"]
    fn encode_empty_returns_bos() {
        let model_path = std::env::var("BML_TEST_GGUF").expect("set BML_TEST_GGUF");
        let path = model_path.as_str();
        let parser = GgufParser::open(path).expect("abrir gguf");
        let vocab = Vocabulary::from_gguf(&parser).expect("cargar vocab");

        let ids = vocab.encode("").unwrap();
        assert!(!ids.is_empty());
        assert_eq!(ids[0], vocab.bos_token_id);
    }
}

#[cfg(test)]
mod wave9_tests {
    use super::*;

    fn gguf_with_tokens(string_tokens: bool) -> Vec<u8> {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes()); // 0 tensors
        bytes.extend(2u64.to_le_bytes()); // 2 metadata entries

        // 1) tokenizer.ggml.model = "llama"
        let k1 = b"tokenizer.ggml.model";
        bytes.extend((k1.len() as u64).to_le_bytes());
        bytes.extend(k1);
        bytes.extend(8u32.to_le_bytes()); // String
        let v1 = b"llama";
        bytes.extend((v1.len() as u64).to_le_bytes());
        bytes.extend(v1);

        // 2) tokenizer.ggml.tokens = Array(String or U32)
        let k2 = b"tokenizer.ggml.tokens";
        bytes.extend((k2.len() as u64).to_le_bytes());
        bytes.extend(k2);
        bytes.extend(9u32.to_le_bytes()); // Array
        if string_tokens {
            bytes.extend(8u32.to_le_bytes()); // elem type: String
            bytes.extend(2u64.to_le_bytes()); // len: 2
            for tok in [b"<unk>".as_slice(), b"<s>".as_slice()] {
                bytes.extend((tok.len() as u64).to_le_bytes());
                bytes.extend(tok);
            }
        } else {
            bytes.extend(4u32.to_le_bytes()); // elem type: U32
            bytes.extend(1u64.to_le_bytes()); // len: 1
            bytes.extend(7u32.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn from_projection_fixture_accepts_string_tokens_and_rejects_non_string_token_entries() {
        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let pid = std::process::id();
        let ok_path = std::env::temp_dir().join(format!("bml-tok-ok-{pid}.gguf"));
        let _c1 = Cleanup(ok_path.clone());
        std::fs::write(&ok_path, gguf_with_tokens(true)).unwrap();
        let parser_ok = GgufParser::open(&ok_path).unwrap();
        let vocab = Vocabulary::from_projection_fixture(&parser_ok).unwrap();
        assert_eq!(
            vocab.id_to_token,
            vec!["<unk>".to_string(), "<s>".to_string()]
        );
        assert_eq!(vocab.token_to_id.get("<unk>"), Some(&0));
        assert_eq!(vocab.token_to_id.get("<s>"), Some(&1));

        let bad_path = std::env::temp_dir().join(format!("bml-tok-bad-{pid}.gguf"));
        let _c2 = Cleanup(bad_path.clone());
        std::fs::write(&bad_path, gguf_with_tokens(false)).unwrap();
        let parser_bad = GgufParser::open(&bad_path).unwrap();
        assert_eq!(
            Vocabulary::from_projection_fixture(&parser_bad).unwrap_err(),
            "projection vocabulary contains a non-string token"
        );
    }
}
