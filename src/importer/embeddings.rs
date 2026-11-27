//! Local multilingual embedding inference with ONNX Runtime (`ort`) and `tokenizers`.
//! Produces L2-normalized, mean-pooled `multilingual-e5-small` vectors per segment.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use anyhow::{Context, Result, anyhow, bail, ensure};
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;
use tokenizers::{PaddingParams, PaddingStrategy, Tokenizer, TruncationParams};

static ORT_ENV: OnceLock<Environment> = OnceLock::new();
static ORT_INIT_LOCK: Mutex<()> = Mutex::new(());

/// Returns the single process-wide ONNX Runtime environment, initializing it lazily on first use.
/// `ort` permits only one environment per process; keeping it alive in a `OnceLock` lets live
/// syncs and repeated imports load and drop `Session`s cleanly without re-initializing `ort`.
fn ort_environment() -> Result<&'static Environment> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    let _guard = ORT_INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    let env = ort::init().with_name("chat-brain").build()?;
    let _ = ORT_ENV.set(env);
    Ok(ORT_ENV.get().expect("ORT_ENV initialized"))
}

use super::chunker::Tokens;

/// Identifies the vectors; stored in `meta` so a model swap re-embeds everything.
pub const MODEL_ID: &str = "intfloat/multilingual-e5-small int8 (Xenova ONNX)";
pub const DIM: usize = 384;
pub const BATCH_SIZE: usize = 32;
const MAX_TOKENS: usize = 512;
/// e5 expects every input prefixed; "query: " is its prefix for symmetric similarity.
const PREFIX: &str = "query: ";
const MODEL_URL: &str = "https://huggingface.co/Xenova/multilingual-e5-small/resolve/main/onnx/model_quantized.onnx";
const TOKENIZER_URL: &str = "https://huggingface.co/Xenova/multilingual-e5-small/resolve/main/tokenizer.json";

fn model_file(dir: &Path, name: &str, url: &str) -> Result<PathBuf> {
    let path = dir.join(name);
    ensure!(path.is_file(), "missing {}; download it from {url}", path.display());
    Ok(path)
}

/// The model's tokenizer without truncation, for measuring text while chunking.
pub fn load_tokenizer(dir: &Path) -> Result<Tokenizer> {
    let path = model_file(dir, "tokenizer.json", TOKENIZER_URL)?;
    Tokenizer::from_file(&path).map_err(|e| anyhow!("loading {}: {e}", path.display()))
}

impl Tokens for Tokenizer {
    fn token_ends(&self, text: &str) -> Result<Vec<usize>> {
        let encoding = self.encode(text, false).map_err(|e| anyhow!("tokenizing: {e}"))?;
        let mut last = 0;
        Ok(encoding
            .get_offsets()
            .iter()
            .map(|&(_, end)| {
                let mut end = end.clamp(last, text.len());
                while !text.is_char_boundary(end) {
                    end += 1;
                }
                last = end;
                end
            })
            .collect())
    }
}

pub struct Embedder {
    session: Session,
    tokenizer: Tokenizer,
    wants_token_type_ids: bool,
}

impl Embedder {
    pub fn load(dir: &Path, mut tokenizer: Tokenizer) -> Result<Self> {
        let model = model_file(dir, "model.onnx", MODEL_URL)?;
        let pad_token = "<pad>";
        let pad_id = tokenizer.token_to_id(pad_token).context("tokenizer has no <pad> token")?;
        tokenizer
            .with_truncation(Some(TruncationParams { max_length: MAX_TOKENS, ..Default::default() }))
            .map_err(|e| anyhow!("configuring truncation: {e}"))?
            .with_padding(Some(PaddingParams {
                strategy: PaddingStrategy::BatchLongest,
                pad_id,
                pad_token: pad_token.into(),
                ..Default::default()
            }));

        let environment = ort_environment()?;
        let session = Session::builder(environment)?
            .commit_from_file(&model)
            .with_context(|| format!("loading {}", model.display()))?;
        let wants_token_type_ids = session.inputs().iter().any(|input| input.name() == "token_type_ids");
        Ok(Self { session, tokenizer, wants_token_type_ids })
    }

    /// Embeds `texts`, returning `texts.len() * DIM` floats, one normalized vector per text.
    pub fn embed(&mut self, texts: &[&str]) -> Result<Vec<f32>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let inputs: Vec<String> = texts.iter().map(|text| format!("{PREFIX}{text}")).collect();
        let encodings = self.tokenizer.encode_batch(inputs, true).map_err(|e| anyhow!("tokenizing: {e}"))?;
        let (batch, seq) = (encodings.len(), encodings[0].len());

        let mut ids = Vec::with_capacity(batch * seq);
        let mut mask = Vec::with_capacity(batch * seq);
        for encoding in &encodings {
            ids.extend(encoding.get_ids().iter().map(|&id| i64::from(id)));
            mask.extend(encoding.get_attention_mask().iter().map(|&m| i64::from(m)));
        }
        let shape = [batch, seq];
        let mut model_inputs = ort::inputs![
            "input_ids" => Tensor::from_array((shape, ids))?,
            "attention_mask" => Tensor::from_array((shape, mask.clone()))?,
        ];
        if self.wants_token_type_ids {
            model_inputs.push(("token_type_ids".into(), Tensor::from_array((shape, vec![0i64; batch * seq]))?.into()));
        }

        let outputs = self.session.run(model_inputs)?;
        let (hidden_shape, hidden) = outputs
            .get("last_hidden_state")
            .context("embedding model returned no last_hidden_state output")?
            .try_extract_tensor::<f32>()?;
        if **hidden_shape != [batch as i64, seq as i64, DIM as i64] {
            bail!("unexpected last_hidden_state shape {hidden_shape:?}");
        }

        // Mean over real tokens; the division is skipped since normalization cancels it.
        let mut vectors = vec![0f32; batch * DIM];
        for (b, vector) in vectors.chunks_exact_mut(DIM).enumerate() {
            for t in (0..seq).filter(|&t| mask[b * seq + t] == 1) {
                let token = &hidden[(b * seq + t) * DIM..][..DIM];
                vector.iter_mut().zip(token).for_each(|(sum, x)| *sum += x);
            }
            let norm = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > 0.0 {
                vector.iter_mut().for_each(|x| *x /= norm);
            }
        }
        Ok(vectors)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ort_environment_can_be_acquired_repeatedly() {
        let a = ort_environment().expect("first ort env init");
        let b = ort_environment().expect("second ort env reuse");
        assert!(std::ptr::eq(a, b));
    }
}
