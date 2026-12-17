use ndarray::{Array2, Array3};
use ort::{session::Session, value::TensorRef};
use rusqlite::{params, Connection, OpenFlags, OptionalExtension};
use rustfft::{num_complex::Complex32, FftPlanner};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tauri::{path::BaseDirectory, AppHandle, Manager};
use tokenizers::Tokenizer;

const TARGET_RATE: u32 = 16_000;
const CHUNK_SECONDS: usize = 30;
const N_FFT: usize = 400;
const HOP_LENGTH: usize = 160;
const N_MELS: usize = 80;
const N_FRAMES: usize = TARGET_RATE as usize * CHUNK_SECONDS / HOP_LENGTH;
const MAX_OUTPUT_TOKENS: usize = 256;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AsrMode {
    Formal,
    Casual,
    Kanglish,
    Unprompted,
}

impl AsrMode {
    fn prompt(self) -> Option<&'static str> {
        match self {
            Self::Formal => Some("formal"),
            Self::Casual => Some("casual"),
            Self::Kanglish => Some("kanglish"),
            Self::Unprompted => None,
        }
    }

    fn correction_threshold(self) -> f32 {
        match self {
            Self::Formal => 0.90,
            Self::Casual => 0.92,
            Self::Kanglish => 0.96,
            Self::Unprompted => 0.93,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AsrStatus {
    pub asr_ready: bool,
    pub model_ready: bool,
    pub model_dir: String,
    pub lexicon_ready: bool,
    pub suite_ready: bool,
    pub max_clip_seconds: u32,
    pub modes: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct AsrAssets {
    pub model_dir: PathBuf,
    pub lexicon_db: PathBuf,
    pub suite_db: PathBuf,
    pub dialect_lexicon: PathBuf,
}

impl AsrAssets {
    pub fn resolve(app: &AppHandle) -> Self {
        let resource = |path: &str| {
            app.path()
                .resolve(path, BaseDirectory::Resource)
                .ok()
                .filter(|candidate| candidate.exists())
        };

        let workspace_data = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../ml/data");
        let bundled_ctc = resource("speech/indic-conformer-ctc-int8");
        let local_ctc = crate::speech::models_directory().join("indic-conformer-ctc-int8");
        let dev_ctc =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../ml/data/indic_conformer_ctc_int8");
        let ctc_model = [bundled_ctc, Some(local_ctc), Some(dev_ctc)]
            .into_iter()
            .flatten()
            .find(|dir| has_indic_ctc_graphs(dir));
        let model_dir = ctc_model.unwrap_or_else(|| {
            let bundled = resource("speech/kannada-asr-int8");
            let local = crate::speech::models_directory().join("kannada-asr-int8");
            let dev = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../ml/kaggle_output/export/kannada-asr-int8");
            [bundled, Some(local), Some(dev)]
                .into_iter()
                .flatten()
                .find(|dir| has_whisper_graphs(dir))
                .unwrap_or_else(|| {
                    crate::speech::models_directory().join("indic-conformer-ctc-int8")
                })
        });

        let lexicon_db = resource("speech/kannada_32district_lexicon.db")
            .unwrap_or_else(|| workspace_data.join("kannada_32district_lexicon.db"));
        let suite_db = resource("speech/kannada_ai_suite.db")
            .unwrap_or_else(|| workspace_data.join("kannada_ai_suite.db"));
        let dialect_lexicon = resource("speech/dialect_lexicon_v3.json")
            .unwrap_or_else(|| workspace_data.join("dialect_lexicon_v3.json"));

        Self {
            model_dir,
            lexicon_db,
            suite_db,
            dialect_lexicon,
        }
    }

    pub fn status(&self) -> AsrStatus {
        let model_ready = has_onnx_graphs(&self.model_dir);
        let lexicon_ready = self.lexicon_db.is_file();
        let suite_ready = self.suite_db.is_file();
        AsrStatus {
            asr_ready: model_ready && lexicon_ready && suite_ready,
            model_ready,
            model_dir: self.model_dir.to_string_lossy().into_owned(),
            lexicon_ready,
            suite_ready,
            max_clip_seconds: CHUNK_SECONDS as u32,
            modes: vec![
                "formal".to_string(),
                "casual".to_string(),
                "kanglish".to_string(),
                "unprompted".to_string(),
            ],
        }
    }
}

fn has_onnx_graphs(dir: &Path) -> bool {
    has_indic_ctc_graphs(dir) || has_whisper_graphs(dir)
}

fn has_indic_ctc_graphs(dir: &Path) -> bool {
    dir.join("preprocessor.onnx").is_file()
        && (dir.join("encoder.onnx").is_file() || dir.join("encoder_int8.onnx").is_file())
        && dir.join("ctc_decoder_int8.onnx").is_file()
        && dir.join("vocab.json").is_file()
        && dir.join("language_masks.json").is_file()
        && dir.join("config.json").is_file()
}

fn has_whisper_graphs(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    let mut encoder = false;
    let mut decoder = false;
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        if lower.ends_with(".onnx") && lower.contains("encoder_model") {
            encoder = true;
        }
        if lower.ends_with(".onnx")
            && lower.contains("decoder_model")
            && !lower.contains("with_past")
        {
            decoder = true;
        }
    }
    encoder
        && decoder
        && dir.join("tokenizer.json").is_file()
        && dir.join("prompt_tokens.json").is_file()
}

enum AsrEngine {
    IndicCtc(crate::indic_ctc::IndicCtcEngine),
    Whisper(WhisperOnnxEngine),
}

impl AsrEngine {
    fn load(model_dir: &Path) -> Result<Self, String> {
        if has_indic_ctc_graphs(model_dir) {
            Ok(Self::IndicCtc(crate::indic_ctc::IndicCtcEngine::load(
                model_dir,
            )?))
        } else {
            Ok(Self::Whisper(WhisperOnnxEngine::load(model_dir)?))
        }
    }

    fn transcribe(&mut self, samples: &[f32], mode: AsrMode) -> Result<String, String> {
        match self {
            Self::IndicCtc(engine) => engine.transcribe(samples),
            Self::Whisper(engine) => engine.transcribe(samples, mode),
        }
    }
}

#[derive(Default, Clone)]
pub struct AsrRuntime(Arc<Mutex<Option<AsrEngine>>>);

impl AsrRuntime {
    pub fn warm_up(&self, assets: &AsrAssets) {
        if !has_onnx_graphs(&assets.model_dir) {
            return;
        }
        if let Ok(mut slot) = self.0.lock() {
            if slot.is_none() {
                if let Ok(engine) = AsrEngine::load(&assets.model_dir) {
                    *slot = Some(engine);
                }
            }
        }
    }

    pub fn transcribe(
        &self,
        assets: &AsrAssets,
        samples_16khz: &[f32],
        mode: AsrMode,
    ) -> Result<String, String> {
        if samples_16khz.is_empty() {
            return Err(
                "No audio was captured. Speak into the microphone and try again.".to_string(),
            );
        }
        let mut slot = self
            .0
            .lock()
            .map_err(|_| "The local ASR engine is busy or unavailable".to_string())?;
        if slot.is_none() {
            *slot = Some(AsrEngine::load(&assets.model_dir)?);
        }
        let raw = slot
            .as_mut()
            .expect("engine was loaded")
            .transcribe(samples_16khz, mode)?;
        postprocess_text(
            &raw,
            mode,
            &assets.lexicon_db,
            &assets.suite_db,
            &assets.dialect_lexicon,
        )
    }
}

struct WhisperOnnxEngine {
    encoder: Session,
    decoder: Session,
    decoder_with_past: Option<Session>,
    encoder_output_name: String,
    decoder_output_name: String,
    tokenizer: Tokenizer,
    prompt_tokens: HashMap<String, Vec<u32>>,
    decoder_start_id: u32,
    kn_id: u32,
    transcribe_id: u32,
    notimestamps_id: u32,
    eos_id: u32,
}

impl WhisperOnnxEngine {
    fn load(model_dir: &Path) -> Result<Self, String> {
        if !has_onnx_graphs(model_dir) {
            return Err(format!(
                "Kannada ASR model files are not installed in {}",
                model_dir.display()
            ));
        }
        let encoder_path = find_graph(model_dir, "encoder_model", false)?;
        let decoder_path = find_graph(model_dir, "decoder_model", true)?;
        let tokenizer_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| format!("Could not load Whisper tokenizer: {e}"))?;
        let prompt_tokens_path = model_dir.join("prompt_tokens.json");
        let prompt_tokens: HashMap<String, Vec<u32>> = serde_json::from_slice(
            &std::fs::read(&prompt_tokens_path)
                .map_err(|e| format!("Could not read ASR prompt tokens: {e}"))?,
        )
        .map_err(|e| format!("Could not parse ASR prompt tokens: {e}"))?;
        let decoder_start_id = tokenizer
            .token_to_id("<|startoftranscript|>")
            .ok_or_else(|| "Whisper tokenizer is missing its decoder start token".to_string())?;
        let kn_id = tokenizer
            .token_to_id("<|kn|>")
            .ok_or_else(|| "Whisper tokenizer is missing <|kn|> token".to_string())?;
        let transcribe_id = tokenizer
            .token_to_id("<|transcribe|>")
            .ok_or_else(|| "Whisper tokenizer is missing <|transcribe|> token".to_string())?;
        let notimestamps_id = tokenizer
            .token_to_id("<|notimestamps|>")
            .ok_or_else(|| "Whisper tokenizer is missing <|notimestamps|> token".to_string())?;
        let eos_id = tokenizer
            .token_to_id("<|endoftext|>")
            .ok_or_else(|| "Whisper tokenizer is missing its end token".to_string())?;

        let env = ort::init()
            .build()
            .map_err(|e| format!("Could not initialize ONNX Runtime: {e}"))?;
        let cpu_threads = std::thread::available_parallelism()
            .map(|count| count.get().clamp(1, 4))
            .unwrap_or(2);
        let mut encoder_builder = Session::builder(&env)
            .map_err(|e| format!("Could not create encoder session: {e}"))?
            .with_intra_threads(cpu_threads)
            .map_err(|e| format!("Could not set encoder CPU thread limit: {e}"))?;
        let encoder = encoder_builder
            .commit_from_file(&encoder_path)
            .map_err(|e| format!("Could not load encoder graph: {e}"))?;
        let mut decoder_builder = Session::builder(&env)
            .map_err(|e| format!("Could not create decoder session: {e}"))?
            .with_intra_threads(cpu_threads)
            .map_err(|e| format!("Could not set decoder CPU thread limit: {e}"))?;
        let decoder = decoder_builder
            .commit_from_file(&decoder_path)
            .map_err(|e| format!("Could not load decoder graph: {e}"))?;
        let decoder_with_past = find_graph(model_dir, "decoder_with_past_model", false)
            .ok()
            .and_then(|p| {
                Session::builder(&env)
                    .ok()?
                    .with_intra_threads(cpu_threads)
                    .ok()?
                    .commit_from_file(&p)
                    .ok()
            });
        let encoder_output_name = encoder
            .outputs()
            .first()
            .map(|output| output.name().to_string())
            .ok_or_else(|| "Whisper encoder graph has no outputs".to_string())?;
        let decoder_output_name = decoder
            .outputs()
            .iter()
            .find(|output| output.name() == "logits")
            .or_else(|| decoder.outputs().first())
            .map(|output| output.name().to_string())
            .ok_or_else(|| "Whisper decoder graph has no outputs".to_string())?;

        Ok(Self {
            encoder,
            decoder,
            decoder_with_past,
            encoder_output_name,
            decoder_output_name,
            tokenizer,
            prompt_tokens,
            decoder_start_id,
            kn_id,
            transcribe_id,
            notimestamps_id,
            eos_id,
        })
    }

    fn transcribe(&mut self, samples: &[f32], mode: AsrMode) -> Result<String, String> {
        let cleaned = preprocess_audio(samples);
        if !has_speech_energy(&cleaned) {
            return Ok(String::new());
        }
        let mel = log_mel_features(&cleaned)?;
        let feature_array = Array3::from_shape_vec((1, N_MELS, N_FRAMES), mel)
            .map_err(|e| format!("Could not shape Whisper audio features: {e}"))?;
        let feature_tensor = TensorRef::from_array_view(&feature_array)
            .map_err(|e| format!("Could not create Whisper audio tensor: {e}"))?;
        let encoder_outputs = self
            .encoder
            .run(ort::inputs!["input_features" => feature_tensor])
            .map_err(|e| format!("Whisper audio encoding failed: {e}"))?;
        let hidden_value = encoder_outputs
            .get(&self.encoder_output_name)
            .ok_or_else(|| "Whisper encoder returned no hidden-state tensor".to_string())?;
        let (hidden_shape, hidden_values) = hidden_value
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("Whisper encoder output is not float32: {e}"))?;
        if hidden_shape.len() != 3 {
            return Err(format!(
                "Unexpected Whisper encoder output shape: {hidden_shape:?}"
            ));
        }
        let hidden_array = Array3::from_shape_vec(
            (
                hidden_shape[0] as usize,
                hidden_shape[1] as usize,
                hidden_shape[2] as usize,
            ),
            hidden_values.to_vec(),
        )
        .map_err(|e| format!("Could not shape Whisper encoder output: {e}"))?;

        let mut decoder_ids = Vec::new();
        if let Some(prompt) = mode.prompt() {
            let prompt_ids = self
                .prompt_tokens
                .get(prompt)
                .ok_or_else(|| format!("ASR prompt tokens are missing mode '{prompt}'"))?;
            decoder_ids.extend(prompt_ids.iter().copied());
        }
        decoder_ids.extend([
            self.decoder_start_id,
            self.kn_id,
            self.transcribe_id,
            self.notimestamps_id,
        ]);
        let input_ids_name = self
            .decoder
            .inputs()
            .iter()
            .find(|input| input.name().to_ascii_lowercase().contains("input_ids"))
            .map(|input| input.name().to_string())
            .ok_or_else(|| "Whisper decoder has no input_ids input".to_string())?;
        let encoder_name = self
            .decoder
            .inputs()
            .iter()
            .find(|input| {
                input
                    .name()
                    .to_ascii_lowercase()
                    .contains("encoder_hidden_states")
            })
            .map(|input| input.name().to_string())
            .ok_or_else(|| "Whisper decoder has no encoder_hidden_states input".to_string())?;

        let mut generated = Vec::with_capacity(MAX_OUTPUT_TOKENS);
        if let Some(dec_past) = self.decoder_with_past.as_mut() {
            let ids = Array2::from_shape_vec(
                (1, decoder_ids.len()),
                decoder_ids.iter().map(|id| i64::from(*id)).collect(),
            )
            .map_err(|e| format!("Could not shape Whisper decoder tokens: {e}"))?;
            let ids_tensor = TensorRef::from_array_view(&ids)
                .map_err(|e| format!("Could not create Whisper token tensor: {e}"))?;
            let hidden_tensor = TensorRef::from_array_view(&hidden_array)
                .map_err(|e| format!("Could not create Whisper hidden-state tensor: {e}"))?;
            let mut outputs = self
                .decoder
                .run(ort::inputs![
                    input_ids_name.as_str() => ids_tensor,
                    encoder_name.as_str() => hidden_tensor
                ])
                .map_err(|e| format!("Whisper token decoding failed: {e}"))?;

            let mut next = select_next_token(
                outputs
                    .get(&self.decoder_output_name)
                    .ok_or_else(|| "Whisper decoder returned no logits tensor".to_string())?,
                &generated,
                self.eos_id,
            )?;

            let mut kv_cache: HashMap<String, ort::value::DynValue> = HashMap::new();
            let out_names: Vec<String> = outputs.keys().map(|k| k.to_string()).collect();
            for name in out_names {
                if let Some(rest) = name.strip_prefix("present.") {
                    if let Some(val) = outputs.remove(&name) {
                        kv_cache.insert(format!("past_key_values.{rest}"), val);
                    }
                }
            }

            while next != self.eos_id && generated.len() < MAX_OUTPUT_TOKENS {
                generated.push(next);
                if trim_trailing_repetition_loop(&mut generated, 3) {
                    break;
                }
                let step_ids = Array2::from_shape_vec((1, 1), vec![i64::from(next)])
                    .map_err(|e| format!("Could not shape step token: {e}"))?;
                let step_val = ort::value::Value::from_array(step_ids)
                    .map_err(|e| format!("Could not create step tensor: {e}"))?
                    .into_dyn();
                let mut feed: Vec<(String, ort::session::SessionInputValue<'_>)> =
                    Vec::with_capacity(kv_cache.len() + 1);
                feed.push((
                    input_ids_name.clone(),
                    ort::session::SessionInputValue::from(step_val),
                ));
                for (k, v) in &kv_cache {
                    feed.push((k.clone(), ort::session::SessionInputValue::from(v)));
                }
                let mut p_out = dec_past
                    .run(feed)
                    .map_err(|e| format!("Whisper KV-cache step failed: {e}"))?;

                next = select_next_token(
                    p_out.get(&self.decoder_output_name).ok_or_else(|| {
                        "Whisper KV decoder returned no logits tensor".to_string()
                    })?,
                    &generated,
                    self.eos_id,
                )?;

                let p_names: Vec<String> = p_out.keys().map(|k| k.to_string()).collect();
                for name in p_names {
                    if let Some(rest) = name.strip_prefix("present.") {
                        if let Some(val) = p_out.remove(&name) {
                            kv_cache.insert(format!("past_key_values.{rest}"), val);
                        }
                    }
                }
            }
        } else {
            for _ in 0..MAX_OUTPUT_TOKENS {
                let ids = Array2::from_shape_vec(
                    (1, decoder_ids.len()),
                    decoder_ids.iter().map(|id| i64::from(*id)).collect(),
                )
                .map_err(|e| format!("Could not shape Whisper decoder tokens: {e}"))?;
                let ids_tensor = TensorRef::from_array_view(&ids)
                    .map_err(|e| format!("Could not create Whisper token tensor: {e}"))?;
                let hidden_tensor = TensorRef::from_array_view(&hidden_array)
                    .map_err(|e| format!("Could not create Whisper hidden-state tensor: {e}"))?;
                let outputs = self
                    .decoder
                    .run(ort::inputs![
                        input_ids_name.as_str() => ids_tensor,
                        encoder_name.as_str() => hidden_tensor
                    ])
                    .map_err(|e| format!("Whisper token decoding failed: {e}"))?;
                let next = select_next_token(
                    outputs
                        .get(&self.decoder_output_name)
                        .ok_or_else(|| "Whisper decoder returned no logits tensor".to_string())?,
                    &generated,
                    self.eos_id,
                )?;
                if next == self.eos_id {
                    break;
                }
                decoder_ids.push(next);
                generated.push(next);
                if trim_trailing_repetition_loop(&mut generated, 3) {
                    break;
                }
            }
        }

        let decoded = self
            .tokenizer
            .decode(&generated, true)
            .map(|text| text.trim().to_string())
            .map_err(|e| format!("Could not decode Whisper output tokens: {e}"))?;
        Ok(clean_hallucinated_text(&decoded))
    }
}

fn find_graph(dir: &Path, pattern: &str, decoder: bool) -> Result<PathBuf, String> {
    let mut paths = std::fs::read_dir(dir)
        .map_err(|e| format!("Could not read ASR model folder: {e}"))?
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
                return false;
            };
            let lower = name.to_ascii_lowercase();
            lower.ends_with(".onnx")
                && lower.contains(pattern)
                && (!decoder || !lower.contains("with_past"))
        })
        .collect::<Vec<_>>();
    paths.sort_by_key(|path| {
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("");
        !name.to_ascii_lowercase().contains("quantized")
    });
    paths
        .into_iter()
        .next()
        .ok_or_else(|| format!("Missing {pattern} ONNX graph in {}", dir.display()))
}

fn log_mel_features(samples: &[f32]) -> Result<Vec<f32>, String> {
    if samples.is_empty() {
        return Err("No microphone samples were captured".to_string());
    }
    let sample_count = TARGET_RATE as usize * CHUNK_SECONDS;
    let mut audio = vec![0.0f32; sample_count];
    for (out, input) in audio.iter_mut().zip(samples.iter()) {
        *out = input.clamp(-1.0, 1.0);
    }

    let mel_filters = slaney_mel_filters();
    let window = (0..N_FFT)
        .map(|n| 0.5f32 - 0.5f32 * (std::f32::consts::TAU * n as f32 / N_FFT as f32).cos())
        .collect::<Vec<_>>();
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(N_FFT);
    let mut spectrum = vec![Complex32::new(0.0, 0.0); N_FFT];
    let mut mel = vec![0.0f32; N_MELS * N_FRAMES];

    for frame in 0..N_FRAMES {
        let center = frame * HOP_LENGTH;
        for n in 0..N_FFT {
            let source = reflect_sample_index(
                center as isize + n as isize - (N_FFT / 2) as isize,
                sample_count,
            );
            spectrum[n] = Complex32::new(audio[source] * window[n], 0.0);
        }
        fft.process(&mut spectrum);
        for m in 0..N_MELS {
            let power = (0..=N_FFT / 2)
                .map(|bin| spectrum[bin].norm_sqr() * mel_filters[m][bin])
                .sum::<f32>();
            mel[m * N_FRAMES + frame] = power.max(1.0e-10).log10();
        }
    }

    let max_log = mel.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for value in &mut mel {
        *value = (value.max(max_log - 8.0) + 4.0) / 4.0;
    }
    Ok(mel)
}

fn reflect_sample_index(index: isize, len: usize) -> usize {
    if index < 0 {
        (-index).min(len as isize - 1) as usize
    } else if index >= len as isize {
        (2 * len as isize - 2 - index).max(0) as usize
    } else {
        index as usize
    }
}

fn slaney_mel_filters() -> Vec<Vec<f32>> {
    let hz_to_mel = |hz: f32| {
        if hz >= 1000.0 {
            15.0 + (hz / 1000.0).ln() / (6.4f32.ln() / 27.0)
        } else {
            hz / (200.0 / 3.0)
        }
    };
    let mel_to_hz = |mel: f32| {
        if mel >= 15.0 {
            1000.0 * ((6.4f32.ln() / 27.0) * (mel - 15.0)).exp()
        } else {
            mel * (200.0 / 3.0)
        }
    };
    let max_mel = hz_to_mel(TARGET_RATE as f32 / 2.0);
    let edges = (0..N_MELS + 2)
        .map(|index| mel_to_hz(max_mel * index as f32 / (N_MELS + 1) as f32))
        .collect::<Vec<_>>();

    (0..N_MELS)
        .map(|mel| {
            let lower = edges[mel];
            let center = edges[mel + 1];
            let upper = edges[mel + 2];
            (0..=N_FFT / 2)
                .map(|bin| {
                    let hz = bin as f32 * TARGET_RATE as f32 / N_FFT as f32;
                    let left = (hz - lower) / (center - lower).max(f32::EPSILON);
                    let right = (upper - hz) / (upper - center).max(f32::EPSILON);
                    left.min(right).max(0.0) * 2.0 / (upper - lower).max(f32::EPSILON)
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

fn postprocess_text(
    input: &str,
    mode: AsrMode,
    lexicon_path: &Path,
    suite_path: &Path,
    dialect_lexicon_path: &Path,
) -> Result<String, String> {
    let normalized = normalize_kannada(input);
    if normalized.is_empty() {
        return Ok(normalized);
    }
    let lexicon = Connection::open_with_flags(lexicon_path, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .map_err(|e| format!("Could not open the Kannada district lexicon: {e}"))?;
    let suite = Connection::open_with_flags(suite_path, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .map_err(|e| format!("Could not open the Kannada AI suite: {e}"))?;

    let mut output = Vec::new();
    let mut previous_core = String::new();
    for token in normalized.split_whitespace() {
        let (leading, core, trailing) = split_punctuation(token);
        let replacement = if contains_kannada(core) && !is_known_word(&lexicon, &suite, core)? {
            suggest_word(
                &lexicon,
                &suite,
                core,
                &previous_core,
                mode.correction_threshold(),
            )?
            .unwrap_or_else(|| core.to_string())
        } else {
            core.to_string()
        };
        output.push(format!("{leading}{replacement}{trailing}"));
        if !core.is_empty() {
            previous_core = core.to_string();
        }
    }
    let output = output.join(" ");
    if matches!(mode, AsrMode::Formal | AsrMode::Unprompted) {
        Ok(apply_standard_meaning_mappings(
            &output,
            dialect_lexicon_path,
        ))
    } else {
        Ok(output)
    }
}

fn apply_standard_meaning_mappings(text: &str, path: &Path) -> String {
    let Ok(bytes) = std::fs::read(path) else {
        return text.to_string();
    };
    let Ok(root) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return text.to_string();
    };
    let mut meanings: HashMap<String, std::collections::HashSet<String>> = HashMap::new();
    if let Some(classes) = root.get("lexicon").and_then(serde_json::Value::as_object) {
        for class in classes.values() {
            if let Some(mappings) = class
                .get("ground_truth_mappings")
                .and_then(serde_json::Value::as_array)
            {
                for mapping in mappings {
                    let phrase = mapping
                        .get("phrase")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("")
                        .trim();
                    let meaning = mapping
                        .get("standard_meaning")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("")
                        .trim();
                    if !phrase.is_empty() && !meaning.is_empty() {
                        meanings
                            .entry(phrase.to_string())
                            .or_default()
                            .insert(meaning.to_string());
                    }
                }
            }
        }
    }
    let mut unique = meanings
        .into_iter()
        .filter_map(|(phrase, forms)| {
            (forms.len() == 1).then(|| (phrase, forms.into_iter().next().unwrap_or_default()))
        })
        .collect::<Vec<_>>();
    unique.sort_by_key(|(phrase, _)| std::cmp::Reverse(phrase.chars().count()));
    unique
        .into_iter()
        .fold(text.to_string(), |result, (phrase, meaning)| {
            result.replace(&phrase, &meaning)
        })
}

fn normalize_kannada(text: &str) -> String {
    let replaced = text
        .replace(['\u{200c}', '\u{200d}'], "")
        .replace("--", " ")
        .replace('_', " ");
    let mut output = String::with_capacity(replaced.len());
    let mut pending_space = false;
    for ch in replaced.chars() {
        if ch.is_whitespace() {
            pending_space = true;
            continue;
        }
        if pending_space && !is_kannada_matra(ch) && !output.is_empty() {
            output.push(' ');
        }
        pending_space = false;
        output.push(ch);
    }
    output.trim().to_string()
}

fn is_kannada_matra(ch: char) -> bool {
    matches!(ch as u32, 0x0C82..=0x0C83 | 0x0CBE..=0x0CCD)
}

fn contains_kannada(text: &str) -> bool {
    text.chars().any(|ch| matches!(ch as u32, 0x0C80..=0x0CFF))
}

fn split_punctuation(token: &str) -> (&str, &str, &str) {
    let Some(start) = token
        .char_indices()
        .find(|(_, ch)| ch.is_alphanumeric() || contains_kannada_char(*ch))
        .map(|(index, _)| index)
    else {
        return (token, "", "");
    };
    let end = token
        .char_indices()
        .rev()
        .find(|(_, ch)| ch.is_alphanumeric() || contains_kannada_char(*ch))
        .map(|(index, ch)| index + ch.len_utf8())
        .unwrap_or(start);
    (&token[..start], &token[start..end], &token[end..])
}

fn contains_kannada_char(ch: char) -> bool {
    matches!(ch as u32, 0x0C80..=0x0CFF)
}

fn is_known_word(lexicon: &Connection, suite: &Connection, word: &str) -> Result<bool, String> {
    let exact = lexicon
        .query_row(
            "SELECT 1 FROM words WHERE word = ?1 LIMIT 1",
            [word],
            |_| Ok(()),
        )
        .optional()
        .map_err(|e| format!("Kannada lexicon lookup failed: {e}"))?
        .is_some();
    if exact {
        return Ok(true);
    }
    let district_word = lexicon
        .query_row(
            "SELECT 1 FROM district_vocab WHERE word = ?1 LIMIT 1",
            [word],
            |_| Ok(()),
        )
        .optional()
        .map_err(|e| format!("District vocabulary lookup failed: {e}"))?
        .is_some();
    if district_word {
        return Ok(true);
    }
    for stem in candidate_stems(word) {
        let root = suite
            .query_row(
                "SELECT 1 FROM kannada_roots WHERE root = ?1 LIMIT 1",
                [&stem],
                |_| Ok(()),
            )
            .optional()
            .map_err(|e| format!("Kannada root lookup failed: {e}"))?
            .is_some();
        let dictionary = suite
            .query_row(
                "SELECT 1 FROM alar_entries WHERE entry = ?1 LIMIT 1",
                [&stem],
                |_| Ok(()),
            )
            .optional()
            .map_err(|e| format!("Kannada dictionary lookup failed: {e}"))?
            .is_some();
        if root || dictionary {
            return Ok(true);
        }
    }
    Ok(false)
}

fn suggest_word(
    lexicon: &Connection,
    _suite: &Connection,
    word: &str,
    previous: &str,
    threshold: f32,
) -> Result<Option<String>, String> {
    let chars = word.chars().count() as i64;
    let first = word.chars().next().unwrap_or_default().to_string();
    let mut statement = lexicon
        .prepare(
            "SELECT word, freq FROM words WHERE substr(word, 1, 1) = ?1 AND length(word) BETWEEN ?2 AND ?3 ORDER BY freq DESC LIMIT 512",
        )
        .map_err(|e| format!("Could not prepare lexicon suggestions: {e}"))?;
    let candidates = statement
        .query_map(params![first, (chars - 2).max(1), chars + 2], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, u32>(1)?))
        })
        .map_err(|e| format!("Could not query lexicon suggestions: {e}"))?;

    let mut best: Option<(String, f32)> = None;
    for candidate in candidates {
        let (candidate, frequency) = candidate.map_err(|e| e.to_string())?;
        let max_len = word.chars().count().max(candidate.chars().count());
        if max_len == 0 {
            continue;
        }
        let distance = edit_distance(word, &candidate);
        let similarity = 1.0 - distance as f32 / max_len as f32;
        let frequency_bonus = ((frequency as f32).powf(0.25) * 0.02).min(0.15);
        let bigram_bonus = if previous.is_empty() {
            0.0
        } else {
            let exists = lexicon
                .query_row(
                    "SELECT 1 FROM bigrams WHERE w1 = ?1 AND w2 = ?2 LIMIT 1",
                    params![previous, candidate],
                    |_| Ok(()),
                )
                .optional()
                .map_err(|e| format!("Kannada bigram lookup failed: {e}"))?
                .is_some();
            if exists {
                0.08
            } else {
                0.0
            }
        };
        let score = similarity + frequency_bonus + bigram_bonus;
        if best
            .as_ref()
            .map(|(_, best_score)| score > *best_score)
            .unwrap_or(true)
        {
            best = Some((candidate, score));
        }
    }
    Ok(best
        .filter(|(_, score)| *score >= threshold)
        .map(|(candidate, _)| candidate))
}

fn edit_distance(left: &str, right: &str) -> usize {
    let right_chars = right.chars().collect::<Vec<_>>();
    let mut previous = (0..=right_chars.len()).collect::<Vec<_>>();
    for (i, left_char) in left.chars().enumerate() {
        let mut current = vec![i + 1; right_chars.len() + 1];
        for (j, right_char) in right_chars.iter().enumerate() {
            current[j + 1] = (current[j] + 1)
                .min(previous[j + 1] + 1)
                .min(previous[j] + usize::from(left_char != *right_char));
        }
        previous = current;
    }
    previous[right_chars.len()]
}

fn candidate_stems(word: &str) -> Vec<String> {
    const SUFFIXES: &[&str] = &[
        "ಗಳಿಂದಾಗಿ",
        "ಗಳಿಗಾಗಿ",
        "ಗಳೊಂದಿಗೆ",
        "ಗಳಲ್ಲಿ",
        "ಗಳಿಂದ",
        "ಗಳಿಗೆ",
        "ಗಳನ್ನು",
        "ಗಳೇ",
        "ಗಳು",
        "ಗಳ",
        "ಕ್ಕಾಗಿ",
        "ಕ್ಕಿಂತ",
        "ಕ್ಕೆ",
        "ಯನ್ನು",
        "ಯಿಂದ",
        "ಯಲ್ಲಿ",
        "ಯದು",
        "ಯೇ",
        "ವನ್ನು",
        "ದಿಂದ",
        "ನಲ್ಲಿ",
        "ಲ್ಲಿ",
        "ಅನ್ನು",
        "ಇಂದ",
        "ಇಗೆ",
        "ಕ್ಕು",
        "ಗೆ",
        "ಕೆ",
        "ನು",
        "ಳು",
        "ರು",
        "ಆಗಿ",
        "ಅಂತ",
        "ಎಂದು",
        "ಅಲ್ಲ",
        "ಇಲ್ಲ",
    ];
    let mut stems = vec![word.to_string()];
    let count = word.chars().count();
    if count < 3 {
        return stems;
    }
    for suffix in SUFFIXES {
        if let Some(base) = word.strip_suffix(suffix) {
            if base.chars().count() >= 2 {
                stems.push(base.to_string());
                stems.push(format!("{base}ು"));
            }
        }
    }
    stems.sort();
    stems.dedup();
    stems
}

fn preprocess_audio(samples: &[f32]) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }
    let mean = samples.iter().map(|&s| f64::from(s)).sum::<f64>() / samples.len() as f64;
    let mut filtered = Vec::with_capacity(samples.len());
    // 1-pole high-pass (~80 Hz at 16 kHz) removes DC offset and 50/60 Hz fan/AC hum.
    let mut prev_x = 0.0f32;
    let mut prev_y = 0.0f32;
    let mut peak = 0.0f32;
    for &raw in samples {
        let x = (raw - mean as f32).clamp(-1.0, 1.0);
        let y = x - prev_x + 0.968 * prev_y;
        prev_x = x;
        prev_y = y;
        let abs = y.abs();
        if abs > peak {
            peak = abs;
        }
        filtered.push(y);
    }
    if (0.015..0.7).contains(&peak) {
        let gain = (0.7 / peak).min(8.0);
        for s in &mut filtered {
            *s = (*s * gain).clamp(-1.0, 1.0);
        }
    }
    filtered
}

fn clean_hallucinated_text(text: &str) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed.chars().all(|c| !c.is_alphanumeric()) {
        return String::new();
    }
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    if words.len() >= 4 {
        let mut counts = HashMap::<&str, usize>::new();
        let mut max_count = 0usize;
        for &w in &words {
            let c = counts.entry(w).or_insert(0);
            *c += 1;
            if *c > max_count {
                max_count = *c;
            }
        }
        // Reject decoder loops like "ಇದು ಇದು. ಇದು ಇದು" where punctuation breaks exact n-grams.
        if max_count * 10 >= words.len() * 7 {
            return String::new();
        }
    }
    trimmed.to_string()
}

fn has_speech_energy(samples: &[f32]) -> bool {
    if samples.is_empty() {
        return false;
    }
    let mut sum_sq = 0.0f64;
    let mut peak = 0.0f32;
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let abs = clamped.abs();
        if abs > peak {
            peak = abs;
        }
        sum_sq += f64::from(clamped) * f64::from(clamped);
    }
    let rms = (sum_sq / samples.len() as f64).sqrt() as f32;
    rms >= 0.0015 || peak >= 0.01
}

fn select_next_token(
    logits_value: &ort::value::DynValue,
    generated: &[u32],
    eos_id: u32,
) -> Result<u32, String> {
    let (shape, logits) = logits_value
        .try_extract_tensor::<f32>()
        .map_err(|e| format!("Whisper decoder logits are not float32: {e}"))?;
    if shape.len() != 3 || shape[0] <= 0 || shape[1] <= 0 || shape[2] <= 0 {
        return Err(format!("Unexpected Whisper logits shape: {shape:?}"));
    }
    let vocab_size = shape[2] as usize;
    let last_row = (shape[1] as usize - 1) * vocab_size;
    let row = logits
        .get(last_row..last_row + vocab_size)
        .ok_or_else(|| format!("Whisper logits buffer truncated for shape {shape:?}"))?;

    let last_five = if generated.len() >= 5 {
        Some(&generated[generated.len() - 5..])
    } else {
        None
    };

    let mut best_id = 0u32;
    let mut best_score = f32::NEG_INFINITY;
    for (idx, &raw_logit) in row.iter().enumerate() {
        let token = idx as u32;
        if token != eos_id {
            if let Some(prefix) = last_five {
                let ngram_seen = generated
                    .windows(6)
                    .any(|w| w[..5] == *prefix && w[5] == token);
                if ngram_seen {
                    continue;
                }
            }
        }
        if raw_logit > best_score {
            best_score = raw_logit;
            best_id = token;
        }
    }
    if best_score.is_finite() {
        Ok(best_id)
    } else {
        Ok(eos_id)
    }
}

fn trim_trailing_repetition_loop(tokens: &mut Vec<u32>, min_repeats: usize) -> bool {
    let n = tokens.len();
    for pat_len in 1..=6 {
        let needed = pat_len * min_repeats;
        if n < needed {
            continue;
        }
        let start = n - needed;
        let pattern = &tokens[start..start + pat_len];
        let all_match = (1..min_repeats)
            .all(|k| &tokens[start + k * pat_len..start + (k + 1) * pat_len] == pattern);
        if all_match {
            // Keep one copy unless the entire sequence is just a hallucinated loop from index 0.
            let keep_len = if start == 0 { 0 } else { start + pat_len };
            tokens.truncate(keep_len);
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_energy_gate_rejects_flat_noise_and_accepts_speech() {
        assert!(!has_speech_energy(&[]));
        assert!(!has_speech_energy(&vec![0.0005; 1600]));
        assert!(has_speech_energy(&vec![0.02; 1600]));
    }

    #[test]
    fn repetition_loop_guard_trims_3x_cycles() {
        let mut tokens = vec![10, 20, 30, 40, 30, 40, 30, 40];
        assert!(trim_trailing_repetition_loop(&mut tokens, 3));
        assert_eq!(tokens, vec![10, 20, 30, 40]);

        let mut pure_loop = vec![55, 55, 55];
        assert!(trim_trailing_repetition_loop(&mut pure_loop, 3));
        assert!(pure_loop.is_empty());
    }
}
