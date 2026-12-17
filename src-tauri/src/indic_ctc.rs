use ndarray::{Array1, Array2, Array3};
use ort::{session::Session, value::TensorRef};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

#[derive(Deserialize)]
struct IndicConfig {
    #[serde(rename = "BLANK_ID", default = "default_blank_id")]
    blank_id: usize,
}

fn default_blank_id() -> usize {
    256
}

pub struct IndicCtcEngine {
    preprocessor: Session,
    encoder: Session,
    decoder: Session,
    vocab: HashMap<String, Vec<String>>,
    language_masks: HashMap<String, Vec<usize>>,
    blank_id: usize,
    preprocessor_outputs: [String; 2],
    encoder_outputs: [String; 2],
    decoder_output: String,
    language_model: Option<ArpaLanguageModel>,
}

struct ArpaLanguageModel {
    order: usize,
    probabilities: HashMap<String, f32>,
    backoffs: HashMap<String, f32>,
}

impl ArpaLanguageModel {
    fn load(path: &Path) -> Result<Self, String> {
        let contents = std::fs::read_to_string(path)
            .map_err(|e| format!("Could not read Kannada ARPA rescorer: {e}"))?;
        let mut order = 0usize;
        let mut model_order = 0usize;
        let mut probabilities = HashMap::new();
        let mut backoffs = HashMap::new();
        for line in contents.lines().map(str::trim) {
            if line.starts_with('\\') && line.ends_with("-grams:") {
                order = line
                    .trim_start_matches('\\')
                    .trim_end_matches("-grams:")
                    .parse::<usize>()
                    .unwrap_or(0);
                model_order = model_order.max(order);
                continue;
            }
            if line.is_empty() || line.starts_with('\\') || order == 0 {
                continue;
            }
            let fields = line.split_whitespace().collect::<Vec<_>>();
            if fields.len() < order + 1 {
                continue;
            }
            let Ok(probability) = fields[0].parse::<f32>() else {
                continue;
            };
            let tokens = fields[1..=order].join("\u{1f}");
            probabilities.insert(tokens.clone(), probability);
            if fields.len() > order + 1 {
                if let Ok(backoff) = fields[order + 1].parse::<f32>() {
                    backoffs.insert(tokens, backoff);
                }
            }
        }
        if model_order < 2 || probabilities.is_empty() {
            return Err(format!(
                "ARPA language model is empty or malformed: {}",
                path.display()
            ));
        }
        Ok(Self {
            order: model_order,
            probabilities,
            backoffs,
        })
    }

    fn score(&self, text: &str) -> f32 {
        let mut words = vec!["<s>".to_string()];
        words.extend(text.split_whitespace().map(str::to_owned));
        words.push("</s>".to_string());
        let mut total = 0.0;
        for index in 1..words.len() {
            let history_start = index.saturating_sub(self.order.saturating_sub(1));
            let history = &words[history_start..index];
            total += self.score_word(history, &words[index]);
        }
        total
    }

    fn score_word(&self, history: &[String], word: &str) -> f32 {
        let mut accumulated = 0.0;
        for history_len in (0..=history.len()).rev() {
            let suffix = &history[history.len() - history_len..];
            let mut sequence = suffix.to_vec();
            sequence.push(word.to_string());
            let key = sequence.join("\u{1f}");
            if let Some(score) = self.probabilities.get(&key) {
                return accumulated + score;
            }
            if history_len > 0 {
                let backoff_key = suffix.join("\u{1f}");
                accumulated += self.backoffs.get(&backoff_key).copied().unwrap_or(0.0);
            }
        }
        accumulated + self.probabilities.get("<unk>").copied().unwrap_or(-10.0)
    }
}

impl IndicCtcEngine {
    pub fn load(dir: &Path) -> Result<Self, String> {
        let encoder_name = if dir.join("encoder.onnx").is_file() {
            "encoder.onnx"
        } else {
            "encoder_int8.onnx"
        };
        let required = [
            "preprocessor.onnx",
            encoder_name,
            "ctc_decoder_int8.onnx",
            "vocab.json",
            "language_masks.json",
        ];
        for name in required {
            if !dir.join(name).is_file() {
                return Err(format!(
                    "IndicConformer CTC asset is missing: {}",
                    dir.join(name).display()
                ));
            }
        }
        let vocab: HashMap<String, Vec<String>> = serde_json::from_slice(
            &std::fs::read(dir.join("vocab.json"))
                .map_err(|e| format!("Could not read CTC vocabulary: {e}"))?,
        )
        .map_err(|e| format!("Could not parse CTC vocabulary: {e}"))?;
        let language_mask_bits: HashMap<String, Vec<bool>> = serde_json::from_slice(
            &std::fs::read(dir.join("language_masks.json"))
                .map_err(|e| format!("Could not read CTC language masks: {e}"))?,
        )
        .map_err(|e| format!("Could not parse CTC language masks: {e}"))?;
        let language_masks = language_mask_bits
            .into_iter()
            .map(|(lang, bits)| {
                (
                    lang,
                    bits.into_iter()
                        .enumerate()
                        .filter_map(|(idx, include)| include.then_some(idx))
                        .collect::<Vec<_>>(),
                )
            })
            .collect::<HashMap<_, _>>();
        let config: IndicConfig = serde_json::from_slice(
            &std::fs::read(dir.join("config.json"))
                .map_err(|e| format!("Could not read IndicConformer config: {e}"))?,
        )
        .map_err(|e| format!("Could not parse IndicConformer config: {e}"))?;
        if !vocab.contains_key("kn") || !language_masks.contains_key("kn") {
            return Err("IndicConformer assets do not contain the Kannada vocabulary/mask".into());
        }

        let env = ort::init()
            .build()
            .map_err(|e| format!("Could not initialize ONNX Runtime: {e}"))?;
        let threads = std::thread::available_parallelism()
            .map(|x| x.get().clamp(1, 4))
            .unwrap_or(2);
        let load = |name: &str| -> Result<Session, String> {
            Session::builder(&env)
                .map_err(|e| format!("Could not create CTC session builder: {e}"))?
                .with_intra_threads(threads)
                .map_err(|e| format!("Could not set CTC CPU thread limit: {e}"))?
                .commit_from_file(dir.join(name))
                .map_err(|e| format!("Could not load IndicConformer graph {name}: {e}"))
        };
        let preprocessor = load("preprocessor.onnx")?;
        let encoder = load(encoder_name)?;
        let decoder = load("ctc_decoder_int8.onnx")?;
        let output_pair =
            |session: &Session, first: &str, second: &str| -> Result<[String; 2], String> {
                let names = session
                    .outputs()
                    .iter()
                    .map(|x| x.name().to_string())
                    .collect::<Vec<_>>();
                let a = names
                    .iter()
                    .find(|x| x.as_str() == first)
                    .cloned()
                    .unwrap_or_else(|| names.first().cloned().unwrap_or_default());
                let b = names
                    .iter()
                    .find(|x| x.as_str() == second)
                    .cloned()
                    .unwrap_or_else(|| names.get(1).cloned().unwrap_or_default());
                if a.is_empty() || b.is_empty() {
                    return Err("IndicConformer graph is missing an expected output".into());
                }
                Ok([a, b])
            };
        let preprocessor_outputs = output_pair(&preprocessor, "audio_signal", "audio_length")?;
        let encoder_outputs = output_pair(&encoder, "outputs", "encoded_lengths")?;
        let decoder_output = decoder
            .outputs()
            .first()
            .map(|x| x.name().to_string())
            .ok_or_else(|| "IndicConformer CTC decoder has no outputs".to_string())?;
        let lm_path = [
            dir.join("kannada_5gram.arpa"),
            dir.join("kenlm_v3/kannada_5gram.arpa"),
            dir.parent()
                .unwrap_or(dir)
                .join("kenlm_v3/kannada_5gram.arpa"),
        ]
        .into_iter()
        .find(|p| p.is_file());
        let language_model = lm_path
            .as_deref()
            .map(ArpaLanguageModel::load)
            .transpose()
            .map_err(|e| format!("Could not load Kannada KenLM rescorer: {e}"))?;
        Ok(Self {
            preprocessor,
            encoder,
            decoder,
            vocab,
            language_masks,
            blank_id: config.blank_id,
            preprocessor_outputs,
            encoder_outputs,
            decoder_output,
            language_model,
        })
    }

    pub fn transcribe(&mut self, samples_16khz: &[f32]) -> Result<String, String> {
        const CHUNK: usize = 30 * 16_000;
        let mut pieces = Vec::new();
        for samples in samples_16khz.chunks(CHUNK) {
            if samples.is_empty() {
                continue;
            }
            let text = self.transcribe_chunk(samples)?;
            if !text.is_empty() {
                pieces.push(text);
            }
        }
        Ok(pieces.join(" "))
    }

    fn transcribe_chunk(&mut self, samples: &[f32]) -> Result<String, String> {
        let waveform = Array2::from_shape_vec((1, samples.len()), samples.to_vec())
            .map_err(|e| format!("Could not shape CTC waveform: {e}"))?;
        let input_length = Array1::from_vec(vec![samples.len() as i64]);
        let waveform_ref = TensorRef::from_array_view(&waveform)
            .map_err(|e| format!("Could not create CTC waveform tensor: {e}"))?;
        let length_ref = TensorRef::from_array_view(&input_length)
            .map_err(|e| format!("Could not create CTC length tensor: {e}"))?;
        let features = self
            .preprocessor
            .run(ort::inputs!["input_signal" => waveform_ref, "length" => length_ref])
            .map_err(|e| format!("IndicConformer audio preprocessing failed: {e}"))?;
        let audio_signal = features
            .get(&self.preprocessor_outputs[0])
            .ok_or("Preprocessor returned no audio features")?;
        let feature_length = features
            .get(&self.preprocessor_outputs[1])
            .ok_or("Preprocessor returned no feature length")?;
        let (feature_shape, feature_values) = audio_signal
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("Invalid CTC feature tensor: {e}"))?;
        let feature_array = Array3::from_shape_vec(
            (
                feature_shape[0] as usize,
                feature_shape[1] as usize,
                feature_shape[2] as usize,
            ),
            feature_values.to_vec(),
        )
        .map_err(|e| format!("Could not shape CTC features: {e}"))?;
        let (_, feature_lengths) = feature_length
            .try_extract_tensor::<i64>()
            .map_err(|e| format!("Invalid CTC feature length: {e}"))?;
        let feature_length_array = Array1::from_vec(feature_lengths.to_vec());
        let audio_ref = TensorRef::from_array_view(&feature_array)
            .map_err(|e| format!("Could not reference CTC features: {e}"))?;
        let length_ref = TensorRef::from_array_view(&feature_length_array)
            .map_err(|e| format!("Could not reference CTC feature length: {e}"))?;
        let encoded = self
            .encoder
            .run(ort::inputs!["audio_signal" => audio_ref, "length" => length_ref])
            .map_err(|e| format!("IndicConformer CTC encoding failed: {e}"))?;
        let encoded_signal = encoded
            .get(&self.encoder_outputs[0])
            .ok_or("CTC encoder returned no representations")?;
        let encoded_length = encoded
            .get(&self.encoder_outputs[1])
            .ok_or("CTC encoder returned no output length")?;
        let (encoded_shape, encoded_values) = encoded_signal
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("Invalid CTC encoder output: {e}"))?;
        let encoded_array = Array3::from_shape_vec(
            (
                encoded_shape[0] as usize,
                encoded_shape[1] as usize,
                encoded_shape[2] as usize,
            ),
            encoded_values.to_vec(),
        )
        .map_err(|e| format!("Could not shape CTC encoder output: {e}"))?;
        let signal_ref = TensorRef::from_array_view(&encoded_array)
            .map_err(|e| format!("Could not reference CTC encoder output: {e}"))?;
        let logits = self
            .decoder
            .run(ort::inputs!["encoder_output" => signal_ref])
            .map_err(|e| format!("IndicConformer CTC decoding failed: {e}"))?;
        let (shape, values) = logits
            .get(&self.decoder_output)
            .ok_or("CTC decoder returned no logits")?
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("Invalid CTC logits: {e}"))?;
        if shape.len() != 3 || shape[0] != 1 {
            return Err(format!("Unexpected CTC logits shape: {shape:?}"));
        }
        let (_, lengths) = encoded_length
            .try_extract_tensor::<i64>()
            .map_err(|e| format!("Invalid CTC encoded length: {e}"))?;
        let frame_count = (lengths.first().copied().unwrap_or(shape[1] as i64).max(0) as usize)
            .min(shape[1] as usize);
        let vocab = self
            .vocab
            .get("kn")
            .ok_or("Kannada CTC vocabulary is missing")?;
        let mask = self
            .language_masks
            .get("kn")
            .ok_or("Kannada CTC mask is missing")?;
        if mask.len() != vocab.len() {
            return Err("Kannada CTC language mask and vocabulary sizes differ".into());
        }
        if mask.is_empty() {
            return Err("Kannada CTC mask is empty".into());
        }
        let mut beams: HashMap<Vec<usize>, (f32, f32)> =
            HashMap::from([(Vec::new(), (0.0, f32::NEG_INFINITY))]);
        for frame in 0..frame_count {
            let base = frame * shape[2] as usize;
            let max_logit = mask
                .iter()
                .map(|&i| values[base + i])
                .fold(f32::NEG_INFINITY, f32::max);
            let log_norm = mask
                .iter()
                .map(|&i| (values[base + i] - max_logit).exp())
                .sum::<f32>()
                .ln()
                + max_logit;
            let log_probs = mask
                .iter()
                .map(|&i| values[base + i] - log_norm)
                .collect::<Vec<_>>();
            let mut top = (0..mask.len()).collect::<Vec<_>>();
            top.sort_unstable_by(|&a, &b| log_probs[b].total_cmp(&log_probs[a]));
            top.truncate(24);
            if self.blank_id < log_probs.len() && !top.contains(&self.blank_id) {
                top.push(self.blank_id);
            }
            let mut next: HashMap<Vec<usize>, (f32, f32)> = HashMap::new();
            for (prefix, &(prob_blank, prob_nonblank)) in &beams {
                let total = log_add(prob_blank, prob_nonblank);
                if self.blank_id < log_probs.len() {
                    let entry = next
                        .entry(prefix.clone())
                        .or_insert((f32::NEG_INFINITY, f32::NEG_INFINITY));
                    entry.0 = log_add(entry.0, total + log_probs[self.blank_id]);
                }
                for &token in &top {
                    if token == self.blank_id {
                        continue;
                    }
                    let token_prob = log_probs[token];
                    let last = prefix.last().copied();
                    if last == Some(token) {
                        let same = next
                            .entry(prefix.clone())
                            .or_insert((f32::NEG_INFINITY, f32::NEG_INFINITY));
                        same.1 = log_add(same.1, prob_nonblank + token_prob);
                        let mut extended = prefix.clone();
                        extended.push(token);
                        let new = next
                            .entry(extended)
                            .or_insert((f32::NEG_INFINITY, f32::NEG_INFINITY));
                        new.1 = log_add(new.1, prob_blank + token_prob);
                    } else {
                        let mut extended = prefix.clone();
                        extended.push(token);
                        let new = next
                            .entry(extended)
                            .or_insert((f32::NEG_INFINITY, f32::NEG_INFINITY));
                        new.1 = log_add(new.1, total + token_prob);
                    }
                }
            }
            let mut ranked = next.into_iter().collect::<Vec<_>>();
            ranked.sort_unstable_by(|a, b| {
                log_add(b.1 .0, b.1 .1).total_cmp(&log_add(a.1 .0, a.1 .1))
            });
            ranked.truncate(12);
            beams = ranked.into_iter().collect();
        }
        let mut candidates = beams
            .into_iter()
            .map(|(ids, (pb, pnb))| {
                let raw = ids
                    .iter()
                    .filter_map(|&i| vocab.get(i))
                    .cloned()
                    .collect::<String>();
                (
                    raw.replace('▁', " ")
                        .split_whitespace()
                        .collect::<Vec<_>>()
                        .join(" "),
                    log_add(pb, pnb),
                )
            })
            .collect::<Vec<_>>();
        candidates.sort_unstable_by(|a, b| {
            let score = |(text, acoustic): &(String, f32)| {
                acoustic
                    + self
                        .language_model
                        .as_ref()
                        .map(|lm| lm.score(text) * std::f32::consts::LN_10 * 0.35)
                        .unwrap_or(0.0)
            };
            score(b).total_cmp(&score(a))
        });
        Ok(candidates
            .into_iter()
            .next()
            .map(|x| x.0)
            .unwrap_or_default())
    }
}

fn log_add(a: f32, b: f32) -> f32 {
    if !a.is_finite() {
        return b;
    }
    if !b.is_finite() {
        return a;
    }
    let hi = a.max(b);
    hi + ((a - hi).exp() + (b - hi).exp()).ln()
}
