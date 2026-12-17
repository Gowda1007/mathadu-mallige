use mathadu_mallige_lib::asr::{AsrAssets, AsrMode, AsrRuntime};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

const EXPECTED_CLIPS: usize = 827;
const BASELINE_WER: f64 = 0.7450;
const BASELINE_CER: f64 = 0.5425;

fn main() -> Result<(), String> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.len() < 2 {
        return Err(
            "Usage: benchmark_multi_accent <onnx-model-dir> <manifest.jsonl> [formal|casual|kanglish|unprompted]"
                .to_string(),
        );
    }

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    let model_dir = resolve_path(&root, &args[0]);
    let manifest_path = resolve_path(&root, &args[1]);
    let mode = parse_mode(args.get(2).map(String::as_str).unwrap_or("unprompted"))?;
    let assets = AsrAssets {
        model_dir,
        lexicon_db: root.join("ml/data/kannada_32district_lexicon.db"),
        suite_db: root.join("ml/data/kannada_ai_suite.db"),
        dialect_lexicon: root.join("ml/data/dialect_lexicon_v3.json"),
    };

    if !assets.status().asr_ready {
        return Err(format!(
            "ASR model or offline lexicon resources are missing: {}",
            assets.model_dir.display()
        ));
    }
    let records = read_manifest(&manifest_path)?;
    if records.len() != EXPECTED_CLIPS {
        return Err(format!(
            "Expected {EXPECTED_CLIPS} held-out clips, found {} in {}",
            records.len(),
            manifest_path.display()
        ));
    }
    let limit = args
        .iter()
        .position(|a| a == "--limit")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse::<usize>().ok());
    let eval_slice = match limit {
        Some(n) => &records[..n.min(records.len())],
        None => &records[..],
    };

    let runtime = AsrRuntime::default();
    let mut word_edits = 0usize;
    let mut ref_words = 0usize;
    let mut char_edits = 0usize;
    let mut ref_chars = 0usize;
    for (index, (audio_path, reference)) in eval_slice.iter().enumerate() {
        let samples = read_wav_16khz(audio_path)?;
        let hypothesis = runtime
            .transcribe(&assets, &samples, mode)
            .map_err(|e| format!("Clip {} ASR failed: {e}", index + 1))?;
        if limit.is_some() {
            println!("[{index}] REF : {reference}");
            println!("[{index}] HYP : {hypothesis}");
        }
        let reference_words = reference.split_whitespace().collect::<Vec<_>>();
        let hypothesis_words = hypothesis.split_whitespace().collect::<Vec<_>>();
        word_edits += edit_distance(&reference_words, &hypothesis_words);
        ref_words += reference_words.len();
        let reference_cer_text = reference.split_whitespace().collect::<Vec<_>>().join(" ");
        let hypothesis_cer_text = hypothesis.split_whitespace().collect::<Vec<_>>().join(" ");
        let reference_chars = reference_cer_text.chars().collect::<Vec<_>>();
        let hypothesis_chars = hypothesis_cer_text.chars().collect::<Vec<_>>();
        char_edits += edit_distance(&reference_chars, &hypothesis_chars);
        ref_chars += reference_chars.len();
        if (index + 1) % 25 == 0 || index + 1 == records.len() {
            eprintln!("Evaluated {}/{} held-out clips", index + 1, records.len());
        }
    }

    let wer = word_edits as f64 / ref_words.max(1) as f64;
    let cer = char_edits as f64 / ref_chars.max(1) as f64;
    let report = json!({
        "clips": records.len(),
        "mode": args.get(2).map(String::as_str).unwrap_or("unprompted"),
        "wer": wer,
        "cer": cer,
        "baseline_wer": BASELINE_WER,
        "baseline_cer": BASELINE_CER,
        "wer_relative_change": (wer - BASELINE_WER) / BASELINE_WER,
        "cer_relative_change": (cer - BASELINE_CER) / BASELINE_CER,
        "manifest": manifest_path.to_string_lossy(),
    });
    let output_dir = root.join("ml/kaggle_output");
    std::fs::create_dir_all(&output_dir)
        .map_err(|e| format!("Could not create report folder: {e}"))?;
    let mode_name = args.get(2).map(String::as_str).unwrap_or("unprompted");
    let output_path = output_dir.join(format!("multi_accent_{mode_name}.json"));
    std::fs::write(
        &output_path,
        serde_json::to_vec_pretty(&report).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("Could not save benchmark report: {e}"))?;
    println!(
        "{}",
        serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
    );
    println!("Saved metrics to {}", output_path.display());
    Ok(())
}

fn parse_mode(mode: &str) -> Result<AsrMode, String> {
    match mode {
        "formal" => Ok(AsrMode::Formal),
        "casual" => Ok(AsrMode::Casual),
        "kanglish" => Ok(AsrMode::Kanglish),
        "unprompted" => Ok(AsrMode::Unprompted),
        _ => Err(format!("Unknown ASR mode: {mode}")),
    }
}

fn resolve_path(root: &Path, value: &str) -> PathBuf {
    let path = PathBuf::from(value);
    if path.is_absolute() || path.exists() {
        path
    } else {
        root.join(path)
    }
}

fn read_manifest(path: &Path) -> Result<Vec<(PathBuf, String)>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("Could not read held-out manifest {}: {e}", path.display()))?;
    let base = path.parent().unwrap_or_else(|| Path::new("."));
    text.lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(index, line)| {
            let row: Value = serde_json::from_str(line)
                .map_err(|e| format!("Invalid manifest JSON on line {}: {e}", index + 1))?;
            let reference = string_field(&row, &["ref", "transcription", "text", "reference"])
                .ok_or_else(|| format!("Missing reference text on manifest line {}", index + 1))?;
            let audio = audio_field(&row)
                .ok_or_else(|| format!("Missing audio path on manifest line {}", index + 1))?;
            let path = PathBuf::from(audio);
            let audio_path = if path.is_absolute() || path.exists() {
                path
            } else {
                base.join(path)
            };
            if !audio_path.is_file() {
                return Err(format!(
                    "Held-out audio file is missing on manifest line {}: {}",
                    index + 1,
                    audio_path.display()
                ));
            }
            Ok((audio_path, reference.trim().to_string()))
        })
        .collect()
}

fn string_field<'a>(row: &'a Value, names: &[&str]) -> Option<&'a str> {
    names
        .iter()
        .find_map(|name| row.get(*name).and_then(Value::as_str))
}

fn audio_field(row: &Value) -> Option<&str> {
    string_field(
        row,
        &["audio_path", "wav_path", "file_path", "path", "file"],
    )
    .or_else(|| {
        row.get("audio")
            .and_then(|audio| audio.as_str().or_else(|| audio.get("path")?.as_str()))
    })
}

fn read_wav_16khz(path: &Path) -> Result<Vec<f32>, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("Could not read held-out WAV {}: {e}", path.display()))?;
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(format!("Not a RIFF/WAVE audio file: {}", path.display()));
    }

    let mut format = None;
    let mut data = None;
    let mut offset = 12usize;
    while offset + 8 <= bytes.len() {
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_len =
            u32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().unwrap()) as usize;
        let start = offset + 8;
        let end = start
            .checked_add(chunk_len)
            .filter(|end| *end <= bytes.len())
            .ok_or_else(|| format!("Truncated WAV chunk in {}", path.display()))?;
        if chunk_id == b"fmt " {
            if chunk_len < 16 {
                return Err(format!("Invalid WAV format chunk in {}", path.display()));
            }
            format = Some((
                u16::from_le_bytes(bytes[start..start + 2].try_into().unwrap()),
                u16::from_le_bytes(bytes[start + 2..start + 4].try_into().unwrap()),
                u32::from_le_bytes(bytes[start + 4..start + 8].try_into().unwrap()),
                u16::from_le_bytes(bytes[start + 12..start + 14].try_into().unwrap()),
                u16::from_le_bytes(bytes[start + 14..start + 16].try_into().unwrap()),
            ));
        } else if chunk_id == b"data" && data.is_none() {
            data = Some(&bytes[start..end]);
        }
        offset = end + (chunk_len & 1);
    }

    let (encoding, channels, sample_rate, block_align, bits) =
        format.ok_or_else(|| format!("WAV format chunk is missing in {}", path.display()))?;
    let audio_data =
        data.ok_or_else(|| format!("WAV data chunk is missing in {}", path.display()))?;
    if channels == 0 || block_align == 0 || !(block_align as usize).is_multiple_of(channels as usize) {
        return Err(format!("Invalid WAV channel layout in {}", path.display()));
    }
    let bytes_per_sample = block_align as usize / channels as usize;
    let minimum_bytes = (bits as usize).div_ceil(8);
    if minimum_bytes == 0 || bytes_per_sample < minimum_bytes {
        return Err(format!("Invalid WAV sample width in {}", path.display()));
    }
    let mono = audio_data
        .chunks_exact(block_align as usize)
        .map(|frame| {
            let mut total = 0.0f32;
            for channel in 0..channels as usize {
                let start = channel * bytes_per_sample;
                let sample = &frame[start..start + minimum_bytes];
                let value = match (encoding, bits) {
                    (1, 8) => (f32::from(sample[0]) - 128.0) / 128.0,
                    (1, 16) => i16::from_le_bytes(sample.try_into().unwrap()) as f32 / 32768.0,
                    (1, 24) => {
                        let raw = i32::from(sample[0])
                            | (i32::from(sample[1]) << 8)
                            | (i32::from(sample[2]) << 16);
                        let signed = if raw & 0x0080_0000 != 0 {
                            raw | !0x00ff_ffff
                        } else {
                            raw
                        };
                        signed as f32 / 8_388_608.0
                    }
                    (1, 32) => {
                        i32::from_le_bytes(sample.try_into().unwrap()) as f32 / 2_147_483_648.0
                    }
                    (3, 32) => f32::from_le_bytes(sample.try_into().unwrap()),
                    _ => {
                        return Err(format!(
                            "Unsupported WAV encoding {encoding} at {bits} bits in {}",
                            path.display()
                        ))
                    }
                };
                total += value;
            }
            Ok(total / channels as f32)
        })
        .collect::<Result<Vec<_>, String>>()?;

    if sample_rate == 16_000 {
        return Ok(mono);
    }
    if mono.is_empty() {
        return Ok(mono);
    }
    let ratio = sample_rate as f64 / 16_000.0;
    let output_len = (((mono.len() - 1) as f64 / ratio).floor() as usize) + 1;
    Ok((0..output_len)
        .map(|index| {
            let position = index as f64 * ratio;
            let left = (position.floor() as usize).min(mono.len() - 1);
            let right = (left + 1).min(mono.len() - 1);
            let fraction = (position - left as f64) as f32;
            mono[left] + (mono[right] - mono[left]) * fraction
        })
        .collect())
}

fn edit_distance<T: Eq>(left: &[T], right: &[T]) -> usize {
    let mut previous = (0..=right.len()).collect::<Vec<_>>();
    for (i, left_value) in left.iter().enumerate() {
        let mut current = vec![i + 1; right.len() + 1];
        for (j, right_value) in right.iter().enumerate() {
            current[j + 1] = (current[j] + 1)
                .min(previous[j + 1] + 1)
                .min(previous[j] + usize::from(left_value != right_value));
        }
        previous = current;
    }
    previous[right.len()]
}
