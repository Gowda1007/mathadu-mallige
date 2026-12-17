use mathadu_mallige_lib::asr::{AsrAssets, AsrMode, AsrRuntime};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Deserialize)]
struct InputClip {
    id: String,
    source: String,
    audio_path: PathBuf,
    #[serde(default)]
    reference: String,
    duration_sec: f64,
}

#[derive(Serialize)]
struct OutputClip {
    id: String,
    source: String,
    audio_path: String,
    reference: String,
    hypothesis: String,
    duration_sec: f64,
    inference_sec: f64,
    wer: Option<f64>,
    cer: Option<f64>,
}

fn main() -> Result<(), String> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.len() != 3 {
        return Err("Usage: preview_local_audio <onnx-model-dir> <clips.jsonl> <results.json>".into());
    }
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    let model_dir = absolute(&args[0]);
    let manifest = absolute(&args[1]);
    let output = absolute(&args[2]);
    let db_dir = root.join("ml/data");
    let assets = AsrAssets {
        model_dir: model_dir.clone(),
        lexicon_db: db_dir.join("kannada_32district_lexicon.db"),
        suite_db: db_dir.join("kannada_ai_suite.db"),
        dialect_lexicon: db_dir.join("dialect_lexicon_v3.json"),
    };
    if !assets.status().asr_ready {
        return Err(format!("Local model or lexicon resources are missing: {}", model_dir.display()));
    }
    let text = std::fs::read_to_string(&manifest)
        .map_err(|e| format!("Could not read {}: {e}", manifest.display()))?;
    let clips = text.lines().filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str::<InputClip>(line).map_err(|e| e.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let runtime = AsrRuntime::default();
    let mut results = Vec::with_capacity(clips.len());
    for (i, clip) in clips.into_iter().enumerate() {
        let audio_path = if clip.audio_path.is_absolute() { clip.audio_path.clone() }
            else { manifest.parent().unwrap_or(Path::new(".")).join(&clip.audio_path) };
        let samples = read_pcm16_mono_wav(&audio_path)?;
        let started = Instant::now();
        let hypothesis = runtime.transcribe(&assets, &samples, AsrMode::Unprompted)
            .map_err(|e| format!("Inference failed for {}: {e}", clip.id))?;
        let inference_sec = started.elapsed().as_secs_f64();
        let (wer, cer) = if clip.reference.trim().is_empty() {
            (None, None)
        } else {
            (Some(error_rate(&clip.reference, &hypothesis, false)),
             Some(error_rate(&clip.reference, &hypothesis, true)))
        };
        results.push(OutputClip {
            id: clip.id,
            source: clip.source,
            audio_path: audio_path.to_string_lossy().into_owned(),
            reference: clip.reference,
            hypothesis,
            duration_sec: clip.duration_sec,
            inference_sec,
            wer,
            cer,
        });
        eprintln!("Local ONNX inference: {}/{}", i + 1, results.capacity());
    }
    if let Some(parent) = output.parent() { std::fs::create_dir_all(parent).map_err(|e| e.to_string())?; }
    std::fs::write(&output, serde_json::to_vec_pretty(&results).map_err(|e| e.to_string())?)
        .map_err(|e| format!("Could not write {}: {e}", output.display()))?;
    println!("Inferred {} clips on the local ONNX runtime -> {}", results.len(), output.display());
    Ok(())
}

fn absolute(value: &str) -> PathBuf {
    let path = PathBuf::from(value);
    if path.is_absolute() { path } else { std::env::current_dir().unwrap_or_default().join(path) }
}

fn read_pcm16_mono_wav(path: &Path) -> Result<Vec<f32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("Could not read {}: {e}", path.display()))?;
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(format!("Expected RIFF/WAVE audio: {}", path.display()));
    }
    let (mut format, mut channels, mut rate, mut bits, mut data) = (None, 0u16, 0u32, 0u16, None);
    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let len = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let start = pos + 8;
        let end = start.checked_add(len).filter(|&e| e <= bytes.len())
            .ok_or_else(|| format!("Truncated WAV chunk: {}", path.display()))?;
        if &bytes[pos..pos + 4] == b"fmt " && len >= 16 {
            format = Some(u16::from_le_bytes(bytes[start..start + 2].try_into().unwrap()));
            channels = u16::from_le_bytes(bytes[start + 2..start + 4].try_into().unwrap());
            rate = u32::from_le_bytes(bytes[start + 4..start + 8].try_into().unwrap());
            bits = u16::from_le_bytes(bytes[start + 14..start + 16].try_into().unwrap());
        } else if &bytes[pos..pos + 4] == b"data" { data = Some(&bytes[start..end]); }
        pos = end + (len & 1);
    }
    if format != Some(1) || channels != 1 || rate != 16_000 || bits != 16 {
        return Err(format!("Expected 16 kHz mono PCM16 WAV (got {:?}, {channels}ch, {rate}Hz, {bits}-bit): {}", format, path.display()));
    }
    let data = data.ok_or_else(|| format!("WAV data chunk missing: {}", path.display()))?;
    Ok(data.as_chunks::<2>().0.iter().map(|&s| i16::from_le_bytes(s) as f32 / 32768.0).collect())
}

fn error_rate(reference: &str, hypothesis: &str, chars: bool) -> f64 {
    let left = if chars { reference.chars().map(|c| c.to_string()).collect::<Vec<_>>() }
        else { reference.split_whitespace().map(str::to_owned).collect() };
    let right = if chars { hypothesis.chars().map(|c| c.to_string()).collect::<Vec<_>>() }
        else { hypothesis.split_whitespace().map(str::to_owned).collect() };
    let mut previous = (0..=right.len()).collect::<Vec<_>>();
    for (i, a) in left.iter().enumerate() {
        let mut current = vec![i + 1; right.len() + 1];
        for (j, b) in right.iter().enumerate() {
            current[j + 1] = (current[j] + 1).min(previous[j + 1] + 1)
                .min(previous[j] + usize::from(a != b));
        }
        previous = current;
    }
    previous[right.len()] as f64 / left.len().max(1) as f64
}
