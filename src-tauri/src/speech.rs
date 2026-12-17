use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Supported audio/speech model extensions discovered in the local models folder.
const MODEL_EXTENSIONS: &[&str] = &["onnx", "bin", "gguf", "ggml"];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct SpeechEngineStatus {
    pub asr_ready: bool,
    pub asr_engine: String,
    pub tts_ready: bool,
    pub tts_engine: String,
    pub models_dir: String,
    pub detected_models: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct OnnxModelInfo {
    pub file_name: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
}

/// Loads an ONNX model via `ort` and returns its input/output tensor names.
#[allow(dead_code)]
pub fn inspect_onnx_model(path: &std::path::Path) -> Result<OnnxModelInfo, String> {
    let env = ort::init()
        .build()
        .map_err(|e| format!("Failed to initialize ONNX Runtime: {e}"))?;
    let session = ort::session::Session::builder(&env)
        .map_err(|e| format!("Failed to create ONNX session builder: {e}"))?
        .commit_from_file(path)
        .map_err(|e| format!("Failed to load ONNX model {}: {e}", path.display()))?;

    let inputs = session
        .inputs()
        .iter()
        .map(|i| i.name().to_string())
        .collect();
    let outputs = session
        .outputs()
        .iter()
        .map(|o| o.name().to_string())
        .collect();
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("model.onnx")
        .to_string();

    Ok(OnnxModelInfo {
        file_name,
        inputs,
        outputs,
    })
}

/// Lightweight RMS speech-activity gate before passing audio frames into ASR/VAD ONNX models.
#[allow(dead_code)]
pub fn vad_energy_active(samples: &[f32], threshold: f32) -> bool {
    compute_rms_f32(samples) >= threshold
}

/// Trait hook for local Kannada ASR engines (e.g. FastConformer-CTC / ONNX / Whisper).
#[allow(dead_code)]
pub trait LocalAsrEngine: Send + Sync {
    fn engine_name(&self) -> &'static str;
    fn transcribe_pcm16(&self, samples_16khz: &[i16]) -> Result<String, String>;
}

/// Trait hook for local Kannada TTS engines (e.g. VITS / Piper / Kokoro).
#[allow(dead_code)]
pub trait LocalTtsEngine: Send + Sync {
    fn engine_name(&self) -> &'static str;
    fn synthesize_pcm16(&self, text: &str) -> Result<Vec<i16>, String>;
}

/// Returns `%LOCALAPPDATA%\com.mathadumallige.desktop\models` (or platform data dir fallback).
pub fn models_directory() -> PathBuf {
    #[cfg(target_os = "windows")]
    let base = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);

    #[cfg(not(target_os = "windows"))]
    let base = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
        .unwrap_or_else(std::env::temp_dir);

    base.join("com.mathadumallige.desktop").join("models")
}

/// Scans `dir` for local speech model files (`.onnx`, `.bin`, `.gguf`, `.ggml`).
pub fn scan_models_in_dir(dir: &std::path::Path) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };

    let mut found: Vec<String> = entries
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            if !path.is_file() {
                return None;
            }
            let ext = path.extension()?.to_str()?.to_ascii_lowercase();
            if MODEL_EXTENSIONS.contains(&ext.as_str()) {
                path.file_name()?.to_str().map(ToString::to_string)
            } else {
                None
            }
        })
        .collect();
    found.sort();
    found
}

/// Scans the default local models directory.
#[allow(dead_code)]
pub fn scan_local_models() -> Vec<String> {
    scan_models_in_dir(&models_directory())
}

pub fn current_speech_status() -> SpeechEngineStatus {
    let dir = models_directory();
    let detected = scan_models_in_dir(&dir);

    let asr_model = detected
        .iter()
        .find(|name| {
            let lower = name.to_ascii_lowercase();
            lower.contains("asr") || lower.contains("conformer") || lower.contains("whisper")
        })
        .cloned();

    let tts_model = detected
        .iter()
        .find(|name| {
            let lower = name.to_ascii_lowercase();
            lower.contains("tts") || lower.contains("vits") || lower.contains("piper")
        })
        .cloned();

    SpeechEngineStatus {
        asr_ready: asr_model.is_some(),
        asr_engine: asr_model
            .map(|m| format!("local-model:{m}"))
            .unwrap_or_else(|| "pending-local-asr".to_string()),
        tts_ready: tts_model.is_some(),
        tts_engine: tts_model
            .map(|m| format!("local-model:{m}"))
            .unwrap_or_else(|| "pending-local-tts".to_string()),
        models_dir: dir.to_string_lossy().into_owned(),
        detected_models: detected,
    }
}

/// Computes normalized RMS [0.0, 1.0] for f32 PCM samples.
pub fn compute_rms_f32(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    let rms = (sum_sq / samples.len() as f64).sqrt() as f32;
    rms.clamp(0.0, 1.0)
}

/// Computes normalized RMS [0.0, 1.0] for i16 PCM samples.
#[allow(dead_code)]
pub fn compute_rms_i16(samples: &[i16]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples
        .iter()
        .map(|&s| {
            let norm = f64::from(s) / f64::from(i16::MAX);
            norm * norm
        })
        .sum();
    let rms = (sum_sq / samples.len() as f64).sqrt() as f32;
    rms.clamp(0.0, 1.0)
}

/// Returns the native OS default input device. The WebView's media-device list is
/// not a reliable source for a Tauri app that captures through CPAL.
pub fn default_input_device_name() -> Option<String> {
    let host = cpal::default_host();
    host.default_input_device()
        .or_else(|| {
            host.input_devices()
                .ok()
                .and_then(|mut devices| devices.next())
        })
        .map(|device| {
            device
                .name()
                .unwrap_or_else(|_| "System default microphone".to_owned())
        })
        .filter(|name| !name.trim().is_empty())
}

/// Manages native OS microphone capture via `cpal` on a dedicated background thread.
#[derive(Clone, Default)]
pub struct NativeMicState {
    active: Arc<AtomicBool>,
    start_lock: Arc<Mutex<()>>,
    stop_signal: Arc<Mutex<Option<Arc<AtomicBool>>>>,
    worker: Arc<Mutex<Option<JoinHandle<()>>>>,
    recording: Arc<Mutex<Vec<f32>>>,
}

impl NativeMicState {
    #[allow(dead_code)]
    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }

    /// Starts native `cpal` audio capture and invokes `on_level` (~15 Hz) with normalized RMS.
    pub fn start<F>(&self, on_level: F) -> Result<String, String>
    where
        F: Fn(f32) + Send + Sync + 'static,
    {
        let _guard = self
            .start_lock
            .lock()
            .map_err(|_| "Mic start lock poisoned".to_string())?;
        self.stop();

        let stop = Arc::new(AtomicBool::new(false));
        let stop_thread = Arc::clone(&stop);
        let active_flag = Arc::clone(&self.active);
        let recording = Arc::clone(&self.recording);
        if let Ok(mut samples) = recording.lock() {
            samples.clear();
        }
        let (tx, rx) = mpsc::sync_channel::<Result<String, String>>(1);

        let handle = std::thread::Builder::new()
            .name("mallige-cpal-mic".to_string())
            .spawn(move || {
                let host = cpal::default_host();
                let Some(device) = host.default_input_device().or_else(|| {
                    host.input_devices()
                        .ok()
                        .and_then(|mut devices| devices.next())
                }) else {
                    let _ = tx.send(Err("No default microphone input device found".to_string()));
                    return;
                };
                let device_name = device
                    .name()
                    .unwrap_or_else(|_| "Default Microphone".to_string());

                let config = match device.default_input_config() {
                    Ok(cfg) => cfg,
                    Err(e) => {
                        let _ = tx.send(Err(format!("Failed to query mic config: {e}")));
                        return;
                    }
                };

                let last_emit = Arc::new(Mutex::new(Instant::now()));
                let emit_interval = Duration::from_millis(66);
                let on_level = Arc::new(on_level);
                let sample_rate = config.sample_rate().0;
                let channels = usize::from(config.channels()).max(1);
                let err_fn = |err| {
                    eprintln!("cpal input stream error: {err}");
                };

                let stream_res = match config.sample_format() {
                    cpal::SampleFormat::F32 => {
                        let last = Arc::clone(&last_emit);
                        let cb = Arc::clone(&on_level);
                        let capture = Arc::clone(&recording);
                        let mut phase = ResamplePhase::default();
                        device.build_input_stream(
                            &config.into(),
                            move |data: &[f32], _| {
                                let mono = downmix_f32(data, channels);
                                append_resampled(&capture, &mono, sample_rate, &mut phase);
                                if let Ok(mut guard) = last.lock() {
                                    if guard.elapsed() >= emit_interval {
                                        *guard = Instant::now();
                                        cb(compute_rms_f32(&mono));
                                    }
                                }
                            },
                            err_fn,
                            None,
                        )
                    }
                    cpal::SampleFormat::I16 => {
                        let last = Arc::clone(&last_emit);
                        let cb = Arc::clone(&on_level);
                        let capture = Arc::clone(&recording);
                        let mut phase = ResamplePhase::default();
                        device.build_input_stream(
                            &config.into(),
                            move |data: &[i16], _| {
                                let mono = downmix_i16(data, channels);
                                append_resampled(&capture, &mono, sample_rate, &mut phase);
                                if let Ok(mut guard) = last.lock() {
                                    if guard.elapsed() >= emit_interval {
                                        *guard = Instant::now();
                                        cb(compute_rms_f32(&mono));
                                    }
                                }
                            },
                            err_fn,
                            None,
                        )
                    }
                    cpal::SampleFormat::U16 => {
                        let last = Arc::clone(&last_emit);
                        let cb = Arc::clone(&on_level);
                        let capture = Arc::clone(&recording);
                        let mut phase = ResamplePhase::default();
                        device.build_input_stream(
                            &config.into(),
                            move |data: &[u16], _| {
                                let mono = downmix_u16(data, channels);
                                append_resampled(&capture, &mono, sample_rate, &mut phase);
                                if let Ok(mut guard) = last.lock() {
                                    if guard.elapsed() >= emit_interval {
                                        *guard = Instant::now();
                                        cb(compute_rms_f32(&mono));
                                    }
                                }
                            },
                            err_fn,
                            None,
                        )
                    }
                    other => {
                        let _ = tx.send(Err(format!("Unsupported mic sample format: {other:?}")));
                        return;
                    }
                };

                let stream = match stream_res {
                    Ok(s) => s,
                    Err(e) => {
                        let _ = tx.send(Err(format!("Failed to open mic stream: {e}")));
                        return;
                    }
                };

                if let Err(e) = stream.play() {
                    let _ = tx.send(Err(format!("Failed to start mic stream: {e}")));
                    return;
                }

                active_flag.store(true, Ordering::Relaxed);
                let _ = tx.send(Ok(device_name));

                while !stop_thread.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(40));
                }

                drop(stream);
                active_flag.store(false, Ordering::Relaxed);
            })
            .map_err(|e| format!("Failed to spawn mic thread: {e}"))?;

        let init_result = match rx.recv_timeout(Duration::from_secs(3)) {
            Ok(res) => res,
            Err(_) => {
                stop.store(true, Ordering::Relaxed);
                let _ = handle.join();
                return Err("Timed out initializing native microphone".to_string());
            }
        };

        match init_result {
            Ok(device_name) => {
                if let Ok(mut sig) = self.stop_signal.lock() {
                    *sig = Some(stop);
                }
                if let Ok(mut worker) = self.worker.lock() {
                    *worker = Some(handle);
                }
                Ok(device_name)
            }
            Err(err) => {
                stop.store(true, Ordering::Relaxed);
                let _ = handle.join();
                Err(err)
            }
        }
    }

    pub fn stop(&self) {
        if let Ok(mut sig) = self.stop_signal.lock() {
            if let Some(flag) = sig.take() {
                flag.store(true, Ordering::Relaxed);
            }
        }
        if let Ok(mut worker) = self.worker.lock() {
            if let Some(handle) = worker.take() {
                let _ = handle.join();
            }
        }
        self.active.store(false, Ordering::Relaxed);
    }

    pub fn stop_and_take_recording(&self) -> Vec<f32> {
        self.stop();
        self.recording
            .lock()
            .map(|mut samples| std::mem::take(&mut *samples))
            .unwrap_or_default()
    }

    /// Drains buffered 16 kHz samples for live streaming when a speech pause is detected
    /// or `max_samples` is reached.
    pub fn take_chunk_if_ready(
        &self,
        min_samples: usize,
        max_samples: usize,
        pause_rms: f32,
    ) -> Option<Vec<f32>> {
        let mut buffer = self.recording.lock().ok()?;
        let len = buffer.len();
        if len >= max_samples {
            return Some(std::mem::take(&mut *buffer));
        }
        if len >= min_samples {
            let tail_start = len.saturating_sub(4_000);
            if compute_rms_f32(&buffer[tail_start..]) < pause_rms {
                return Some(std::mem::take(&mut *buffer));
            }
        }
        None
    }
}

fn downmix_f32(samples: &[f32], channels: usize) -> Vec<f32> {
    samples
        .chunks_exact(channels)
        .map(|frame| frame[0].clamp(-1.0, 1.0))
        .collect()
}

fn downmix_i16(samples: &[i16], channels: usize) -> Vec<f32> {
    samples
        .chunks_exact(channels)
        .map(|frame| f32::from(frame[0]) / 32768.0)
        .collect()
}

fn downmix_u16(samples: &[u16], channels: usize) -> Vec<f32> {
    samples
        .chunks_exact(channels)
        .map(|frame| (f32::from(frame[0]) - 32768.0) / 32768.0)
        .collect()
}

#[derive(Default)]
struct ResamplePhase {
    pos: f64,
    prev_tail: Option<f32>,
}

fn append_resampled(
    recording: &Arc<Mutex<Vec<f32>>>,
    samples: &[f32],
    source_rate: u32,
    phase: &mut ResamplePhase,
) {
    const MAX_SAMPLES: usize = 16_000 * 30;
    if samples.is_empty() || source_rate == 0 {
        return;
    }
    let ratio = source_rate as f64 / 16_000.0;
    let has_prev = phase.prev_tail.is_some();
    let offset = usize::from(has_prev);
    let total_len = samples.len() + offset;
    let sample_at = |idx: usize| -> f32 {
        if has_prev && idx == 0 {
            phase.prev_tail.unwrap_or(0.0)
        } else {
            samples[idx - offset]
        }
    };

    let mut pos = phase.pos + offset as f64;
    let mut resampled = Vec::with_capacity(((samples.len() as f64 / ratio) as usize) + 2);
    while (pos.floor() as usize + 1) < total_len {
        let left = pos.floor() as usize;
        let frac = (pos - left as f64) as f32;
        let s0 = sample_at(left);
        let s1 = sample_at(left + 1);
        resampled.push(s0 + (s1 - s0) * frac);
        pos += ratio;
    }
    phase.pos = pos - total_len as f64;
    phase.prev_tail = samples.last().copied();

    if let Ok(mut buffer) = recording.lock() {
        let remaining = MAX_SAMPLES.saturating_sub(buffer.len());
        buffer.extend(resampled.into_iter().take(remaining));
    }
}

impl Drop for NativeMicState {
    fn drop(&mut self) {
        if Arc::strong_count(&self.active) <= 1 {
            self.stop();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_calculations_stay_normalized() {
        assert_eq!(compute_rms_f32(&[]), 0.0);
        assert!((compute_rms_f32(&[0.5, -0.5]) - 0.5).abs() < 1e-5);
        assert_eq!(compute_rms_f32(&[2.0, -2.0]), 1.0);
        assert_eq!(compute_rms_i16(&[]), 0.0);
        assert!(compute_rms_i16(&[i16::MAX, -i16::MAX]) > 0.99);
    }

    #[test]
    fn scan_models_filters_supported_extensions() {
        let dir = std::env::temp_dir().join("mallige_speech_scan_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp test dir");
        std::fs::write(dir.join("kannada-asr.onnx"), b"stub").unwrap();
        std::fs::write(dir.join("notes.txt"), b"ignore").unwrap();
        std::fs::write(dir.join("piper-tts.bin"), b"stub").unwrap();

        let found = scan_models_in_dir(&dir);
        assert_eq!(
            found,
            vec!["kannada-asr.onnx".to_string(), "piper-tts.bin".to_string()]
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
