$ErrorActionPreference = 'Continue'
$env:PYTHONWARNINGS = 'ignore'
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Py = 'C:\Users\Nithyananda\miniforge3\envs\kannada-ocr\python.exe'
Set-Location $RepoRoot

Write-Host '============================================================' -ForegroundColor Cyan
Write-Host ' Mathadu Mallige v3 - Resumable Zero-Credit Local Pipeline  ' -ForegroundColor Cyan
Write-Host '============================================================' -ForegroundColor Cyan

# Stage 1: English scan
$engProg = 'ml\data\asr_model_corpus_eval\english_progress.json'
$engDone = $false
if (Test-Path $engProg) {
    $j = Get-Content $engProg -Raw | ConvertFrom-Json
    if ($j.complete -eq $true) { $engDone = $true }
}
if ($engDone) {
    Write-Host '[1/6 SKIP] English scan already complete (52,483 clips).' -ForegroundColor Green
} else {
    Write-Host '[1/6 RUN] Running English-only gated scan...' -ForegroundColor Yellow
    & $Py ml\find_english_words_v3.py --device cuda --threshold 0.90
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# Stage 2: Zipformer 827-clip
$zipOut = 'ml\data\asr_model_corpus_eval\zipformer_827.json'
if (Test-Path $zipOut) {
    Write-Host '[2/6 SKIP] Zipformer 827-clip benchmark already complete.' -ForegroundColor Green
} else {
    Write-Host '[2/6 RUN] Running Zipformer 827-clip benchmark...' -ForegroundColor Yellow
    $Snap = Get-ChildItem "$env:USERPROFILE\.cache\huggingface\hub\models--SPRINGLab--k2\snapshots" -Directory | Select-Object -First 1
    & $Py ml\bench_zipformer_streaming.py --manifest ml\data\multi_accent_bench\multi_accent_manifest.jsonl --model "$($Snap.FullName)\kannada\jit_script_chunk_32_left_128.pt" --tokens "$($Snap.FullName)\kannada\tokens.txt" --out $zipOut --device cuda
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# Stage 3: IndicConformer 827-clip
$icOut = 'ml\data\asr_model_corpus_eval\indicconformer_827.json'
if (Test-Path $icOut) {
    Write-Host '[3/6 SKIP] IndicConformer 827-clip benchmark already complete.' -ForegroundColor Green
} else {
    Write-Host '[3/6 RUN] Running IndicConformer CTC+RNNT 827-clip benchmark...' -ForegroundColor Yellow
    & $Py ml\bench_v3_candidates.py --manifest ml\data\multi_accent_bench\multi_accent_manifest.jsonl --limit 0 --decoders ctc,rnnt --out $icOut
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# Stage 4: 8-class Lexicon & Distill Shards
$distInv = 'ml\data\v3_distill_shards\distill_inventory.json'
if (Test-Path $distInv) {
    Write-Host '[4/6 SKIP] 8-class v3_distill_shards already built.' -ForegroundColor Green
} else {
    Write-Host '[4/6 RUN] Building 8-class lexicon + v3_distill_shards...' -ForegroundColor Yellow
    & $Py ml\build_dialect_lexicon_v3.py; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $Py ml\prepare_v3_distill_shards.py; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# Stage 5: 5-gram ARPA LM
$arpaOut = 'ml\data\kenlm_v3\kannada_v3_5gram.arpa'
if (Test-Path $arpaOut) {
    Write-Host '[5/6 SKIP] 5-gram Kannada+Kanglish ARPA LM already built.' -ForegroundColor Green
} else {
    Write-Host '[5/6 RUN] Building 5-gram Kannada+Kanglish ARPA LM...' -ForegroundColor Yellow
    & $Py ml\train_kannada_arpa_v3.py; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# Stage 6: Rust workspace verification & 827-clip IndicConformer CTC int8 + ARPA benchmark
Write-Host '[6/7 RUN] Running cargo test --workspace...' -ForegroundColor Yellow
cargo test --workspace
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$rustBenchOut = 'ml\data\asr_model_corpus_eval\rust_indic_ctc_int8_827.json'
if (Test-Path $rustBenchOut) {
    Write-Host '[7/7 SKIP] Rust 827-clip IndicConformer CTC int8 + ARPA benchmark already complete.' -ForegroundColor Green
} else {
    Write-Host '[7/7 RUN] Running Rust 827-clip IndicConformer CTC int8 + 5-gram ARPA benchmark...' -ForegroundColor Yellow
    cargo run --manifest-path src-tauri\Cargo.toml --release --bin benchmark_multi_accent -- ml\data\indic_conformer_ctc_int8 ml\data\multi_accent_bench\multi_accent_manifest.jsonl unprompted | Tee-Object -FilePath $rustBenchOut
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host '=== ALL V3 LOCAL PIPELINE STAGES COMPLETE ===' -ForegroundColor Green
