$ErrorActionPreference = 'Continue'
$env:PYTHONWARNINGS = 'ignore'
$RepoRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = 'C:\Users\Nithyananda\miniforge3\envs\kannada-ocr\python.exe'
$OutputDir = Join-Path $RepoRoot 'ml\data\asr_model_corpus_eval'
$LogPath = Join-Path $OutputDir 'model_sweep.log'
$HfCache = Join-Path $env:USERPROFILE '.cache\huggingface\hub\models--SPRINGLab--k2\snapshots'

Set-Location $RepoRoot
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
$Snapshot = Get-ChildItem $HfCache -Directory | Select-Object -First 1
if (-not $Snapshot) { throw 'Cached SPRINGLab/k2 snapshot is missing.' }
$ZipModel = Join-Path $Snapshot.FullName 'kannada\jit_script_chunk_32_left_128.pt'
$ZipTokens = Join-Path $Snapshot.FullName 'kannada\tokens.txt'
if (-not (Test-Path -LiteralPath $ZipModel) -or -not (Test-Path -LiteralPath $ZipTokens)) { throw 'Zipformer model or tokens file is missing.' }

$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'

function Invoke-Stage([string]$Label, [string[]]$CommandArgs) {
    "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] START $Label" | Add-Content -LiteralPath $LogPath -Encoding UTF8
    & $PythonExe @CommandArgs *>> $LogPath
    $StageExit = $LASTEXITCODE
    "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] END $Label exit=$StageExit" | Add-Content -LiteralPath $LogPath -Encoding UTF8
    if ($StageExit -ne 0) { exit $StageExit }
}

Invoke-Stage 'English-only gated scan (clean non-YouTube; excludes rejected and held-out)' @(
    'ml\find_english_words_v3.py', '--device', 'cuda', '--threshold', '0.90'
)
Invoke-Stage 'SPRINGLab Zipformer streaming benchmark (827 held-out clips)' @(
    'ml\bench_zipformer_streaming.py', '--manifest', 'ml\data\multi_accent_bench\multi_accent_manifest.jsonl',
    '--model', $ZipModel, '--tokens', $ZipTokens, '--out', 'ml\data\asr_model_corpus_eval\zipformer_827.json', '--device', 'cuda'
)
Invoke-Stage 'IndicConformer CTC and RNNT benchmark (827 held-out clips)' @(
    'ml\bench_v3_candidates.py', '--manifest', 'ml\data\multi_accent_bench\multi_accent_manifest.jsonl',
    '--limit', '0', '--decoders', 'ctc,rnnt', '--out', 'ml\data\asr_model_corpus_eval\indicconformer_827.json'
)
"[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] SWEEP COMPLETE" | Add-Content -LiteralPath $LogPath -Encoding UTF8
