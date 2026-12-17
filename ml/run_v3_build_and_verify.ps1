$ErrorActionPreference = 'Continue'
$env:PYTHONWARNINGS = 'ignore'
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Py = 'C:\Users\Nithyananda\miniforge3\envs\kannada-ocr\python.exe'
Set-Location $RepoRoot

Write-Output '=== 1/4 Rebuilding 8-class dialect lexicon & weights ==='
& $Py ml\build_dialect_lexicon_v3.py; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Output '=== 2/4 Building eval-guarded v3 distill shards (non-YouTube) ==='
& $Py ml\prepare_v3_distill_shards.py; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Output '=== 3/4 Training 5-gram Kannada + Kanglish + Dialect ARPA LM ==='
& $Py ml\train_kannada_arpa_v3.py; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Output '=== 4/4 Running Rust workspace tests ==='
cargo test --workspace; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Output '=== V3 PREP & VERIFY COMPLETE ==='
