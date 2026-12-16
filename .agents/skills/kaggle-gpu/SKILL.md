---
name: kaggle-gpu
description: Kaggle 2x-T4 GPU kernel push, Python 3.13 dependency hygiene, DDP/NCCL guards, and 20 GB disk / 30h quota management.
---

# Kaggle 2x-T4 GPU Skill

## Pre-Launch Checks
1. **Env & Conflicts:** Kaggle's Python 3.13 image preinstalls `diffusers>=0.42` (requires `huggingface-hub>=1.32`). When pinning `transformers==4.57.6` + `optimum[onnxruntime]`, run `pip uninstall -y -q diffusers` first and run a subprocess import probe (including `optimum.onnxruntime`) before launching GPUs.
2. **Disk Limit (20 GB `/kaggle/working`):** Never cache large datasets (>10 GB) in `/kaggle/working`. Stream 1 Parquet shard at a time into `/tmp/shard_r{local_rank}` with `ParquetFile.iter_batches()` and unlink immediately after reading.
3. **2x-T4 DDP:** Launch via `torchrun --nproc_per_node=2` (guard with `LOCAL_RANK`), use `fp16=True`, `gradient_checkpointing=True`, `ddp_find_unused_parameters=False`, and `dist.barrier()` around rank-0 downloads.
4. **Time & Checkpoints:** Cap training at `10h 30m` (`MAX_KAGGLE_SECONDS=37800`) to leave 90m for eval + ONNX export + HF upload (`HF_TOKEN_II` / `HF_TOKEN`). Always verify `kernels_status` reaches `RUNNING`.
