# CUDA Real-GPU Benchmark Package

This package upgrades your existing CPU-simulated CUDA kernel work into
something validated on real GPU hardware. Three files:

## Files

1. **`tiled_matmul_kernel.cu`** — the actual CUDA kernel source. Contains:
   - `tiledMatMulKernel`: your shared-memory tiled matmul (the kernel you
     already designed, now written to actually run on a GPU)
   - `naiveMatMulKernel`: an untiled baseline, for an on-GPU tiling-vs-no-tiling
     comparison (separate from the cuBLAS comparison)
   - A CPU reference implementation + correctness validation, so you check
     numerical correctness against a known-good result before trusting any
     timing number — same discipline as your original project, just now
     applied to real hardware output instead of CPU simulation

2. **`cuda_gpu_benchmark.py`** — Python harness for the cuBLAS comparison
   and mixed-precision (TF32) sweep, meant to run in a Colab notebook.

3. **This README.**

## How to run it (Google Colab, free tier)

1. Go to [colab.research.google.com](https://colab.research.google.com), new notebook
2. `Runtime > Change runtime type > T4 GPU`
3. Upload `tiled_matmul_kernel.cu` to the Colab file system (left sidebar > upload)
4. **First, run the standalone kernel** (simplest path to real numbers):
   ```
   !nvcc -O3 tiled_matmul_kernel.cu -o tiled_matmul
   !./tiled_matmul
   ```
   This prints real wall-clock time, GFLOPS, and a PASS/FAIL correctness
   check at N=256/512/1024, straight from actual GPU execution.

5. **Then run the cuBLAS comparison**: upload `cuda_gpu_benchmark.py`,
   run it as a notebook cell (or `!python cuda_gpu_benchmark.py`). This
   gives you the cuBLAS baseline numbers at each size.

6. **Profile with nsight** (in a separate Colab cell):
   ```
   !ncu --set full -o profile_output ./tiled_matmul
   ```
   Pulls real SM occupancy %, memory throughput, and achieved-vs-theoretical
   bandwidth — the numbers that turn "I wrote a tiled kernel" into "I
   measured 62% SM occupancy and closed X% of the gap to cuBLAS."

7. **Mixed precision**: the harness already has `torch.backends.cuda.matmul.allow_tf32 = True`.
   Run the cuBLAS sweep with this on and off to get a real accuracy/speed
   tradeoff number for FP32 vs TF32.

## What NOT to do

Don't report any number from this until you've seen the correctness
PASS/FAIL output. If validation fails on real hardware, that's useful
information too — it likely means a boundary-condition bug that the CPU
simulation didn't catch (a very real, very common gap between
simulated and hardware-validated code, and worth understanding if it
happens rather than just re-running until it passes).

## Once you have real numbers

Send them back and the resume project entry gets rewritten honestly —
something like:

> "Ran the tiled matmul kernel on an NVIDIA T4 GPU, measuring X ms /
> Y GFLOPS at N=1024, achieving Z% of cuBLAS's throughput at the same
> size. Profiled with Nsight Compute, finding W% SM occupancy, and
> closed the gap by [whatever the actual optimization ends up being]."

That's a fundamentally stronger, more specific bullet than what's there
now — but only once the numbers in it are real.
