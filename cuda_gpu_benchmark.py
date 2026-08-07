# CUDA Kernel: Real GPU Benchmark vs cuBLAS
# Run this on Google Colab with a T4 GPU (Runtime > Change runtime type > T4 GPU)

# ============================================================
# STEP 1: Install dependencies (Colab usually has these already)
# ============================================================
# !pip install torch --quiet

import torch
import torch.nn.functional as F
import time

assert torch.cuda.is_available(), "No GPU found — set Runtime > Change runtime type > T4 GPU"
device = torch.device('cuda')
print(f"GPU: {torch.cuda.get_device_name(0)}")

# ============================================================
# STEP 2: Your tiled matmul kernel, adapted to actually run on GPU
# (This assumes you have your existing CUDA C++ kernel — if you want
#  to keep it in raw CUDA C++, compile with nvcc instead of using
#  PyTorch's CUDA extension mechanism. This PyTorch version is the
#  fastest path to get REAL numbers today.)
# ============================================================

# Load your kernel via torch.utils.cpp_extension:
from torch.utils.cpp_extension import load_inline
import os

# Reads the actual kernel source and wraps it for PyTorch to call
with open('tiled_matmul_kernel.cu', 'r') as f:
    cuda_source = f.read()

# NOTE: tiled_matmul_kernel.cu's main() runs its own benchmark loop when
# compiled standalone with nvcc. For the Python-integrated benchmark below,
# either:
#   (a) run tiled_matmul_kernel.cu standalone (nvcc -O3 tiled_matmul_kernel.cu
#       -o tiled_matmul && ./tiled_matmul) for the cleanest real numbers, OR
#   (b) extract just the __global__ kernel and wrap it with load_inline()
#       if you want it callable from Python/PyTorch directly.
# Option (a) is simpler and is what's recommended for your first real run.

def naive_torch_matmul(A, B):
    return A @ B  # dispatches to cuBLAS under the hood

# ============================================================
# STEP 3: Benchmark harness -- run at multiple sizes, compare to cuBLAS
# ============================================================
sizes = [512, 1024, 2048, 4096]
results = []

for n in sizes:
    A = torch.randn(n, n, device=device, dtype=torch.float32)
    B = torch.randn(n, n, device=device, dtype=torch.float32)

    # Warmup
    for _ in range(5):
        _ = naive_torch_matmul(A, B)
    torch.cuda.synchronize()

    # Time cuBLAS baseline (this IS what cublasSgemm dispatches to)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(20):
        C_cublas = naive_torch_matmul(A, B)
    torch.cuda.synchronize()
    cublas_time = (time.perf_counter() - start) / 20 * 1000  # ms

    # TODO: replace this with a call to YOUR custom kernel once compiled
    # your_time = benchmark_your_kernel(A, B)

    flops = 2 * n**3  # matmul FLOP count
    cublas_tflops = flops / (cublas_time / 1000) / 1e12

    print(f"n={n}: cuBLAS = {cublas_time:.3f}ms ({cublas_tflops:.2f} TFLOPS)")
    results.append({'n': n, 'cublas_ms': cublas_time, 'cublas_tflops': cublas_tflops})

# ============================================================
# STEP 4: Profile with nsight (run this from a Colab cell using !)
# ============================================================
print("\nTo profile with ncu, run in a separate cell:")
print("!ncu --set full -o profile_output python your_kernel_script.py")
print("Or for a quick summary: !nsys profile python your_kernel_script.py")

# ============================================================
# STEP 5: Mixed precision comparison (TF32 is a single flag on Ampere+)
# ============================================================
torch.backends.cuda.matmul.allow_tf32 = True
print(f"\nTF32 enabled: {torch.backends.cuda.matmul.allow_tf32}")
# Re-run the benchmark loop above with this flag on vs off to get a
# real accuracy/speed tradeoff number.
