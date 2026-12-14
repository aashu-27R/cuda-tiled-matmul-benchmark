# CUDA Tiled Matrix Multiplication

A shared memory tiled matrix multiplication kernel in CUDA C++, with a naive
kernel for comparison, a CPU reference implementation, and correctness
checking before any timing number is trusted.

## What is in here

- `tiled_matmul_kernel.cu` has the tiled kernel, the naive untiled kernel,
  the CPU reference, and a standalone benchmark. Tiles are 32 by 32, each
  block loads tiles of A and B into shared memory, and boundary guards handle
  sizes that are not tile aligned.
- `cuda_gpu_benchmark.py` is a PyTorch harness that times the cuBLAS baseline
  at N = 512, 1024, 2048, and 4096.

The standalone program warms up, times 20 runs with CUDA events at N = 256,
512, and 1024, validates the GPU result against the CPU reference, and prints
average time, GFLOPS, and PASS or FAIL for each size.

## Run it

You need an NVIDIA GPU and the CUDA toolkit. A free Google Colab T4 runtime
works.

```bash
nvcc -O3 tiled_matmul_kernel.cu -o tiled_matmul
./tiled_matmul
```

For the cuBLAS baseline:

```bash
python cuda_gpu_benchmark.py
```

To profile the standalone kernel with Nsight Compute:

```bash
ncu --set full -o profile_output ./tiled_matmul
```

## Notes

Check the correctness result before using a timing number. A fast kernel that
returns the wrong matrix is not a result.

The Python harness currently times cuBLAS only. The custom kernel is timed by
the standalone CUDA program, so compare the two at the same size and on the
same GPU.
