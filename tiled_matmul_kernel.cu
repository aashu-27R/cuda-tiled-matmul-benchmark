// tiled_matmul_kernel.cu
//
// Tiled matrix multiplication kernel using shared memory to reduce global
// memory bandwidth pressure. This is the real CUDA C++ kernel -- compile
// and run this on an actual GPU (e.g. Colab T4) to get real hardware
// numbers, replacing the CPU-simulated validation used previously.
//
// Compile standalone with:
//   nvcc -O3 tiled_matmul_kernel.cu -o tiled_matmul
//   ./tiled_matmul
//
// Or load from Python via torch.utils.cpp_extension.load() -- see
// cuda_gpu_benchmark.py for that path.

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

#define TILE_WIDTH 32

// ---------------------------------------------------------------------
// Tiled matmul kernel: C = A * B, all matrices N x N, row-major.
// Each thread block loads a TILE_WIDTH x TILE_WIDTH tile of A and B into
// shared memory, computes partial products, and accumulates across tiles
// along the K dimension. This is the standard shared-memory tiling
// pattern that reduces redundant global memory reads.
// ---------------------------------------------------------------------
__global__ void tiledMatMulKernel(const float* A, const float* B, float* C, int N) {
    __shared__ float As[TILE_WIDTH][TILE_WIDTH];
    __shared__ float Bs[TILE_WIDTH][TILE_WIDTH];

    int row = blockIdx.y * TILE_WIDTH + threadIdx.y;
    int col = blockIdx.x * TILE_WIDTH + threadIdx.x;

    float sum = 0.0f;
    int numTiles = (N + TILE_WIDTH - 1) / TILE_WIDTH;

    for (int t = 0; t < numTiles; ++t) {
        int aCol = t * TILE_WIDTH + threadIdx.x;
        int bRow = t * TILE_WIDTH + threadIdx.y;

        // Guard against non-tile-aligned dimensions (boundary case)
        As[threadIdx.y][threadIdx.x] = (row < N && aCol < N) ? A[row * N + aCol] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (bRow < N && col < N) ? B[bRow * N + col] : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE_WIDTH; ++k) {
            sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < N && col < N) {
        C[row * N + col] = sum;
    }
}

// ---------------------------------------------------------------------
// Naive baseline kernel (no tiling, no shared memory) for on-GPU
// comparison -- shows what shared-memory tiling actually buys you,
// isolated from the cuBLAS comparison in the Python harness.
// ---------------------------------------------------------------------
__global__ void naiveMatMulKernel(const float* A, const float* B, float* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; ++k) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

// ---------------------------------------------------------------------
// CPU reference implementation, used to validate numerical correctness
// of the GPU result before trusting any timing number.
// ---------------------------------------------------------------------
void cpuMatMul(const float* A, const float* B, float* C, int N) {
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < N; ++k) {
                sum += A[i * N + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

bool validateResult(const float* gpuResult, const float* cpuResult, int N, float tol = 1e-2f) {
    for (int i = 0; i < N * N; ++i) {
        if (fabs(gpuResult[i] - cpuResult[i]) > tol) {
            printf("Mismatch at index %d: GPU=%f CPU=%f\n", i, gpuResult[i], cpuResult[i]);
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------
// Main: allocate, run tiled kernel on GPU, validate against CPU
// reference, and print real wall-clock timing.
// Run at multiple sizes to build the same size-sweep table used in the
// Python cuBLAS comparison harness.
// ---------------------------------------------------------------------
int main() {
    int sizes[] = {256, 512, 1024};  // start small; validate before going to 2048/4096
    int numSizes = sizeof(sizes) / sizeof(sizes[0]);

    for (int s = 0; s < numSizes; ++s) {
        int N = sizes[s];
        size_t bytes = N * N * sizeof(float);

        float *h_A = (float*)malloc(bytes);
        float *h_B = (float*)malloc(bytes);
        float *h_C_gpu = (float*)malloc(bytes);
        float *h_C_cpu = (float*)malloc(bytes);

        srand(42);
        for (int i = 0; i < N * N; ++i) {
            h_A[i] = (float)(rand() % 100) / 100.0f;
            h_B[i] = (float)(rand() % 100) / 100.0f;
        }

        float *d_A, *d_B, *d_C;
        cudaMalloc(&d_A, bytes);
        cudaMalloc(&d_B, bytes);
        cudaMalloc(&d_C, bytes);
        cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice);

        dim3 blockDim(TILE_WIDTH, TILE_WIDTH);
        dim3 gridDim((N + TILE_WIDTH - 1) / TILE_WIDTH, (N + TILE_WIDTH - 1) / TILE_WIDTH);

        // Warmup
        tiledMatMulKernel<<<gridDim, blockDim>>>(d_A, d_B, d_C, N);
        cudaDeviceSynchronize();

        // Timed run (real wall-clock GPU time via CUDA events)
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        cudaEventRecord(start);
        for (int iter = 0; iter < 20; ++iter) {
            tiledMatMulKernel<<<gridDim, blockDim>>>(d_A, d_B, d_C, N);
        }
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float ms = 0;
        cudaEventElapsedTime(&ms, start, stop);
        float avgMs = ms / 20.0f;

        cudaMemcpy(h_C_gpu, d_C, bytes, cudaMemcpyDeviceToHost);

        // Validate against CPU reference before trusting the timing
        cpuMatMul(h_A, h_B, h_C_cpu, N);
        bool correct = validateResult(h_C_gpu, h_C_cpu, N);

        double flops = 2.0 * N * N * N;
        double gflops = (flops / (avgMs / 1000.0)) / 1e9;

        printf("N=%d | avg time: %.3f ms | %.2f GFLOPS | correctness: %s\n",
               N, avgMs, gflops, correct ? "PASS" : "FAIL");

        cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
        free(h_A); free(h_B); free(h_C_gpu); free(h_C_cpu);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }

    return 0;
}
