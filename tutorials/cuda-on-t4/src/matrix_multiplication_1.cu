#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err));                                  \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

// KERNEL = the exact program (lesson plan) that EVERY SINGLE STUDENT (thread) runs.
// Every student executes this same function and computes one element C[row][col],
// using its own built-in 2D name tags (blockIdx, blockDim, threadIdx).
// A class is 16 by 16 students (256 students = 8 rows/warps).
// The class whiteboard (shared memory) stays blank: every factor is read
// straight from the district storeroom (A and B in GDDR6).
__global__ void matmul_naive(float *C, const float *A, const float *B, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f; // running total kept on this student's desk (register)
        // One storeroom read from A and one from B for every k.
        // Classmates need overlapping values, but this kernel has no whiteboard to share them.
        for (int k = 0; k < K; k++) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

static float cpu_ref_cell(const float *A, const float *B, int row, int col, int N, int K) {
    double sum = 0.0;
    for (int k = 0; k < K; k++) {
        sum += (double)A[row * K + k] * (double)B[k * N + col];
    }
    return (float)sum;
}

int main() {
    const int M = 1024, N = 1024, K = 1024;
    const size_t bytes_A = (size_t)M * K * sizeof(float);
    const size_t bytes_B = (size_t)K * N * sizeof(float);
    const size_t bytes_C = (size_t)M * N * sizeof(float);

    // Non-constant values so indexing or transpose bugs cannot hide behind uniform 1s.
    float *h_A = (float *)malloc(bytes_A);
    float *h_B = (float *)malloc(bytes_B);
    float *h_C = (float *)malloc(bytes_C);
    for (int r = 0; r < M; r++) {
        for (int k = 0; k < K; k++) {
            h_A[r * K + k] = (float)((r + k) % 7) * 0.25f;
        }
    }
    for (int k = 0; k < K; k++) {
        for (int c = 0; c < N; c++) {
            h_B[k * N + c] = (float)((k * 3 + c) % 5) * 0.5f;
        }
    }

    float *d_A = NULL, *d_B = NULL, *d_C = NULL;
    CUDA_CHECK(cudaMalloc(&d_A, bytes_A));
    CUDA_CHECK(cudaMalloc(&d_B, bytes_B));
    CUDA_CHECK(cudaMalloc(&d_C, bytes_C));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes_A, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes_B, cudaMemcpyHostToDevice));

    // 16x16 = 256 students per class (8 rows), 64x64 = 4,096 classes across the district.
    // On a T4 (1,024 students/school), 4 classes sit in each school at once.
    dim3 threadsPerBlock(16, 16);
    dim3 numBlocks((N + 15) / 16, (M + 15) / 16);

    // Warmup launch
    matmul_naive<<<numBlocks, threadsPerBlock>>>(d_C, d_A, d_B, M, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed launch
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    matmul_naive<<<numBlocks, threadsPerBlock>>>(d_C, d_A, d_B, M, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes_C, cudaMemcpyDeviceToHost));

    // Spot-check corners and interior points against CPU double-precision reference.
    const int checks[][2] = {{0, 0}, {0, N - 1}, {M - 1, 0}, {M - 1, N - 1}, {17, 42}, {511, 777}};
    int errors = 0;
    for (int i = 0; i < 6; i++) {
        int r = checks[i][0], c = checks[i][1];
        float expected = cpu_ref_cell(h_A, h_B, r, c, N, K);
        float got = h_C[r * N + c];
        if (fabsf(got - expected) > 1e-2f) {
            fprintf(stderr, "Mismatch at C[%d][%d]: got %.4f, expected %.4f\n", r, c, got, expected);
            errors++;
        }
    }

    double gflops = (2.0 * (double)M * (double)N * (double)K) / (ms * 1e6);
    printf("matmul_naive (%dx%dx%d)\n", M, K, N);
    printf("Time: %.3f ms | Throughput: %.1f GFLOPS | Spot-check errors: %d\n", ms, gflops, errors);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    free(h_A);
    free(h_B);
    free(h_C);
    return errors == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
