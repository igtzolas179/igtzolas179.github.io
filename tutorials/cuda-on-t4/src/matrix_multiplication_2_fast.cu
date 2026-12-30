#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define TILE_SIZE 16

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
// Every student runs this same function to compute one element C[row][col],
// using its own built-in 2D name tags (blockIdx, blockDim, threadIdx).
// This class keeps two 16x16 tiles on its whiteboard (shared memory).
// Every student in the class can read the board; other classes cannot.
//
// Experiment from Lesson 2: compile with -DSKIP_SYNC_B to omit the second
// __syncthreads() and reproduce a real shared-memory race condition.
__global__ void matmul_tiled(float *C, const float *A, const float *B, int M, int N, int K) {
    __shared__ float a_tile[TILE_SIZE][TILE_SIZE];
    __shared__ float b_tile[TILE_SIZE][TILE_SIZE];

    int tx = threadIdx.x, ty = threadIdx.y; // this student's seat in the 16x16 class
    int row = blockIdx.y * TILE_SIZE + ty;
    int col = blockIdx.x * TILE_SIZE + tx;
    float sum = 0.0f; // running total kept on this student's desk (register)

    // Walk across K in strips of TILE_SIZE. Each strip cuts storeroom reads by 16x.
    int phases = (K + TILE_SIZE - 1) / TILE_SIZE;
    for (int phase = 0; phase < phases; phase++) {
        // Each student carries one A value and one B value from the storeroom to the whiteboard.
        a_tile[ty][tx] = (row < M && phase * TILE_SIZE + tx < K)
            ? A[row * K + phase * TILE_SIZE + tx] : 0.0f;
        b_tile[ty][tx] = (phase * TILE_SIZE + ty < K && col < N)
            ? B[(phase * TILE_SIZE + ty) * N + col] : 0.0f;

        // Sync a: wait until every row (warp) finishes writing this strip to the whiteboard.
        __syncthreads();

        // Multiply straight from the whiteboard — zero storeroom trips inside this loop.
        for (int i = 0; i < TILE_SIZE; i++) {
            sum += a_tile[ty][i] * b_tile[i][tx];
        }

#ifndef SKIP_SYNC_B
        // Sync b: wait until every row finishes reading before the next strip overwrites the board.
        __syncthreads();
#endif
    }

    if (row < M && col < N) {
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

    dim3 threadsPerBlock(TILE_SIZE, TILE_SIZE);
    dim3 numBlocks((N + TILE_SIZE - 1) / TILE_SIZE, (M + TILE_SIZE - 1) / TILE_SIZE);

    // Warmup launch
    matmul_tiled<<<numBlocks, threadsPerBlock>>>(d_C, d_A, d_B, M, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed launch
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    matmul_tiled<<<numBlocks, threadsPerBlock>>>(d_C, d_A, d_B, M, N, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes_C, cudaMemcpyDeviceToHost));

    // Check 64 spread-out cells (especially helpful to catch race errors when -DSKIP_SYNC_B is used).
    int errors = 0;
    for (int r = 0; r < M; r += 128) {
        for (int c = 0; c < N; c += 128) {
            float expected = cpu_ref_cell(h_A, h_B, r, c, N, K);
            float got = h_C[r * N + c];
            if (fabsf(got - expected) > 1e-2f) {
                if (errors < 5) {
                    fprintf(stderr, "Mismatch at C[%d][%d]: got %.4f, expected %.4f\n",
                            r, c, got, expected);
                }
                errors++;
            }
        }
    }

    double gflops = (2.0 * (double)M * (double)N * (double)K) / (ms * 1e6);
#ifdef SKIP_SYNC_B
    printf("matmul_tiled [SKIP_SYNC_B ENABLED] (%dx%dx%d)\n", M, K, N);
#else
    printf("matmul_tiled (%dx%dx%d, TILE_SIZE=%d)\n", M, K, N, TILE_SIZE);
#endif
    printf("Time: %.3f ms | Throughput: %.1f GFLOPS | Checked 64 cells, errors: %d\n",
           ms, gflops, errors);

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
