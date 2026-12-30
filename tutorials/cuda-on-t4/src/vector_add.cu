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
// All 1,000,192 students execute this same function in parallel (SPMD: Single Program, Multiple Data);
// the only difference between students is their built-in name tags (blockIdx, blockDim, threadIdx).
// The class whiteboard (shared memory) is unused; a, b, and c live in the storeroom (GDDR6).
__global__ void addKernel(int *c, const int *a, const int *b, int size) {
    // Built-in CUDA variables: blockIdx.x = class ID, blockDim.x = class size, threadIdx.x = student ID.
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // The last class may be short: students past the end of the lists sit out.
    if (i < size) {
        c[i] = a[i] + b[i];
    }
}

int main(int argc, char **argv) {
    // Optional CLI argument to experiment with class size (e.g. 32, 64, 128, 256, 512, 1024).
    int threadsPerBlock = (argc > 1) ? atoi(argv[1]) : 256;
    if (threadsPerBlock <= 0 || threadsPerBlock > 1024) {
        fprintf(stderr, "threadsPerBlock must be in 1..1024 (got %d)\n", threadsPerBlock);
        return EXIT_FAILURE;
    }

    const int size = 1000000;
    const size_t bytes = (size_t)size * sizeof(int);

    // 1. The lists start in CPU memory: a[i] = i, b[i] = 2 * i.
    int *h_a = (int *)malloc(bytes);
    int *h_b = (int *)malloc(bytes);
    int *h_c = (int *)malloc(bytes);
    for (int i = 0; i < size; i++) {
        h_a[i] = i;
        h_b[i] = i * 2;
    }

    // 2. Reserve space in the district storeroom (GDDR6) and copy a and b across PCIe.
    int *dev_a = NULL, *dev_b = NULL, *dev_c = NULL;
    CUDA_CHECK(cudaMalloc(&dev_a, bytes));
    CUDA_CHECK(cudaMalloc(&dev_b, bytes));
    CUDA_CHECK(cudaMalloc(&dev_c, bytes));
    CUDA_CHECK(cudaMemcpy(dev_a, h_a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dev_b, h_b, bytes, cudaMemcpyHostToDevice));

    // 3. Launch enough classes (blocks) to cover all 1,000,000 elements.
    // On a Tesla T4 (40 schools, 4 teacher rooms = 1,024 students max, 16 class slots in metadata):
    //   threadsPerBlock = 256 -> 4 classes/school (100% occupancy), 3,907 classes total.
    //   threadsPerBlock = 32  -> 16 classes/school (50% occupancy, hits 16-class metadata ceiling).
    int blocksPerGrid = (size + threadsPerBlock - 1) / threadsPerBlock;

    // Warmup launch
    addKernel<<<blocksPerGrid, threadsPerBlock>>>(dev_c, dev_a, dev_b, size);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed launch
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    addKernel<<<blocksPerGrid, threadsPerBlock>>>(dev_c, dev_a, dev_b, size);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    // 4. Bring results home and verify every element.
    CUDA_CHECK(cudaMemcpy(h_c, dev_c, bytes, cudaMemcpyDeviceToHost));

    int errors = 0;
    for (int i = 0; i < size; i++) {
        if (h_c[i] != 3 * i) {
            errors++;
        }
    }

    // 2 arrays read + 1 array written = 3 * bytes of storeroom traffic.
    double gbps = (3.0 * (double)bytes) / (ms * 1e6);
    printf("vector_add: %d elements | grid=%d classes x %d students\n",
           size, blocksPerGrid, threadsPerBlock);
    printf("Time: %.4f ms | Effective bandwidth: %.1f GB/s\n", ms, gbps);
    printf("Verification: c[0]=%d, c[%d]=%d | errors=%d\n",
           h_c[0], size - 1, h_c[size - 1], errors);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(dev_a));
    CUDA_CHECK(cudaFree(dev_b));
    CUDA_CHECK(cudaFree(dev_c));
    free(h_a);
    free(h_b);
    free(h_c);
    return errors == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
