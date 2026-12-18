#include "histogram.h"
#include "cuda_utils.h"
#include <cstdio>
#include <cstring>

/*
 * GPU histogram kernel: each thread processes multiple bytes using strided
 * access, updating a shared-memory histogram with atomicAdd. Block-local
 * histograms are reduced to global via atomicAdd on global memory.
 */
__global__ void histoKernel(const unsigned char *data, unsigned int size,
                            unsigned int *globalHisto) {
    __shared__ unsigned int localHisto[256];

    int tid = threadIdx.x;
    if (tid < 256)
        localHisto[tid] = 0;
    __syncthreads();

    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (unsigned int i = gid; i < size; i += stride)
        atomicAdd(&localHisto[data[i]], 1);

    __syncthreads();

    if (tid < 256 && localHisto[tid] > 0)
        atomicAdd(&globalHisto[tid], localHisto[tid]);
}

void gpuHistogram(const char *filename, unsigned int *freq,
                  unsigned int fileSize, unsigned int *sourceData) {
    FILE *f = fopen(filename, "rb");
    if (!f) {
        perror(filename);
        exit(EXIT_FAILURE);
    }
    unsigned char *rawData = (unsigned char *)malloc(fileSize);
    size_t bytesRead = fread(rawData, 1, fileSize, f);
    fclose(f);
    if (bytesRead != fileSize) {
        fprintf(stderr, "Error: read %zu of %u bytes from %s\n", bytesRead,
                fileSize, filename);
        exit(EXIT_FAILURE);
    }

    memcpy(sourceData, rawData, fileSize);

    unsigned char *d_data;
    unsigned int *d_histo;
    CHECK_CUDA(cudaMalloc(&d_data, fileSize));
    CHECK_CUDA(cudaMalloc(&d_histo, 256 * sizeof(unsigned int)));
    CHECK_CUDA(cudaMemset(d_histo, 0, 256 * sizeof(unsigned int)));
    CHECK_CUDA(cudaMemcpy(d_data, rawData, fileSize, cudaMemcpyHostToDevice));

    int blockSize = 256;
    int numBlocks = (fileSize + blockSize - 1) / blockSize;
    if (numBlocks > 16384)
        numBlocks = 16384;

    histoKernel<<<numBlocks, blockSize>>>(d_data, fileSize, d_histo);
    CHECK_LAST_CUDA();
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(
        cudaMemcpy(freq, d_histo, 256 * sizeof(unsigned int), cudaMemcpyDeviceToHost));

    CHECK_CUDA(cudaFree(d_data));
    CHECK_CUDA(cudaFree(d_histo));
    free(rawData);
}
