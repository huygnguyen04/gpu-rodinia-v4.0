/*
 * Modern GPU Huffman Encoder Benchmark
 *
 * A modernized Rodinia benchmark implementing GPU-accelerated Huffman
 * encoding based on the reduce-merge-shuffle scheme from:
 *
 *   Tian et al., "Revisiting Huffman Coding: Toward Extreme Performance
 *   on Modern GPU Architectures," IPDPS 2021.
 *
 * Pipeline:
 *   1. GPU histogram of input bytes
 *   2. CPU canonical Huffman codebook construction
 *   3. GPU reduce-merge-shuffle encoding
 *   4. GPU gather (prefix sum + pack) into final bitstream
 *   5. Verify GPU output against CPU reference encoder
 *
 * Usage: ./huffman <input_file>
 */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/time.h>

#include "cuda_utils.h"
#include "encode_cpu.h"
#include "encode_kernel.h"
#include "histogram.h"
#include "huffman_codebook.h"
#include "parameters.h"

static double getTimeMs() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec * 1000.0 + tv.tv_usec / 1000.0;
}

static unsigned int getFileSize(const char *filename) {
    FILE *f = fopen(filename, "rb");
    if (!f) {
        perror(filename);
        exit(EXIT_FAILURE);
    }
    fseek(f, 0, SEEK_END);
    unsigned int size = (unsigned int)ftell(f);
    fclose(f);
    return size;
}

static bool compareOutputs(const unsigned int *cpuOut,
                           const unsigned int *gpuOut, unsigned int numWords) {
    bool match = true;
    int diffCount = 0;
    for (unsigned int i = 0; i < numWords; i++) {
        if (cpuOut[i] != gpuOut[i]) {
            if (diffCount < 10) {
                printf("  MISMATCH at word[%u]: CPU=0x%08X  GPU=0x%08X\n", i,
                       cpuOut[i], gpuOut[i]);
            }
            diffCount++;
            match = false;
        }
    }
    if (!match)
        printf("  Total mismatches: %d / %u words\n", diffCount, numWords);
    return match;
}

int main(int argc, char *argv[]) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <input_file>\n", argv[0]);
        return EXIT_FAILURE;
    }

    if (!initCUDA())
        return EXIT_FAILURE;

    const char *filename = argv[1];
    unsigned int fileSize = getFileSize(filename);

    /* Truncate to multiple of CHUNK_SIZE for clean block alignment */
    unsigned int numBytes = (fileSize / CHUNK_SIZE) * CHUNK_SIZE;
    if (numBytes == 0) {
        fprintf(stderr, "Error: file too small (need >= %d bytes)\n",
                CHUNK_SIZE);
        return EXIT_FAILURE;
    }
    unsigned int numBlocks = numBytes / CHUNK_SIZE;

    printf("---------------------------------------------------\n");
    printf("Modern GPU Huffman Encoder (Reduce-Merge-Shuffle)\n");
    printf("---------------------------------------------------\n");
    printf("Input: %s (%u bytes, using %u bytes, %u blocks)\n", filename,
           fileSize, numBytes, numBlocks);

    /* ---- Step 1: GPU Histogram ---- */
    unsigned int freq[NUM_SYMBOLS] = {0};
    unsigned int *sourceData = (unsigned int *)malloc(fileSize);

    double t0 = getTimeMs();
    gpuHistogram(filename, freq, fileSize, sourceData);
    double histoTime = getTimeMs() - t0;

    /* ---- Step 2: Build Canonical Codebook (CPU) ---- */
    unsigned int codewords[NUM_SYMBOLS] = {0};
    unsigned int codewordlens[NUM_SYMBOLS] = {0};

    t0 = getTimeMs();
    unsigned int maxCWLen =
        buildCanonicalCodebook(freq, codewords, codewordlens);
    double codebookTime = getTimeMs() - t0;

    double entropy = computeEntropy(freq, fileSize);
    double avgBitwidth = computeAvgBitwidth(freq, codewordlens, fileSize);
    int reductionFactor = computeReductionFactor(avgBitwidth);

    printf("Entropy: %.4f bits/symbol\n", entropy);
    printf("Avg codeword length: %.4f bits\n", avgBitwidth);
    printf("Max codeword length: %u bits\n", maxCWLen);
    printf("Reduction factor r: %d (merging %d symbols/thread)\n",
           reductionFactor, 1 << reductionFactor);
    printf("Shuffle factor s: %d\n", CHUNK_MAGNITUDE - reductionFactor);
    printf("\n");

    /* ---- Step 3: CPU Reference Encode ---- */
    unsigned char *byteData = (unsigned char *)sourceData;
    unsigned int cpuOutSize = numBytes;
    unsigned int *cpuOut = (unsigned int *)calloc(cpuOutSize, sizeof(unsigned int));
    unsigned int cpuBits = 0;

    t0 = getTimeMs();
    cpuHuffmanEncode(byteData, numBytes, cpuOut, &cpuBits, codewords,
                     codewordlens);
    double cpuEncTime = getTimeMs() - t0;

    unsigned int cpuOutBytes = (cpuBits + 7) / 8;
    unsigned int cpuOutWords = (cpuBits + 31) / 32;
    printf("CPU Encode: %.3f ms, %u bits (%u bytes, ratio %.2f:1)\n",
           cpuEncTime, cpuBits, cpuOutBytes,
           (double)numBytes / (double)cpuOutBytes);

    /* ---- Step 4: GPU Encode ---- */
    unsigned char *d_input;
    unsigned int *d_blockOutput, *d_blockBitCounts;
    unsigned int *d_packedOutput = nullptr;

    /* Worst-case uint32 slots per CHUNK_SIZE-byte block before gather.
     * Uses max codeword length from the Huffman table (already returned by
     * buildCanonicalCodebook). Do NOT cap to CHUNK_SIZE: that mistakenly
     * treated bytes as words — long codes need >1024 slots per ~1 KiB block.
     */
    unsigned int maxWordsPerBlock =
        (CHUNK_SIZE * maxCWLen + 31u) / 32u;
    size_t blockOutputBytes = (size_t)numBlocks * maxWordsPerBlock * sizeof(unsigned int);

    /* Check GPU memory before allocating.
     * d_packedOutput is allocated later by the gather kernel (exact size). */
    size_t freeMem = 0, totalGpuMem = 0;
    cudaMemGetInfo(&freeMem, &totalGpuMem);
    size_t encodeNeeded = (size_t)numBytes + blockOutputBytes +
                          (size_t)numBlocks * sizeof(unsigned int);

    printf("GPU memory: %.1f MB free / %.1f MB total\n",
           freeMem / 1e6, totalGpuMem / 1e6);
    printf("GPU alloc:  %.1f MB for encode (input %.1f + intermediate %.1f)\n",
           encodeNeeded / 1e6, numBytes / 1e6, blockOutputBytes / 1e6);

    if (encodeNeeded > (size_t)(freeMem * 0.95)) {
        fprintf(stderr,
                "Error: need %.1f MB but only %.1f MB free on GPU.\n"
                "Try a smaller input file, or use a GPU with more memory.\n",
                encodeNeeded / 1e6, freeMem / 1e6);
        free(sourceData);
        free(cpuOut);
        return EXIT_FAILURE;
    }

    CHECK_CUDA(cudaMalloc(&d_input, numBytes));
    CHECK_CUDA(cudaMalloc(&d_blockOutput, blockOutputBytes));
    CHECK_CUDA(
        cudaMalloc(&d_blockBitCounts, numBlocks * sizeof(unsigned int)));

    CHECK_CUDA(cudaMemcpy(d_input, byteData, numBytes, cudaMemcpyHostToDevice));

    /* Upload codebook to GPU constant memory (once) */
    uploadCodebook(codewords, codewordlens);

    /* Warmup */
    launchEncodeKernel(d_input, numBytes,
                       reductionFactor, maxWordsPerBlock,
                       d_blockOutput, d_blockBitCounts, numBlocks);
    CHECK_CUDA(cudaDeviceSynchronize());

    /* Timed encode runs */
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int i = 0; i < NUM_TIMING_RUNS; i++) {
        launchEncodeKernel(d_input, numBytes,
                           reductionFactor, maxWordsPerBlock,
                           d_blockOutput, d_blockBitCounts, numBlocks);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    CHECK_CUDA(cudaDeviceSynchronize());

    float gpuEncTimeMs = 0;
    cudaEventElapsedTime(&gpuEncTimeMs, start, stop);
    gpuEncTimeMs /= NUM_TIMING_RUNS;

    /* Free intermediate buffer before allocating output to reduce peak memory.
     * The gather kernel only reads from d_blockOutput, so we keep it alive
     * during gather but could free d_input if we needed more room. */

    /* Timed gather -- allocates d_packedOutput internally (exact size) */
    cudaEventRecord(start);
    unsigned int gpuTotalBits = 0;
    launchGatherKernel(d_blockOutput, d_blockBitCounts, numBlocks,
                       maxWordsPerBlock, &d_packedOutput, &gpuTotalBits);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float gpuGatherTimeMs = 0;
    cudaEventElapsedTime(&gpuGatherTimeMs, start, stop);

    unsigned int gpuOutWords = (gpuTotalBits + 31) / 32;
    unsigned int gpuOutBytes = (gpuTotalBits + 7) / 8;

    double gpuThroughputGBs =
        ((double)numBytes / 1e9) / ((double)gpuEncTimeMs / 1e3);

    printf("GPU Encode: %.3f ms (%.2f GB/s), %u bits (%u bytes, ratio %.2f:1)\n",
           gpuEncTimeMs, gpuThroughputGBs, gpuTotalBits, gpuOutBytes,
           (double)numBytes / (double)gpuOutBytes);
    printf("GPU Gather: %.3f ms\n", gpuGatherTimeMs);

    /* ---- Step 5: Verification ---- */
    unsigned int *gpuOut =
        (unsigned int *)calloc(gpuOutWords + 1, sizeof(unsigned int));
    CHECK_CUDA(cudaMemcpy(gpuOut, d_packedOutput,
                           gpuOutWords * sizeof(unsigned int),
                           cudaMemcpyDeviceToHost));

    printf("\n--- Verification ---\n");
    if (cpuBits != gpuTotalBits) {
        printf("BIT COUNT MISMATCH: CPU=%u bits, GPU=%u bits\n", cpuBits,
               gpuTotalBits);
    }

    unsigned int wordsToCompare = (cpuOutWords < gpuOutWords) ? cpuOutWords : gpuOutWords;
    bool match = compareOutputs(cpuOut, gpuOut, wordsToCompare);

    if (match && cpuBits == gpuTotalBits) {
        printf("PASSED: GPU output matches CPU reference.\n");
    } else {
        printf("FAILED: GPU output does NOT match CPU reference.\n");
    }

    /* ---- Timing Summary ---- */
    printf("\n--- Timing Summary ---\n");
    printf("  Histogram:  %.3f ms\n", histoTime);
    printf("  Codebook:   %.3f ms\n", codebookTime);
    printf("  GPU Encode: %.3f ms (%.2f GB/s)\n", gpuEncTimeMs,
           gpuThroughputGBs);
    printf("  GPU Gather: %.3f ms\n", gpuGatherTimeMs);
    printf("  CPU Encode: %.3f ms (reference)\n", cpuEncTime);
    printf("  Total GPU:  %.3f ms\n",
           histoTime + codebookTime + gpuEncTimeMs + gpuGatherTimeMs);

    /* ---- Cleanup ---- */
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    free(sourceData);
    free(cpuOut);
    free(gpuOut);
    CHECK_CUDA(cudaFree(d_input));
    CHECK_CUDA(cudaFree(d_blockOutput));
    CHECK_CUDA(cudaFree(d_blockBitCounts));
    CHECK_CUDA(cudaFree(d_packedOutput));
    CHECK_CUDA(cudaDeviceReset());

    return match ? EXIT_SUCCESS : EXIT_FAILURE;
}
