/*
 * GPU Huffman encode + gather kernels.
 *
 * Encode:  one CUDA block per CHUNK_SIZE bytes of input. Each thread merges
 *          BYTES_PER_THREAD codewords into a per-block bitstream stored
 *          dense in shared memory, then flushes to a per-block global slot.
 *
 * Gather:  CUB exclusive scan over per-block bit counts gives global bit
 *          offsets. A second kernel stitches per-block bitstreams into a
 *          single MSB-first packed output using atomicOr at word boundaries.
 *
 * Bit ordering matches encode_cpu.cpp: MSB of word 0 holds bit 0 of stream.
 */

#include "cuda_utils.h"
#include "encode_kernel.h"
#include "parameters.h"

#include <cstdio>
#include <cstdlib>
#include <cub/device/device_scan.cuh>

/* ----- Constant-memory codebook (256 symbols) ------------------------- */

__constant__ unsigned int c_codewords[NUM_SYMBOLS];
__constant__ unsigned int c_codewordlens[NUM_SYMBOLS];

void uploadCodebook(const unsigned int *h_codewords,
                    const unsigned int *h_codewordlens) {
    CHECK_CUDA(cudaMemcpyToSymbol(c_codewords, h_codewords,
                                  NUM_SYMBOLS * sizeof(unsigned int)));
    CHECK_CUDA(cudaMemcpyToSymbol(c_codewordlens, h_codewordlens,
                                  NUM_SYMBOLS * sizeof(unsigned int)));
}

/* ----- Encode kernel -------------------------------------------------- */

#define BLOCK_THREADS 256
#define BYTES_PER_THREAD (CHUNK_SIZE / BLOCK_THREADS)
static_assert(CHUNK_SIZE % BLOCK_THREADS == 0,
              "CHUNK_SIZE must be a multiple of BLOCK_THREADS");

/* Write `cwlen` bits of `cw` (LSB-aligned in `cw`) into `s_out` at the
 * given bit position, MSB-first. May straddle one 32-bit boundary. */
__device__ inline void writeBits(unsigned int *s_out,
                                 unsigned int bitPos,
                                 unsigned int cw,
                                 unsigned int cwlen) {
    while (cwlen > 0) {
        unsigned int wordIdx = bitPos >> 5;
        unsigned int bitOff  = bitPos & 31u;
        unsigned int space   = 32u - bitOff;
        unsigned int n       = (cwlen < space) ? cwlen : space;
        unsigned int mask    = (n == 32u) ? 0xFFFFFFFFu : ((1u << n) - 1u);
        unsigned int bits    = (cw >> (cwlen - n)) & mask;
        atomicOr(&s_out[wordIdx], bits << (space - n));
        bitPos += n;
        cwlen  -= n;
    }
}

__global__ void encodeKernel(const unsigned char *__restrict__ d_input,
                             unsigned int chunkWordsMax,
                             unsigned int *__restrict__ d_blockOutput,
                             unsigned int *__restrict__ d_blockBitCounts) {
    /* Shared layout: [chunkWordsMax words for output] [BLOCK_THREADS words for scan] */
    extern __shared__ unsigned int s_buf[];
    unsigned int *s_out  = s_buf;
    unsigned int *s_lens = s_buf + chunkWordsMax;

    unsigned int tid  = threadIdx.x;
    unsigned int blk  = blockIdx.x;
    unsigned int base = blk * CHUNK_SIZE + tid * BYTES_PER_THREAD;

    /* 1) Load my BYTES_PER_THREAD bytes and sum their codeword lengths */
    unsigned char syms[BYTES_PER_THREAD];
    unsigned int  localBits = 0;
    #pragma unroll
    for (int i = 0; i < BYTES_PER_THREAD; i++) {
        syms[i]    = d_input[base + i];
        localBits += c_codewordlens[syms[i]];
    }

    /* 2) Block-wide inclusive Hillis-Steele scan on bit lengths */
    s_lens[tid] = localBits;
    __syncthreads();
    for (unsigned int off = 1; off < BLOCK_THREADS; off <<= 1) {
        unsigned int v = (tid >= off) ? s_lens[tid - off] : 0u;
        __syncthreads();
        s_lens[tid] += v;
        __syncthreads();
    }
    unsigned int myOffset = s_lens[tid] - localBits;       /* exclusive prefix */
    unsigned int totalBits = s_lens[BLOCK_THREADS - 1];

    /* 3) Zero the per-block dense output buffer in shared memory */
    for (unsigned int i = tid; i < chunkWordsMax; i += BLOCK_THREADS)
        s_out[i] = 0u;
    __syncthreads();

    /* 4) Each thread writes its sequence of codewords MSB-first */
    unsigned int bp = myOffset;
    #pragma unroll
    for (int i = 0; i < BYTES_PER_THREAD; i++) {
        unsigned int cw  = c_codewords[syms[i]];
        unsigned int cl  = c_codewordlens[syms[i]];
        writeBits(s_out, bp, cw, cl);
        bp += cl;
    }
    __syncthreads();

    /* 5) Flush valid words to global */
    unsigned int totalWords  = (totalBits + 31u) >> 5;
    unsigned int *outBase    = d_blockOutput + (size_t)blk * chunkWordsMax;
    for (unsigned int i = tid; i < totalWords; i += BLOCK_THREADS)
        outBase[i] = s_out[i];

    /* 6) Per-block bit count */
    if (tid == 0) d_blockBitCounts[blk] = totalBits;
}

void launchEncodeKernel(const unsigned char *d_input, unsigned int /*numBytes*/,
                        int /*reductionFactor*/,
                        unsigned int maxWordsPerBlock,
                        unsigned int *d_blockOutput,
                        unsigned int *d_blockBitCounts,
                        unsigned int numBlocks) {
    /* Reduction factor is currently fixed by BLOCK_THREADS / BYTES_PER_THREAD;
     * the parameter is kept for API stability and future tuning. */
    size_t shmem = ((size_t)maxWordsPerBlock + BLOCK_THREADS) * sizeof(unsigned int);
    encodeKernel<<<numBlocks, BLOCK_THREADS, shmem>>>(
        d_input, maxWordsPerBlock, d_blockOutput, d_blockBitCounts);
    CHECK_LAST_CUDA();
}

/* ----- Gather kernel -------------------------------------------------- */

__global__ void gatherKernel(const unsigned int *__restrict__ d_blockOutput,
                             const unsigned int *__restrict__ d_blockBitCounts,
                             const unsigned int *__restrict__ d_blockBitOffsets,
                             unsigned int chunkWordsMax,
                             unsigned int *__restrict__ d_packed) {
    unsigned int blk      = blockIdx.x;
    unsigned int tid      = threadIdx.x;
    unsigned int nthreads = blockDim.x;

    unsigned int bitCount = d_blockBitCounts[blk];
    if (bitCount == 0) return;

    unsigned int B        = d_blockBitOffsets[blk];
    unsigned int srcWords = (bitCount + 31u) >> 5;

    const unsigned int *src = d_blockOutput + (size_t)blk * chunkWordsMax;

    /* Each src[i] holds the next **32 contiguous bits** of this block's
     * local stream (MSB-first). In the global concatenated stream those
     * chunks start at bits B, B+32, B+64, ... — not at word (B>>5)+i with
     * a single shared in-word shift. Wrong placement caused out-of-bounds
     * atomicOr and illegal memory access on large multi-block inputs. */
    for (unsigned int i = tid; i < srcWords; i += nthreads) {
        unsigned int pos   = B + (i << 5);
        unsigned int dword = pos >> 5;
        unsigned int bit   = pos & 31u;
        unsigned int S     = src[i];
        if (bit == 0u) {
            atomicOr(&d_packed[dword], S);
        } else {
            atomicOr(&d_packed[dword],     S >> bit);
            atomicOr(&d_packed[dword + 1], S << (32u - bit));
        }
    }
}

void launchGatherKernel(const unsigned int *d_blockOutput,
                        const unsigned int *d_blockBitCounts,
                        unsigned int numBlocks,
                        unsigned int chunkWordsMax,
                        unsigned int **d_packedOutput,
                        unsigned int *h_totalBits) {
    unsigned int *d_offsets = nullptr;
    CHECK_CUDA(cudaMalloc(&d_offsets, (size_t)numBlocks * sizeof(unsigned int)));

    /* CUB exclusive scan: per-block bit counts -> per-block global bit offsets */
    void  *d_temp     = nullptr;
    size_t temp_bytes = 0;
    cub::DeviceScan::ExclusiveSum(d_temp, temp_bytes,
                                  d_blockBitCounts, d_offsets, numBlocks);
    CHECK_CUDA(cudaMalloc(&d_temp, temp_bytes));
    cub::DeviceScan::ExclusiveSum(d_temp, temp_bytes,
                                  d_blockBitCounts, d_offsets, numBlocks);
    CHECK_CUDA(cudaFree(d_temp));

    /* totalBits = offsets[N-1] + bitCounts[N-1] */
    unsigned int lastOffset = 0, lastCount = 0;
    CHECK_CUDA(cudaMemcpy(&lastOffset,
                          d_offsets + (numBlocks - 1),
                          sizeof(unsigned int), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&lastCount,
                          d_blockBitCounts + (numBlocks - 1),
                          sizeof(unsigned int), cudaMemcpyDeviceToHost));
    unsigned int totalBits  = lastOffset + lastCount;
    unsigned int totalWords = (totalBits + 31u) / 32u;
    *h_totalBits = totalBits;

    /* Allocate packed output: ceil(totalBits/32) words. Stitched atomicOr
     * from an arbitrary bit offset can touch dword+1 past the last fully
     * filled word; two padding words keep the final split legal. */
    size_t outAlloc = ((size_t)totalWords + 2u) * sizeof(unsigned int);
    CHECK_CUDA(cudaMalloc(d_packedOutput, outAlloc));
    CHECK_CUDA(cudaMemset(*d_packedOutput, 0, outAlloc));

    int gatherThreads = 128;
    gatherKernel<<<numBlocks, gatherThreads>>>(
        d_blockOutput, d_blockBitCounts, d_offsets,
        chunkWordsMax, *d_packedOutput);
    CHECK_LAST_CUDA();

    CHECK_CUDA(cudaFree(d_offsets));
}
