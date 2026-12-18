#ifndef ENCODE_KERNEL_H
#define ENCODE_KERNEL_H

#include <cstdint>

/*
 * Modern GPU Huffman encoding using reduce-merge + shuffle-merge.
 * Based on Tian et al., "Revisiting Huffman Coding: Toward Extreme
 * Performance on Modern GPU Architectures," IPDPS 2021.
 *
 * Each CUDA block encodes one chunk of 2^M input bytes into a dense
 * bitstream. A separate gather pass stitches the per-block outputs
 * into a single contiguous bitstream.
 *
 * Parameters:
 *   d_input       - Input data as bytes (device pointer)
 *   numBytes      - Total number of input bytes
 *   h_codewords   - Codebook: codewords[symbol] (host, 256 entries)
 *   h_codewordlens- Codebook: code lengths[symbol] (host, 256 entries)
 *   reductionFactor - r from avg bitwidth analysis
 *   d_blockOutput - Per-block encoded words (device, pre-allocated)
 *   d_blockBitCounts - Per-block output bit count (device, numBlocks entries)
 *   numBlocks     - Number of encoding chunks
 */
/*
 * Upload codebook to GPU constant memory (call once before encoding).
 */
void uploadCodebook(const unsigned int *h_codewords,
                    const unsigned int *h_codewordlens);

void launchEncodeKernel(const unsigned char *d_input, unsigned int numBytes,
                        int reductionFactor,
                        unsigned int maxWordsPerBlock,
                        unsigned int *d_blockOutput,
                        unsigned int *d_blockBitCounts,
                        unsigned int numBlocks);

/*
 * Gather per-block bitstreams into a single packed output.
 * Allocates the output buffer internally (exact size from prefix sum).
 *
 * Parameters:
 *   d_blockOutput    - Per-block encoded data
 *   d_blockBitCounts - Per-block bit counts
 *   numBlocks        - Number of blocks
 *   chunkWordsMax    - Max uint32 words per block output
 *   d_packedOutput   - Output: device pointer to allocated packed bitstream
 *   h_totalBits      - Output: total bits written
 */
void launchGatherKernel(const unsigned int *d_blockOutput,
                        const unsigned int *d_blockBitCounts,
                        unsigned int numBlocks,
                        unsigned int chunkWordsMax,
                        unsigned int **d_packedOutput,
                        unsigned int *h_totalBits);

#endif
