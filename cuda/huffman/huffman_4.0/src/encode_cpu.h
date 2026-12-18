#ifndef ENCODE_CPU_H
#define ENCODE_CPU_H

/*
 * CPU serial Huffman encoder -- used as a correctness reference.
 *
 * Encodes 'numBytes' input bytes using the given codebook, producing
 * a packed bitstream in 'outData'.
 *
 * Parameters:
 *   inData       - Input byte array
 *   numBytes     - Number of input bytes
 *   outData      - Output buffer (must be at least numBytes uint32s)
 *   outBits      - Output: total number of bits written
 *   codewords    - Codebook: codeword for each byte value (256 entries)
 *   codewordlens - Codebook: code length for each byte value (256 entries)
 */
void cpuHuffmanEncode(const unsigned char *inData, unsigned int numBytes,
                      unsigned int *outData, unsigned int *outBits,
                      const unsigned int *codewords,
                      const unsigned int *codewordlens);

#endif
