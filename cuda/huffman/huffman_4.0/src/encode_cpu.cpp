#include "encode_cpu.h"
#include <cstring>

void cpuHuffmanEncode(const unsigned char *inData, unsigned int numBytes,
                      unsigned int *outData, unsigned int *outBits,
                      const unsigned int *codewords,
                      const unsigned int *codewordlens) {
    memset(outData, 0, numBytes * sizeof(unsigned int));

    unsigned int bitPos = 0;
    for (unsigned int i = 0; i < numBytes; i++) {
        unsigned int cw = codewords[inData[i]];
        unsigned int cwlen = codewordlens[inData[i]];

        unsigned int bitsRemaining = cwlen;
        while (bitsRemaining > 0) {
            unsigned int wordIdx = bitPos / 32;
            unsigned int bitOff = bitPos % 32;
            unsigned int space = 32 - bitOff;
            unsigned int bitsToWrite =
                (bitsRemaining < space) ? bitsRemaining : space;

            unsigned int bits =
                (cw >> (bitsRemaining - bitsToWrite)) &
                ((1u << bitsToWrite) - 1);
            outData[wordIdx] |= (bits << (space - bitsToWrite));

            bitPos += bitsToWrite;
            bitsRemaining -= bitsToWrite;
        }
    }
    *outBits = bitPos;
}
