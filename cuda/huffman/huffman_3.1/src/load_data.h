#ifndef _LOADTESTDATA_H_
#define _LOADTESTDATA_H_

//#include "testdatagen.h"
#include "hist.cu"
#include "huffTree.h"
#include "length_limit.h"

inline void initParams(char *file_name, uint num_block_threads, uint &num_blocks, uint &num_elements, uint &mem_size, uint symbol_type_size){
    if (file_name == NULL) {
        num_elements = num_blocks * num_block_threads;
        mem_size = num_elements * symbol_type_size;
    }
    else {
        FILE *f = fopen(file_name, "rb");
        if (!f) { perror(file_name); exit(1); }
        fseek(f, 0, SEEK_END);
        mem_size = ftell(f);
        fclose(f);
        num_elements = mem_size / symbol_type_size;
        //todo add check if we need 1 more block!
        num_blocks = num_elements / num_block_threads;
    }
}

inline void loadData(char *file_name, uint *sourceData, uint *codewords, uint *codewordlens, uint num_elements, uint mem_size, double &H){
    if (file_name == NULL) {
        printf("No input file\n");
        exit(-1);
    }
    else 
      {
        unsigned int freqs[UniqueSymbols] = {0};
        runHisto(file_name,freqs,mem_size,sourceData);
        INode* root = BuildTree(freqs);

        HuffCodeMap codes;
        GenerateCodes(root, HuffCode(), codes);
        delete root;

        for (HuffCodeMap::const_iterator it = codes.begin(); it != codes.end(); ++it)
          {
            unsigned int count = distance(it->second.begin(),it->second.end());
            codewordlens[(unsigned int)(it->first)]=count;
          }

        /* PAVLE assumes max codeword length <= 16 bits (cw64 holds 4 codewords).
         * Standard Huffman on skewed inputs can produce 20-30 bit codes which
         * silently corrupt cw64; clamp lengths to MAX_CODEWORD_LEN bits. */
        unsigned int maxLen = 0;
        for (int i = 0; i < NUM_SYMBOLS; i++)
            if (codewordlens[i] > maxLen) maxLen = codewordlens[i];
        if (maxLen > MAX_CODEWORD_LEN) {
            printf("[length-limit] Huffman max code length = %u bits > %d; "
                   "clamping (canonical re-derivation)\n",
                   maxLen, MAX_CODEWORD_LEN);
            clampHuffmanLengthsToMax(codewordlens, freqs, MAX_CODEWORD_LEN);
        }
        /* Always re-derive codewords canonically from the (possibly clamped)
         * length array. Canonical codes give a deterministic, well-defined
         * mapping that matches the CPU reference encoder. */
        buildCanonicalCodes(codewords, codewordlens);

        H = 0.0;
        for (unsigned int i=0; i<256; i++)
          if (freqs[i] > 0) {
              double p = (double)freqs[i] / (double)mem_size;
              H += p * log(p) / log(2.0);
          }
        H = -H;
        printf("\n%s, %u bytes, entropy %f\n\n", file_name, mem_size, H);
      }
}

#endif
