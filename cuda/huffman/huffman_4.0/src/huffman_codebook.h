#ifndef HUFFMAN_CODEBOOK_H
#define HUFFMAN_CODEBOOK_H

#include "parameters.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <queue>
#include <vector>

/*
 * CPU Huffman tree construction + canonical code generation.
 *
 * For 256 byte symbols, CPU construction takes <0.1ms which is faster than
 * GPU kernel launch overhead. GPU-parallel construction (Tian et al.) is
 * only beneficial for >1024 symbols (see IPDPS 2021, Table III).
 */

struct HuffmanNode {
    unsigned int freq;
    int symbol;
    HuffmanNode *left, *right;

    HuffmanNode(unsigned int f, int s)
        : freq(f), symbol(s), left(nullptr), right(nullptr) {}
    HuffmanNode(unsigned int f, HuffmanNode *l, HuffmanNode *r)
        : freq(f), symbol(-1), left(l), right(r) {}
    ~HuffmanNode() {
        delete left;
        delete right;
    }
};

struct NodeCmp {
    bool operator()(const HuffmanNode *a, const HuffmanNode *b) const {
        return a->freq > b->freq;
    }
};

/*
 * Build canonical Huffman codes from a 256-bin frequency histogram.
 *
 * Canonical codes have the property that for a given length, codewords are
 * assigned in numerically increasing order. This is the same scheme used
 * by DEFLATE, JPEG, etc.
 *
 * Steps:
 *   1. Build standard Huffman tree (priority queue, O(n log n))
 *   2. Extract codeword lengths via DFS
 *   3. Generate canonical codes from lengths
 *
 * Output:
 *   codewords[i]    = the canonical Huffman codeword for byte value i
 *   codewordlens[i] = the bit length of that codeword (0 if symbol unused)
 *
 * Returns the maximum codeword length.
 */
inline unsigned int buildCanonicalCodebook(const unsigned int freq[NUM_SYMBOLS],
                                           unsigned int codewords[NUM_SYMBOLS],
                                           unsigned int codewordlens[NUM_SYMBOLS]) {
    memset(codewords, 0, NUM_SYMBOLS * sizeof(unsigned int));
    memset(codewordlens, 0, NUM_SYMBOLS * sizeof(unsigned int));

    /* Count active symbols */
    int activeCount = 0;
    int lastActive = -1;
    for (int i = 0; i < NUM_SYMBOLS; i++) {
        if (freq[i] > 0) {
            activeCount++;
            lastActive = i;
        }
    }

    if (activeCount == 0)
        return 0;

    if (activeCount == 1) {
        codewords[lastActive] = 0;
        codewordlens[lastActive] = 1;
        return 1;
    }

    /* Step 1: Build Huffman tree */
    std::priority_queue<HuffmanNode *, std::vector<HuffmanNode *>, NodeCmp> pq;
    for (int i = 0; i < NUM_SYMBOLS; i++) {
        if (freq[i] > 0)
            pq.push(new HuffmanNode(freq[i], i));
    }

    while (pq.size() > 1) {
        HuffmanNode *left = pq.top();
        pq.pop();
        HuffmanNode *right = pq.top();
        pq.pop();
        pq.push(new HuffmanNode(left->freq + right->freq, left, right));
    }
    HuffmanNode *root = pq.top();

    /* Step 2: Extract codeword lengths via iterative DFS */
    {
        struct StackEntry {
            HuffmanNode *node;
            unsigned int depth;
        };
        std::vector<StackEntry> stack;
        stack.push_back({root, 0});
        while (!stack.empty()) {
            StackEntry e = stack.back();
            stack.pop_back();
            if (e.node->symbol >= 0) {
                codewordlens[e.node->symbol] = e.depth;
            } else {
                if (e.node->right)
                    stack.push_back({e.node->right, e.depth + 1});
                if (e.node->left)
                    stack.push_back({e.node->left, e.depth + 1});
            }
        }
    }
    delete root;

    /* Step 3: Generate canonical codes from lengths.
     *
     * Algorithm: sort symbols by (length, symbol). Assign codes sequentially
     * within each length group, incrementing and left-shifting when moving
     * to a longer length.
     */
    struct SymLen {
        int symbol;
        unsigned int len;
    };
    std::vector<SymLen> active;
    unsigned int maxLen = 0;
    for (int i = 0; i < NUM_SYMBOLS; i++) {
        if (codewordlens[i] > 0) {
            active.push_back({i, codewordlens[i]});
            if (codewordlens[i] > maxLen)
                maxLen = codewordlens[i];
        }
    }

    std::sort(active.begin(), active.end(), [](const SymLen &a, const SymLen &b) {
        return (a.len < b.len) || (a.len == b.len && a.symbol < b.symbol);
    });

    unsigned int code = 0;
    unsigned int prevLen = active[0].len;
    codewords[active[0].symbol] = 0;

    for (size_t i = 1; i < active.size(); i++) {
        code++;
        if (active[i].len > prevLen) {
            code <<= (active[i].len - prevLen);
            prevLen = active[i].len;
        }
        codewords[active[i].symbol] = code;
    }

    return maxLen;
}

/*
 * Compute Shannon entropy from a frequency histogram and total byte count.
 */
inline double computeEntropy(const unsigned int freq[NUM_SYMBOLS],
                             unsigned int totalBytes) {
    double H = 0.0;
    for (int i = 0; i < NUM_SYMBOLS; i++) {
        if (freq[i] > 0) {
            double p = (double)freq[i] / (double)totalBytes;
            H -= p * log2(p);
        }
    }
    return H;
}

/*
 * Compute the average codeword bitwidth (weighted by symbol frequency).
 */
inline double computeAvgBitwidth(const unsigned int freq[NUM_SYMBOLS],
                                 const unsigned int codewordlens[NUM_SYMBOLS],
                                 unsigned int totalBytes) {
    double avg = 0.0;
    for (int i = 0; i < NUM_SYMBOLS; i++) {
        if (freq[i] > 0)
            avg += (double)freq[i] * (double)codewordlens[i];
    }
    return avg / (double)totalBytes;
}

/*
 * Determine the optimal reduction factor for reduce-merge encoding.
 *
 * Given average bitwidth beta, we want 2^r symbols merged such that
 * the merged codeword length is close to but below 32 bits.
 * r = floor(log2(W/2 / beta)) where W = 32.
 *
 * Clamped to [1, CHUNK_MAGNITUDE-1].
 */
inline int computeReductionFactor(double avgBitwidth) {
    if (avgBitwidth <= 0.0)
        return 1;
    int r = (int)floor(log2(16.0 / avgBitwidth));
    if (r < 1) r = 1;
    if (r > CHUNK_MAGNITUDE - 1) r = CHUNK_MAGNITUDE - 1;
    return r;
}

#endif
