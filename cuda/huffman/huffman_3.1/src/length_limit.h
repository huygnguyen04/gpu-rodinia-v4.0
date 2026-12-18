/*
 * Length-limited Huffman length adjustment + canonical code generation.
 *
 * The PAVLE encoder/decoder design assumes:
 *   - Per-thread accumulator cw64 holds 4 codewords -> max codeword <= 16 bits
 *   - CPU encoder stores each codeword in a 32-bit unsigned int
 *
 * For skewed inputs (Zipf, text, real corpora) standard Huffman produces
 * codewords up to ~30 bits, which silently corrupts PAVLE output. This file
 * adjusts an existing length set so no codeword exceeds MAX_CODEWORD_LEN
 * bits using a Kraft-inequality fix-up, then derives canonical codewords.
 *
 * The fix-up is a heuristic (Voorhis-style): it always produces a valid
 * prefix code with max length <= MAX_CODEWORD_LEN, but may be a few percent
 * suboptimal vs. true package-merge. Acceptable for benchmark fairness.
 */

#ifndef _LENGTH_LIMIT_H_
#define _LENGTH_LIMIT_H_

#include <algorithm>
#include <cstring>
#include <vector>
#include "parameters.h"

#define MAX_CODEWORD_LEN 16

/*
 * Clamp Huffman code lengths so none exceed maxLen, then re-balance via
 * Kraft inequality so the result is still a valid prefix code.
 *
 *   lengths[i] : current Huffman length for symbol i (0 if symbol unused);
 *                modified in place
 *   freqs[i]   : symbol frequency (used for tie-breaking)
 *   maxLen     : maximum allowed code length
 */
inline void clampHuffmanLengthsToMax(unsigned int lengths[NUM_SYMBOLS],
                                     const unsigned int freqs[NUM_SYMBOLS],
                                     int maxLen) {
    int active = 0;
    for (int i = 0; i < NUM_SYMBOLS; i++) {
        if (lengths[i] > 0) active++;
        if ((int)lengths[i] > maxLen) lengths[i] = (unsigned int)maxLen;
    }
    if (active <= 1) return;

    /* Kraft sum scaled by 2^maxLen. Valid prefix code <=> K <= 2^maxLen. */
    long long target = 1LL << maxLen;
    long long K = 0;
    for (int i = 0; i < NUM_SYMBOLS; i++) {
        if (lengths[i] > 0)
            K += 1LL << (maxLen - (int)lengths[i]);
    }

    /* If clamping shortened some long codes, K > target; lengthen the
     * shortest existing code (least painful in expected bit-rate) until
     * Kraft is satisfied. Tie-break on lowest frequency. */
    while (K > target) {
        int best = -1;
        for (int i = 0; i < NUM_SYMBOLS; i++) {
            if (lengths[i] == 0) continue;
            if ((int)lengths[i] >= maxLen) continue;
            if (best < 0 ||
                lengths[i] < lengths[best] ||
                (lengths[i] == lengths[best] && freqs[i] < freqs[best])) {
                best = i;
            }
        }
        if (best < 0) break;  /* every code already at maxLen; unreachable
                                 for valid (active <= 2^maxLen) inputs */
        K -= 1LL << (maxLen - (int)lengths[best]);
        lengths[best]++;
        K += 1LL << (maxLen - (int)lengths[best]);
    }

    /* If K < target after the increase phase, we have spare budget; shorten
     * the longest codes greedily wherever it still satisfies Kraft. This
     * recovers most of the bit-rate that the clamp + extend cost. */
    while (true) {
        int best = -1;
        for (int i = 0; i < NUM_SYMBOLS; i++) {
            if (lengths[i] <= 1) continue;
            long long delta = 1LL << (maxLen - (int)lengths[i]);
            if (K + delta > target) continue;
            if (best < 0 ||
                lengths[i] > lengths[best] ||
                (lengths[i] == lengths[best] && freqs[i] > freqs[best])) {
                best = i;
            }
        }
        if (best < 0) break;
        K += 1LL << (maxLen - (int)lengths[best]);
        lengths[best]--;
    }
}

/*
 * Generate canonical Huffman codewords from a length array.
 *
 * Canonical: within each length, codes are assigned in numerically
 * increasing order of (length, symbol). codewords[i] holds the cwlen[i]
 * code bits in the LOW cwlen[i] bits, MSB of the codeword at bit
 * cwlen[i]-1 (matching PAVLE's encoder/decoder convention).
 */
inline void buildCanonicalCodes(unsigned int codewords[NUM_SYMBOLS],
                                const unsigned int lengths[NUM_SYMBOLS]) {
    struct SL { int sym; unsigned int len; };
    std::vector<SL> active;
    for (int i = 0; i < NUM_SYMBOLS; i++) {
        codewords[i] = 0;
        if (lengths[i] > 0) active.push_back({i, lengths[i]});
    }
    if (active.empty()) return;
    if (active.size() == 1) {
        codewords[active[0].sym] = 0;
        return;
    }
    std::sort(active.begin(), active.end(), [](const SL &a, const SL &b) {
        if (a.len != b.len) return a.len < b.len;
        return a.sym < b.sym;
    });

    unsigned int code    = 0;
    unsigned int prevLen = active[0].len;
    codewords[active[0].sym] = 0;
    for (size_t i = 1; i < active.size(); i++) {
        code++;
        if (active[i].len > prevLen) {
            code <<= (active[i].len - prevLen);
            prevLen = active[i].len;
        }
        codewords[active[i].sym] = code;
    }
}

#endif /* _LENGTH_LIMIT_H_ */
