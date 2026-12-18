#ifndef PARAMETERS_H
#define PARAMETERS_H

#include <cstdint>

typedef unsigned int uint;

static const int NUM_SYMBOLS = 256;

/*
 * Encoding chunk magnitude. Each CUDA block processes 2^CHUNK_MAGNITUDE
 * input symbols. M=10 (1024 symbols/block) is the optimal setting from
 * Tian et al. IPDPS 2021, Table II.
 */
static const int CHUNK_MAGNITUDE = 10;
static const int CHUNK_SIZE = (1 << CHUNK_MAGNITUDE);

/*
 * Number of timing iterations for GPU kernel benchmarking.
 */
static const int NUM_TIMING_RUNS = 10;

#endif
