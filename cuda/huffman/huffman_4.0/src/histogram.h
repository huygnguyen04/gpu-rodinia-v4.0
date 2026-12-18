#ifndef HISTOGRAM_H
#define HISTOGRAM_H

#include <cstdint>

/*
 * Compute a 256-bin byte histogram of data in 'filename' on the GPU.
 * Also loads the raw file data into 'sourceData' (allocated by caller,
 * size 'fileSize' bytes).
 * 'freq' must be a 256-element array, zeroed by caller.
 */
void gpuHistogram(const char *filename, unsigned int *freq,
                  unsigned int fileSize, unsigned int *sourceData);

#endif
