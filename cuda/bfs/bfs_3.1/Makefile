# BFS 3.1: original Rodinia level-synchronous BFS
#
#   make              build ./bfs
#   make nvtx         build ./bfs_nvtx (same code with NVTX ranges for Nsight Systems)
#   make ARCH=sm_90   pick the GPU architecture (default: detected from nvidia-smi)

include ../../../common/make.config

NVCC_FLAGS := -O3 -lineinfo -std=c++11 -arch=$(ARCH) -I../../util
HEADERS    := src/kernel.cu src/kernel2.cu ../../util/bfs_common.h

all: bfs
nvtx: bfs_nvtx

bfs: src/bfs.cu $(HEADERS)
	$(NVCC) $(NVCC_FLAGS) -o $@ $<

bfs_nvtx: src/bfs.cu $(HEADERS)
	$(NVCC) $(NVCC_FLAGS) -DUSE_NVTX -o $@ $<

clean:
	rm -f bfs bfs_nvtx result.txt

.PHONY: all nvtx clean
