# BFS 3.1: original Rodinia level-synchronous BFS
#
#   make              build ./bfs
#   make nvtx         build ./bfs_nvtx (same code with NVTX ranges for Nsight Systems)
#   make ARCH=sm_90   pick the GPU architecture (default: detected from nvidia-smi)

include ../../../common/make.config

NVCC_FLAGS := -arch=$(ARCH) -I../../util
KERNELS    := src/kernel.cu src/kernel2.cu

all: bfs
nvtx: bfs_nvtx

bfs: src/bfs.cu $(KERNELS)
	$(NVCC) $(NVCC_FLAGS) -DTIMING -o $@ $<

bfs_nvtx: src/bfs_nvtx.cu $(KERNELS)
	$(NVCC) $(NVCC_FLAGS) -O3 -lineinfo -use_fast_math -std=c++11 -o $@ $<

clean:
	rm -f bfs bfs_nvtx result.txt

.PHONY: all nvtx clean
