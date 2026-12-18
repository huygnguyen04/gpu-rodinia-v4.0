# BFS 4.0: frontier-based BFS (Gunrock style)
#
#   make              build ./bfs
#   make nvtx         build ./bfs_nvtx (same code with NVTX ranges for Nsight Systems)
#   make ARCH=sm_90   pick the GPU architecture (default: detected from nvidia-smi)

include ../../../common/make.config

NVCC_FLAGS := -O3 -lineinfo -use_fast_math -std=c++11 -arch=$(ARCH) -I../../util

all: bfs
nvtx: bfs_nvtx

bfs: src/bfs_gunrock.cu
	$(NVCC) $(NVCC_FLAGS) -o $@ $<

bfs_nvtx: src/bfs_gunrock_nvtx.cu
	$(NVCC) $(NVCC_FLAGS) -o $@ $<

clean:
	rm -f bfs bfs_nvtx result_gunrock.txt result_gunrock_style.txt

.PHONY: all nvtx clean
