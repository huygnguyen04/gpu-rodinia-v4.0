# KMeans 3.1: original Rodinia KMeans
#
#   make              build ./kmeans and ./kmeans_large
#   make kmeans       original code: up to 34 features and 1 KB text rows
#   make kmeans_large same algorithm patched for wide data (64 KB rows, any
#                     feature count); this is the baseline to compare 4.0 with
#   make dbg=1        debug build
#   make ARCH=sm_90   pick the GPU architecture (default: detected from nvidia-smi)

include ../../../common/make.config

CC         := gcc
CC_FLAGS   := -g -fopenmp -O2
LIBS       := -L$(CUDA_LIB_DIR) -Wl,-rpath,$(CUDA_LIB_DIR) -lcudart -lstdc++ -lm

ifeq ($(dbg),1)
  NVCC_FLAGS := -g -O0 -arch=$(ARCH)
else
  NVCC_FLAGS := -O3 -lineinfo -use_fast_math -std=c++11 -arch=$(ARCH)
endif

SHARED := build/cluster.o build/getopt.o build/kmeans_clustering.o build/rmse.o

all: kmeans kmeans_large

kmeans: $(SHARED) build/kmeans.o build/kmeans_cuda.o
	$(CC) $(CC_FLAGS) $^ -o $@ $(LIBS)

kmeans_large: $(SHARED) build/kmeans_large.o build/kmeans_cuda_large.o
	$(CC) $(CC_FLAGS) $^ -o $@ $(LIBS)

build/%.o: src/%.c src/kmeans.h | build
	$(CC) $(CC_FLAGS) -c $< -o $@

build/%.o: src/%.cu src/kmeans_cuda_kernel.cu src/kmeans_cuda_kernel_large.cu src/kmeans.h | build
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

build:
	mkdir -p build

clean:
	rm -rf build kmeans kmeans_large

.PHONY: all clean
