# KMeans 4.0: register-cached, fused assign + update KMeans
#
#   make                      build ./kmeans
#   make separate=1           separate assign and update kernels (default: fused)
#   make rclusters=32         clusters cached in registers per pass (default 16)
#   make blocksize=512        threads per block, assignment kernels
#   make blocksize_update=512 threads per block, update kernels
#   make dbg=1                debug build
#   make ARCH=sm_90           pick the GPU architecture (default: detected from nvidia-smi)
#
# Run `make clean` before rebuilding with different options.

include ../../../common/make.config

CC         := gcc
CC_FLAGS   := -g -fopenmp -O2
LIBS       := -L$(CUDA_LIB_DIR) -Wl,-rpath,$(CUDA_LIB_DIR) -lcudart -lstdc++ -lm

ifeq ($(dbg),1)
  NVCC_FLAGS := -g -O0 -arch=$(ARCH)
else
  NVCC_FLAGS := -O3 -lineinfo -use_fast_math -std=c++11 -arch=$(ARCH)
endif
ifeq ($(separate),1)
  NVCC_FLAGS += -DSEPARATE_KERNELS
endif
ifdef rclusters
  NVCC_FLAGS += -DR_CLUSTERS=$(rclusters)
endif
ifdef blocksize
  NVCC_FLAGS += -DBLOCK_SIZE_ASSIGN=$(blocksize)
endif
ifdef blocksize_update
  NVCC_FLAGS += -DBLOCK_SIZE_UPDATE=$(blocksize_update)
endif

OBJ := $(addprefix build/,cluster.o getopt.o kmeans.o kmeans_clustering.o kmeans_cuda.o rmse.o)

all: kmeans

kmeans: $(OBJ)
	$(CC) $(CC_FLAGS) $^ -o $@ $(LIBS)

build/%.o: src/%.c src/kmeans.h | build
	$(CC) $(CC_FLAGS) -c $< -o $@

build/%.o: src/%.cu src/kmeans_cuda_kernel.cu src/kmeans.h | build
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

build:
	mkdir -p build

clean:
	rm -rf build kmeans

.PHONY: all clean
