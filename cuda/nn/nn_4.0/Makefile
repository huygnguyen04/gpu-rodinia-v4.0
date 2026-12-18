# NN 4.0: exact k-nearest neighbours on dense vectors (cuBLAS + GPU top-k)
#
#   make              build ./nn
#   make ARCH=sm_90   pick the GPU architecture (default: detected from nvidia-smi)

include ../../../common/make.config

NVCC_FLAGS := -O3 -arch=$(ARCH)
LIBS       := -lcublas -Xlinker -rpath=$(CUDA_LIB_DIR)

all: nn

nn: src/nn_knn.cu
	$(NVCC) $(NVCC_FLAGS) -o $@ $< $(LIBS)

clean:
	rm -f nn

.PHONY: all clean
