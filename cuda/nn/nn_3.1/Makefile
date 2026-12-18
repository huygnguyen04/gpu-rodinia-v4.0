# NN 3.1: original Rodinia nearest neighbour (2-D latitude/longitude records)
#
#   make              build ./nn
#   make TIMING=1     print transfer and kernel times
#   make ARCH=sm_90   pick the GPU architecture (default: detected from nvidia-smi)

include ../../../common/make.config

NVCC_FLAGS := -arch=$(ARCH) -I../../util
ifdef TIMING
  NVCC_FLAGS += -DTIMING
endif

all: nn

nn: src/nn_cuda.cu
	$(NVCC) $(NVCC_FLAGS) -o $@ $<

clean:
	rm -f nn

.PHONY: all clean
