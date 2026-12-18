# HotSpot 3.1: original Rodinia pyramid stencil
#
#   make                                  build ./hotspot (16x16 blocks)
#   make KERNEL_DIM="-DRD_WG_SIZE_0=32"   other block sizes
#   make DEBUG=1                          debug build
#   make ARCH=sm_90                       pick the GPU architecture (default: detected from nvidia-smi)

include ../../../common/make.config

NVCC_FLAGS := -arch=$(ARCH) $(KERNEL_DIM)
ifdef DEBUG
  NVCC_FLAGS += -g
endif

all: hotspot

hotspot: src/hotspot.cu
	$(NVCC) $(NVCC_FLAGS) -o $@ $<

clean:
	rm -f hotspot output*.out

.PHONY: all clean
