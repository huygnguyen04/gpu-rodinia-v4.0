# HotSpot 4.0: modern tiled stencils
#
#   make              build ./hotspot and ./hotspot_v1
#   make hotspot      v2: compile-time temporal blocking (K = 4 or 8), optional
#                     persistent kernel
#   make hotspot_v1   v1: re-engineered pyramid kernel, 32x32 tiles
#
#   make BLOCK=32     tile size of v1 (even, >= 4)
#   make HMV2_B=32    tile size of v2
#   make NCU=1        add -lineinfo for the Nsight Compute source view
#   make VERBOSE=1    print register and memory use of every kernel
#   make DEBUG=1      debug build
#   make ARCH=sm_90   pick the GPU architecture (default: detected from nvidia-smi)

include ../../../common/make.config

BLOCK  ?= 32
HMV2_B ?= 32

NVCC_FLAGS := -arch=$(ARCH) -std=c++17 --expt-relaxed-constexpr
ifdef DEBUG
  NVCC_FLAGS += -G -g -O0
else
  NVCC_FLAGS += -O3 -use_fast_math
endif
ifdef NCU
  NVCC_FLAGS += -lineinfo
endif
ifdef VERBOSE
  NVCC_FLAGS += --ptxas-options=-v
endif

HEADERS := src/cpu_reference.h src/timing.h

all: hotspot hotspot_v1

# -rdc=true and cudadevrt are needed by the persistent (grid-synchronised) kernel.
hotspot: src/hotspot_modern_v2.cu $(HEADERS)
	$(NVCC) $(NVCC_FLAGS) -DHMV2_B=$(HMV2_B) -rdc=true -o $@ $< -lcudadevrt

hotspot_v1: src/hotspot_modern.cu $(HEADERS)
	$(NVCC) $(NVCC_FLAGS) -DHM_BLOCK=$(BLOCK) -o $@ $<

clean:
	rm -f hotspot hotspot_v1 output*.out

.PHONY: all clean
