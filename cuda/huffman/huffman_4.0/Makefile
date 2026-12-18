# Huffman 4.0: GPU histogram, block-level prefix scan and gather encoder
#
#   make              build ./huffman
#   make DEBUG=1      debug build
#   make ARCH=sm_90   pick the GPU architecture (default: detected from nvidia-smi)
#
# Run `make clean` before rebuilding with different options.

include ../../../common/make.config

CXX        ?= g++
CXX_FLAGS  := -O3 -Wall -std=c++14
NVCC_FLAGS := -O3 -arch=$(ARCH) -std=c++14 -Xcompiler -Wall

ifdef DEBUG
  NVCC_FLAGS += -g -G -DDEBUG
endif

OBJ  := build/main.o build/histogram.o build/encode_kernel.o build/encode_cpu.o
DEPS := $(wildcard src/*.h)

all: huffman

huffman: $(OBJ)
	$(NVCC) $(NVCC_FLAGS) -o $@ $^

build/%.o: src/%.cu $(DEPS) | build
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

build/%.o: src/%.cpp $(DEPS) | build
	$(CXX) $(CXX_FLAGS) -c $< -o $@

build:
	mkdir -p build

clean:
	rm -rf build huffman

.PHONY: all clean
