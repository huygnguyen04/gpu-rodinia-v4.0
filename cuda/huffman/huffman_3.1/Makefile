# Huffman 3.1: original Rodinia encoder (PAVLE)
#
#   make              build ./huffman
#   make TESTING=1    also encode on the CPU and check the GPU output bit for bit
#   make CACHECWLUT=1 cache the codeword table in shared memory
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
ifdef TESTING
  NVCC_FLAGS += -DTESTING
endif
ifdef CACHECWLUT
  NVCC_FLAGS += -DCACHECWLUT
endif

# main_test_cu.cu #includes the other .cu files, so they are only dependencies.
OBJ  := build/main_test_cu.o build/cpuencode.o build/stats_logger.o
DEPS := $(wildcard src/*.h src/*.cu)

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
