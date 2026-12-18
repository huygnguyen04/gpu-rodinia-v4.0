include common/make.config

RODINIA_BASE_DIR := $(shell pwd)

CUDA_BIN_DIR := $(RODINIA_BASE_DIR)/bin/linux/cuda
OMP_BIN_DIR := $(RODINIA_BASE_DIR)/bin/linux/omp
OPENCL_BIN_DIR := $(RODINIA_BASE_DIR)/bin/linux/opencl

# Paths are relative to cuda/. The modernized benchmarks have a _3.1 (original) and a
# _4.0 (modern) version; benchmarks that are not maintained live in cuda/cuda_unused/.
MODERN_DIRS := bfs/bfs_3.1 bfs/bfs_4.0 kmeans/kmeans_3.1 kmeans/kmeans_4.0 huffman/huffman_3.1 huffman/huffman_4.0 nn/nn_3.1 nn/nn_4.0 hotspot/hotspot_3.1 hotspot/hotspot_4.0
CUDA_DIRS := $(MODERN_DIRS) cuda_unused/backprop cfd gaussian cuda_unused/heartwall lavaMD cuda_unused/leukocyte lud nw cuda_unused/srad streamcluster particlefilter pathfinder mummergpu
OMP_DIRS  := backprop bfs cfd		   heartwall hotspot kmeans lavaMD leukocyte lud nn nw srad streamcluster particlefilter pathfinder mummergpu
OCL_DIRS  := backprop bfs cfd gaussian heartwall hotspot kmeans lavaMD leukocyte lud nn	nw srad streamcluster particlefilter pathfinder

.PHONY: all CUDA OMP OPENCL clean CUDA_clean OMP_clean OCL_clean

all: CUDA OMP OPENCL

CUDA: 
	mkdir -p $(CUDA_BIN_DIR)
	cd cuda/bfs/bfs_3.1;		make;	cp bfs $(CUDA_BIN_DIR)/bfs_3.1
	cd cuda/bfs/bfs_4.0;		make;	cp bfs $(CUDA_BIN_DIR)/bfs_4.0
	cd cuda/kmeans/kmeans_3.1;	make;	cp kmeans $(CUDA_BIN_DIR)/kmeans_3.1
	cd cuda/kmeans/kmeans_4.0;	make;	cp kmeans $(CUDA_BIN_DIR)/kmeans_4.0
	cd cuda/huffman/huffman_3.1;	make;	cp huffman $(CUDA_BIN_DIR)/huffman_3.1
	cd cuda/huffman/huffman_4.0;	make;	cp huffman $(CUDA_BIN_DIR)/huffman_4.0
	cd cuda/nn/nn_3.1;		make;	cp nn $(CUDA_BIN_DIR)/nn_3.1
	cd cuda/nn/nn_4.0;		make;	cp nn $(CUDA_BIN_DIR)/nn_4.0
	cd cuda/hotspot/hotspot_3.1;	make;	cp hotspot $(CUDA_BIN_DIR)/hotspot_3.1
	cd cuda/hotspot/hotspot_4.0;	make;	cp hotspot $(CUDA_BIN_DIR)/hotspot_4.0
	cd cuda/cuda_unused/backprop;	make;	cp backprop $(CUDA_BIN_DIR)
	cd cuda/cfd;			make;	cp euler3d euler3d_double pre_euler3d pre_euler3d_double $(CUDA_BIN_DIR)
	cd cuda/gaussian;		make;	cp gaussian $(CUDA_BIN_DIR)
	cd cuda/cuda_unused/heartwall;	make;	cp heartwall $(CUDA_BIN_DIR)
	cd cuda/lavaMD;			make;	cp lavaMD $(CUDA_BIN_DIR)
	cd cuda/cuda_unused/leukocyte;	make;	cp CUDA/leukocyte $(CUDA_BIN_DIR)
	cd cuda/lud;			make;	cp cuda/lud_cuda $(CUDA_BIN_DIR)
	cd cuda/nw;			make;	cp needle $(CUDA_BIN_DIR)
	cd cuda/cuda_unused/srad/srad_v1;	make;	cp srad $(CUDA_BIN_DIR)/srad_v1
	cd cuda/cuda_unused/srad/srad_v2;	make;   cp srad $(CUDA_BIN_DIR)/srad_v2
	cd cuda/streamcluster;		make;	cp sc_gpu $(CUDA_BIN_DIR)
	cd cuda/particlefilter;		make;	cp particlefilter_naive particlefilter_float $(CUDA_BIN_DIR)       
	cd cuda/pathfinder;		make;	cp pathfinder $(CUDA_BIN_DIR)
	cd cuda/mummergpu;		make;	cp bin/mummergpu $(CUDA_BIN_DIR)
	cd cuda/hybridsort;              make;   cp hybridsort $(CUDA_BIN_DIR)
	cd cuda/cuda_unused/dwt2d;       make;   cp dwt2d  $(CUDA_BIN_DIR)
	
	
OMP:
	mkdir -p $(OMP_BIN_DIR)
	cd openmp/backprop;				make;	cp backprop $(OMP_BIN_DIR)
	cd openmp/bfs;					make;	cp bfs $(OMP_BIN_DIR)
	cd openmp/cfd;					make;	cp euler3d_cpu euler3d_cpu_double pre_euler3d_cpu pre_euler3d_cpu_double $(OMP_BIN_DIR)
	cd openmp/heartwall;				make;	cp heartwall $(OMP_BIN_DIR)
	cd openmp/hotspot;				make;	cp hotspot $(OMP_BIN_DIR)
	cd openmp/kmeans/kmeans_openmp;			make;	cp kmeans $(OMP_BIN_DIR)
	cd openmp/lavaMD;				make;	cp lavaMD $(OMP_BIN_DIR)
	cd openmp/leukocyte;				make;	cp OpenMP/leukocyte $(OMP_BIN_DIR)
	cd openmp/lud;					make;	cp omp/lud_omp $(OMP_BIN_DIR)
	cd openmp/nn;					make;	cp nn $(OMP_BIN_DIR)
	cd openmp/nw;					make;	cp needle $(OMP_BIN_DIR)
	cd openmp/srad/srad_v1;				make;	cp srad $(OMP_BIN_DIR)/srad_v1
	cd openmp/srad/srad_v2;				make;   cp srad $(OMP_BIN_DIR)/srad_v2
	cd openmp/streamcluster;			make;	cp sc_omp $(OMP_BIN_DIR)
	cd openmp/particlefilter;			make;	cp particle_filter $(OMP_BIN_DIR)
	cd openmp/pathfinder;				make;	cp pathfinder $(OMP_BIN_DIR)
	cd openmp/mummergpu;				make;	cp bin/mummergpu $(OMP_BIN_DIR)

OPENCL:
	mkdir -p $(OPENCL_BIN_DIR)
	cd opencl/backprop;			make;	cp backprop     $(OPENCL_BIN_DIR)
	cd opencl/bfs;				make;	cp bfs		$(OPENCL_BIN_DIR)
	cd opencl/b+tree;			make;	cp b+tree	$(OPENCL_BIN_DIR)
	cd opencl/cfd;				make;	cp euler3d	$(OPENCL_BIN_DIR)
	cd opencl/hotspot;			make;	cp hotspot	$(OPENCL_BIN_DIR)
	cd opencl/kmeans;			make;	cp kmeans	$(OPENCL_BIN_DIR)
	cd opencl/lavaMD;			make;	cp lavaMD	$(OPENCL_BIN_DIR)
	cd opencl/leukocyte;			make;	cp OpenCL/leukocyte	$(OPENCL_BIN_DIR)
	cd opencl/lud/ocl;			make;	cp lud		$(OPENCL_BIN_DIR)
	cd opencl/myocyte;			make;	cp myocyte	$(OPENCL_BIN_DIR)
	cd opencl/nw;				make;	cp nw		$(OPENCL_BIN_DIR)
	cd opencl/srad;				make;	cp srad		$(OPENCL_BIN_DIR)
	cd opencl/streamcluster;		make;	cp streamcluster	$(OPENCL_BIN_DIR)
	cd opencl/pathfinder;			make;	cp pathfinder	$(OPENCL_BIN_DIR)
	cd opencl/particlefilter;		make;	cp OCL_particlefilter_naive OCL_particlefilter_single OCL_particlefilter_double $(OPENCL_BIN_DIR)
	cd opencl/gaussian;			make;	cp gaussian	$(OPENCL_BIN_DIR)
	cd opencl/nn;				make;	cp nn	$(OPENCL_BIN_DIR)
	cd opencl/heartwall;		        make;	cp heartwall	$(OPENCL_BIN_DIR)
	cd opencl/hybridsort;              	make;   cp hybridsort $(CUDA_BIN_DIR)
	cd opencl/dwt2d;                   	make;   cp dwt2d  $(CUDA_BIN_DIR)
	
clean: CUDA_clean OMP_clean OCL_clean

CUDA_clean:
	rm -f $(CUDA_BIN_DIR)/*
	for dir in $(CUDA_DIRS) ; do (cd cuda/$$dir && $(MAKE) clean) ; done
	
OMP_clean:
	rm -f $(OMP_BIN_DIR)/*
	for dir in $(OMP_DIRS) ; do (cd openmp/$$dir && $(MAKE) clean) ; done

OCL_clean:
	rm -f $(OPENCL_BIN_DIR)/*
	for dir in $(OCL_DIRS) ; do (cd opencl/$$dir && $(MAKE) clean) ; done
