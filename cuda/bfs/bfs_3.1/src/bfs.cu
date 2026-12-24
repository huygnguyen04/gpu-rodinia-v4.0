/***********************************************************************************
  Implementing Breadth first search on CUDA using algorithm given in HiPC'07
  paper "Accelerating Large Graph Algorithms on the GPU using CUDA"

  Copyright (c) 2008 International Institute of Information Technology - Hyderabad. 
  All rights reserved.

  Permission to use, copy, modify and distribute this software and its documentation for 
  educational purpose is hereby granted without fee, provided that the above copyright 
  notice and this permission notice appear in all copies of this software and that you do 
  not sell the software.

  THE SOFTWARE IS PROVIDED "AS IS" AND WITHOUT WARRANTY OF ANY KIND,EXPRESS, IMPLIED OR 
  OTHERWISE.

  Created by Pawan Harish.
 ************************************************************************************/
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda.h>

#include "bfs_common.h"

#define MAX_THREADS_PER_BLOCK 512

#define CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
	fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
	exit(1); } } while (0)

//Structure to hold a node information
struct Node
{
	int starting;
	int no_of_edges;
};

#include "kernel.cu"
#include "kernel2.cu"

//The graph on the host, in pinned memory so that copies to the GPU run at full speed
struct Graph
{
	int no_of_nodes, edge_list_size, source;
	Node* nodes;
	int* edges;
};

//The graph and the state of a search on the GPU
struct Device
{
	Node* graph_nodes;
	int* graph_edges;
	bool *graph_mask, *updating_graph_mask, *graph_visited;
	int* cost;
	bool* over;
};

void ReadError(const char* path)
{
	fprintf(stderr, "Error reading graph file %s\n", path);
	exit(1);
}

Graph ReadGraph(const char* path)
{
	Graph g;
	FILE* fp = fopen(path, "r");
	if (!fp || fscanf(fp, "%d", &g.no_of_nodes) != 1) ReadError(path);

	CUDA_CHECK(cudaMallocHost((void**) &g.nodes, sizeof(Node)*g.no_of_nodes));
	for (int i = 0; i < g.no_of_nodes; i++)
		if (fscanf(fp, "%d %d", &g.nodes[i].starting, &g.nodes[i].no_of_edges) != 2) ReadError(path);

	if (fscanf(fp, "%d %d", &g.source, &g.edge_list_size) != 2) ReadError(path);
	if (g.source < 0 || g.source >= g.no_of_nodes) ReadError(path);

	CUDA_CHECK(cudaMallocHost((void**) &g.edges, sizeof(int)*g.edge_list_size));
	int cost;
	for (int i = 0; i < g.edge_list_size; i++)
		if (fscanf(fp, "%d %d", &g.edges[i], &cost) != 2) ReadError(path);

	fclose(fp);
	return g;
}

////////////////////////////////////////////////////////////////////////////////
//One breadth first search. Returns the number of levels.
////////////////////////////////////////////////////////////////////////////////
int BFSGraph(const Device& d, int no_of_nodes, int source)
{
	//Make execution Parameters according to the number of nodes
	//Distribute threads across multiple Blocks if necessary
	int num_of_blocks = 1;
	int num_of_threads_per_block = no_of_nodes;
	if (no_of_nodes > MAX_THREADS_PER_BLOCK)
	{
		num_of_blocks = (int)ceil(no_of_nodes/(double)MAX_THREADS_PER_BLOCK);
		num_of_threads_per_block = MAX_THREADS_PER_BLOCK;
	}
	dim3 grid(num_of_blocks, 1, 1);
	dim3 threads(num_of_threads_per_block, 1, 1);

	{
		NVTX_RANGE("Reset");
		CUDA_CHECK(cudaMemset(d.graph_mask, 0, sizeof(bool)*no_of_nodes));
		CUDA_CHECK(cudaMemset(d.updating_graph_mask, 0, sizeof(bool)*no_of_nodes));
		CUDA_CHECK(cudaMemset(d.graph_visited, 0, sizeof(bool)*no_of_nodes));
		CUDA_CHECK(cudaMemset(d.cost, 0xFF, sizeof(int)*no_of_nodes));  //-1 = not reached

		//set the source node as true in the mask
		CUDA_CHECK(cudaMemset(d.graph_mask + source, 1, sizeof(bool)));
		CUDA_CHECK(cudaMemset(d.graph_visited + source, 1, sizeof(bool)));
		CUDA_CHECK(cudaMemset(d.cost + source, 0, sizeof(int)));
	}

	int k = 0;
	bool stop;
	//Call the Kernel untill all the elements of Frontier are not false
	do
	{
		NVTX_RANGE("Level");
		//if no thread changes this value then the loop stops
		stop = false;
		CUDA_CHECK(cudaMemcpy(d.over, &stop, sizeof(bool), cudaMemcpyHostToDevice));

		Kernel<<< grid, threads, 0 >>>(d.graph_nodes, d.graph_edges, d.graph_mask, d.updating_graph_mask, d.graph_visited, d.cost, no_of_nodes);
		Kernel2<<< grid, threads, 0 >>>(d.graph_mask, d.updating_graph_mask, d.graph_visited, d.over, no_of_nodes);

		CUDA_CHECK(cudaMemcpy(&stop, d.over, sizeof(bool), cudaMemcpyDeviceToHost));
		k++;
	}
	while (stop);
	return k;
}

////////////////////////////////////////////////////////////////////////////////
// Main Program
////////////////////////////////////////////////////////////////////////////////
int main(int argc, char** argv)
{
	BfsOptions options = parse_bfs_options(argc, argv);

	printf("Reading %s\n", options.graph);
	Graph g = ReadGraph(options.graph);
	const int n = g.no_of_nodes;
	printf("Graph: %d nodes, %d stored edges\n", n, g.edge_list_size);

	auto neighbours = [&](int v) {
		const int* first = g.edges + g.nodes[v].starting;
		return Neighbours{first, first + g.nodes[v].no_of_edges};
	};

	Device d;
	CUDA_CHECK(cudaMalloc((void**) &d.graph_nodes, sizeof(Node)*n));
	CUDA_CHECK(cudaMalloc((void**) &d.graph_edges, sizeof(int)*g.edge_list_size));
	CUDA_CHECK(cudaMalloc((void**) &d.graph_mask, sizeof(bool)*n));
	CUDA_CHECK(cudaMalloc((void**) &d.updating_graph_mask, sizeof(bool)*n));
	CUDA_CHECK(cudaMalloc((void**) &d.graph_visited, sizeof(bool)*n));
	CUDA_CHECK(cudaMalloc((void**) &d.cost, sizeof(int)*n));
	CUDA_CHECK(cudaMalloc((void**) &d.over, sizeof(bool)));
	int* h_cost;
	CUDA_CHECK(cudaMallocHost((void**) &h_cost, sizeof(int)*n));

	double start = now_ms();
	{
		NVTX_RANGE("Copy graph to GPU");
		CUDA_CHECK(cudaMemcpy(d.graph_nodes, g.nodes, sizeof(Node)*n, cudaMemcpyHostToDevice));
		CUDA_CHECK(cudaMemcpy(d.graph_edges, g.edges, sizeof(int)*g.edge_list_size, cudaMemcpyHostToDevice));
		CUDA_CHECK(cudaDeviceSynchronize());
	}
	double graph_copy_ms = now_ms() - start;

	std::vector<int> sources = pick_sources(n, neighbours, g.source, options.searches);
	if (sources.size() > 1)
	{
		NVTX_RANGE("Warm-up");   //not timed: CUDA loads the kernels when they first run
		BFSGraph(d, n, sources[0]);
	}

	BfsReport report;
	bool correct = true;
	for (size_t i = 0; i < sources.size(); i++)
	{
		start = now_ms();
		int levels;
		{
			NVTX_RANGE("Search");
			levels = BFSGraph(d, n, sources[i]);
		}
		double searched = now_ms();
		{
			NVTX_RANGE("Copy result to host");
			CUDA_CHECK(cudaMemcpy(h_cost, d.cost, sizeof(int)*n, cudaMemcpyDeviceToHost));
		}
		double copied = now_ms();

		report.add(n, neighbours, sources[i], h_cost, levels, searched - start, copied - searched);
		if (options.check) correct = check_distances(n, neighbours, sources[i], h_cost) && correct;
		if (i == 0) write_distances("result.txt", h_cost, n);
	}
	report.print(graph_copy_ms, (double)sizeof(Node)*n + (double)sizeof(int)*g.edge_list_size);
	if (options.check) printf("Check:                %s\n", correct ? "all distances are correct" : "FAILED");

	cudaFree(d.graph_nodes);
	cudaFree(d.graph_edges);
	cudaFree(d.graph_mask);
	cudaFree(d.updating_graph_mask);
	cudaFree(d.graph_visited);
	cudaFree(d.cost);
	cudaFree(d.over);
	cudaFreeHost(g.nodes);
	cudaFreeHost(g.edges);
	cudaFreeHost(h_cost);
	return correct ? 0 : 1;
}
