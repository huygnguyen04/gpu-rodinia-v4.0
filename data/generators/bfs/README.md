# BFS graphs

Three ways to get a graph. Everything is written to `data/datasets/bfs/`.
Ready-made graphs are on [Box](https://virginia.box.com/s/gvyjdq8qt9ei0ojyd3itokngq7pr2al2).

| Folder | Graphs | Command |
|---|---|---|
| `random/` | Original Rodinia random graphs, 2 to 4 edges per node | `bash random/generate.sh 64k 1M` |
| `rmat/` | Undirected RMAT graphs with the Graph500 parameters (0.57, 0.19, 0.19) [1] | `bash rmat/generate.sh sparse 1M 8M` |
| `real_graphs/` | Converter for SNAP [2], DIMACS-10 [3, 4] and Network Repository [5] files | see below |

`sparse` means 8 undirected edges per node and `dense` means 64. Without sizes, a script makes
its full list of sizes.

For RMAT, every edge is stored in both directions and the nodes are numbered at random. RMAT files
made with the generator before December 2026 have neither, and a search from most nodes reaches only
a part of the graph. Make them again. PaRMAT picks new random edges on every run, so keep the file
if you want to repeat a measurement.

The BFS programs read at most 2,147,483,647 stored edges. The largest sizes in the lists, 32M nodes
for `sparse` and 8M for `dense`, stay below that.

### Converting a real graph

```bash
cd data/generators/bfs/real_graphs
python3 convert_dataset_to_csr.py web-Google.txt.gz ../../../datasets/bfs/web-Google.txt \
    --undirected --relabel --format rodinia --source 0
```

It reads edge lists, plain or compressed (`.gz`, `.bz2`). Use `--one-based` if node numbers
start at 1. Used so far with cit-Patents, roadNet-CA, soc-LiveJournal1, web-Google, asia_osm,
coAuthorDBLP, coPaperDBLP and nlpkkt200.

### Requirements

* `random/`: g++. `graphgen.py` does the same without a compiler, but slower.
* `rmat/`: Linux, Python 3 and NumPy. `PaRMAT_gen` comes from
  [PaRMAT](https://github.com/farkhor/PaRMAT).

## File format

```
<number of nodes>
<index of first edge> <number of edges>     one line per node

<source node>

<number of edges>
<destination> <weight>                      one line per edge
```

## References

1. F. Khorasani, R. Gupta, L. N. Bhuyan, "Scalable SIMD-Efficient Graph Processing on GPUs," PACT 2015.
2. J. Leskovec, A. Krevl, "SNAP Datasets: Stanford Large Network Dataset Collection," 2014. http://snap.stanford.edu/data
3. D. A. Bader et al., "Benchmarking for Graph Clustering and Partitioning," Encyclopedia of Social Network Analysis and Mining, Springer, 2014.
4. D. A. Bader et al. (eds.), *Graph Partitioning and Graph Clustering: 10th DIMACS Implementation Challenge*, AMS, 2013.
5. R. A. Rossi, N. K. Ahmed, "The Network Data Repository," AAAI 2015. https://networkrepository.com
