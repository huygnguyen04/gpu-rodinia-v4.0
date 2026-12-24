# Profiling

Scripts to time the CUDA benchmarks and to collect hardware counters with NVIDIA Nsight. They
work on any machine with an NVIDIA GPU and the CUDA Toolkit, with or without SLURM. The tools
`nsys` (Nsight Systems) and `ncu` (Nsight Compute) must be on your `PATH`; the analysis scripts
need Python 3 with pandas and matplotlib.

```
profiling/
  profile.sh          profile one of the modernized benchmarks, both versions side by side
  nsys.sh, ncu.sh     profile any program (profile.sh calls these)
  ncu_metrics.txt     hardware counters that ncu.sh exports
  slurm.sh            run profile.sh as a SLURM job
  hotspot_sweep.sh    time HotSpot over many grid sizes, without Nsight
  analysis/           turn raw profiles into tables and plots
  validate/           check that 3.1 and 4.0 give the same answers
```

## Profile a benchmark

```bash
# 1. Build both versions
make -C cuda/kmeans/kmeans_3.1
make -C cuda/kmeans/kmeans_4.0

# 2. Profile them: 5 timed runs with nsys, then one run with ncu
K=64 ./profiling/profile.sh kmeans both data/datasets/kmeans/kdd_cup

# 3. Make the tables and plots
python3 profiling/analysis/nsys_summary.py kmeans
python3 profiling/analysis/ncu_summary.py kmeans
```

The benchmark is `bfs`, `kmeans`, `huffman`, `nn` or `hotspot`, and the version `3.1`, `4.0` or
`both`. Without a dataset a small one from `data/datasets` is used. Run `profile.sh` without
arguments to see every setting. Often used:

| Setting | Meaning |
|---|---|
| `TOOLS=nsys` | Timing only. `ncu` replays every kernel many times and can be slow |
| `RUNS=3` | Number of timed runs |
| `NCU_ARGS="--launch-count 50"` | Profile only the first 50 kernel launches. The counters then say nothing about the rest |
| `SOURCES=1` | Number of BFS searches (default: 64 with nsys, 1 with ncu). Use few for road networks, they have thousands of levels |
| `K=64` | Clusters (kmeans) or neighbours (nn) |

Raw output goes to `results/<benchmark>/raw/<dataset>/<gpu>/<version>/`, which git ignores. The
tables and plots go to `results/<benchmark>/nsys/` and `results/<benchmark>/ncu/`.

## Profile any other program

```bash
./profiling/nsys.sh out/ ./cuda/gaussian/gaussian -s 1024 -q
./profiling/ncu.sh  out/ ./cuda/gaussian/gaussian -s 1024 -q
```

For the NVTX ranges of BFS, build `bfs_nvtx` with `make nvtx` and add `TRACE=cuda,nvtx`.

## On a SLURM cluster

Submit from the repository root. Cluster options go to `sbatch`, the rest to `profile.sh`:

```bash
sbatch -p gpu --constraint=h100 profiling/slurm.sh kmeans both
```

## Check the results

```bash
python3 profiling/validate/compare_kmeans.py cuda/kmeans/kmeans_3.1/kmeans \
        cuda/kmeans/kmeans_4.0/kmeans data/datasets/kmeans/kdd_cup -m 10 -n 10 -r
python3 profiling/validate/compare_hotspot.py output_3.1.out output_4.0.out
python3 profiling/validate/compare_nn.py          # needs the converted vectors, see data/generators/nn
cuda/bfs/bfs_4.0/bfs graph.txt -check             # BFS, the same for bfs_3.1
```

Huffman 4.0 checks itself against a CPU encoder in every run.
