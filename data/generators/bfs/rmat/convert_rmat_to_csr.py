#!/usr/bin/env python3
"""
Turn a PaRMAT edge list into an undirected graph in the Rodinia BFS format.

Usage: convert_rmat_to_csr.py <edge_list> <output> <nodes> [seed]

PaRMAT writes every edge once, from the lower to the higher node number. That is
not an undirected graph yet, and low numbers are always the nodes with the most
edges. So this script, as Graph500 asks for:

  1. renumbers the nodes at random (the seed fixes the order),
  2. stores every edge in both directions,
  3. drops self-loops and repeated edges.

The start node in the file is a random node that has at least one edge.
The file format is described in ../README.md.
"""

import sys

import numpy as np

INT32_MAX = 2**31 - 1
CHUNK = 1 << 20  # lines written at a time


def to_undirected_csr(edges, nodes, rng):
    """Return (row offsets, neighbours) of the renumbered, undirected graph."""
    new_id = rng.permutation(nodes)
    src, dst = new_id[edges[:, 0]], new_id[edges[:, 1]]
    keep = src != dst
    src, dst = src[keep], dst[keep]

    # One number per stored edge, so that sorting groups the edges by node
    keys = np.concatenate([src * nodes + dst, dst * nodes + src])
    del src, dst, keep
    keys.sort()
    if len(keys):
        keys = keys[np.concatenate([[True], keys[1:] != keys[:-1]])]

    offsets = np.zeros(nodes + 1, dtype=np.int64)
    np.cumsum(np.bincount(keys // nodes, minlength=nodes), out=offsets[1:])
    return offsets, (keys % nodes).astype(np.int32)


def write_rodinia(path, offsets, neighbours, source):
    """Write the graph as text, see ../README.md."""
    nodes, degrees = len(offsets) - 1, np.diff(offsets)
    with open(path, "w", newline="\n") as f:
        f.write(f"{nodes}\n")
        for i in range(0, nodes, CHUNK):
            start, count = offsets[i:min(i + CHUNK, nodes)].tolist(), degrees[i:i + CHUNK].tolist()
            f.write("".join(f"{s} {c}\n" for s, c in zip(start, count)))
        f.write(f"\n{source}\n\n{len(neighbours)}\n")
        for i in range(0, len(neighbours), CHUNK):
            f.write("".join(f"{v} 1\n" for v in neighbours[i:i + CHUNK].tolist()))


def main():
    if len(sys.argv) not in (4, 5):
        sys.exit(__doc__.strip())
    edge_list, output, nodes = sys.argv[1], sys.argv[2], int(sys.argv[3])
    rng = np.random.default_rng(int(sys.argv[4]) if len(sys.argv) == 5 else 1)

    edges = np.loadtxt(edge_list, dtype=np.int64, ndmin=2)
    if edges.size == 0 or edges.shape[1] != 2:
        sys.exit(f"Error: {edge_list} is not a list of edges")
    if edges.min() < 0 or edges.max() >= nodes:
        sys.exit(f"Error: {edge_list} has node numbers outside 0 to {nodes - 1}")

    offsets, neighbours = to_undirected_csr(edges, nodes, rng)
    # The BFS programs keep edge numbers in 32-bit integers
    if len(neighbours) > INT32_MAX:
        sys.exit(f"Error: {len(neighbours):,} stored edges, the BFS programs can read {INT32_MAX:,}")

    degrees = np.diff(offsets)
    source = int(rng.choice(np.flatnonzero(degrees)))
    write_rodinia(output, offsets, neighbours, source)
    print(f"{output}: {nodes:,} nodes, {len(neighbours) // 2:,} undirected edges "
          f"({len(neighbours):,} stored), largest degree {degrees.max():,}, start node {source}")


if __name__ == "__main__":
    main()
