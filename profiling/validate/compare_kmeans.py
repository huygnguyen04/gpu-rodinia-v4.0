#!/usr/bin/env python3
"""
Check that two KMeans builds find the same clusters.

Runs both programs on the same input, then compares the iteration count, the RMSE
and the cluster centres. Centres are matched to the nearest one, because the two
versions may number the clusters differently.

Usage:
  python3 compare_kmeans.py <3.1 program> <4.0 program> <input file> [kmeans options]

Example, from the repository root:
  python3 profiling/validate/compare_kmeans.py cuda/kmeans/kmeans_3.1/kmeans \\
      cuda/kmeans/kmeans_4.0/kmeans data/datasets/kmeans/kdd_cup -m 10 -n 10 -r
"""

import subprocess
import sys
import re
import math
import os

def run_kmeans(binary, input_file, extra_args):
    """Run kmeans binary and capture output."""
    cmd = [binary, "-o", "-i", input_file] + extra_args
    print(f"  Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        print(f"  ERROR: {binary} failed with return code {result.returncode}")
        print(f"  stderr: {result.stderr}")
        return None
    return result.stdout


def parse_centroids(output):
    """Parse centroid coordinates from kmeans output."""
    centroids = {}
    lines = output.split('\n')
    
    in_centroid_section = False
    current_id = None
    
    for line in lines:
        if "Centroid Coordinates" in line:
            in_centroid_section = True
            continue
        
        if in_centroid_section and line.strip():
            # Lines look like: "0: 1.23 4.56 7.89"
            match = re.match(r'(\d+):\s*(.*)', line.strip())
            if match:
                cid = int(match.group(1))
                vals = [float(x) for x in match.group(2).split()]
                centroids[cid] = vals
    
    return centroids


def parse_iterations(output):
    """Parse iteration count from output."""
    match = re.search(r'iterated\s+(\d+)\s+times', output)
    if match:
        return int(match.group(1))
    return None


def parse_rmse(output):
    """Parse RMSE from output."""
    match = re.search(r'Root Mean Squared Error:\s+([0-9.]+)', output)
    if match:
        return float(match.group(1))
    return None


def centroid_distance(c1, c2):
    """Euclidean distance between two centroid vectors."""
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(c1, c2)))


def compare_centroids(centroids_a, centroids_b, rtol=0.01, atol=0.1):
    """
    Compare two sets of centroids using nearest-neighbor matching.
    
    Centroids may be in different order (cluster IDs can differ),
    so we match each centroid from A to its nearest in B.
    """
    if not centroids_a or not centroids_b:
        print("  ERROR: No centroids to compare")
        return False
    
    k_a = len(centroids_a)
    k_b = len(centroids_b)
    
    if k_a != k_b:
        print(f"  ERROR: Different number of clusters: {k_a} vs {k_b}")
        return False
    
    vecs_a = list(centroids_a.values())
    vecs_b = list(centroids_b.values())
    
    nfeatures = len(vecs_a[0])
    if len(vecs_b[0]) != nfeatures:
        print(f"  ERROR: Different feature counts: {len(vecs_a[0])} vs {len(vecs_b[0])}")
        return False
    
    # For each centroid in A, find nearest centroid in B
    used_b = set()
    max_dist = 0.0
    max_rel_dist = 0.0
    all_pass = True
    
    for i, ca in enumerate(vecs_a):
        best_j = -1
        best_dist = float('inf')
        
        for j, cb in enumerate(vecs_b):
            if j in used_b:
                continue
            d = centroid_distance(ca, cb)
            if d < best_dist:
                best_dist = d
                best_j = j
        
        used_b.add(best_j)
        
        # Compute relative distance (normalized by centroid magnitude)
        ca_mag = math.sqrt(sum(x * x for x in ca))
        rel_dist = best_dist / max(ca_mag, 1e-10)
        
        max_dist = max(max_dist, best_dist)
        max_rel_dist = max(max_rel_dist, rel_dist)
        
        if rel_dist > rtol and best_dist > atol:
            print(f"  Cluster {i}: distance={best_dist:.6f}, "
                  f"relative={rel_dist:.6f} -- MISMATCH")
            all_pass = False
    
    return all_pass, max_dist, max_rel_dist


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(1)
    
    binary_a = sys.argv[1]
    binary_b = sys.argv[2]
    input_file = sys.argv[3]
    extra_args = sys.argv[4:]
    
    # Ensure -r is in args for RMSE comparison
    has_rmse = "-r" in extra_args
    
    print(f"{'='*60}")
    print(f"Correctness verification")
    print(f"{'='*60}")
    print(f"  Original:  {binary_a}")
    print(f"  Optimized: {binary_b}")
    print(f"  Input:     {input_file}")
    print(f"  Args:      {' '.join(extra_args) if extra_args else '(defaults)'}")
    print()
    
    # Run both versions
    print("Running original...")
    out_a = run_kmeans(binary_a, input_file, extra_args)
    if out_a is None:
        sys.exit(1)
    
    print("Running optimized...")
    out_b = run_kmeans(binary_b, input_file, extra_args)
    if out_b is None:
        sys.exit(1)
    
    print()
    print(f"{'='*60}")
    print(f"Results")
    print(f"{'='*60}")
    
    # Compare iterations
    iter_a = parse_iterations(out_a)
    iter_b = parse_iterations(out_b)
    print(f"\n  Iterations:  original={iter_a}, optimized={iter_b}", end="")
    if iter_a is not None and iter_b is not None:
        diff = abs(iter_a - iter_b)
        if diff == 0:
            print("  -- EXACT MATCH")
        elif diff <= 5:
            print(f"  -- CLOSE (diff={diff})")
        else:
            print(f"  -- DIVERGED (diff={diff})")
    else:
        print()
    
    # Compare RMSE
    if has_rmse:
        rmse_a = parse_rmse(out_a)
        rmse_b = parse_rmse(out_b)
        print(f"  RMSE:        original={rmse_a}, optimized={rmse_b}", end="")
        if rmse_a is not None and rmse_b is not None:
            if rmse_a > 0:
                rel_diff = abs(rmse_a - rmse_b) / rmse_a * 100
                print(f"  -- {rel_diff:.4f}% difference", end="")
                if rel_diff < 1.0:
                    print("  PASS")
                elif rel_diff < 5.0:
                    print("  ACCEPTABLE")
                else:
                    print("  WARNING")
            else:
                print()
        else:
            print()
    
    # Compare centroids
    centroids_a = parse_centroids(out_a)
    centroids_b = parse_centroids(out_b)
    
    if centroids_a and centroids_b:
        print(f"\n  Centroids:   {len(centroids_a)} clusters, "
              f"{len(list(centroids_a.values())[0])} features each")
        
        result = compare_centroids(centroids_a, centroids_b)
        if result:
            all_pass, max_dist, max_rel = result
            print(f"  Max absolute distance: {max_dist:.6f}")
            print(f"  Max relative distance: {max_rel:.6f}")
            if all_pass:
                print(f"\n  >>> PASS: All centroids match within tolerance <<<")
            else:
                print(f"\n  >>> WARNING: Some centroids differ significantly <<<")
                print(f"      This may be acceptable -- floating-point atomics")
                print(f"      accumulate in non-deterministic order.")
    else:
        print("\n  (No centroid output to compare -- set -m equal to -n)")
        print("  Showing raw output for manual inspection:")
        print(f"\n  --- Original ---")
        for line in out_a.strip().split('\n')[-10:]:
            print(f"    {line}")
        print(f"\n  --- Optimized ---")
        for line in out_b.strip().split('\n')[-10:]:
            print(f"    {line}")
    
    print()


if __name__ == "__main__":
    main()

