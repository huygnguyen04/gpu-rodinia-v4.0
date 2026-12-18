#!/usr/bin/env python3
"""
Convert .fvecs (ANN benchmark format) to K-Means format
Usage: python3 convert_fvecs.py input.fvecs output.txt [max_vectors]
"""

import struct
import sys
import os

def read_fvecs(filename, max_vectors=None):
    """
    Read .fvecs file format
    
    Format: [d (int)] [vector components (d floats)] repeated
    
    Args:
        filename: Path to .fvecs file
        max_vectors: Maximum number of vectors to read (None = all)
    
    Returns:
        list of lists: Each inner list is a vector
        int: dimension of vectors
    """
    vectors = []
    dimension = None
    
    print(f"Reading {filename}...")
    
    with open(filename, 'rb') as f:
        vec_count = 0
        
        while True:
            # Read dimension (4 bytes, little-endian int)
            dim_bytes = f.read(4)
            if not dim_bytes:
                break  # EOF
            
            d = struct.unpack('<i', dim_bytes)[0]
            
            # Set dimension on first vector
            if dimension is None:
                dimension = d
                print(f"  Vector dimension: {dimension}")
            elif d != dimension:
                print(f"Warning: Inconsistent dimension at vector {vec_count}: {d} != {dimension}")
            
            # Read vector components (d floats, 4 bytes each)
            vec_bytes = f.read(d * 4)
            if len(vec_bytes) != d * 4:
                print(f"Warning: Incomplete vector at position {vec_count}")
                break
            
            # Unpack floats (little-endian)
            vector = struct.unpack(f'<{d}f', vec_bytes)
            vectors.append(vector)
            
            vec_count += 1
            
            # Progress reporting
            if vec_count % 50000 == 0:
                print(f"  Read {vec_count:,} vectors...")
            
            # Check max limit
            if max_vectors and vec_count >= max_vectors:
                print(f"  Reached limit of {max_vectors:,} vectors")
                break
    
    print(f"Read {len(vectors):,} vectors × {dimension} dimensions")
    return vectors, dimension


def write_kmeans_format(vectors, dimension, output_file):
    """
    Write vectors in K-Means ASCII format
    
    Format: ID feat1 feat2 ... featN
    The ID column is required because kmeans always skips the first
    token on each line (treats it as an object identifier).
    """
    npoints = len(vectors)
    
    print(f"\nWriting {output_file}...")
    print(f"  Format: {npoints:,} points × {dimension} features")
    
    with open(output_file, 'w') as f:
        # Header: number of points
        # f.write(f"{npoints}\n")
        
        # Header: number of features
        # f.write(f"{dimension}\n")
        
        # Data: ID followed by space-separated values
        for i, vec in enumerate(vectors):
            # Prepend numeric ID (kmeans skips the first token on each line)
            line = f'{i+1} ' + ' '.join(f'{x:.6f}' for x in vec)
            f.write(line + '\n')
            
            if (i + 1) % 50000 == 0:
                print(f"  Wrote {i + 1:,} vectors...")
    
    print(f"Conversion complete!")


def write_kmeans_binary(vectors, dimension, output_file):
    """
    Write vectors in K-Means binary format (faster for large datasets)
    
    Format:
        4 bytes: number of points (int)
        4 bytes: number of features (int)
        npoints * nfeatures * 4 bytes: float data
    """
    import numpy as np
    
    npoints = len(vectors)
    
    print(f"\nWriting binary {output_file}...")
    print(f"  Format: {npoints:,} points × {dimension} features")
    
    # Convert to numpy array
    data = np.array(vectors, dtype=np.float32)
    
    with open(output_file, 'wb') as f:
        # Write header
        np.array([npoints], dtype=np.int32).tofile(f)
        np.array([dimension], dtype=np.int32).tofile(f)
        
        # Write data
        data.tofile(f)
    
    print(f"Binary conversion complete!")
    print(f"  Size: {os.path.getsize(output_file) / 1024 / 1024:.2f} MB")


def main():
    if len(sys.argv) < 3:
        print("Convert .fvecs (ANN benchmark) to K-Means format")
        print("\nUsage:")
        print("  python3 convert_fvecs.py <input.fvecs> <output.txt> [max_vectors] [--binary]")
        print("\nExamples:")
        print("  # Convert SIFT small (10k vectors)")
        print("  python3 convert_fvecs.py siftsmall_base.fvecs sift_10k.txt")
        print()
        print("  # Convert first 100k vectors from SIFT1M")
        print("  python3 convert_fvecs.py sift_base.fvecs sift_100k.txt 100000")
        print()
        print("  # Convert full SIFT1M (1M vectors)")
        print("  python3 convert_fvecs.py sift_base.fvecs sift_1m.txt")
        print()
        print("  # Convert to binary format (faster loading)")
        print("  python3 convert_fvecs.py sift_base.fvecs sift_1m.bin --binary")
        print()
        print("Available datasets:")
        print("  SIFT10K:  10,000 vectors × 128 dim")
        print("  SIFT1M:   1,000,000 vectors × 128 dim")
        print("  GIST1M:   1,000,000 vectors × 960 dim")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    
    # Parse optional arguments
    max_vectors = None
    binary_mode = False
    
    for arg in sys.argv[3:]:
        if arg == '--binary':
            binary_mode = True
        else:
            try:
                max_vectors = int(arg)
            except ValueError:
                print(f"Warning: Unknown argument '{arg}', ignoring")
    
    # Check input file exists
    if not os.path.exists(input_file):
        print(f"Error: Input file not found: {input_file}")
        sys.exit(1)
    
    # Read .fvecs file
    vectors, dimension = read_fvecs(input_file, max_vectors)
    
    if len(vectors) == 0:
        print("Error: No vectors read from file")
        sys.exit(1)
    
    # Write output
    if binary_mode:
        write_kmeans_binary(vectors, dimension, output_file)
        print(f"\nRun with: ./kmeans -i {output_file} -b -n <k> -m <k>")
    else:
        write_kmeans_format(vectors, dimension, output_file)
        print(f"\nRun with: ./kmeans -i {output_file} -n <k> -m <k>")
    
    # File size info
    input_size = os.path.getsize(input_file) / 1024 / 1024
    output_size = os.path.getsize(output_file) / 1024 / 1024
    print(f"\nFile sizes:")
    print(f"  Input:  {input_size:.2f} MB")
    print(f"  Output: {output_size:.2f} MB")


if __name__ == "__main__":
    main()
