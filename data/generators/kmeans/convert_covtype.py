#!/usr/bin/env python3
"""
Convert Covertype CSV to K-Means ASCII format
Usage: python3 convert_covtype.py covtype.data output.txt [max_rows]
"""

import sys
import csv

def convert_covtype(input_file, output_file, max_rows=None):
    """
    Convert Covertype CSV to K-Means format
    
    Args:
        input_file: Path to covtype.data
        output_file: Path to output file
        max_rows: Maximum number of rows to convert (None = all)
    """
    print(f"Reading {input_file}...")
    
    # Read all data (or subset)
    data = []
    with open(input_file, 'r') as f:
        reader = csv.reader(f)
        for i, row in enumerate(reader):
            if max_rows and i >= max_rows:
                break
            
            # Remove the last column (class label)
            # Keep only the 54 features
            features = row[:-1]  
            data.append(features)
            
            if (i + 1) % 50000 == 0:
                print(f"  Read {i + 1} rows...")
    
    npoints = len(data)
    nfeatures = len(data[0]) if data else 0
    
    print(f"\nDataset info:")
    print(f"  Points: {npoints:,}")
    print(f"  Features: {nfeatures}")
    
    # Write in K-Means format
    print(f"\nWriting to {output_file}...")
    with open(output_file, 'w') as f:
        # First line: number of points
        # f.write(f"{npoints}\n")
        # Second line: number of features  
        # f.write(f"{nfeatures}\n")
        
        # Data lines: ID followed by space-separated features
        # The ID column is required because kmeans always skips the first
        # token on each line (treats it as an object identifier).
        for i, features in enumerate(data):
            f.write(f"{i+1} " + " ".join(features) + "\n")
            
            if (i + 1) % 50000 == 0:
                print(f"  Wrote {i + 1} rows...")
    
    print(f"\nConversion complete!")
    print(f"  Output: {output_file}")
    print(f"  Size: {npoints:,} points × {nfeatures} features")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python3 convert_covtype.py <input.csv> <output.txt> [max_rows]")
        print("\nExamples:")
        print("  # Convert first 10,000 rows")
        print("  python3 convert_covtype.py covtype.data covtype_10k.txt 10000")
        print("\n  # Convert first 100,000 rows")
        print("  python3 convert_covtype.py covtype.data covtype_100k.txt 100000")
        print("\n  # Convert all rows (581,012)")
        print("  python3 convert_covtype.py covtype.data covtype_full.txt")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    max_rows = int(sys.argv[3]) if len(sys.argv) > 3 else None
    
    convert_covtype(input_file, output_file, max_rows)
