#!/usr/bin/env python3
"""
Convert HIGGS CSV to K-Means Rodinia format
Usage: python3 convert_higgs.py HIGGS.csv output.txt [max_rows]
"""

import sys
import csv

def convert_higgs(input_file, output_file, max_rows=None):
    """
    Convert HIGGS CSV to K-Means format
    
    HIGGS format:
        Column 0: Label (0 or 1) - REMOVE for clustering
        Columns 1-28: 28 features - USE for clustering
    
    K-Means format:
        ID feature1 feature2 ... feature28
    
    Args:
        input_file: Path to HIGGS.csv
        output_file: Path to output file
        max_rows: Maximum number of rows to convert (None = all)
    """
    print(f"Reading {input_file}...")
    
    # Read data
    data = []
    with open(input_file, 'r') as f:
        reader = csv.reader(f)
        for i, row in enumerate(reader):
            if max_rows and i >= max_rows:
                break
            
            # Skip label (first column), keep features (columns 1-28)
            features = row[1:]  # Remove label at position 0
            data.append(features)
            
            if (i + 1) % 100000 == 0:
                print(f"  Read {i + 1} rows...")
    
    npoints = len(data)
    nfeatures = len(data[0]) if data else 0
    
    print(f"\nDataset info:")
    print(f"  Points: {npoints:,}")
    print(f"  Features: {nfeatures}")
    
    # Write in K-Means format with IDs
    print(f"\nWriting to {output_file}...")
    with open(output_file, 'w') as f:
        for i, features in enumerate(data):
            # ID (row number starting from 1) + space-separated features
            f.write(f"{i+1} " + " ".join(features) + "\n")
            
            if (i + 1) % 100000 == 0:
                print(f"  Wrote {i + 1} rows...")
    
    print(f"\nConversion complete!")
    print(f"  Output: {output_file}")
    print(f"  Size: {npoints:,} points × {nfeatures} features")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Convert HIGGS CSV to K-Means Rodinia format")
        print("\nUsage:")
        print("  python3 convert_higgs.py <HIGGS.csv> <output.txt> [max_rows]")
        print("\nExamples:")
        print("  # Convert first 10,000 rows")
        print("  python3 convert_higgs.py HIGGS.csv higgs_10k.txt 10000")
        print("\n  # Convert first 100,000 rows")
        print("  python3 convert_higgs.py HIGGS.csv higgs_100k.txt 100000")
        print("\n  # Convert first 1,000,000 rows")
        print("  python3 convert_higgs.py HIGGS.csv higgs_1m.txt 1000000")
        print("\n  # Convert all rows (11 million)")
        print("  python3 convert_higgs.py HIGGS.csv higgs_full.txt")
        print("\nHIGGS dataset:")
        print("  Total: 11,000,000 samples")
        print("  Features: 28 (after removing label)")
        print("  Label column (removed): Column 0 (binary classification)")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    max_rows = int(sys.argv[3]) if len(sys.argv) > 3 else None
    
    convert_higgs(input_file, output_file, max_rows)
