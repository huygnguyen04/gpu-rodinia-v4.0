#!/usr/bin/env python3
"""
Convert USCensus1990 CSV to K-Means Rodinia format
Usage: python3 convert_uscensus.py USCensus1990.data.txt output.txt [max_rows]
"""

import sys
import csv
import os

def convert_uscensus(input_file, output_file, max_rows=None):
    """
    Convert USCensus1990 CSV to K-Means format
    
    USCensus1990 format:
        Line 1: Header (caseid,dAge,dAncstry1,...) - SKIP
        Line 2+: caseid,feature1,feature2,...,feature68
        
    K-Means format:
        ID feature1 feature2 ... feature68
    
    Args:
        input_file: Path to USCensus1990.data.txt
        output_file: Path to output file
        max_rows: Maximum number of rows to convert (None = all, excluding header)
    """
    print(f"Reading {input_file}...")
    
    # Read data
    data = []
    header = None
    
    with open(input_file, 'r') as f:
        reader = csv.reader(f)
        
        # Read header
        header = next(reader)
        print(f"  Header columns: {len(header)}")
        print(f"  First 5 columns: {header[:5]}")
        print(f"  Last 5 columns: {header[-5:]}")
        
        # Read data rows
        for i, row in enumerate(reader):
            if max_rows and i >= max_rows:
                break
            
            if len(row) == 0:
                continue  # Skip empty lines
            
            # Skip caseid (first column), keep all features
            features = row[1:]  # Remove caseid at position 0
            data.append(features)
            
            if (i + 1) % 100000 == 0:
                print(f"  Read {i + 1} rows...")
    
    npoints = len(data)
    nfeatures = len(data[0]) if data else 0
    
    print(f"\nDataset info:")
    print(f"  Points: {npoints:,}")
    print(f"  Features: {nfeatures} (caseid removed)")
    
    # Validate data consistency
    inconsistent = 0
    for i, row in enumerate(data):
        if len(row) != nfeatures:
            print(f"Warning: Row {i+1} has {len(row)} features, expected {nfeatures}")
            inconsistent += 1
            if inconsistent > 10:
                print(f"... and more inconsistent rows (stopping warnings)")
                break
    
    if inconsistent > 0:
        print(f"\n⚠ Found {inconsistent} rows with inconsistent feature counts")
        print("  Consider cleaning the data first")
    
    # Write in K-Means format with numeric IDs
    print(f"\nWriting to {output_file}...")
    with open(output_file, 'w') as f:
        for i, features in enumerate(data):
            # Numeric ID (1-based) + space-separated features
            f.write(f"{i+1} " + " ".join(features) + "\n")
            
            if (i + 1) % 100000 == 0:
                print(f"  Wrote {i + 1} rows...")
    
    print(f"\nConversion complete!")
    print(f"  Output: {output_file}")
    print(f"  Size: {npoints:,} points × {nfeatures} features")
    
    # File size info
    if os.path.exists(output_file):
        output_size = os.path.getsize(output_file) / 1024 / 1024
        print(f"  File size: {output_size:.2f} MB")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Convert USCensus1990 CSV to K-Means Rodinia format")
        print("\nUsage:")
        print("  python3 convert_uscensus.py <USCensus1990.data.txt> <output.txt> [max_rows]")
        print("\nExamples:")
        print("  # Convert first 10,000 records")
        print("  python3 convert_uscensus.py USCensus1990.data.txt census_10k.txt 10000")
        print("\n  # Convert first 100,000 records")
        print("  python3 convert_uscensus.py USCensus1990.data.txt census_100k.txt 100000")
        print("\n  # Convert first 1,000,000 records")
        print("  python3 convert_uscensus.py USCensus1990.data.txt census_1m.txt 1000000")
        print("\n  # Convert all records (2.4 million)")
        print("  python3 convert_uscensus.py USCensus1990.data.txt census_full.txt")
        print("\nUSCensus1990 dataset:")
        print("  Total: 2,458,285 records")
        print("  Features: 68 (after removing caseid)")
        print("  Caseid column (removed): First column")
        print("\nNote:")
        print("  - Header row is automatically skipped")
        print("  - Caseid column is removed (K-means doesn't need it)")
        print("  - Numeric IDs (1 to N) are added for Rodinia format")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    max_rows = int(sys.argv[3]) if len(sys.argv) > 3 else None
    
    if not os.path.exists(input_file):
        print(f"Error: Input file not found: {input_file}")
        sys.exit(1)
    
    convert_uscensus(input_file, output_file, max_rows)
