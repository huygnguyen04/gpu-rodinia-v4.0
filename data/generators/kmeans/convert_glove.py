#!/usr/bin/env python3
"""
Convert GloVe word embeddings to K-Means Rodinia format
Usage: python3 convert_glove.py glove.txt output.txt [max_rows]
"""

import sys
import os

def convert_glove(input_file, output_file, max_rows=None):
    """
    Convert GloVe format to K-Means format
    
    GloVe format:
        word dim0 dim1 dim2 ... dimN
        
    K-Means format:
        ID feature1 feature2 ... featureN
    
    Args:
        input_file: Path to GloVe text file
        output_file: Path to output file
        max_rows: Maximum number of rows to convert (None = all)
    """
    print(f"Reading {input_file}...")
    
    # Read data
    data = []
    nfeatures = None
    words = []  # Optional: keep track of words for reference
    
    with open(input_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if max_rows and i >= max_rows:
                break
            
            line = line.strip()
            if not line:
                continue  # Skip empty lines
            
            # Split line: first token is word, rest are features
            tokens = line.split()
            
            if len(tokens) < 2:
                print(f"Warning: Skipping malformed line {i+1}: {line[:50]}...")
                continue
            
            word = tokens[0]
            features = tokens[1:]
            
            # Detect dimensionality from first valid line
            if nfeatures is None:
                nfeatures = len(features)
                print(f"  Detected dimensionality: {nfeatures}")
            
            # Verify consistent dimensionality
            if len(features) != nfeatures:
                print(f"Warning: Line {i+1} has {len(features)} features, expected {nfeatures}")
                print(f"  Word: '{word}', skipping...")
                continue
            
            words.append(word)
            data.append(features)
            
            if (i + 1) % 100000 == 0:
                print(f"  Read {i + 1} lines...")
    
    npoints = len(data)
    
    print(f"\nDataset info:")
    print(f"  Points: {npoints:,}")
    print(f"  Features: {nfeatures}")
    print(f"  First 5 words: {words[:5]}")
    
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
    
    # Optionally save word mapping
    word_map_file = output_file.rsplit('.', 1)[0] + '_words.txt'
    with open(word_map_file, 'w') as f:
        for i, word in enumerate(words):
            f.write(f"{i+1} {word}\n")
    print(f"  Word mapping: {word_map_file} (ID → word)")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Convert GloVe word embeddings to K-Means Rodinia format")
        print("\nUsage:")
        print("  python3 convert_glove.py <glove.txt> <output.txt> [max_rows]")
        print("\nExamples:")
        print("  # Convert first 10,000 words")
        print("  python3 convert_glove.py glove.6B.50d.txt glove_10k.txt 10000")
        print("\n  # Convert first 100,000 words")
        print("  python3 convert_glove.py glove.6B.100d.txt glove_100k.txt 100000")
        print("\n  # Convert all words")
        print("  python3 convert_glove.py glove.6B.300d.txt glove_full.txt")
        print("\nGloVe datasets:")
        print("  glove.6B.50d.txt:   400,000 words × 50 dimensions")
        print("  glove.6B.100d.txt:  400,000 words × 100 dimensions")
        print("  glove.6B.200d.txt:  400,000 words × 200 dimensions")
        print("  glove.6B.300d.txt:  400,000 words × 300 dimensions")
        print("  glove.42B.300d.txt: 1,900,000 words × 300 dimensions")
        print("  glove.840B.300d.txt: 2,200,000 words × 300 dimensions")
        print("\nOutput:")
        print("  <output.txt>: K-Means input file")
        print("  <output>_words.txt: ID to word mapping (for reference)")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    max_rows = int(sys.argv[3]) if len(sys.argv) > 3 else None
    
    if not os.path.exists(input_file):
        print(f"Error: Input file not found: {input_file}")
        sys.exit(1)
    
    convert_glove(input_file, output_file, max_rows)
