# MUMmerGPU sequences

MUMmerGPU aligns short reads (queries) to a reference genome. Both are FASTA files.

In `data/datasets/mummergpu/`:

| File | Content |
|---|---|
| `NC_003997.fna` | Bacillus anthracis str. Ames, complete genome (reference) |
| `NC_003997.20k.fna` | Smaller reference for quick tests |
| `NC_003997_q25bp.50k.fna` | 50,000 reads of 25 bases |
| `NC_003997_q100bp.fna` | Reads of 100 bases; too large for git, download it from [Box](https://virginia.box.com/s/gvyjdq8qt9ei0ojyd3itokngq7pr2al2) |

Make new reads by sampling a reference:

```bash
cd data/datasets/mummergpu
python3 ../../generators/mummergpu/genreads.py NC_003997.fna 100 200000 > NC_003997_q100bp.200k.fna
```

Arguments: reference, read length, number of reads. `-s SEED` changes the random seed.
