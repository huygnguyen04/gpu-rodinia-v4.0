# Hybridsort data

Text files of space-separated floats in [0, 1), often on one very long line.

* `100.txt` and `500000.txt` in `data/datasets/hybridsort/` come with the repository.
  `100.txt` starts with the number of values.
* `generate.sh` writes `1K.txt` to `100M.txt`. These hold only the values, without a count.

```bash
bash generate.sh
```
