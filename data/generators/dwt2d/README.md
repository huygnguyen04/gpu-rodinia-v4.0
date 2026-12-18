# DWT2D images

24-bit BMP images. `data/datasets/dwt2d/` has checkerboards from 4x4 to 128x128 pixels,
`example.bmp` and the 1024x1024 image `rgb.bmp`.

```bash
bash generate.sh 256 2048     # 256.bmp and 2048.bmp
```

`create.cpp` with `bmp.cpp` is the generator of the original suite.
