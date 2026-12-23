<p align="center"><img src="https://raw.githubusercontent.com/Don-Yin/pytfce/main/docs/figures/logo/banner.png" alt="" width="100%"></p>

# pytfce

Fast probabilistic Threshold-Free Cluster Enhancement in Python: analytical p-values for neuroimaging maps, without permutations.

https://github.com/user-attachments/assets/c237f791-de9b-4d04-9f51-82abb3eb1e05

## Quick start

```bash
pip install pytfce
```

```python
from pytfce import ptfce_baseline

result = ptfce_baseline(Z, mask)  # Z: 3-D Z-map, mask: boolean brain mask
result["p"], result["Z_enhanced"], result["fwer_z_thresh"]
```

## Variants

| Variant | How it finds clusters | Default threshold grid |
|---------|-----------------------|-----------------------:|
| `ptfce_baseline` (R pTFCE method) | Labels connected components at each threshold | 100 |
| `ptfce_exact` (hybrid eTFCE–GRF) | Compensated lazy-offset active-root union-find sweep | 500 |
| `ptfce_continuous_limit` | Grid-free continuous √(2I) limit (requires Numba) | exact |

All variants share the same Gaussian random field probabilities and aggregation (`ptfce_baseline` and `ptfce_exact` approximate the integral on their chosen grid; `ptfce_continuous_limit` evaluates the continuous limit).

### Optional Numba backend

Python is the default. To compile the union-find loops:

```bash
pip install 'pytfce[accelerated]'
```

```python
from pytfce import ptfce_exact

result = ptfce_exact(Z, mask, uf_backend="numba")
```

## Whole-brain example

Age-related structural MRI decline across 563 healthy adults from the IXI cohort (1 mm MNI152 space, 1.73M brain voxels, seven canonical axial slices, FWER α = 0.05). `ptfce_exact` recovers 2.8× more contiguous brain tissue than Bonferroni (21.5% vs 7.8%) in 0.27 s with Numba, without permutations (`Dice = 0.99` with `ptfce_continuous_limit`).

![Whole-brain IXI detection](https://raw.githubusercontent.com/Don-Yin/pytfce/main/docs/figures/fig-detection.png)

## Runtime

Median wall-clock runtime on the same 1.73M-voxel whole-brain IXI map (Apple Silicon M4 Max, warm runs). On a matched 500-threshold grid, `ptfce_exact` finishes in 1.36 s in pure Python (16× faster than `ptfce_baseline`) and 0.27 s with Numba (81× faster); `ptfce_continuous_limit` evaluates the grid-free integral in 0.31 s.

![Runtime comparison](https://raw.githubusercontent.com/Don-Yin/pytfce/main/docs/figures/fig-runtime.png)

| Read more | |
|---|---|
| [Explainer video](https://github.com/Don-Yin/pytfce/releases/download/v0.1.2/pytfce-how-it-works.mp4) | How pTFCE works, from p-values to the package (10 min; CC BY-SA 4.0) |
| [Usage](https://github.com/Don-Yin/pytfce/blob/main/docs/usage.md) | Read a NIfTI file, use residual smoothness, compare backend timings |
| [API reference](https://github.com/Don-Yin/pytfce/blob/main/docs/api.md) | Parameters, backend selection and result keys |
| [Cite the software](https://github.com/Don-Yin/pytfce/blob/main/CITATION.cff) | Versioned citation; also available from GitHub’s **Cite this repository** menu |
| [Companion paper](https://arxiv.org/abs/2603.11344) | Cite the preprint for the hybrid method |

## License

MIT
