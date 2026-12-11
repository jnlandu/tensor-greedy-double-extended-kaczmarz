# Experiments of the revised paper

The scripts in this folder produce the tables and figures of the revised version of

> J. Mabiala, L. Tondji, *A Tensor Greedy Double-Block Extended Kaczmarz Method for
> Inconsistent Tensor Linear Systems under the t-product*.

They reuse the problem generators of the first version (`v1_experiments.py`), so the
data are the same as in the first version, and they re-run every method in the same session,
so that CPU times can be compared within a table.

## Setup

```bash
pip install -r ../../requirements.txt
cd experiments/revision
```

The results depend on the fixes made during the revision in the two companion packages:

* `trk_algorithms`: TREK uses the exact projections of Huang and Zhong (Fourier-domain
  tube pseudoinverses), and `rcond=None` selects PyTorch's default cutoff;
* `tensor_toolbox`: `t_pinv_apply(..., rcond=None)` uses PyTorch's default cutoff.

All pseudoinverses (every method and the reference solution) use `torch.linalg.pinv`'s
default cutoff, `max(m, n) * eps` relative to the largest singular value of each Fourier
slice (`--rcond auto` below). The runs of the paper were made in single precision on an
Apple M3 (MPS backend); CPU times depend on the machine.

**Data.** The SuiteSparse matrices are in `../data/suitesparse/`. The color test image
(`flower.jpg`) is not part of the repository: put it in `<repo>/imgs/` or point the
environment variable `TGDBEK_IMGS` to its folder. The gray phantom is generated.

## Scripts

| Script | Paper | Output (`results/`) |
|---|---|---|
| `revision_baselines.py --example dense --rcond auto` | Table 1, Table 5 (dense rows) | `ex1-dense-auto.json` |
| `revision_baselines.py --example sparse --rcond auto` | Table 2, Table 5 (sparse rows) | `ex2-sparse-auto.json` |
| `revision_baselines.py --example images --rcond auto` | Tables 3, 4, Table 5 (images) | `ex3-ex4-images-auto.json` |
| `revision_baselines.py --example eta-dense --rcond auto` | Table 6, Fig. 11 | `ex5-eta-dense-auto.json` |
| `revision_baselines.py --example eta-sparse --rcond auto` | Table 7 | `ex5-eta-sparse-auto.json` |
| `revision_baselines.py --example eta-images --rcond auto` | Table 7 | `ex5-eta-images-auto.json` |
| `revision_figures.py` | Figs. 2–11 | `figures/` |
| `diag_nos5.py` | Example 4.2: cutoffs on `nos5` | `diag-nos5.json` |
| `revision_nos5_precision.py` | Table 2: `nos5` with cutoff 1e-2 and in double precision | `nos5-precision.json` |
| `revision_pf.py` | Table 8 (Algorithm 2, η = 0.1, …, 1.0) | `ex-pf.json` |
| `revision_pf_figures.py` | Figs. 12–14 | `figures/` |
| `table_pf.py`, `summarize_pf.py` | LaTeX rows of Table 8, η sweep of Algorithm 2 | printed |

`tgdbeak.py` implements Algorithm 2 (the pseudoinverse-free variant), with the step
`t_k^a` (`step="adaptive"`) or `t_k^s` (`step="sd"`). `figstyle.py` is the common plotting
style.

`revision_figures.py` and `revision_pf_figures.py` cache their runs in
`results/figures/cache-*.pkl`; `--replot` redraws the figures from the cache.

The JSON files in `results/` are the results reported in the paper. Re-running a script
overwrites them.
