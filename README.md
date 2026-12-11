# Tensor Greedy Double Block Extended Kaczmarz (TGDBEK)

Code for the paper

> J. Mabiala, L. Tondji, *A Tensor Greedy Double-Block Extended Kaczmarz Method for Inconsistent Tensor Linear Systems under the t-product*.

TGDBEK solves inconsistent tensor systems $\mathcal{A} * \mathcal{X} = \mathcal{B}$ under the t-product. At each iteration it picks the lateral and horizontal slices with the largest residuals, instead of using a fixed partition, and projects onto them. We prove that it converges linearly to $\mathcal{A}^\dagger * \mathcal{B}$. We also give a pseudoinverse-free variant, in `experiments/revision/tgdbeak.py`.

## Install

```bash
git clone https://github.com/jnlandu/tensor-greedy-double-extended-kaczmarz.git
cd tensor-greedy-double-extended-kaczmarz
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

This also installs our two companion packages: [`tensor_toolbox`](https://github.com/jnlandu/tensor-tensor-toolbox-in-python) (t-product) and [`trk_algorithms`](https://github.com/jnlandu/tensor-randomized-kaczmarz-algorithms) (TREK, TREBK, TREGBK, TREABK).

## Experiments

The tables and figures of the paper come from `experiments/revision/`. Its [README](experiments/revision/README.md) says which script gives which table. For example:

```bash
cd experiments/revision
python revision_baselines.py --example dense --rcond auto   # Table 1
```

The scripts directly in `experiments/` (`run_all_experiments.py`, `ex*.py`) are the ones of the first version of the paper.

A few things to know:

- the color image `flower.jpg` is not in the repo; put it in `imgs/` or set `TGDBEK_IMGS` to its folder;
- the SuiteSparse matrices are in `experiments/data/suitesparse/`;
- we ran everything in single precision on an Apple M3 (MPS), so your CPU times will differ.

## Layout

```
tgdbek/                 the method
experiments/revision/   experiments of the paper
experiments/            experiments of the first version
```
