# PINN and Fourier Neural Operator for Black-Scholes Option Pricing

This project is a compact scientific machine learning research repo for quantitative finance. It compares classical Black-Scholes pricing tools with two neural approaches:

- Analytical Black-Scholes formula
- Finite difference solution of the Black-Scholes PDE
- Physics-Informed Neural Network (PINN)
- Fourier Neural Operator (FNO)

The code uses only synthetic data generated from the analytical Black-Scholes formula, so no external market data is required. It is designed to run locally on a MacBook, including Apple Silicon Macs. PyTorch automatically selects CUDA first, then MPS, then CPU.

## Motivation

Traditional derivative pricing relies on analytical formulas, PDE solvers, and Monte Carlo methods. Scientific machine learning methods such as PINNs and neural operators may accelerate pricing and risk computation while preserving mathematical structure. This project gives a small, readable starting point for experimenting with those ideas under the Black-Scholes model.

For a single one-dimensional European call option, a finite difference method is already very accurate and cheap. The goal of the PINN/FNO experiments is therefore not simply to beat finite differences on one price. The more meaningful question is amortized pricing: after training once, can a neural model price many parameter scenarios or whole price surfaces faster while keeping acceptable error?

## Results Preview

The repository includes a few representative figures under `docs/figures/`. Full experiment outputs are regenerated locally under `outputs/`.

![FNO surface comparison](docs/figures/fno_surface_comparison_3d.png)

![Method comparison curves](docs/figures/comparison_curves.png)

![Amortized runtime](docs/figures/amortized_runtime_per_price.png)

![Amortized relative L2 error](docs/figures/amortized_relative_l2.png)

## Key Takeaway

On a single vanilla Black-Scholes pricing task, finite difference methods remain the strongest numerical baseline. The neural methods are more interesting in amortized settings: once trained, PINNs and FNOs can reuse the learned mapping across many parameter scenarios. In the included lightweight benchmark, FNO gives a useful trade-off between accuracy and repeated pricing speed, while PINN demonstrates physics-constrained learning of the PDE.

## Mathematical Background

For a European option value `V(S, t)`, the Black-Scholes PDE is:

```text
dV/dt + 0.5*sigma^2*S^2*d2V/dS2 + r*S*dV/dS - r*V = 0
```

For a European call with strike `K` and maturity `T`, the terminal payoff is:

```text
V(S, T) = max(S - K, 0)
```

The standard call boundary conditions are:

```text
V(0, t) = 0
V(S_max, t) approx S_max - K*exp(-r*(T - t))
```

The analytical formula is used both as a baseline and as a source of synthetic supervised data.

For a more detailed explanation of the Black-Scholes model, finite difference methods, PINNs, and FNOs, see the project theory note:

[docs/theory.md](docs/theory.md)

## Method Intuition

**Black-Scholes analytical pricing** gives the closed-form benchmark for European calls and puts. It is the ground truth used to generate synthetic labels and evaluate all methods.

**Finite difference methods** discretize the Black-Scholes PDE over asset price and time. They are accurate and reliable for this one-dimensional PDE, but must be rerun when option parameters change.

**PINNs** train a neural network to satisfy the PDE, terminal payoff, boundary conditions, and optional supervised labels. They are useful when physical constraints matter, but optimization can be harder than standard supervised learning.

**FNOs** learn an operator: a mapping from parameterized input fields to an entire pricing surface. After training, an FNO can produce full surfaces quickly, which makes it attractive for repeated or amortized pricing workloads.

## Methods

**Analytical formula**

Vectorized NumPy functions compute European call and put prices plus call Delta, Gamma, and Vega.

**Finite difference solver**

The PDE is solved backward from terminal payoff using an implicit finite difference scheme in time-to-maturity. This gives a stable classical baseline.

**PINN**

The PINN takes `[S, t, K, r, sigma]` and predicts option value `V`. Its loss combines the PDE residual, terminal payoff, boundary conditions, and optional analytical supervision.

**FNO**

The FNO learns a mapping from parameter channels over an `(S, tau)` grid to a full price surface `V(S, tau)`. The default grid and model are intentionally small enough for laptop experimentation.

## What Is Being Compared?

There are two comparison modes:

**Single-scenario accuracy**

`compare_methods.py` compares all methods for one parameter set. In this setting, finite difference should usually be the strongest non-analytical method for vanilla Black-Scholes because it is solving a low-dimensional PDE directly.

**Amortized multi-scenario pricing**

`benchmark_amortized.py` samples many combinations of `S0, K, r, sigma` and prices them in batch. Finite difference must solve a new PDE for every scenario. PINN and FNO reuse trained checkpoints, so their cost is mostly neural inference. This is where SciML methods can become more attractive.

## Installation on Mac

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For Apple Silicon, install the current PyTorch build from the official PyTorch instructions if your environment does not already provide MPS support.

## Usage

Run commands from the project root:

```bash
python -m src.experiments.run_baseline
python -m src.experiments.run_pinn
python -m src.experiments.run_fno
python -m src.experiments.visualize_models
python -m src.experiments.compare_methods
python -m src.experiments.benchmark_amortized
```

Quick smoke-test runs:

```bash
python -m src.experiments.run_pinn --epochs 5
python -m src.experiments.run_fno --epochs 2
python -m src.experiments.compare_methods --train-missing --quick-pinn-epochs 5 --quick-fno-epochs 2
python -m src.experiments.benchmark_amortized --train-missing --quick-pinn-epochs 5 --quick-fno-epochs 2
```

## Expected Outputs

The scripts save results under `outputs/`, including:

- Loss curves for PINN and FNO training
- Analytical, finite difference, PINN, and FNO price surface plots
- 3D price surfaces and side-by-side predicted/true/error surfaces
- Price slices and error slices at selected maturities
- Runtime and error bar charts
- Error heatmaps
- Predicted-versus-true plots
- CSV files with MAE, RMSE, MAPE, relative L2 error, and runtime
- Amortized benchmark CSVs for multi-scenario pricing
- Model checkpoints for PINN and FNO

## Project Structure

```text
black_scholes_sciml/
├── configs/
├── data/
├── notebooks/
├── outputs/
├── src/
│   ├── pinn/
│   ├── fno/
│   └── experiments/
└── tests/
```

## Tests

```bash
pytest
```

The tests cover analytical Black-Scholes values, finite difference sanity checks, and device detection.

## Device Support

The helper in `src/device.py` chooses:

1. CUDA, if available
2. Apple MPS, if available
3. CPU

The FNO uses Fourier transforms and complex tensors. If a particular PyTorch MPS build lacks the required FFT kernels, the FNO training helper falls back to CPU for that experiment.

## Future Extensions

- Heston stochastic volatility model
- American options
- Basket options
- Deep BSDE solvers
- No-arbitrage constraints
- Greeks estimation with neural models
- GPU and Apple Silicon benchmark suite
- Calibration to implied volatility surfaces
