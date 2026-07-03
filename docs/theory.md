# Theory Notes: Black-Scholes, Finite Differences, PINNs, and FNOs

This note gives the mathematical and modeling background behind the project. The goal is not to replace a full derivatives pricing textbook, but to make the repository readable as a compact scientific machine learning case study.

## 1. Black-Scholes Model

The Black-Scholes model assumes that the underlying asset price follows a geometric Brownian motion:

```text
dS_t = r S_t dt + sigma S_t dW_t
```

where:

- `S_t` is the underlying asset price.
- `r` is the risk-free interest rate.
- `sigma` is volatility.
- `W_t` is Brownian motion.

Under the usual no-arbitrage assumptions, the value `V(S, t)` of a European option satisfies the Black-Scholes PDE:

```text
dV/dt + 0.5 * sigma^2 * S^2 * d2V/dS2 + r * S * dV/dS - r * V = 0
```

For a European call option with strike `K` and maturity `T`, the terminal payoff is:

```text
V(S, T) = max(S - K, 0)
```

The standard analytical call price is:

```text
C = S * N(d1) - K * exp(-rT) * N(d2)

d1 = [log(S/K) + (r + 0.5*sigma^2)T] / [sigma * sqrt(T)]
d2 = d1 - sigma * sqrt(T)
```

where `N(.)` is the standard normal cumulative distribution function.

The analytical solution is extremely valuable in this project because it gives exact synthetic labels. That means the project does not need external market data.

## 2. Greeks

Greeks measure option sensitivity. This repository implements common call Greeks:

```text
Delta = dV/dS
Gamma = d2V/dS2
Vega  = dV/dsigma
```

They are useful for risk management and can also be used to evaluate whether a learned model has sensible local derivatives.

## 3. Finite Difference PDE Solver

Finite difference methods solve the PDE by discretizing the asset dimension `S` and time dimension `t`.

This repository solves the PDE in time-to-maturity:

```text
tau = T - t
```

The PDE becomes:

```text
dV/dtau = 0.5 * sigma^2 * S^2 * d2V/dS2 + r * S * dV/dS - r * V
```

with initial condition:

```text
V(S, 0) = max(S - K, 0)
```

The code uses an implicit scheme. Implicit finite difference methods require solving a linear system at each time step, but they are stable for the small grids used here.

For a one-dimensional European option, finite difference methods are very strong:

- They are accurate.
- They are deterministic.
- They are easy to validate against the analytical formula.

This is why the finite difference method is treated as a high-quality numerical baseline, not as a weak method that neural models should trivially beat.

## 4. Physics-Informed Neural Network

A PINN represents the option value with a neural network:

```text
V_theta(S, t, K, r, sigma)
```

Instead of only fitting labels, the network is trained to satisfy the PDE and option constraints. The training objective combines:

```text
L_total =
    w_pde      * L_pde
  + w_terminal * L_terminal
  + w_boundary * L_boundary
  + w_data     * L_data
```

The PDE residual loss is:

```text
R_theta =
    dV_theta/dt
  + 0.5 * sigma^2 * S^2 * d2V_theta/dS2
  + r * S * dV_theta/dS
  - r * V_theta

L_pde = mean(R_theta^2)
```

The derivatives are computed with PyTorch automatic differentiation.

PINNs are attractive because they encode mathematical structure directly into training. However, their optimization problem can be difficult because the model must balance several competing constraints at once:

- PDE residual
- terminal payoff
- boundary values
- supervised labels

In this project, the PINN is not expected to outperform finite difference accuracy on a simple one-dimensional PDE. Its value is educational and methodological: it demonstrates constrained neural PDE learning.

## 5. Fourier Neural Operator

A Fourier Neural Operator learns a mapping between functions, not just a mapping between finite-dimensional vectors.

In this project, the FNO learns:

```text
input fields:  S-grid, tau-grid, K, r, sigma
output field:  V(S, tau)
```

The core idea is to transform hidden features into Fourier space, learn low-frequency spectral modes, and transform back:

```text
x -> FFT(x) -> learned spectral weights -> inverse FFT -> updated feature field
```

This makes the FNO well suited to learning smooth solution operators for PDE-like problems.

Compared with the PINN:

- The FNO uses direct supervised surface labels.
- It predicts an entire price surface at once.
- It is often easier to optimize for this toy Black-Scholes setting.

Compared with finite differences:

- Finite differences solve a new PDE for each parameter set.
- A trained FNO reuses learned parameters and can price many scenarios in batch.

That is the main amortized-pricing story in this repository.

## 6. What Should Win?

The answer depends on the benchmark.

For a single vanilla Black-Scholes price:

```text
Analytical formula >= finite difference >> neural methods
```

The analytical formula is exact, and finite difference is extremely accurate.

For many repeated parameter scenarios:

```text
Analytical formula is still fastest when available.
Finite difference remains accurate but must rerun the PDE.
PINN/FNO can reuse trained checkpoints for fast inference.
```

In real quantitative finance research, neural operators become more compelling when closed-form formulas are unavailable or when the pricing problem is high-dimensional, path-dependent, or parameterized by complex surfaces.

## 7. Natural Extensions

The same project structure can be extended to harder problems:

- Heston stochastic volatility
- American options
- basket options
- barrier options
- local volatility surfaces
- implied volatility calibration
- Deep BSDE solvers
- no-arbitrage neural constraints

These extensions would make the comparison against classical solvers more interesting, because finite difference grids become expensive in higher dimensions.
