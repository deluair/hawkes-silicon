![hawkes-silicon](assets/header.jpg)

# hawkes-silicon

Raw Apple Silicon ARM64 + 128-bit NEON Mach-O kernel for high-frequency market microstructure **univariate and bivariate exponential-kernel Hawkes self-exciting point processes**, emitted directly from Python as raw 32-bit AArch64 machine-code instructions with **zero C compiler, zero assembler, zero linker, and zero `libc`/`libm` imports**.

Every empirical metric, profile surface, branching ratio, goodness-of-fit residual, and timing below is derived from live **Binance Public Historical Spot Trade Streams (`2026-12-23 UTC`)** and pinned in [`data/manifest.json`](data/manifest.json) and [`data/benchmark_results.json`](data/benchmark_results.json).

---

## Key Specifications & Receipts

| Metric | Measured Value | Verification Source |
| :--- | :--- | :--- |
| **Executable Binary** | `dist/hawkes_arm64` (**33,145 B**, 2,972 AArch64 insns) | `stat -f%z` (`<= 65,536 B` gate) |
| **Binary SHA-256** | `25dcb379efb0e0037bb17707940bda122a0a61e1b04a81ab28c77456409b7922` | `data/benchmark_results.json` |
| **External Dependencies** | **Zero** (`nm -u` empty, `rc=0`; direct XNU `svc #0x80` traps) | `nm -u` + `codesign -vvv` |
| **Genuine NEON SIMD Ops** | **563** `.2d` / `.16b` instructions (`0` `x18`, `0` `xzr`, `0` bad `sp`, `0` `.long`) | Full `otool -tvj` scan |
| **Transcendental Accuracy** | `exp_2d`: max **2 ULP** normal / **1 ULP** subnormal; `ln_2d`: max **1 ULP** normal / **0 ULP** subnormal; `ln(x<0) = NaN` | Direct `--test-math` probe (3,538 pts) |
| **Class A Oracle Parity** | Mode 0 grid LL+Grad: **`4.05e-14`**; Mode 2 KS: **`5.55e-17`**; Mode 3 Bivariate: **`2.02e-16`** | Independent NumPy/SciPy oracle |
| **64×64 Profile Grid (16.78M evals)** | **53.77 ms** vs **65.61 ms** NEON-C (**1.22× faster**), **88.35 ms** Scalar-C (**1.64×**), **120.41 ms** NumPy (**2.24×**) | Interleaved 11-rep `CNTVCT_EL0` |
| **16-Start MLE (`N = 28,271` ticks)** | **34.28 ms** vs **7,901.18 ms** SciPy L-BFGS-B (**230.5× faster**) | Apple M5 (`macOS 27.3.1`) |

---

## Mathematical Formulation

### 1. Univariate Exponential-Kernel Hawkes Process (`O(N)` Ogata 1978 Recursion)

Given ordered event timestamps $0 \le t_0 \le t_1 \le \dots \le t_{N-1} \le T$ on $[0, T]$ with inter-arrivals $\Delta t_i = t_i - t_{i-1} \ge 0$, the conditional intensity is:

$$\lambda(t) = \mu + \sum_{t_k < t} \alpha e^{-\beta (t - t_k)}, \qquad \mu > 0,\; \alpha \ge 0,\; \beta > 0$$

with **branching ratio (endogeneity / reflexivity)** $n = \alpha / \beta$. Weak stationarity requires $n < 1$ (mean endogenous cluster size $1/(1-n)$ and half-life $\tau_{1/2} = \ln(2)/\beta$).

Using the exact `O(N)` recursive state $A_i = \sum_{k < i} e^{-\beta(t_i - t_k)}$ together with its first and second $\beta$-derivatives $B_i = \partial_\beta A_i$ and $C_i = \partial_{\beta\beta}^2 A_i$ (updated with $E_i = e^{-\beta \Delta t_i}$):

$$A_i = E_i (1 + A_{i-1}), \qquad B_i = E_i B_{i-1} - \Delta t_i A_i, \qquad C_i = E_i C_{i-1} - 2 \Delta t_i E_i B_{i-1} + (\Delta t_i)^2 A_i$$

the exact log-likelihood $\ell(\mu, \alpha, \beta)$, 3-element analytical gradient $\nabla \ell$, and 6 unique entries of the exact $3 \times 3$ observed-information Hessian $H = \nabla^2 \ell$ are evaluated in a single `O(N)` streaming pass requiring only one `exp` and one `ln` per event (plus one end-of-window decay $E_T = e^{-\beta(T - t_{N-1})}$ for $S_0 = \sum_i e^{-\beta(T-t_i)}$):

$$\ell(\mu, \alpha, \beta) = \sum_{i=0}^{N-1} \ln(\mu + \alpha A_i) - \mu T - \frac{\alpha}{\beta}(N - S_0)$$

### 2. Multi-Start Log-Parameterized Safeguarded Newton MLE & Hessian SEs (Mode 1)

Because the `O(N)` time recursion is serial across events, `dist/hawkes_arm64` vectorizes **across parallel parameter sets and multi-starts** in 128-bit NEON `.2d` lanes (4-wide interleaved quads in Mode 0, 2-wide zero-spill full-Hessian pairs in Mode 1):

- **Unconstrained (`flags = 0`):** $(\mu, \alpha, \beta) = (e^{\theta_0}, e^{\theta_1}, e^{\theta_2})$, guaranteeing $\mu, \alpha, \beta > 0$.
- **Stationary-Constrained (`flags = 1`):** $\mu = e^{\theta_0},\; \beta = e^{\theta_2},\; n = \sigma(\theta_1) \in (0, 1),\; \alpha = n\beta < \beta$, strictly enforcing stationarity $n < 1$.
- **Observed-Information Standard Errors:** Inverts $I(\hat\theta) = -H(\hat\mu, \hat\alpha, \hat\beta)$ via $3 \times 3$ Cholesky and computes $\text{SE}(\hat n)$ via the delta method $\nabla n^T I^{-1} \nabla n$.

### 3. Time-Rescaling Theorem Compensator Residuals & KS Diagnostics (Mode 2)

By Ogata's time-rescaling theorem, under a correctly specified process the transformed inter-arrival intervals:

$$\tau_i = \Lambda(t_i) - \Lambda(t_{i-1}) = \hat\mu \Delta t_i + \frac{\hat\alpha}{\hat\beta}\left(1 - e^{-\hat\beta \Delta t_i}\right)(1 + A_{i-1}), \qquad i = 1, \dots, N-1$$

are i.i.d. $\operatorname{Exp}(1)$. Mode 2 batch-precomputes $e^{-\hat\beta \Delta t_i}$ in 2-wide NEON, runs the exact compensator recursion, executes an in-place iterative `O(M log M)` heapsort natively in raw ARM64, and evaluates the exact Kolmogorov-Smirnov supremum $D_{\text{KS}} = \sup_k \max(|k/M - F(\tau_{(k)})|, |(k-1)/M - F(\tau_{(k)})|)$ in 2-wide NEON alongside the dispersion ratio $\operatorname{Var}(\tau)/\bar{\tau}^2$ and lag-1 autocorrelation $\rho_1(\tau)$.

### 4. Bivariate $2 \times 2$ Aggressive Buy/Sell Cross-Excitation (Mode 3)

Splitting order flow by trade initiator (`mark = 0` aggressive buy, `mark = 1` aggressive sell):

$$\lambda_d(t) = \mu_d + \sum_{j \in \{0,1\}} \sum_{t_k < t,\, m_k = j} \alpha_{dj} e^{-\beta_{dj}(t - t_k)}, \qquad d \in \{0, 1\}$$

Mode 3 maps the two excitation columns $[j=0, j=1]$ natively onto 2-wide NEON `.2d` registers, computing the exact log-likelihood, all 10 analytical gradient components, and the spectral radius $\rho(G)$ of the branching matrix $G_{dj} = \alpha_{dj} / \beta_{dj}$.

---

## Primary-Source Public Data & Manifest Integrity

All data come directly from **Binance Public Historical Spot Trades** (`https://data.binance.vision/data/spot/daily/trades/`) for **`2026-12-23 UTC`**, verified against Binance's official `.CHECKSUM` SHA-256 files:

| Symbol | Date (UTC) | Timestamp Unit | Raw Daily Trades | Tied Intervals (`dt = 0`) | Daily Quote Volume (USDT) | Official `.zip` SHA-256 (prefix) |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| **BTCUSDT** | `2026-12-23` | Microseconds | 4,380,913 | 3,893,030 (**88.86%**) | $1,067,462,857 | `1a1b48f8d0f06846...` |
| **ETHUSDT** | `2026-12-23` | Microseconds | 2,438,368 | 2,070,314 (**84.91%**) | $517,613,356 | `d130ed90ab551d18...` |

`scripts/fetch_data.py` defaults to read-only `--verify` (zero network access, enforcing exact file-set membership and SHA-256s in `data/manifest.json`); `--refresh` is mutually exclusive with `--verify`.

---

## Empirical Microstructure Findings (`2026-12-23 UTC`)

![Benchmark & Microstructure Diagnostics](assets/hawkes_benchmark.png)

### 1. Tied-Timestamp Inflation vs Burst Aggregation & Cross-Asset Comparison

Even at **1-microsecond** exchange clock precision, **87.84%** of consecutive raw trade fills during the BTCUSDT US equity open overlap (`14:30–15:00 UTC`, `232,512` fills) share identical timestamps because a single aggressive market order sweeps multiple resting limit orders atomically.

| Stream (`2026-12-23 UTC`, 30 min = 1,800 s) | Events $N$ | Tied % | $\hat\mu$ (s⁻¹) | $\hat\beta$ (s⁻¹) | Half-Life | Branching Ratio $\hat n \pm \text{SE}$ | KS Stat | Dispersion | Lag-1 $\rho_1$ | Ljung-Box $Q(10)$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BTCUSDT US Open — Raw Fills** | 232,512 | 87.84% | 13.93 | $7.20 \times 10^{10}$ | $9.6\text{ ps}$ | **1.0000** (stat: **0.7970**) | 0.8784 | 28.031 | -0.0065 | 512.8 |
| **BTCUSDT US Open — Sub-μs Jitter (`<1 μs`)** | 232,512 | 0.00% | 15.66 | $6.30 \times 10^6$ | $0.11\text{ μs}$ | **0.8788** $\pm$ 0.0019 | 0.3189 | 1.402 | 0.1207 | 5,159.9 |
| **BTCUSDT US Open — Burst-Aggregated** | 28,271 | 0.00% | 7.49 | 509.03 | **1.36 ms** | **0.5228** $\pm$ 0.0046 | 0.0665 | 1.301 | 0.1917 | 2,677.7 |
| **BTCUSDT Quiet Asia (`02:30–03:00`) — Burst-Agg** | 14,678 | 0.00% | 3.94 | 421.78 | **1.64 ms** | **0.5172** $\pm$ 0.0063 | 0.0829 | 1.423 | 0.1509 | 868.8 |
| **ETHUSDT US Open — Burst-Aggregated** | 20,191 | 0.00% | 4.28 | 380.05 | **1.82 ms** | **0.6187** $\pm$ 0.0058 | 0.0760 | 1.749 | 0.1373 | 734.5 |

Key microstructure takeaways:
1. **Naive raw fills destroy inference:** Unconstrained MLE on raw ticks diverges to the upper $\beta$ bound ($7.20 \times 10^{10}\text{ s}^{-1}$) with $\hat n = 1.0000$ and $\text{KS} = 0.8784$ (literally equal to the tied-interval fraction).
2. **Microsecond jittering does NOT fix atomic sweeps:** Spreading tied fills uniformly inside their $1\text{ μs}$ bin still inflates $\hat n$ to **0.8788** (vs true burst-aggregated **0.5228**) with an artificial $0.11\text{ μs}$ half-life and $\text{KS} = 0.3189$. Burst aggregation of simultaneous matching-engine fills is essential.
3. **Intraday diurnal regime shift:** Across 24 contiguous 5-minute burst-aggregated UTC slices on `2026-12-23`, BTCUSDT event rate swings **5.1×** from **3.37 events/s** (`06:00 UTC`) to **17.18 events/s** (`15:00 UTC`), while endogenous branching ratio $\hat n(h)$ spans **0.303** (`11:00 UTC`) to **0.699** (`02:00 UTC`, median **0.513**).
4. **ETHUSDT exhibits higher endogeneity than BTCUSDT:** During the same US open window, ETHUSDT branching ratio is **0.6187 ± 0.0058** vs BTCUSDT **0.5228 ± 0.0046** ($+0.096$, $>13\sigma$ difference).

### 2. Bivariate $2 \times 2$ Aggressive Buy vs Aggressive Sell Cross-Excitation (`BTCUSDT` US Open, `N = 28,271`)

Fitting the 10-parameter bivariate exponential Hawkes process (`14,358` buy-initiated, `13,913` sell-initiated burst events) via `dist/hawkes_arm64` Mode 3 yields:

$$G = \begin{pmatrix} n_{B \leftarrow B} & n_{B \leftarrow S} \\ n_{S \leftarrow B} & n_{S \leftarrow S} \end{pmatrix} = \begin{pmatrix} 0.5403 & 0.0114 \\ 0.0077 & 0.5170 \end{pmatrix}, \qquad \rho(G) = 0.5436$$

- Exogenous baseline rates are nearly symmetric ($\hat\mu_B = 3.58\text{ s}^{-1}$, $\hat\mu_S = 3.67\text{ s}^{-1}$).
- **Same-side self-excitation dominates opposite-side cross-excitation by 55.44×** (mean diagonal $0.5286$ vs mean off-diagonal $0.0095$), consistent with child-order splitting and momentum sweeping dominating millisecond-scale cross-book reaction.
- Log-likelihood parity vs the independent Python oracle: `71,977.86807824597` vs `71,977.86807824599` (relative error **`2.02e-16`**).

---

## Interleaved Compute Benchmarks (Apple M5, `macOS 27.3.1`)

All timings are **compute-only**, bracketed by `ISB` + `MRS CNTVCT_EL0`, converted via overflow-safe `divmod` using each binary's live `CNTFRQ_EL0` (`24,000,000 Hz` for `dist/hawkes_arm64` targeting macOS 14 SDK; `1,000,000,000 Hz` for clang-21 C binaries targeting macOS 27 ARMv8.6 `FEAT_ECV` — cross-verified against host wall-clock time). All compiled binaries run **11 interleaved repetitions** with cyclic ordering after warmup.

| Workload | Raw ARM64+NEON (median / p10–p90) | NEON-C `-O3` (median) | Scalar-C `-fno-vec` (median) | Python / NumPy / SciPy | ARM64 vs NEON-C | ARM64 vs Scalar-C | ARM64 vs Python |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Mode 0: 64×64 Profile Grid** (`N=4,096`, 16.78M evals) | **53.77 ms** (53.66–61.71) | 65.61 ms | 88.35 ms | 120.41 ms | **1.22× faster** | **1.64× faster** | **2.24× faster** |
| **Mode 0: 16×16 Full Stream** (`N=28,271`, 7.24M evals) | **25.78 ms** (24.85–26.82) | 31.46 ms | 41.44 ms | 128.01 ms | **1.22× faster** | **1.61× faster** | **4.96× faster** |
| **Mode 1: 16-Start MLE** (`N=28,271`, stationary) | **34.28 ms** (32.04–35.51) | 28.15 ms | **23.67 ms** | 7,901.18 ms* | 0.82× (C wins) | 0.69× (C wins) | **230.5× faster** |
| **Mode 2: Compensator + KS** (`N=28,271`) | **1.84 ms** (1.83–1.85) | 1.01 ms | **0.99 ms** | 22.22 ms | 0.55× (C wins) | 0.54× (C wins) | **12.1× faster** |
| **Mode 3: Bivariate 2×2 (16 mats)** (`N=28,271`) | **5.96 ms** (5.93–5.99) | **4.28 ms** | 4.85 ms | 1,109.63 ms* | 0.72× (C wins) | 0.81× (C wins) | **186.2× faster** |

*\*Python Mode 1 (SciPy L-BFGS-B) measured on 2 full starts on `N=28,271` ticks (`mean 493.8 ms/start`) × 16; Python Mode 3 measured on 1 matrix (`69.35 ms`) × 16.*

### Direct `--test-math` Transcendental ULP Audit (`dist/hawkes_arm64`)

Measured directly on the shipped binary via `./dist/hawkes_arm64 --test-math <in.bin> <out.bin>` across **3,538** IEEE-754 double probe values:

| Function | Normal Range Max ULP | Subnormal Range Max ULP | Negative Inputs (`x < 0`) | Zero (`x = 0`) | `+Inf` / Overflow |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`_neon_exp_2d`** | **2 ULP** (`[-708, 709]`) | **1 ULP** (`[-745.1, -708.4]`) | finite (`exp(x)`) | `1.0` | `+Inf` (`x > 709.78`) |
| **`_neon_log_2d`** | **1 ULP** (`[2.2e-308, 1e300]`) | **0 ULP** (`[5e-324, 2.2e-308)`) | **`NaN`** (verified) | **`-Inf`** (verified) | **`+Inf`** (verified) |

---

## Hardening & Binary Safety Architecture

- **Private Input Copy (No Mutable `mmap` TOCTOU):** Reads the entire input file via an `EINTR`-safe `SYS_read` loop into a private anonymous `MAP_PRIVATE | MAP_ANON` buffer, executes a 1-byte EOF growth probe, and closes `fd_in` before validation or compute.
- **TOCTOU-Free Input == Output Aliasing Guard:** Opens output with `O_WRONLY | O_CREAT` (**without `O_TRUNC`**), runs `fstat64` on the opened descriptor (failing closed on error), verifies `(st_dev, st_ino)` against the input descriptor, and invokes `ftruncate(fd_out, 0)` only after verification. Symlink and direct-path aliases exit cleanly with code `7` without touching the input file.
- **Strict IEEE-754 Finiteness & Domain Validation:** Rejects any `NaN`, `+Inf`, or `-Inf` (exponent mask `0x7FF0000000000000`) on **both** inputs and outputs (except `--test-math`), enforces `0 <= t_0 <= t_1 <= ... <= t_{N-1} <= T`, positive `mu, beta`, non-negative `alpha`, strict `alpha < beta` in stationary Mode 1, and `{0.0, 1.0}` marks in Mode 3.
- **Exact Deterministic Exit Codes** (all verified in `tests/test_hawkes.py` on ARM64, NEON-C, and Scalar-C): `0` OK, `1` bad CLI args, `2` input I/O or concurrent size drift, `3` malformed header/size/flags, `4` output open/`fstat64` error, `5` write/`ftruncate` error, `6` mmap OOM, `7` aliasing guard, `8` non-finite or domain violation.

---

## Scope, Limitations & Where We Lose

1. **Tied-Timestamp Inflation of $\hat n = \alpha/\beta$:** Raw exchange trade feeds emit multiple identical-timestamp fills for single aggressive sweeps (`88.86%` of BTCUSDT and `84.91%` of ETHUSDT intervals on `2026-12-23`). Both raw fits (`n = 1.000`) and sub-microsecond jittering (`n = 0.879`) severely overstate market endogeneity. Users must apply burst aggregation (or order-ID grouping where available) before interpreting $\hat n$.
2. **Intraday Diurnal Seasonality vs Constant Baseline $\mu$:** Our core kernel assumes a piecewise-constant exogenous baseline $\mu$ over each window. Real 24-hour crypto order flow exhibits a 5.1× diurnal rate swing (`3.37` to `17.18 events/s`), causing stationary constant-$\mu$ models over 30-minute windows to be formally rejected by Ogata's KS test (`KS = 0.0665`, $p \approx 10^{-109}$) and Ljung-Box (`Q(10) = 2,677.7`). Fitting shorter rolling windows (`5 min`) or adding a deterministic diurnal spline $\mu(t)$ is required for multi-hour horizons.
3. **Single-Exponential vs Sum-of-Exponentials / Power-Law Kernel Decay:** Burst-aggregated residuals still exhibit overdispersion (`Var(τ)/Mean(τ)² = 1.30–1.75`) and positive lag-1 autocorrelation (`0.14–0.19`). This is a known limitation of single-exponential kernels (half-life ~1.4 ms): real microstructure excitation combines millisecond HFT reactions with multi-second institutional execution schedules (power-law or 2–3 exponential sum kernels).
4. **Serial `O(N)` Recursion & Where Compiled C Beats Raw ARM64:**
   - **Mode 1 (16-Start MLE): Scalar-C (`23.67 ms`) and NEON-C (`28.15 ms`) beat Raw ARM64 (`34.28 ms`).** Two honest reasons: (a) pairing two independent starts in 2-wide NEON wastes cycles whenever one start converges in 5 iterations while its partner needs 18 iterations (lane divergence), whereas Scalar-C moves immediately to the next start; and (b) Mode 1 in `hawkes_arm64` calls `_neon_exp_2d`/`_neon_log_2d` out-of-line inside `_univ_eval_full_2d`, whereas `clang -O3` inlines and schedules them across registers.
   - **Mode 2 (Single-Stream Compensator + KS): Scalar-C (`0.99 ms`) and NEON-C (`1.01 ms`) beat Raw ARM64 (`1.84 ms`).** The recurrence $A_i = E_i(1 + A_{i-1})$ and heapsort are inherently scalar; `clang`'s libm scalar `log` and branch-predicted heapsort outrun our un-inlined `_scalar_log` helper.
   - **Mode 3 (Bivariate 2×2): NEON-C (`4.28 ms`) and Scalar-C (`4.85 ms`) beat Raw ARM64 (`5.96 ms`).** Again, `clang -O3` inlines `neon_exp_2d` inside the bivariate loop while `hawkes_arm64` keeps it out-of-line to stay at 32 KiB.
   - **Where Raw ARM64+NEON Wins Decisively:** On **Mode 0 (batched 2D profile log-likelihood + gradient grids)**, our zero-call 4-wide (2× `.2d`) interleaved kernel shares every Horner coefficient load across 4 parameter sets and saturates Apple M5's wide NEON pipes, beating `clang -O3` NEON-C by **1.22×** (`53.77 ms` vs `65.61 ms` on 16.78M evals; `25.78 ms` vs `31.46 ms` on 7.24M full-stream evals), Scalar-C by **1.61–1.64×**, and vectorized NumPy by **2.24–4.96×**.
5. **Platform Scope:** `dist/hawkes_arm64` targets macOS Apple Silicon (`arm64` Mach-O, XNU syscalls). The matched C baselines (`baselines/c/hawkes_c.c` and `baselines/c/hawkes_c_simd.c`) guard AArch64 instructions with `#if defined(__aarch64__)` for portable fallback compilation.

---

## Reproducibility & Verification

Run all 8 verification gates locally (read-only manifest check, raw Mach-O rebuild, binary size/symbols/codesign/`otool -tvj` audit, C baseline compilation with `-Wall -Wextra -Werror`, full pytest parity + `--test-math` ULP + exact exit-code suite, `ruff` lint, and benchmark SHA-256 receipt verification):

```bash
bash scripts/verify.sh
```

To re-run benchmarks and regenerate both visual assets from scratch:

```bash
uv run python scripts/benchmark.py
uv run python scripts/generate_assets.py
```

To re-download live Binance data from upstream and rebuild `data/manifest.json`:

```bash
uv run python scripts/fetch_data.py --refresh
```
