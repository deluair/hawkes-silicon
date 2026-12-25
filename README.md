![hawkes-silicon](assets/header.jpg)

# hawkes-silicon

Raw Apple Silicon ARM64 + 128-bit NEON Mach-O kernel for high-frequency market microstructure **univariate and bivariate exponential-kernel Hawkes self-exciting point processes**, emitted directly from Python as raw 32-bit AArch64 machine-code instructions with **zero C compiler, zero assembler, zero linker, and zero imported `libc`/`libm` symbols**.

Every empirical metric, conditional likelihood slice, branching ratio, goodness-of-fit residual, and timing below is derived from live **Binance Public Historical Spot Trade Streams (`2026-12-23 UTC`)** and pinned in [`data/manifest.json`](data/manifest.json) and [`data/benchmark_results.json`](data/benchmark_results.json).

---

## Key Specifications & Receipts

| Metric | Measured Value | Verification Source |
| :--- | :--- | :--- |
| **Executable Binary** | `dist/hawkes_arm64` (**33,145 B**, 4,416 AArch64 insns) | `stat -f%z` (`<= 65,536 B` gate) |
| **Binary SHA-256** | `8f33b05c6c24675f0c28e61c26fe9fb305930e5e9b2c8ac744cd3eecd9e57cb8` | `data/benchmark_results.json` |
| **Imported Symbols / Load Cmds** | **Zero imported symbols** (`nm -u` empty, `rc=0`; direct XNU `svc #0x80` traps; carries only the minimal `LC_LOAD_DYLIB /usr/lib/libSystem.B.dylib` header required by macOS `dyld`) | `nm -u` + `codesign -vvv` + `silicon/macho.py` |
| **Genuine NEON SIMD Ops** | **997** `.2d` / `.16b` instructions (`0` `x18`, `0` `xzr`, `0` bad `sp`, `0` `.long`, `0` `udf`) | Full `otool -tvj` scan |
| **Transcendental Accuracy** | `exp_2d`: max **2 ULP** normal / **1 ULP** subnormal; `ln_2d`: max **1 ULP** normal / **0 ULP** subnormal; `ln(x<0) = NaN`, `ln(0) = -Inf`, `ln(+Inf) = +Inf` | Direct `--test-math` probe (3,538 pts) |
| **Class A Oracle Parity** | Mode 0 grid LL+Grad: **`3.40e-14`**; Mode 2 KS: **`5.55e-17`**; Mode 3 Bivariate: **`0.0`** (exact float64 agreement at MLE) | Independent NumPy/SciPy oracle |
| **64×64 Conditional Slice (16.78M evals)** | **47.26 ms** vs **60.59 ms** orig NEON-C (**1.28×**; fair-C `-O3 -mcpu=native` re-audit: **45.79 ms** vs **47.24 ms**, **`0.969×`**, bit-exact `0.00e+00`), **58.11 ms** Scalar-C (**1.23×**), **105.00 ms** NumPy (**2.22×**) | Interleaved `CNTVCT_EL0` + Fair-C re-audit |
| **16-Start MLE (`N = 28,271` ticks)** | **29.43 ms** vs **7,715.26 ms**\* extrapolated SciPy L-BFGS-B (**262.1× faster**) | Apple M5 Max (`macOS 27.3.1`) |

---

## Mathematical Formulation

### 1. Univariate Exponential-Kernel Hawkes Process (`O(N)` Ogata 1978 Recursion)

Given ordered event timestamps $0 \le t_0 \le t_1 \le \dots \le t_{N-1} \le T$ on $[0, T]$ with inter-arrivals $\Delta t_i = t_i - t_{i-1} \ge 0$, the discrete-index conditional intensity evaluated at event $i$ is:

$$\lambda(t_i) = \mu + \sum_{k < i} \alpha e^{-\beta (t_i - t_k)}, \qquad \mu > 0,\; \alpha \ge 0,\; \beta > 0$$

with **branching ratio (endogeneity / reflexivity)** $n = \alpha / \beta$. Weak stationarity requires $n < 1$ (mean endogenous cluster size $1/(1-n)$ and half-life $\tau_{1/2} = \ln(2)/\beta$). Note the stream-order tie convention $k < i$ (so simultaneous predecessors with $t_k \le t_i$ and $\Delta t = 0$ contribute $e^{-\beta \cdot 0} = 1$ to $A_i$), which is what drives tied-timestamp inflation on unaggregated raw fills.

Using the exact `O(N)` recursive state $A_i = \sum_{k < i} e^{-\beta(t_i - t_k)}$ together with its first and second $\beta$-derivatives $B_i = \partial_\beta A_i$ and $C_i = \partial_{\beta\beta}^2 A_i$ (updated with $E_i = e^{-\beta \Delta t_i}$):

$$A_i = E_i (1 + A_{i-1}), \qquad B_i = E_i B_{i-1} - \Delta t_i A_i, \qquad C_i = E_i C_{i-1} - 2 \Delta t_i E_i B_{i-1} + (\Delta t_i)^2 A_i$$

the exact log-likelihood $\ell(\mu, \alpha, \beta)$, 3-element analytical gradient $\nabla \ell$, and 6 unique entries of the exact $3 \times 3$ observed-information Hessian $H = \nabla^2 \ell$ are evaluated in a single `O(N)` streaming pass:

$$\ell(\mu, \alpha, \beta) = \sum_{i=0}^{N-1} \ln(\mu + \alpha A_i) - \mu T - \alpha K_0(\beta), \qquad K_0(\beta) = \sum_{i=0}^{N-1} \frac{1 - e^{-\beta(T - t_i)}}{\beta}$$

For standard regimes ($\beta(T - t_0) > 0.1$ and $N - S_0 \ge 0.1 N$), $K_0 = (N - S_0)/\beta$ and its derivatives $K_1, K_2$ are computed in `O(1)` from end-of-window $S_0, S_1, S_2$; whenever $\beta(T - t_0) \le 0.1$ or $N - S_0 < 0.1 N$, all four implementations switch automatically to degree-8 small-argument Taylor expansions $\phi_1(x), \phi_2(x), \phi_3(x)$ for $x = \beta(T - t_i) \le 0.1$ to eliminate catastrophic cancellation down to $\beta \sim 10^{-20}$.

### 2. Multi-Start Box-Projected Safeguarded Newton MLE & Hessian SEs (Mode 1)

Because the `O(N)` time recursion is serial across events, `dist/hawkes_arm64` vectorizes **across parallel parameter sets and multi-starts** in 128-bit NEON `.2d` lanes (4-wide interleaved quads in Mode 0, 2-wide zero-spill inlined full-Hessian pairs in Mode 1):

- **Unconstrained (`flags = 0`):** $(\mu, \alpha, \beta) = (e^{\theta_0}, e^{\theta_1}, e^{\theta_2})$ on the box $\theta \in [-25, 25]^3$, guaranteeing $\mu, \alpha, \beta > 0$.
- **Stationary-Constrained (`flags = 1`):** $\mu = e^{\theta_0},\; \beta = e^{\theta_2},\; n = \sigma(\theta_1) \in (0, 1),\; \alpha = n\beta < \beta$ on $\theta \in [-25, 25]^3$, strictly enforcing stationarity $n < 1$.
- **Active-Set Box Projection & Strict NaN Rejection:** Projects active box constraints ($\theta_j \in \{-25, +25\}$ with outward gradient) out of the $3 \times 3$ damped Newton system so boundary optima (such as raw tied fills hitting $\beta = e^{25}$) converge cleanly to KKT optimality instead of stalling. Every floating-point convergence and step-acceptance branch uses strictly ordered NaN-rejecting comparisons and explicit `0x7FF` finiteness checks.
- **Observed-Information Standard Errors:** Inverts $I(\hat\theta) = -H(\hat\mu, \hat\alpha, \hat\beta)$ via $3 \times 3$ Cholesky and computes $\text{SE}(\hat n)$ via the delta method $\nabla n^T I^{-1} \nabla n$.

### 3. Time-Rescaling Theorem Compensator Residuals & KS Diagnostics (Mode 2)

By Ogata's time-rescaling theorem, under a correctly specified process the transformed inter-arrival intervals:

$$\tau_i = \Lambda(t_i) - \Lambda(t_{i-1}) = \hat\mu \Delta t_i + \hat\alpha \cdot \frac{1 - e^{-\hat\beta \Delta t_i}}{\hat\beta}(1 + A_{i-1}), \qquad i = 1, \dots, N-1$$

are i.i.d. $\operatorname{Exp}(1)$ (using $\Delta t_i \phi_1(\hat\beta \Delta t_i)$ whenever $\hat\beta \Delta t_i \le 0.1$). Mode 2 batch-precomputes $e^{-\hat\beta \Delta t_i}$ and $\ln(\lambda_i)$ in 2-wide inlined NEON, runs the exact compensator recursion, executes an in-place iterative `O(M log M)` heapsort natively in raw ARM64, and evaluates the exact Kolmogorov-Smirnov supremum $D_{\text{KS}}$ in 2-wide NEON alongside the dispersion ratio $\operatorname{Var}(\tau)/\bar{\tau}^2$ and lag-1 autocorrelation $\rho_1(\tau)$.

### 4. Bivariate $2 \times 2$ Aggressive Buy/Sell Cross-Excitation (Mode 3)

Splitting order flow by trade initiator (`mark = 0` aggressive buy, `mark = 1` aggressive sell):

$$\lambda_d(t_i) = \mu_d + \sum_{j \in \{0,1\}} \sum_{k < i,\, m_k = j} \alpha_{dj} e^{-\beta_{dj}(t_i - t_k)}, \qquad d \in \{0, 1\}$$

Mode 3 maps the two excitation columns $[j=0, j=1]$ natively onto 2-wide NEON `.2d` registers with inlined `exp`/`ln`, computing the exact log-likelihood, all 10 analytical gradient components (with small-argument cancellation protection), and the spectral radius $\rho(G)$ of the branching matrix $G_{dj} = \alpha_{dj} / \beta_{dj}$.

---

## Primary-Source Public Data & Manifest Integrity

All data come directly from **Binance Public Historical Spot Trades** (`https://data.binance.vision/data/spot/daily/trades/`) for **`2026-12-23 UTC`**, verified against Binance's official `.CHECKSUM` SHA-256 files:

| Symbol | Date (UTC) | Timestamp Unit | Raw Daily Trades | Tied Intervals (`dt = 0`) | Daily Quote Volume (USDT) | Official `.zip` SHA-256 (prefix) |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| **BTCUSDT** | `2026-12-23` | Microseconds | 4,380,913 | 3,893,030 (**88.86%**) | $1,067,462,857 | `1a1b48f8d0f06846...` |
| **ETHUSDT** | `2026-12-23` | Microseconds | 2,438,368 | 2,070,314 (**84.91%**) | $517,613,356 | `d130ed90ab551d18...` |

`scripts/fetch_data.py` defaults to fail-closed read-only `--verify` (zero network access): it binds every required filename directly to `data/streams/<name>` and its exact SHA-256 in `data/manifest.json`, rejects path redirection, symlinks, nested subdirectories, and any untracked files under `data/`. `--refresh` is mutually exclusive with `--verify`.

---

## Empirical Microstructure Findings (`2026-12-23 UTC`)

![Benchmark & Microstructure Diagnostics](assets/hawkes_benchmark.png)

### 1. Tied-Timestamp Inflation vs Burst Aggregation & Cross-Asset Comparison

Even at **1-microsecond** exchange clock precision, **87.84%** of consecutive raw trade fills during the BTCUSDT US equity open overlap (`14:30–15:00 UTC`, `232,512` fills across `28,271` unique timestamps) share identical timestamps. Most tied clusters reflect a single aggressive market order sweeping multiple resting limit orders atomically, though **4** BTCUSDT and **5** ETHUSDT US-open microsecond timestamps contain opposing-aggressor fills (both buy- and sell-initiated within the same microsecond); burst aggregation assigns the quote-volume-dominant aggressor side per microsecond.

| Stream (`2026-12-23 UTC`, 30 min = 1,800 s) | Events $N$ | Tied % | $\hat\mu$ (s⁻¹) | $\hat\beta$ (s⁻¹) | Half-Life | Branching Ratio $\hat n \pm \text{SE}$ | Converged Starts | KS Stat | Dispersion | Lag-1 $\rho_1$ | Ljung-Box $Q(10)$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| **BTCUSDT US Open — Raw Fills ($\beta = e^{25}$ cap)** | 232,512 | 87.84% | 15.71 | $7.20 \times 10^{10}$\* | $9.6\text{ ps}$ | **0.8784** $\pm$ 0.0019 | 4/4 (stat: 4/4) | 0.8784 | 27.088 | -0.0019 | 444.8 |
| **BTCUSDT US Open — Sub-μs Jitter (`<1 μs`)** | 232,512 | 0.00% | 15.66 | $6.30 \times 10^6$ | $0.11\text{ μs}$ | **0.8788** $\pm$ 0.0019 | 4/4 (stat: 4/4) | 0.3189 | 1.402 | 0.1207 | 5,159.9 |
| **BTCUSDT US Open — Burst-Aggregated** | 28,271 | 0.00% | 7.49 | 509.03 | **1.36 ms** | **0.5228** $\pm$ 0.0046 | 4/4 (stat: 4/4) | 0.0665 | 1.301 | 0.1917 | 2,677.7 |
| **BTCUSDT Quiet Asia (`02:30–03:00`) — Burst-Agg** | 14,678 | 0.00% | 3.94 | 421.78 | **1.64 ms** | **0.5172** $\pm$ 0.0063 | 4/4 (stat: 4/4) | 0.0829 | 1.423 | 0.1509 | 868.8 |
| **ETHUSDT US Open — Burst-Aggregated** | 20,191 | 0.00% | 4.28 | 380.05 | **1.82 ms** | **0.6187** $\pm$ 0.0058 | 3/4 (stat: 4/4) | 0.0760 | 1.749 | 0.1373 | 734.5 |

*\*On raw fills with exact $\Delta t = 0$ ties, the unconstrained log-likelihood increases monotonically as $\beta \to \infty$; active-set box-projected Newton converges cleanly (`4/4` starts for both unconstrained and stationary, $\ell = 5,382,371.37$) to the conditional MLE at the $\beta = e^{25}$ box ceiling, where $\hat n = 0.8784$ equals the tied-interval fraction $N_{\text{tie}}/N = 204,241 / 232,512$.*

Key microstructure takeaways:
1. **Naive raw fills degenerate $\beta \to \infty$ and inflate $\hat n$ to the tie fraction:** At the $\beta = e^{25}$ upper ceiling, both unconstrained and stationary box-constrained MLEs converge (`4/4`) to $\hat n = 0.8784 \pm 0.0019$, $\hat\mu = 15.71\text{ s}^{-1}$, $\ell = 5,382,371.37$, with $\text{KS} = 0.8784$ (literally the tied-interval fraction) and severe overdispersion (`27.09`).
2. **Microsecond jittering does NOT fix simultaneous fills:** Spreading tied fills uniformly inside their $1\text{ μs}$ bin yields virtually the same inflated branching ratio (**0.8788 ± 0.0019** vs raw **0.8784** and burst-aggregated **0.5228**) with an artificial $0.11\text{ μs}$ half-life and $\text{KS} = 0.3189$. Burst aggregation of simultaneous matching-engine fills is essential.
3. **Intraday diurnal regime shift (hourly 5-minute sampling):** Across 24 hourly 5-minute burst-aggregated UTC slices (`:00–:05` of each UTC hour, separated by 55-minute gaps — `2` of `24` hours sampled on `2026-12-23`), BTCUSDT event rate swings **5.1×** from **3.37 events/s** (`06:00–06:05 UTC`) to **17.18 events/s** (`15:00–15:05 UTC`), while endogenous branching ratio $\hat n(h)$ spans **0.3032** (`11:00–11:05 UTC`) to **0.6994** (`02:00–02:05 UTC`, median **0.5073**).
4. **ETHUSDT exhibits higher endogeneity than BTCUSDT:** During the same `14:30–15:00 UTC` window, ETHUSDT branching ratio is **0.6187 ± 0.0058** vs BTCUSDT **0.5228 ± 0.0046** ($+0.0959$, **`12.97σ`** under independence).

### 2. Bivariate $2 \times 2$ Aggressive Buy vs Aggressive Sell Cross-Excitation (`BTCUSDT` US Open, `N = 28,271`)

Fitting the 10-parameter bivariate exponential Hawkes process (`14,358` buy-initiated, `13,913` sell-initiated burst events) via 3-start L-BFGS-B + damped Newton polish calling `dist/hawkes_arm64` Mode 3 converges cleanly (`converged: true`, all 3 starts within `8.89e-08` LL, `max |grad_theta| = 4.24e-09`, strictly positive-definite observed information `min eig = 5.98`):

$$G = \begin{pmatrix} n_{B \leftarrow B} & n_{B \leftarrow S} \\ n_{S \leftarrow B} & n_{S \leftarrow S} \end{pmatrix} = \begin{pmatrix} 0.5403 \pm 0.0065 & 0.0114 \pm 0.0017 \\ 0.0077 \pm 0.0015 & 0.5170 \pm 0.0064 \end{pmatrix}, \qquad \rho(G) = 0.5436 \pm 0.0059$$

- Exogenous baseline rates are nearly symmetric ($\hat\mu_B = 3.58 \pm 0.05\text{ s}^{-1}$, $\hat\mu_S = 3.67 \pm 0.05\text{ s}^{-1}$).
- **Same-side self-excitation dominates opposite-side cross-excitation by `55.44× ± 6.57×`** (mean diagonal $0.5286$ vs mean off-diagonal $0.0095$), consistent with child-order splitting and momentum sweeping dominating millisecond-scale cross-book reaction.
- Log-likelihood parity vs the independent Python oracle: `71,977.86807824211` vs `71,977.86807824211` (relative error **`0.0`**).

---

## Interleaved Compute Benchmarks (Apple M5 Max, `macOS 27.3.1`)

All timings are **compute-only**, bracketed by `ISB` + `MRS CNTVCT_EL0`, converted via overflow-safe `divmod` using each binary's live `CNTFRQ_EL0` (`24,000,000 Hz` for `dist/hawkes_arm64` targeting macOS 14 SDK; `1,000,000,000 Hz` for clang-21 C binaries targeting macOS 27 ARMv8.6 `FEAT_ECV`). All three compiled binaries pre-touch output buffers and allocate/free Mode 2 scratch **outside** the compute timer, use identical cancellation-free compensator math, and run **11 interleaved repetitions** with cyclic ordering after warmup. NEON-C uses the **exact same 4-wide Mode 0 layout, 2-way even/odd Estrin-Horner `exp_2d`/`ln_2d`, and split-LN2 Cody-Waite reduction** as Raw ARM64 (including NEON `exp`/`ln` in Modes 2 & 3), and Scalar-C Mode 0 computes only LL + gradient (zero unused Hessian moments).

| Workload | Raw ARM64+NEON (median / p10–p90) | Matched NEON-C `-O3` (median) | Scalar-C `-fno-vec` (median) | Python / NumPy / SciPy | ARM64 vs NEON-C | ARM64 vs Scalar-C | ARM64 vs Python |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Mode 0: 64×64 Conditional Slice** (`N=4,096`, 16.78M evals) | **47.26 ms** (47.22–47.30) | 60.59 ms | 58.11 ms | 105.00 ms | **1.28× faster** | **1.23× faster** | **2.22× faster** |
| **Mode 0: 16×16 Full Stream** (`N=28,271`, 7.24M evals) | **20.47 ms** (20.44–20.54) | 26.22 ms | 25.30 ms | 115.57 ms | **1.28× faster** | **1.24× faster** | **5.65× faster** |
| **Mode 1: 16-Start MLE** (`N=28,271`, stationary) | **29.43 ms** (29.39–29.47) | 24.93 ms | **19.77 ms** | 7,715.26 ms\* | 0.85× (C wins) | 0.67× (C wins) | **262.1× faster**\* |
| **Mode 2: Compensator + KS** (`N=28,271`) | **1.68 ms** (1.67–1.70) | **0.91 ms** | 0.93 ms | 20.85 ms | 0.54× (C wins) | 0.55× (C wins) | **12.4× faster** |
| **Mode 3: Bivariate 2×2 (16 mats)** (`N=28,271`) | **5.74 ms** (5.45–5.90) | 5.03 ms | **4.84 ms** | 1,035.81 ms\* | 0.88× (C wins) | 0.84× (C wins) | **180.6× faster**\* |

*\*Python extrapolations (no synthetic percentiles): Mode 1 SciPy L-BFGS-B measured on 2 full starts on `N=28,271` ticks (`474.9 ms`, `489.5 ms`; mean `482.2 ms/start`) × 16; Mode 3 Python oracle measured on 1 matrix (`64.74 ms`) × 16.*

> **Fair-C Re-Audit Disclosure (`RECLASSIFIED_PARITY`):** The table above preserves the original published 11-rep Apple M5 Max snapshot in `data/benchmark_results.json` (where `scripts/verify.sh:64` omitted `-mcpu=native` and Mode 0 `hawkes_c_simd.c` called generic full-guard `neon_exp_2d`/`neon_log_2d` sequentially instead of ASM's domain-specialized interleaved 4-wide non-positive `exp` + positive `ln`). Under a fair algorithm-matched `-O3 -mcpu=native` strict IEEE-754 NEON-C baseline on the same Apple M5 Max (9 interleaved reps), Mode 0 64×64 drops from `60.53 ms` (`1.281×`) to **`45.79 ms` vs `47.24 ms` ARM64 (`0.969×`, Fair C wins)** with **bit-exact `0.00e+00` parity** across all `16,384` outputs. Both `scripts/verify.sh` (`-mcpu=native`) and `baselines/c/hawkes_c_simd.c` have been remediated in-repo; see [Pure ARM64+NEON vs. Rust / C (LLVM)](#pure-arm64neon-vs-rust--c-llvm-does-it-make-sense-here) below.

### Direct `--test-math` Transcendental ULP Audit (`dist/hawkes_arm64`)

Measured directly on the shipped binary via `./dist/hawkes_arm64 --test-math <in.bin> <out.bin>` across **3,538** IEEE-754 double probe values (and cross-checked on `build/hawkes_c_simd` in pytest):

| Function | Normal Range Max ULP | Subnormal Range Max ULP | Negative Inputs (`x < 0`) | Zero (`x = 0`) | `+Inf` / Overflow |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`_neon_exp_2d`** | **2 ULP** (`[-708, 709]`) | **1 ULP** (`[-745.1, -708.4]`) | finite (`exp(x)`) | `1.0` | `+Inf` (`x > 709.78`) |
| **`_neon_log_2d`** | **1 ULP** (`[2.2e-308, 1e300]`) | **0 ULP** (`[5e-324, 2.2e-308)`) | **`NaN`** (verified) | **`-Inf`** (verified) | **`+Inf`** (verified) |

---

## Hardening & Binary Safety Architecture

- **Private Input Copy & Checked `close()`:** Reads the entire input file via an `EINTR`-safe `SYS_read` loop into a private anonymous `MAP_PRIVATE | MAP_ANON` buffer, executes a 1-byte EOF growth probe, and checks the `close()` return status on both input (exit `2`) and output (exit `5`) across ARM64, NEON-C, and Scalar-C.
- **TOCTOU-Free Input == Output Aliasing Guard:** Opens output with `O_WRONLY | O_CREAT` (**without `O_TRUNC`**), runs `fstat64` on the opened descriptor (failing closed on error), verifies `(st_dev, st_ino)` against the input descriptor, and invokes `ftruncate(fd_out, 0)` only after verification. Symlink and direct-path aliases exit cleanly with code `7` without touching the input file.
- **Strict IEEE-754 Finiteness, Overflow & Mode 4 Gating:** Rejects any `NaN`, `+Inf`, or `-Inf` (exponent mask `0x7FF0000000000000`) on **both** inputs and outputs (including inlined 4-wide Mode 0 intensity overflow to `+Inf`, verified on 1, 4, and 5 parameter sets), strictly gates Mode 4 behind `--test-math`, enforces `0 <= t_0 <= ... <= t_{N-1} <= T`, positive `mu, beta`, non-negative `alpha`, strict `alpha < beta` in stationary Mode 1, and `{0.0, 1.0}` marks in Mode 3.
- **Exact Deterministic Exit Codes** (all verified in `tests/test_hawkes.py`): `0` OK, `1` bad CLI args, `2` input I/O or concurrent size drift, `3` malformed header/size/flags or ungated Mode 4, `4` output open/`fstat64` error, `5` write/`ftruncate`/`close` error (verified via `RLIMIT_FSIZE=1`), `6` mmap OOM (verified directly against `emit_mmap_anon` via an out-of-range `1 << 50` B XNU `SYS_mmap` allocation, since macOS XNU does not allow lowering `RLIMIT_AS` below active VM), `7` aliasing guard, `8` non-finite/overflow or domain violation.

---

## Scope, Limitations & Where We Lose

1. **Tied-Timestamp Inflation of $\hat n = \alpha/\beta$:** Raw exchange trade feeds emit multiple identical-timestamp fills (`88.86%` of BTCUSDT and `84.91%` of ETHUSDT daily intervals on `2026-12-23`), including a small number of same-microsecond opposing-aggressor fills (`4` BTCUSDT, `5` ETHUSDT during US open). Both raw fills (`n = 0.8784` at the $\beta = e^{25}$ ceiling) and sub-microsecond jittering (`n = 0.8788`) severely overstate market endogeneity relative to burst aggregation (`0.5228`).
2. **Intraday Diurnal Seasonality, Conditional Slice & KS Caveat:** Our core kernel assumes a piecewise-constant exogenous baseline $\mu$ over each window. Real 24-hour crypto order flow exhibits a 5.1× diurnal rate swing (`3.37` to `17.18 events/s` across our 24 hourly 5-minute slices), causing stationary constant-$\mu$ models over 30-minute windows to be rejected by Ogata's KS test (`KS = 0.0665`, uncorrected asymptotic one-sample $\operatorname{Exp}(1)$ $p \approx 4.6 \times 10^{-109}$, without Lilliefors in-sample parameter-estimation recalibration) and Ljung-Box (`Q(10) = 2,677.7`). Note also that the 64×64 likelihood surface in Panel 2 is a **2D conditional log-likelihood slice** holding $\mu$ fixed at the full-stream MLE $\hat\mu = 7.49\text{ s}^{-1}$, rather than a profile likelihood re-optimizing $\mu$ at each $(n, \beta)$ grid point.
3. **Single-Exponential vs Sum-of-Exponentials / Power-Law Kernel Decay:** Burst-aggregated residuals still exhibit overdispersion (`Var(τ)/Mean(τ)² = 1.30–1.75`) and positive lag-1 autocorrelation (`0.14–0.19`), reflecting the known limitation of single-exponential kernels (half-life ~1.4 ms) relative to multi-timescale power-law or sum-of-exponentials kernels.
4. **Serial `O(N)` Recursion & Where Compiled C Beats Raw ARM64:**
   - **Mode 1 (16-Start MLE): Scalar-C (`19.77 ms`) and NEON-C (`24.93 ms`) beat Raw ARM64 (`29.43 ms`).** Pairing two independent starts in 2-wide NEON wastes cycles whenever one start converges in fewer iterations than its partner (lane divergence), whereas Scalar-C moves immediately to the next start and uses Apple's tuned `libm` scalar `exp`/`log`; clang also schedules register-renamed spills across the 14-accumulator Hessian loop more aggressively than our hand-scheduled 2-wide loop.
   - **Mode 2 (Single-Stream Compensator + KS): NEON-C (`0.91 ms`) and Scalar-C (`0.93 ms`) beat Raw ARM64 (`1.68 ms`).** The recurrence $A_i = E_i(1 + A_{i-1})$ and heapsort are inherently scalar, and clang's loop-unrolled heapsort and branchless codegen outrun our compact raw ARM64 heapsort.
   - **Mode 3 (Bivariate 2×2): Scalar-C (`4.84 ms`) and NEON-C (`5.03 ms`) beat Raw ARM64 (`5.74 ms`).** Our inlined Mode 3 narrowed the gap to `0.88×` vs NEON-C, with clang still edging ahead via register scheduling across the mark-dependent branch.
   - **Mode 0 (Batched 2D Conditional Slice — Fair-C Re-Audit):** In the original published snapshot (`data/benchmark_results.json`), Raw ARM64+NEON (`47.26 ms`) beat the original `clang -O3` NEON-C baseline (`60.59 ms`) by `1.28×` (`20.47 ms` vs `26.22 ms` on 7.24M full-stream evals), Scalar-C by `1.23–1.24×`, and vectorized NumPy by `2.22–5.65×`. However, the algorithmic re-audit established that the entire `1.28×` gap over NEON-C came from omitting `-mcpu=native` in `scripts/verify.sh:64` and calling generic full-guard `neon_exp_2d`/`neon_log_2d` sequentially in C vs. ASM's domain-specialized interleaved 4-wide non-positive `exp` + positive `ln`; matching both in strict IEEE-754 `-O3 -mcpu=native` C yields **`45.79 ms` vs `47.24 ms` ARM64 (`0.969×`, bit-exact `0.00e+00`)** on Apple M5 Max (`57.94 ms` vs `59.39 ms`, `0.976×`, bit-exact on Apple M4).
5. **Platform Scope:** `dist/hawkes_arm64` targets macOS Apple Silicon (`arm64` Mach-O, XNU syscalls). `baselines/c/hawkes_c.c` is portable across AArch64 and non-ARM POSIX targets (verified with `clang -arch x86_64 -fsyntax-only -Wall -Wextra -Werror` using `<time.h>` `CLOCK_MONOTONIC`), whereas `baselines/c/hawkes_c_simd.c` requires AArch64 NEON intrinsics and fails cleanly at compile time (`#error`) on non-ARM targets.

---

## Reproducibility & Verification

Run all 8 verification gates locally (zero `.github/workflows` + full tracked-repo privacy scan, fail-closed manifest check, raw Mach-O rebuild, binary size/symbols/codesign/`otool -tvj` + `udf` audit, C baseline compilation + portable x86_64 syntax check, full 26-test pytest parity + `--test-math` ULP + regression + exit-code suite, `ruff` lint, benchmark SHA-256 receipt verification, and git noreply author check):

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

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (hawkes-silicon) — `RECLASSIFIED_PARITY` (`0.969×` vs. fair algorithm-matched `-O3 -mcpu=native` NEON-C; originally published as `1.28×`):** **No for single-core kernel speed — strict IEEE-754 `-O3 -mcpu=native` NEON-C beats raw ARM64 across every mode (`0.969×` on Mode 0, `0.54×–0.88×` on Modes 1–3).** The original `1.28×` Mode 0 advantage (`47.26 ms` vs `60.59 ms`) traced entirely to two baseline handicaps (`scripts/verify.sh:64` missing `-mcpu=native`, plus generic full-guard sequential `neon_exp_2d`/`neon_log_2d` in C vs. ASM's domain-specialized interleaved 4-wide non-positive `exp` + positive `ln` with the exact `(lam - lam)` IEEE-754 NaN-poison guard). Removing both handicaps in standard strict IEEE-754 C (`-O3 -mcpu=native`, zero `-ffast-math`, zero inline compute asm) flipped Mode 0 to **`45.79 ms` vs `47.24 ms` ARM64 (`0.969×`)** with **bit-exact `0.00e+00` parity** across all `16,384` outputs on Apple M5 Max (and `57.94 ms` vs `59.39 ms`, `0.976×`, bit-exact on Apple M4). For any production, cross-platform (`x86_64`/Linux), multi-threaded, or team-maintained deployment, Rust (`std::arch::aarch64`) or C (`<arm_neon.h>`) with `-O3 -mcpu=native` is strictly superior; pure raw ARM64 Mach-O emission remains a zero-dependency binary-footprint and low-level verification artifact (`33,145 B`, zero `libc`/`libm` imports).

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Mode 0 64×64 — Original Published Snapshot** (`data/benchmark_results.json`, M5 Max, 11 reps; C lacked `-mcpu=native` & used generic `exp`/`ln`) | `47.26 ms` (`1.00×`) | `60.59 ms` (`1.28×`, `-O3` only) | `58.11 ms` (`1.23×`) | `105.00 ms` (`2.22×` vs NumPy; `7,715.26 ms` / `262.1×` on 16-start MLE) |
| **Mode 0 64×64 — Fair-C Re-Audit (`RECLASSIFIED_PARITY`)** (M5 Max, 9 interleaved reps, Apple Clang `21.0.0`, `-O3 -mcpu=native`, strict IEEE-754; Mode 1 MLE: `0.85×`) | `47.24 ms` (`1.00×`) | **`45.79 ms` (`0.969×`, Fair C wins)** *(live orig C: `60.53 ms` / `1.281×`; parity: **bit-exact `0.00e+00`** across `16,384` doubles; live M4 check: `57.94 ms` vs `59.39 ms` = `0.976×`, bit-exact)* | `58.11 ms` (`1.23×` published) | `105.00 ms` (`2.22×` vs NumPy) |
| **Binary Footprint & Imports** | **`33,145 B`**, `997` `.2d`/`.16b` NEON ops, **`0` libc/libm imports** | `51,616 B` (`build/hawkes_c_simd`, `clang`/LLVM; same backend as `rustc`) | `35,008 B` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

**Fair-C Re-Audit Root Cause (`TRANSCENDENTAL_SPECIALIZATION_AND_COMPILER_FLAGS`) & In-Repo Remediation:**
1. **Missing `-mcpu=native`:** `scripts/verify.sh:64` previously compiled `baselines/c/hawkes_c_simd.c` with `clang -O3 -Wall -Wextra -Werror` (no `-mcpu=native`), fixed to `clang -O3 -mcpu=native -Wall -Wextra -Werror`.
2. **Transcendental Specialization Asymmetry:** `baselines/c/hawkes_c_simd.c` Mode 0 `univ_eval_grad_4d` previously called generic `neon_exp_2d`/`neon_log_2d` (full `+Inf`/NaN/0/neg masks + 4 `vbslq_f64` selects) sequentially on pair A then pair B, whereas `silicon/build_hawkes.py:1249-1428` (`_emit_univ_eval_grad_4d`) inlined domain-specialized non-positive `exp` (`-beta*dt <= 0`, omitting `+Inf` clamp) and positive `ln` (replacing 5 special-case guards with the exact 2-instruction `(lam - lam)` NaN-poison identity) interleaved 4-wide across pairs A and B. `baselines/c/hawkes_c_simd.c` now implements this exact algorithm-matched 4-wide Mode 0 kernel with `restrict` on `t` (keeping generic `neon_exp_2d`/`neon_log_2d` intact for Mode 4 `--test-math` and Modes 1–3) and preserves bit-exact `0.00e+00` parity against `dist/hawkes_arm64`.

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* original published raw median was `1.005×` (geomean `1.025×`, IQR `[0.925×, 1.113×]`, `9` clear wins `>= 1.20×`); after live fair-C re-audit of all `9` `ARM64_CLEAR_WIN` repos (`0 / 9` survived above `1.05×`), suite median moves to **`0.990×`**, geomean to **`0.957×`**, IQR to **`[0.910×, 1.030×]`**, with **`0`** clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `28` ties `0.95×–1.09×`, and `24` LLVM wins `< 0.95×`. Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability and equal or better single-core throughput.
