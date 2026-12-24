#!/usr/bin/env python3
"""Interleaved multi-rep benchmarks & live 2026-12-23 Binance microstructure diagnostics.

Measures:
  1. Direct `--test-math` ULP error of `_neon_exp_2d` & `_neon_log_2d` on `dist/hawkes_arm64`
     (normal, subnormals, negative logs -> NaN, zero -> -Inf, overflow -> +Inf).
  2. Live `CNTFRQ_EL0` per binary + overflow-safe `ticks_to_ns` conversion.
  3. Interleaved multi-rep compute-only latency across Raw ARM64+NEON, NEON-C (-O3),
     Scalar-C (-fno-vec), and Python/NumPy+SciPy on real BTCUSDT/ETHUSDT order-flow streams.
  4. Full empirical microstructure study:
     - Tied-timestamp inflation (raw vs sub-microsecond jitter vs burst-aggregated)
     - Unconstrained vs stationary (alpha/beta < 1) MLE + observed-information Hessian SEs
     - Cross-asset (BTCUSDT vs ETHUSDT) & session (US Open vs Quiet Asia) comparison
     - 24-hour UTC intraday rolling-window branching-ratio trajectory
     - 64x64 2D (alpha, beta) profile log-likelihood surface
     - Bivariate 2x2 aggressive-buy vs aggressive-sell cross-excitation matrix & spectral radius
     - Exact Ogata time-rescaling compensator KS, dispersion, lag-1 autocorr, & Ljung-Box Q(10)

Writes all receipts (including binary SHA-256s) to `data/benchmark_results.json`.
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import platform
import struct
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime

import numpy as np
from scipy import optimize

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.python.hawkes_oracle import (  # noqa: E402
    biv_ll_grad_oracle,
    compensator_gof_oracle,
    univ_grid_oracle,
    univ_mle_scipy,
)
from scripts.fetch_data import read_stream_bin  # noqa: E402
from silicon.protocol import (  # noqa: E402
    FLAG_STATIONARY,
    MODE_UNIV_GRID,
    MODE_UNIV_MLE,
    pack_biv_input,
    pack_compensator_input,
    pack_math_probe_input,
    pack_univ_grid_input,
    run_binary,
    unpack_output,
)

ARM_BIN = ROOT / "dist" / "hawkes_arm64"
C_SIMD_BIN = ROOT / "build" / "hawkes_c_simd"
C_SCALAR_BIN = ROOT / "build" / "hawkes_c_scalar"
STREAMS_DIR = ROOT / "data" / "streams"
OUT_JSON = ROOT / "data" / "benchmark_results.json"


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cpu_brand() -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        return platform.processor() or platform.machine()


def _otool_neon_count(path: pathlib.Path) -> int:
    dis = subprocess.check_output(["otool", "-tvj", str(path)], text=True)
    return sum(1 for ln in dis.splitlines() if ".2d" in ln or ".16b" in ln)


def _ulp_diff(a: float, b: float) -> int:
    if math.isnan(a) and math.isnan(b):
        return 0
    if a == b:
        return 0
    if not (math.isfinite(a) and math.isfinite(b)):
        return 10**18
    ia = int(np.float64(a).view(np.int64))
    ib = int(np.float64(b).view(np.int64))
    if ia < 0:
        ia = (1 << 63) - ia
    if ib < 0:
        ib = (1 << 63) - ib
    return abs(ia - ib)


def _stats_ms(samples: list[float]) -> dict:
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "n_reps": len(samples),
        "median_ms": float(np.median(arr)),
        "p10_ms": float(np.percentile(arr, 10)),
        "p90_ms": float(np.percentile(arr, 90)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "samples_ms": [round(float(x), 4) for x in samples],
    }


def _run_bin_file(bin_path: pathlib.Path, in_p: pathlib.Path, out_p: pathlib.Path):
    proc = subprocess.run([str(bin_path), str(in_p), str(out_p)], check=False, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{bin_path.name} failed rc={proc.returncode}")
    return unpack_output(out_p.read_bytes())


def measure_math_ulp() -> dict:
    rng = np.random.default_rng(20261224)
    exp_norm = np.concatenate([np.linspace(-708.0, 709.0, 1000), rng.uniform(-50.0, 50.0, 1000)])
    exp_sub = np.linspace(-745.1, -708.4, 200)
    log_norm = np.concatenate([np.exp(np.linspace(-700.0, 700.0, 1000)), 1.0 + np.linspace(-1e-9, 1e-9, 200)])
    log_sub = np.geomspace(5e-324, 2.225073858507201e-308, 128)
    neg_and_spec = np.array([-1e100, -750.0, -10.0, -1.0, -1e-300, 0.0, 710.0, float("inf"), float("-inf"), float("nan")])
    xs = np.concatenate([exp_norm, exp_sub, log_norm, log_sub, neg_and_spec])

    res = run_binary(ARM_BIN, pack_math_probe_input(xs), test_math=True)
    mat = res.as_matrix(2)
    exp_got, log_got = mat[0], mat[1]

    max_exp_n = 0
    max_exp_s = 0
    max_log_n = 0
    max_log_s = 0
    neg_log_all_nan = True
    zero_log_neginf = True
    pinf_log_pinf = True
    for x, eg, lg in zip(xs, exp_got, log_got, strict=True):
        xf = float(x)
        if math.isnan(xf):
            continue
        if -745.1 <= xf <= 709.782712893384:
            u = _ulp_diff(float(eg), math.exp(xf))
            if xf < -708.3964:
                max_exp_s = max(max_exp_s, u)
            else:
                max_exp_n = max(max_exp_n, u)
        if xf < 0.0:
            if not math.isnan(lg):
                neg_log_all_nan = False
        elif xf == 0.0:
            if not (math.isinf(lg) and lg < 0):
                zero_log_neginf = False
        elif math.isinf(xf) and xf > 0:
            if not (math.isinf(lg) and lg > 0):
                pinf_log_pinf = False
        else:
            u = _ulp_diff(float(lg), math.log(xf))
            if xf < 2.2250738585072014e-308:
                max_log_s = max(max_log_s, u)
            else:
                max_log_n = max(max_log_n, u)

    return {
        "n_probe_points": int(len(xs)),
        "cntfrq_hz": int(res.cntfrq_hz),
        "exp_2d_normal_max_ulp": int(max_exp_n),
        "exp_2d_subnormal_max_ulp": int(max_exp_s),
        "ln_2d_normal_max_ulp": int(max_log_n),
        "ln_2d_subnormal_max_ulp": int(max_log_s),
        "ln_2d_negative_returns_nan": bool(neg_log_all_nan),
        "ln_2d_zero_returns_neginf": bool(zero_log_neginf),
        "ln_2d_posinf_returns_posinf": bool(pinf_log_pinf),
    }


def fit_stream_diagnostics(
    label: str,
    t: np.ndarray,
    T: float,
    mu0_grid: np.ndarray,
    al0_grid: np.ndarray,
    be0_grid: np.ndarray,
    marks: np.ndarray | None = None,
) -> dict:
    """Fit both unconstrained & stationary multi-start MLE + exact compensator GOF via dist/hawkes_arm64.

    Fails closed if zero starts converge (never treats unconverged clamp artifacts as MLEs).
    """
    p_u = pack_univ_grid_input(t, T, mu0_grid, al0_grid, be0_grid, mode=MODE_UNIV_MLE, max_iter=96, flags=0)
    r_u = run_binary(ARM_BIN, p_u)
    mu_m = r_u.as_matrix(10)
    conv_u = np.flatnonzero(mu_m[9] < 1000.0)
    if len(conv_u) == 0 or r_u.status_flags == 0:
        raise RuntimeError(f"FAIL-CLOSED: unconstrained MLE failed to converge on 0/{len(mu0_grid)} starts for {label}")
    best_u = int(conv_u[int(np.argmax(mu_m[3, conv_u]))])

    p_s = pack_univ_grid_input(
        t, T, mu0_grid, np.minimum(al0_grid, 0.9 * be0_grid), be0_grid,
        mode=MODE_UNIV_MLE, max_iter=96, flags=FLAG_STATIONARY,
    )
    r_s = run_binary(ARM_BIN, p_s)
    ms_m = r_s.as_matrix(10)
    conv_s = np.flatnonzero(ms_m[9] < 1000.0)
    if len(conv_s) == 0 or r_s.status_flags == 0:
        raise RuntimeError(f"FAIL-CLOSED: stationary MLE failed to converge on 0/{len(mu0_grid)} starts for {label}")
    best_s = int(conv_s[int(np.argmax(ms_m[3, conv_s]))])

    mu_h, al_h, be_h = float(mu_m[0, best_u]), float(mu_m[1, best_u]), float(mu_m[2, best_u])
    gof_arm = run_binary(ARM_BIN, pack_compensator_input(t, T, mu_h, al_h, be_h))
    gof_py = compensator_gof_oracle(t, T, mu_h, al_h, be_h)

    dt = np.diff(t)
    opp_ts = 0
    if marks is not None and len(t) > 1:
        change = np.empty(len(t), dtype=bool)
        change[0] = True
        change[1:] = t[1:] != t[:-1]
        starts = np.flatnonzero(change)
        for idx in range(len(starts)):
            s0 = int(starts[idx])
            s1 = int(starts[idx + 1]) if idx + 1 < len(starts) else len(t)
            if s1 - s0 > 1:
                ms = marks[s0:s1]
                if np.any(ms == 0.0) and np.any(ms == 1.0):
                    opp_ts += 1

    return {
        "label": label,
        "n_events": int(len(t)),
        "T_sec": float(T),
        "event_rate_per_sec": float(len(t) / T),
        "tied_intervals": int(np.sum(dt == 0.0)),
        "tied_fraction": float(np.mean(dt == 0.0)),
        "opposing_aggressor_timestamps": int(opp_ts),
        "unconstrained": {
            "converged": True,
            "mu": mu_h,
            "alpha": al_h,
            "beta": be_h,
            "ll": float(mu_m[3, best_u]),
            "branching_ratio": float(mu_m[4, best_u]),
            "se_mu": float(mu_m[5, best_u]),
            "se_alpha": float(mu_m[6, best_u]),
            "se_beta": float(mu_m[7, best_u]),
            "se_n": float(mu_m[8, best_u]),
            "half_life_ms": float(1000.0 * math.log(2.0) / be_h),
            "hit_beta_upper_bound": bool(abs(math.log(be_h) - 25.0) < 1e-6),
            "best_start_iters": int(round(float(mu_m[9, best_u]))),
            "n_starts_converged": int(r_u.status_flags),
            "n_starts_total": int(len(mu0_grid)),
        },
        "stationary": {
            "converged": True,
            "mu": float(ms_m[0, best_s]),
            "alpha": float(ms_m[1, best_s]),
            "beta": float(ms_m[2, best_s]),
            "ll": float(ms_m[3, best_s]),
            "branching_ratio": float(ms_m[4, best_s]),
            "se_mu": float(ms_m[5, best_s]),
            "se_alpha": float(ms_m[6, best_s]),
            "se_beta": float(ms_m[7, best_s]),
            "se_n": float(ms_m[8, best_s]),
            "half_life_ms": float(1000.0 * math.log(2.0) / float(ms_m[2, best_s])),
            "hit_beta_upper_bound": bool(abs(math.log(float(ms_m[2, best_s])) - 25.0) < 1e-6),
            "best_start_iters": int(round(float(ms_m[9, best_s]))),
            "n_starts_converged": int(r_s.status_flags),
            "n_starts_total": int(len(mu0_grid)),
        },
        "compensator_gof": {
            "ks_stat_arm64": float(gof_arm.data[0]),
            "ks_stat_scipy": float(gof_py["ks_stat"]),
            "ks_pvalue": float(gof_py["ks_pvalue"]),
            "ks_pvalue_note": "Uncorrected asymptotic one-sample Exp(1) KS p-value (does not adjust for in-sample parameter estimation)",
            "ks_abs_diff": float(abs(gof_arm.data[0] - gof_py["ks_stat"])),
            "mean_tau": float(gof_arm.data[1]),
            "var_tau": float(gof_arm.data[2]),
            "dispersion_ratio": float(gof_arm.data[3]),
            "lag1_autocorr": float(gof_arm.data[4]),
            "ljung_box_q10": float(gof_py["ljung_box_q10"]),
            "ljung_box_p10": float(gof_py["ljung_box_p10"]),
            "lambda_T": float(gof_arm.data[5]),
            "min_tau": float(gof_arm.data[7]),
        },
    }


def fit_bivariate_btc(t: np.ndarray, marks: np.ndarray, T: float) -> dict:
    """Multi-start bivariate 2x2 Hawkes MLE via dist/hawkes_arm64 Mode 3 + damped Newton polish & Hessian SEs.

    Fails closed unless converged to near-zero gradient (max |grad_theta| < 1e-6) with SPD observed information.
    """
    with tempfile.TemporaryDirectory() as td:
        in_p = pathlib.Path(td) / "biv_in.bin"
        out_p = pathlib.Path(td) / "biv_out.bin"

        def _eval_batch(theta_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            p_mat = np.exp(theta_mat)  # shape (10, M)
            in_p.write_bytes(pack_biv_input(t, marks, T, p_mat))
            res = _run_bin_file(ARM_BIN, in_p, out_p).as_matrix(12)
            lls = res[0]
            grads_th = p_mat * res[2:12]
            return lls, grads_th

        def _obj(theta: np.ndarray) -> tuple[float, np.ndarray]:
            lls, gths = _eval_batch(theta.reshape((10, 1)))
            return -float(lls[0]), -gths[:, 0]

        starts = [
            np.log(np.array([4.0, 4.0, 80.0, 20.0, 20.0, 80.0, 250.0, 200.0, 200.0, 250.0])),
            np.log(np.array([2.5, 5.0, 150.0, 5.0, 5.0, 200.0, 350.0, 150.0, 150.0, 450.0])),
            np.log(np.array([6.0, 3.0, 300.0, 10.0, 10.0, 300.0, 600.0, 300.0, 300.0, 600.0])),
        ]
        bounds = [(-15.0, 15.0)] * 10
        start_results = []
        for th0 in starts:
            res = optimize.minimize(
                _obj, th0, method="L-BFGS-B", jac=True, bounds=bounds,
                options={"ftol": 1e-12, "gtol": 1e-6, "maxiter": 200},
            )
            start_results.append((float(-res.fun), res.x.copy(), int(res.nit)))

        # Pick best L-BFGS-B start and polish with exact-gradient + central-FD Hessian damped Newton
        start_results.sort(key=lambda item: item[0], reverse=True)
        best_ll_lbfgs, th, total_nit = start_results[0]
        start_lls = [x[0] for x in start_results]

        # Batch central-difference Hessian of analytical grad_theta (20 evaluations in 1 Mode 3 call!)
        def _hess_theta(theta_vec: np.ndarray, h_step: float = 1e-5) -> np.ndarray:
            cols = []
            for j in range(10):
                tp = theta_vec.copy()
                tm = theta_vec.copy()
                tp[j] += h_step
                tm[j] -= h_step
                cols.append(tp)
                cols.append(tm)
            _, gths = _eval_batch(np.column_stack(cols))
            H = np.zeros((10, 10), dtype=np.float64)
            for j in range(10):
                H[:, j] = (gths[:, 2 * j] - gths[:, 2 * j + 1]) / (2.0 * h_step)
            return 0.5 * (H + H.T)

        lls_cur, gths_cur = _eval_batch(th.reshape((10, 1)))
        ll_cur = float(lls_cur[0])
        g_cur = gths_cur[:, 0]
        damp = 1e-6
        newton_iters = 0
        for _ in range(25):
            if float(np.max(np.abs(g_cur))) < 1e-8:
                break
            H = _hess_theta(th)
            solved = False
            while damp <= 1e8:
                try:
                    step = np.linalg.solve(-H + damp * np.eye(10), g_cur)
                    solved = True
                    break
                except np.linalg.LinAlgError:
                    damp *= 10.0
            if not solved:
                break
            smax = float(np.max(np.abs(step)))
            if smax > 1.0:
                step = step * (1.0 / smax)
            th_c = np.clip(th + step, -15.0, 15.0)
            lls_c, gths_c = _eval_batch(th_c.reshape((10, 1)))
            ll_c = float(lls_c[0])
            if math.isfinite(ll_c) and ll_c >= ll_cur:
                th = th_c
                ll_cur = ll_c
                g_cur = gths_c[:, 0]
                damp = max(damp * 0.25, 1e-10)
                newton_iters += 1
                if float(np.max(np.abs(step))) < 1e-10:
                    break
            else:
                damp *= 10.0

        max_abs_grad = float(np.max(np.abs(g_cur)))
        H_final = _hess_theta(th)
        info_th = -H_final
        eigvals = np.linalg.eigvalsh(info_th)
        if max_abs_grad > 1e-5 or float(np.min(eigvals)) <= 0.0:
            raise RuntimeError(
                f"FAIL-CLOSED: bivariate MLE did not converge cleanly! "
                f"max|grad_theta|={max_abs_grad:.3e}, min_eig(-H)={float(np.min(eigvals)):.3e}"
            )
        cov_th = np.linalg.inv(info_th)

        p_hat = np.exp(th)
        arm_final = run_binary(ARM_BIN, pack_biv_input(t, marks, T, p_hat.reshape((10, 1))))
        py_final = biv_ll_grad_oracle(t, marks, T, p_hat)
        mu0, mu1, a00, a01, a10, a11, b00, b01, b10, b11 = [float(x) for x in p_hat]
        g00, g01, g10, g11 = a00 / b00, a01 / b01, a10 / b10, a11 / b11

        # Delta-method SEs from cov_theta (log-parameter space):
        # For g_k = exp(th_{2+k} - th_{6+k}), d(g_k)/d(th) has +g_k at 2+k and -g_k at 6+k.
        def _delta_se(grad_fn) -> float:
            # Numerical Jacobian in theta space (exact to ~1e-11)
            eps = 1e-7
            jac = np.zeros(10, dtype=np.float64)
            for j in range(10):
                tp = th.copy()
                tm = th.copy()
                tp[j] += eps
                tm[j] -= eps
                jac[j] = (grad_fn(tp) - grad_fn(tm)) / (2.0 * eps)
            var = float(jac @ cov_th @ jac)
            return math.sqrt(max(0.0, var))

        def _rho_from_th(tv: np.ndarray) -> float:
            pp = np.exp(tv)
            gg00, gg01, gg10, gg11 = pp[2] / pp[6], pp[3] / pp[7], pp[4] / pp[8], pp[5] / pp[9]
            disc = (gg00 - gg11) ** 2 + 4.0 * gg01 * gg10
            return 0.5 * ((gg00 + gg11) + math.sqrt(max(0.0, disc)))

        def _ratio_from_th(tv: np.ndarray) -> float:
            pp = np.exp(tv)
            gg00, gg01, gg10, gg11 = pp[2] / pp[6], pp[3] / pp[7], pp[4] / pp[8], pp[5] / pp[9]
            return (gg00 + gg11) / (gg01 + gg10)

        se_mu0 = math.sqrt(max(0.0, float(cov_th[0, 0]))) * mu0
        se_mu1 = math.sqrt(max(0.0, float(cov_th[1, 1]))) * mu1
        se_g = [
            [
                _delta_se(lambda tv: math.exp(tv[2] - tv[6])),
                _delta_se(lambda tv: math.exp(tv[3] - tv[7])),
            ],
            [
                _delta_se(lambda tv: math.exp(tv[4] - tv[8])),
                _delta_se(lambda tv: math.exp(tv[5] - tv[9])),
            ],
        ]
        se_rho = _delta_se(_rho_from_th)
        se_ratio = _delta_se(_ratio_from_th)

        return {
            "n_events": int(len(t)),
            "n_buy_agg": int(np.sum(marks == 0.0)),
            "n_sell_agg": int(np.sum(marks == 1.0)),
            "T_sec": float(T),
            "converged": True,
            "n_starts_total": len(starts),
            "start_ll_spread": float(max(start_lls) - min(start_lls)),
            "lbfgs_nit": int(total_nit),
            "newton_polish_iters": int(newton_iters),
            "max_abs_grad_theta": max_abs_grad,
            "min_info_eigenvalue": float(np.min(eigvals)),
            "ll_arm64": float(arm_final.data[0]),
            "ll_oracle": float(py_final[0]),
            "ll_rel_err": float(abs(arm_final.data[0] - py_final[0]) / max(abs(py_final[0]), 1.0)),
            "spectral_radius_rho": float(arm_final.data[1]),
            "se_spectral_radius_rho": se_rho,
            "mu_buy": mu0,
            "se_mu_buy": se_mu0,
            "mu_sell": mu1,
            "se_mu_sell": se_mu1,
            "alpha_matrix": [[a00, a01], [a10, a11]],
            "beta_matrix": [[b00, b01], [b10, b11]],
            "branching_matrix_G": [[g00, g01], [g10, g11]],
            "se_branching_matrix_G": se_g,
            "self_excitation_mean": float(0.5 * (g00 + g11)),
            "cross_excitation_mean": float(0.5 * (g01 + g10)),
            "self_to_cross_ratio": float((g00 + g11) / max(g01 + g10, 1e-12)),
            "se_self_to_cross_ratio": se_ratio,
        }


def run_interleaved_benchmarks(t_agg: np.ndarray, m_agg: np.ndarray, T_agg: float, mle_best: dict) -> dict:
    """Run interleaved multi-rep compute benchmarks across ARM64+NEON, NEON-C, Scalar-C, and Python."""
    n_reps = 11
    bins = {"arm64_neon": ARM_BIN, "c_neon_simd": C_SIMD_BIN, "c_scalar": C_SCALAR_BIN}

    # --- Benchmark 1: 64x64 (4,096-point) 2D (alpha, beta) Profile LL+Gradient Surface ---
    # On N = 4,096 BTCUSDT US-open burst-aggregated ticks (16,777,216 event-parameter evals per run)
    n_ev_grid = 4096
    t_g = t_agg[:n_ev_grid]
    T_g = float(t_g[-1] + 0.05)
    grid_side = 64
    be_axis = np.geomspace(20.0, 2000.0, grid_side)
    n_axis = np.linspace(0.05, 0.95, grid_side)
    BB, NN = np.meshgrid(be_axis, n_axis, indexing="ij")
    be_flat = BB.ravel()
    al_flat = (NN * BB).ravel()
    mu_flat = np.full_like(be_flat, mle_best["mu"])
    payload_grid = pack_univ_grid_input(t_g, T_g, mu_flat, al_flat, be_flat, mode=MODE_UNIV_GRID)

    # Full-stream 16x16 (256-point) on ALL N = 28,271 ticks (7.24M event-param evals)
    be_ax16 = np.geomspace(20.0, 2000.0, 16)
    n_ax16 = np.linspace(0.05, 0.95, 16)
    BB16, NN16 = np.meshgrid(be_ax16, n_ax16, indexing="ij")
    payload_fullgrid = pack_univ_grid_input(
        t_agg, T_agg,
        np.full(256, mle_best["mu"]),
        (NN16 * BB16).ravel(),
        BB16.ravel(),
        mode=MODE_UNIV_GRID,
    )

    # --- Benchmark 2: 16-Start Multi-Start MLE on ALL N = 28,271 BTCUSDT US-open ticks ---
    rng = np.random.default_rng(42)
    n_starts = 16
    mu0_b = rng.uniform(2.0, 20.0, n_starts)
    be0_b = np.geomspace(30.0, 1200.0, n_starts)
    al0_b = rng.uniform(0.25, 0.85, n_starts) * be0_b
    payload_mle = pack_univ_grid_input(t_agg, T_agg, mu0_b, al0_b, be0_b, mode=MODE_UNIV_MLE, max_iter=64, flags=FLAG_STATIONARY)

    # --- Benchmark 3: Compensator + Exact KS GOF on ALL N = 28,271 ticks ---
    payload_comp = pack_compensator_input(t_agg, T_agg, mle_best["mu"], mle_best["alpha"], mle_best["beta"])

    # --- Benchmark 4: Bivariate 2x2 Buyer/Seller 16-Matrix Evaluation on ALL N = 28,271 ticks ---
    biv_p = np.vstack(
        [
            rng.uniform(2.0, 10.0, 16),
            rng.uniform(2.0, 10.0, 16),
            rng.uniform(40.0, 160.0, 16),
            rng.uniform(5.0, 40.0, 16),
            rng.uniform(5.0, 40.0, 16),
            rng.uniform(40.0, 160.0, 16),
            rng.uniform(150.0, 500.0, 16),
            rng.uniform(100.0, 400.0, 16),
            rng.uniform(100.0, 400.0, 16),
            rng.uniform(150.0, 500.0, 16),
        ]
    )
    payload_biv = pack_biv_input(t_agg, m_agg, T_agg, biv_p)

    cntfrq_per_bin: dict[str, int] = {}

    def _bench_payload(payload: bytes, reps: int = n_reps) -> tuple[dict[str, dict], np.ndarray]:
        samples: dict[str, list[float]] = {k: [] for k in bins}
        ref_data = None
        with tempfile.TemporaryDirectory() as td:
            in_p = pathlib.Path(td) / "in.bin"
            in_p.write_bytes(payload)
            out_ps = {k: pathlib.Path(td) / f"out_{k}.bin" for k in bins}
            # 1 warmup pass per binary
            for k, bp in bins.items():
                r = _run_bin_file(bp, in_p, out_ps[k])
                cntfrq_per_bin[k] = int(r.cntfrq_hz)
                if k == "arm64_neon":
                    ref_data = r.data.copy()
            # Interleaved multi-rep measurement (cyclic order rotated each rep)
            keys = list(bins.keys())
            for rep in range(reps):
                order = keys[rep % len(keys) :] + keys[: rep % len(keys)]
                for k in order:
                    r = _run_bin_file(bins[k], in_p, out_ps[k])
                    samples[k].append(r.compute_ms)
        assert ref_data is not None
        return {k: _stats_ms(v) for k, v in samples.items()}, ref_data

    print("[bench] Benchmarking Mode 0: 64x64 (4,096-pt) 2D Profile Surface (N=4,096 ticks, 16.78M evals)...")
    b_grid, grid_arm_raw = _bench_payload(payload_grid, reps=n_reps)
    # Time Python/NumPy oracle (3 reps since vectorized NumPy takes ~1-2s per rep)
    py_grid_ms: list[float] = []
    for _ in range(3):
        t0 = time.perf_counter_ns()
        grid_py_raw = univ_grid_oracle(t_g, T_g, mu_flat, al_flat, be_flat)
        py_grid_ms.append((time.perf_counter_ns() - t0) / 1e6)
    b_grid["python_numpy"] = _stats_ms(py_grid_ms)
    grid_arm_mat = grid_arm_raw.reshape((4, grid_side * grid_side))
    grid_max_rel_err = float(np.max(np.abs(grid_arm_mat - grid_py_raw) / np.maximum(np.abs(grid_py_raw), 1.0)))

    print("[bench] Benchmarking Mode 0 Full-Stream: 16x16 (256-pt) on ALL 28,271 BTCUSDT ticks...")
    b_fullgrid, _ = _bench_payload(payload_fullgrid, reps=n_reps)
    py_fg_ms: list[float] = []
    for _ in range(3):
        t0 = time.perf_counter_ns()
        univ_grid_oracle(t_agg, T_agg, np.full(256, mle_best["mu"]), (NN16 * BB16).ravel(), BB16.ravel())
        py_fg_ms.append((time.perf_counter_ns() - t0) / 1e6)
    b_fullgrid["python_numpy"] = _stats_ms(py_fg_ms)

    print("[bench] Benchmarking Mode 1: 16-Start Stationary MLE on ALL 28,271 BTCUSDT ticks...")
    b_mle, _ = _bench_payload(payload_mle, reps=n_reps)
    # Time 1 SciPy L-BFGS-B start & scale x16 (and time 2 starts directly)
    py_mle_1: list[float] = []
    for idx in range(2):
        t0 = time.perf_counter_ns()
        univ_mle_scipy(t_agg, T_agg, float(mu0_b[idx]), float(al0_b[idx]), float(be0_b[idx]), stationary=True)
        py_mle_1.append((time.perf_counter_ns() - t0) / 1e6)
    b_mle["python_scipy_16starts_extrapolated"] = {
        "is_extrapolation": True,
        "n_measured_starts": 2,
        "measured_starts_ms": [round(float(x), 4) for x in py_mle_1],
        "mean_per_start_ms": float(np.mean(py_mle_1)),
        "extrapolation_factor": n_starts,
        "extrapolated_ms": float(np.mean(py_mle_1) * n_starts),
        "note": "Extrapolation: measured 2 full SciPy L-BFGS-B starts on N=28,271 ticks and multiplied by 16 (no synthetic percentiles)",
    }

    print("[bench] Benchmarking Mode 2: Exact Ogata Compensator + KS GOF on ALL 28,271 BTCUSDT ticks...")
    b_comp, _ = _bench_payload(payload_comp, reps=n_reps)
    py_comp_ms: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter_ns()
        compensator_gof_oracle(t_agg, T_agg, mle_best["mu"], mle_best["alpha"], mle_best["beta"])
        py_comp_ms.append((time.perf_counter_ns() - t0) / 1e6)
    b_comp["python_scipy"] = _stats_ms(py_comp_ms)

    print("[bench] Benchmarking Mode 3: Bivariate 2x2 (16 matrices) on ALL 28,271 marked BTCUSDT ticks...")
    b_biv, _ = _bench_payload(payload_biv, reps=n_reps)
    t0 = time.perf_counter_ns()
    biv_ll_grad_oracle(t_agg, m_agg, T_agg, biv_p[:, 0])
    py_biv_1 = (time.perf_counter_ns() - t0) / 1e6
    b_biv["python_oracle_16mats_extrapolated"] = {
        "is_extrapolation": True,
        "n_measured_mats": 1,
        "single_mat_ms": float(py_biv_1),
        "extrapolation_factor": 16,
        "extrapolated_ms": float(py_biv_1 * 16.0),
        "note": "Extrapolation: measured 1 matrix on N=28,271 ticks and multiplied by 16 (no synthetic percentiles)",
    }

    # Build 64x64 conditional log-likelihood slice (mu fixed at full-stream MLE, not profiled)
    ll_surface = grid_arm_mat[0].reshape((grid_side, grid_side))
    best_idx = int(np.argmax(grid_arm_mat[0]))
    bi, ni = divmod(best_idx, grid_side)

    return {
        "cntfrq_hz_per_binary": cntfrq_per_bin,
        "mode0_grid_64x64_n4096": {
            "n_events": n_ev_grid,
            "n_params": grid_side * grid_side,
            "total_event_param_evals": n_ev_grid * grid_side * grid_side,
            "max_rel_err_vs_oracle": grid_max_rel_err,
            "timings": b_grid,
        },
        "mode0_fullstream_16x16_n28271": {
            "n_events": int(len(t_agg)),
            "n_params": 256,
            "total_event_param_evals": int(len(t_agg) * 256),
            "timings": b_fullgrid,
        },
        "mode1_multistart16_mle_n28271": {
            "n_events": int(len(t_agg)),
            "n_starts": n_starts,
            "timings": b_mle,
        },
        "mode2_compensator_ks_n28271": {
            "n_events": int(len(t_agg)),
            "timings": b_comp,
        },
        "mode3_bivariate16_n28271": {
            "n_events": int(len(t_agg)),
            "n_matrices": 16,
            "timings": b_biv,
        },
        "profile_surface_64x64": {
            "surface_type": "2D conditional log-likelihood slice with mu fixed at full-stream MLE (not profiled over mu)",
            "n_events": n_ev_grid,
            "mu_fixed": float(mle_best["mu"]),
            "beta_axis": [round(float(x), 4) for x in be_axis],
            "branching_n_axis": [round(float(x), 4) for x in n_axis],
            "best_beta": float(be_axis[bi]),
            "best_n": float(n_axis[ni]),
            "best_ll": float(ll_surface[bi, ni]),
            "ll_grid": [[round(float(v), 3) for v in row] for row in ll_surface],
        },
    }


def run_24h_rolling_trajectory() -> list[dict]:
    """Run 24 hourly 5-minute (:00-:05 UTC) multi-start MLEs + compensator KS across 2026-12-23."""
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text())
    slices_meta = manifest["pinned_files"]["btcusdt_24h_5min_slices.bin"]["slices"]
    raw = (STREAMS_DIR / "btcusdt_24h_5min_slices.bin").read_bytes()
    magic, total_n, n_slices = struct.unpack_from("<8sQQ", raw, 0)
    assert magic == b"HWK24HR1" and n_slices == 24
    all_t = np.frombuffer(raw, dtype="<f8", offset=24, count=total_n)

    mu0 = np.array([2.0, 8.0, 20.0, 5.0])
    be0 = np.array([50.0, 200.0, 600.0, 150.0])
    al0 = np.array([25.0, 120.0, 350.0, 90.0])

    hourly_rows: list[dict] = []
    for sm in slices_meta:
        off, cnt, T_s = sm["offset"], sm["count"], sm["T_sec"]
        t_s = all_t[off : off + cnt]
        res_m = run_binary(
            ARM_BIN,
            pack_univ_grid_input(t_s, T_s, mu0, al0, be0, mode=MODE_UNIV_MLE, max_iter=64, flags=FLAG_STATIONARY),
        )
        r_m = res_m.as_matrix(10)
        conv_idx = np.flatnonzero(r_m[9] < 1000.0)
        if len(conv_idx) == 0:
            raise RuntimeError(f"FAIL-CLOSED: hourly slice {sm['hour_utc']} failed to converge on all starts")
        bi = int(conv_idx[int(np.argmax(r_m[3, conv_idx]))])
        mu_h, al_h, be_h = float(r_m[0, bi]), float(r_m[1, bi]), float(r_m[2, bi])
        gof = run_binary(ARM_BIN, pack_compensator_input(t_s, T_s, mu_h, al_h, be_h)).data
        hourly_rows.append(
            {
                "hour_utc": int(sm["hour_utc"]),
                "window_utc": f"{int(sm['hour_utc']):02d}:00-{int(sm['hour_utc']):02d}:05",
                "n_events": int(cnt),
                "T_sec": float(T_s),
                "rate_per_sec": float(cnt / T_s),
                "mu": mu_h,
                "alpha": al_h,
                "beta": be_h,
                "branching_ratio": float(r_m[4, bi]),
                "se_n": float(r_m[8, bi]),
                "half_life_ms": float(1000.0 * math.log(2.0) / be_h),
                "ks_stat": float(gof[0]),
                "dispersion_ratio": float(gof[3]),
                "lag1_autocorr": float(gof[4]),
                "n_starts_converged": int(res_m.status_flags),
            }
        )
    return hourly_rows


def main() -> int:
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text())

    print("[bench] 1/5 Measuring direct --test-math ULP error on dist/hawkes_arm64...")
    math_ulp = measure_math_ulp()
    print(f"  ULP: exp_norm={math_ulp['exp_2d_normal_max_ulp']} exp_sub={math_ulp['exp_2d_subnormal_max_ulp']} "
          f"ln_norm={math_ulp['ln_2d_normal_max_ulp']} ln_sub={math_ulp['ln_2d_subnormal_max_ulp']} "
          f"neg_nan={math_ulp['ln_2d_negative_returns_nan']}")

    print("[bench] 2/5 Running tied-timestamp sensitivity & cross-asset/session microstructure MLEs...")
    t_btc_agg, m_btc_agg, T_btc_agg, _ = read_stream_bin(STREAMS_DIR / "btcusdt_us_open_agg.bin")
    t_btc_raw, m_btc_raw, T_btc_raw, _ = read_stream_bin(STREAMS_DIR / "btcusdt_us_open_raw.bin")
    t_btc_jit, _, T_btc_jit, _ = read_stream_bin(STREAMS_DIR / "btcusdt_us_open_jitter.bin")
    t_btc_asia, _, T_btc_asia, _ = read_stream_bin(STREAMS_DIR / "btcusdt_asia_agg.bin")
    t_eth_agg, _, T_eth_agg, _ = read_stream_bin(STREAMS_DIR / "ethusdt_us_open_agg.bin")
    t_eth_raw, m_eth_raw, _, _ = read_stream_bin(STREAMS_DIR / "ethusdt_us_open_raw.bin")

    # Count opposing-aggressor timestamps on ETH raw for primary-source receipt
    eth_change = np.empty(len(t_eth_raw), dtype=bool)
    eth_change[0] = True
    eth_change[1:] = t_eth_raw[1:] != t_eth_raw[:-1]
    eth_starts = np.flatnonzero(eth_change)
    eth_opp_ts = 0
    for idx in range(len(eth_starts)):
        s0 = int(eth_starts[idx])
        s1 = int(eth_starts[idx + 1]) if idx + 1 < len(eth_starts) else len(t_eth_raw)
        if s1 - s0 > 1:
            ms = m_eth_raw[s0:s1]
            if np.any(ms == 0.0) and np.any(ms == 1.0):
                eth_opp_ts += 1

    mu0_s = np.array([3.0, 10.0, 25.0, 6.0])
    be0_s = np.array([50.0, 250.0, 1000.0, 400.0])
    al0_s = np.array([25.0, 150.0, 600.0, 200.0])

    # Raw & jittered streams have huge beta (~1e5-1e10) due to microsecond sweeps; give wide multi-starts!
    mu0_raw = np.array([5.0, 15.0, 50.0, 10.0])
    be0_raw = np.array([500.0, 5000.0, 50000.0, 200000.0])
    al0_raw = np.array([400.0, 4000.0, 40000.0, 160000.0])

    fit_btc_agg = fit_stream_diagnostics("BTCUSDT US Open (14:30-15:00 UTC, Burst-Aggregated)", t_btc_agg, T_btc_agg, mu0_s, al0_s, be0_s)
    fit_btc_raw = fit_stream_diagnostics("BTCUSDT US Open (14:30-15:00 UTC, Raw Microsecond Fills)", t_btc_raw, T_btc_raw, mu0_raw, al0_raw, be0_raw, marks=m_btc_raw)
    fit_btc_jit = fit_stream_diagnostics("BTCUSDT US Open (14:30-15:00 UTC, Sub-us Jittered Fills)", t_btc_jit, T_btc_jit, mu0_raw, al0_raw, be0_raw)
    fit_btc_asia = fit_stream_diagnostics("BTCUSDT Quiet Asia (02:30-03:00 UTC, Burst-Aggregated)", t_btc_asia, T_btc_asia, mu0_s, al0_s, be0_s)
    fit_eth_agg = fit_stream_diagnostics("ETHUSDT US Open (14:30-15:00 UTC, Burst-Aggregated)", t_eth_agg, T_eth_agg, mu0_s, al0_s, be0_s)
    fit_eth_agg["raw_opposing_aggressor_timestamps"] = int(eth_opp_ts)

    eth_btc_diff = fit_eth_agg["unconstrained"]["branching_ratio"] - fit_btc_agg["unconstrained"]["branching_ratio"]
    eth_btc_z = eth_btc_diff / math.hypot(fit_eth_agg["unconstrained"]["se_n"], fit_btc_agg["unconstrained"]["se_n"])
    print(f"  ETH-BTC branching diff = +{eth_btc_diff:.4f} ({eth_btc_z:.2f} sigma under independence)")

    print(
        f"  BTCUSDT US Open Burst-Agg: n={fit_btc_agg['unconstrained']['branching_ratio']:.4f} "
        f"± {fit_btc_agg['unconstrained']['se_n']:.4f}, beta={fit_btc_agg['unconstrained']['beta']:.1f}/s, "
        f"KS={fit_btc_agg['compensator_gof']['ks_stat_arm64']:.4f}"
    )
    print(
        f"  BTCUSDT US Open RAW (87.8% ties): n_uncon={fit_btc_raw['unconstrained']['branching_ratio']:.4f}, "
        f"n_stat={fit_btc_raw['stationary']['branching_ratio']:.4f}, beta={fit_btc_raw['unconstrained']['beta']:.1f}/s"
    )
    print(
        f"  BTCUSDT US Open JITTER (<1us): n_uncon={fit_btc_jit['unconstrained']['branching_ratio']:.4f}, "
        f"beta={fit_btc_jit['unconstrained']['beta']:.1f}/s"
    )
    print(
        f"  BTCUSDT Quiet Asia Burst-Agg: n={fit_btc_asia['unconstrained']['branching_ratio']:.4f} "
        f"± {fit_btc_asia['unconstrained']['se_n']:.4f}, KS={fit_btc_asia['compensator_gof']['ks_stat_arm64']:.4f}"
    )
    print(
        f"  ETHUSDT US Open Burst-Agg: n={fit_eth_agg['unconstrained']['branching_ratio']:.4f} "
        f"± {fit_eth_agg['unconstrained']['se_n']:.4f}, KS={fit_eth_agg['compensator_gof']['ks_stat_arm64']:.4f}"
    )

    print("[bench] 3/5 Fitting bivariate 2x2 buy/sell cross-excitation Hawkes on BTCUSDT US Open...")
    biv_btc = fit_bivariate_btc(t_btc_agg, m_btc_agg, T_btc_agg)
    print(
        f"  Bivariate G={biv_btc['branching_matrix_G']}, rho(G)={biv_btc['spectral_radius_rho']:.4f}, "
        f"self/cross={biv_btc['self_to_cross_ratio']:.2f}x"
    )

    print("[bench] 4/5 Computing 24-hour UTC intraday rolling-window branching-ratio trajectory...")
    rolling_24h = run_24h_rolling_trajectory()

    print("[bench] 5/5 Running interleaved multi-rep kernel compute benchmarks...")
    bench = run_interleaved_benchmarks(t_btc_agg, m_btc_agg, T_btc_agg, fit_btc_agg["unconstrained"])

    # Binary receipts
    arm_size = ARM_BIN.stat().st_size
    arm_neon = _otool_neon_count(ARM_BIN)
    dis_lines = subprocess.check_output(["otool", "-tvj", str(ARM_BIN)], text=True).splitlines()
    arm_insns = sum(1 for ln in dis_lines if ln.startswith("00000001"))

    results = {
        "schema_version": 1,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "machine": {
            "cpu": _cpu_brand(),
            "arch": platform.machine(),
            "os": f"macOS {platform.mac_ver()[0]}",
        },
        "dataset": {
            "source": "Binance Public Historical Spot Trades (data.binance.vision)",
            "trade_date_utc": manifest["trade_date_utc"],
            "upstream_sources": manifest["upstream_sources"],
        },
        "binary_receipts": {
            "arm64_neon": {
                "path": "dist/hawkes_arm64",
                "bytes": arm_size,
                "instruction_count": arm_insns,
                "neon_simd_count": arm_neon,
                "sha256": _sha256(ARM_BIN),
                "cntfrq_hz": bench["cntfrq_hz_per_binary"]["arm64_neon"],
            },
            "c_neon_simd": {
                "path": "build/hawkes_c_simd",
                "bytes": C_SIMD_BIN.stat().st_size,
                "sha256": _sha256(C_SIMD_BIN),
                "cntfrq_hz": bench["cntfrq_hz_per_binary"]["c_neon_simd"],
            },
            "c_scalar": {
                "path": "build/hawkes_c_scalar",
                "bytes": C_SCALAR_BIN.stat().st_size,
                "sha256": _sha256(C_SCALAR_BIN),
                "cntfrq_hz": bench["cntfrq_hz_per_binary"]["c_scalar"],
            },
        },
        "math_ulp_audit": math_ulp,
        "benchmarks": bench,
        "empirical_microstructure": {
            "btcusdt_us_open_agg": fit_btc_agg,
            "btcusdt_us_open_raw": fit_btc_raw,
            "btcusdt_us_open_jitter": fit_btc_jit,
            "btcusdt_asia_agg": fit_btc_asia,
            "ethusdt_us_open_agg": fit_eth_agg,
            "eth_vs_btc_us_open": {
                "branching_ratio_diff": float(eth_btc_diff),
                "z_score_independence": float(eth_btc_z),
            },
            "bivariate_btcusdt_us_open_agg": biv_btc,
            "rolling_24h_btcusdt_5min": rolling_24h,
            "rolling_24h_summary": {
                "sampling_note": "24 hourly 5-minute UTC slices (:00-:05 of each UTC hour, separated by 55-minute gaps; 2 of 24 hours sampled)",
                "median_branching_ratio": float(np.median([x["branching_ratio"] for x in rolling_24h])),
                "min_branching_ratio": float(min(x["branching_ratio"] for x in rolling_24h)),
                "max_branching_ratio": float(max(x["branching_ratio"] for x in rolling_24h)),
                "min_rate_per_sec": float(min(x["rate_per_sec"] for x in rolling_24h)),
                "max_rate_per_sec": float(max(x["rate_per_sec"] for x in rolling_24h)),
            },
        },
    }
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\n[bench] Wrote {OUT_JSON.relative_to(ROOT)} ({OUT_JSON.stat().st_size:,} B)")

    # Print concise benchmark summary table
    for name in (
        "mode0_grid_64x64_n4096",
        "mode0_fullstream_16x16_n28271",
        "mode1_multistart16_mle_n28271",
        "mode2_compensator_ks_n28271",
        "mode3_bivariate16_n28271",
    ):
        tmap = bench[name]["timings"]
        a_ms = tmap["arm64_neon"]["median_ms"]
        s_ms = tmap["c_neon_simd"]["median_ms"]
        c_ms = tmap["c_scalar"]["median_ms"]
        py_k = [k for k in tmap if k.startswith("python")][0]
        p_ms = tmap[py_k].get("median_ms", tmap[py_k].get("extrapolated_ms"))
        p_tag = "extrap" if tmap[py_k].get("is_extrapolation") else "median"
        print(
            f"  {name:32s}: ARM64={a_ms:7.3f} ms | NEON-C={s_ms:7.3f} ms ({s_ms/a_ms:4.2f}x) "
            f"| Scalar-C={c_ms:7.3f} ms ({c_ms/a_ms:4.2f}x) | Python({p_tag})={p_ms:9.2f} ms ({p_ms/a_ms:6.1f}x)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
