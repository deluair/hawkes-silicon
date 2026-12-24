"""Independent NumPy/SciPy reference oracle for univariate & bivariate Hawkes processes.

Provides exact O(N) Ogata (1978) log-likelihood, analytical gradient, exact observed-information
Hessian, multi-start SciPy L-BFGS-B MLE (unconstrained & stationary alpha/beta < 1), exact Ogata
time-rescaling compensator residuals + Kolmogorov-Smirnov / dispersion / Ljung-Box diagnostics,
and bivariate 2x2 buyer/seller cross-excitation Hawkes log-likelihood & analytical gradient.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import optimize, stats


def _phi1_scalar(x: float) -> float:
    """Exact (1 - exp(-x)) / x without catastrophic cancellation for x >= 0."""
    if x <= 0.1:
        p = 1.0 / 362880.0
        for d in (40320.0, 5040.0, 720.0, 120.0, 24.0, 6.0, 2.0, 1.0):
            p = (1.0 / d) - x * p
        return p
    return -math.expm1(-x) / x


def _phi2_scalar(x: float) -> float:
    """Exact (1 - (1 + x) * exp(-x)) / x^2 without catastrophic cancellation for x >= 0."""
    if x <= 0.1:
        return (
            0.5
            - x
            * (
                1.0 / 3.0
                - x
                * (
                    1.0 / 8.0
                    - x
                    * (
                        1.0 / 30.0
                        - x
                        * (
                            1.0 / 144.0
                            - x
                            * (
                                1.0 / 840.0
                                - x * (1.0 / 5760.0 - x * (1.0 / 45360.0 - x * (1.0 / 403200.0)))
                            )
                        )
                    )
                )
            )
        )
    e = math.exp(-x)
    return (1.0 - (1.0 + x) * e) / (x * x)


def _phi3_scalar(x: float) -> float:
    """Exact (2 - (2 + 2*x + x^2) * exp(-x)) / x^3 without catastrophic cancellation for x >= 0."""
    if x <= 0.1:
        return (
            1.0 / 3.0
            - x
            * (
                1.0 / 4.0
                - x
                * (
                    1.0 / 10.0
                    - x
                    * (
                        1.0 / 36.0
                        - x
                        * (
                            1.0 / 168.0
                            - x
                            * (
                                1.0 / 960.0
                                - x * (1.0 / 6480.0 - x * (1.0 / 50400.0 - x * (1.0 / 443520.0)))
                            )
                        )
                    )
                )
            )
        )
    e = math.exp(-x)
    return (2.0 - (2.0 + 2.0 * x + x * x) * e) / (x * x * x)


def _exact_comp_k012(t: np.ndarray, T: float, beta: float) -> tuple[float, float, float]:
    """Cancellation-free compensator sums K0, K1, K2 for small beta*(T - t_i)."""
    k0 = 0.0
    k1 = 0.0
    k2 = 0.0
    inv_b = 1.0 / beta
    inv_b2 = inv_b * inv_b
    inv_b3 = inv_b2 * inv_b
    for ti in t:
        u = float(T - ti)
        x = beta * u
        if x <= 0.1:
            u2 = u * u
            k0 += u * _phi1_scalar(x)
            k1 += u2 * _phi2_scalar(x)
            k2 += (u2 * u) * _phi3_scalar(x)
        else:
            e = math.exp(-x)
            om = 1.0 - e
            k0 += om * inv_b
            k1 += (om - x * e) * inv_b2
            k2 += (2.0 * om - (2.0 * x + x * x) * e) * inv_b3
    return k0, k1, k2


def univ_ll_grad_hess(
    t: np.ndarray,
    T: float,
    mu: float,
    alpha: float,
    beta: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact O(N) Ogata (1978) univariate exponential-kernel log-likelihood, gradient, & 3x3 Hessian."""
    n = len(t)
    A = 0.0
    B = 0.0
    C = 0.0
    ll = 0.0
    s_w = 0.0
    s_Aw = 0.0
    s_Bw = 0.0
    s_Cw = 0.0
    s_w2 = 0.0
    s_Aw2 = 0.0
    s_A2w2 = 0.0
    s_Bw2 = 0.0
    s_ABw2 = 0.0
    s_B2w2 = 0.0

    for i in range(n):
        if i > 0:
            dt = float(t[i] - t[i - 1])
            E = math.exp(-beta * dt)
            B_dec = E * B
            A = E * A
            B = B_dec - dt * A
            C = E * C - 2.0 * dt * B_dec + (dt * dt) * A
        lam = mu + alpha * A
        w = 1.0 / lam
        w2 = w * w
        ll += math.log(lam)
        s_w += w
        s_Aw += A * w
        s_Bw += B * w
        s_Cw += C * w
        s_w2 += w2
        s_Aw2 += A * w2
        s_A2w2 += (A * A) * w2
        s_Bw2 += B * w2
        s_ABw2 += (A * B) * w2
        s_B2w2 += (B * B) * w2
        A += 1.0

    dt_T = float(T - t[n - 1])
    E_T = math.exp(-beta * dt_T)
    B_dec_T = E_T * B
    S0 = E_T * A
    S1 = B_dec_T - dt_T * S0
    S2 = E_T * C - 2.0 * dt_T * B_dec_T + (dt_T * dt_T) * S0

    N_m_S0 = float(n) - S0
    if beta * float(T - t[0]) <= 0.1 or N_m_S0 < 0.1 * float(n):
        K0, K1, K2 = _exact_comp_k012(t, T, beta)
    else:
        inv_b = 1.0 / beta
        inv_b2 = inv_b * inv_b
        inv_b3 = inv_b2 * inv_b
        K0 = N_m_S0 * inv_b
        K1 = N_m_S0 * inv_b2 + S1 * inv_b
        K2 = 2.0 * N_m_S0 * inv_b3 + 2.0 * S1 * inv_b2 - S2 * inv_b

    ll = ll - mu * T - alpha * K0
    d_mu = s_w - T
    d_alpha = s_Aw - K0
    d_beta = alpha * s_Bw + alpha * K1

    h_mm = -s_w2
    h_ma = -s_Aw2
    h_mb = -alpha * s_Bw2
    h_aa = -s_A2w2
    h_ab = s_Bw - alpha * s_ABw2 + K1
    h_bb = alpha * s_Cw - (alpha * alpha) * s_B2w2 - alpha * K2

    grad = np.array([d_mu, d_alpha, d_beta], dtype=np.float64)
    hess = np.array(
        [[h_mm, h_ma, h_mb], [h_ma, h_aa, h_ab], [h_mb, h_ab, h_bb]],
        dtype=np.float64,
    )
    return float(ll), grad, hess


def univ_grid_oracle(
    t: np.ndarray,
    T: float,
    mu: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
) -> np.ndarray:
    """Vectorized NumPy/Python batch evaluation across M (mu, alpha, beta) triples -> shape (4, M)."""
    m = len(mu)
    t_arr = np.asarray(t, dtype=np.float64)
    dt = np.diff(t_arr)
    mu_v = np.asarray(mu, dtype=np.float64)
    al_v = np.asarray(alpha, dtype=np.float64)
    be_v = np.asarray(beta, dtype=np.float64)

    A = np.zeros(m, dtype=np.float64)
    B = np.zeros(m, dtype=np.float64)
    ll = np.log(mu_v).copy()
    w0 = 1.0 / mu_v
    s_w = w0.copy()
    s_Aw = np.zeros(m, dtype=np.float64)
    s_Bw = np.zeros(m, dtype=np.float64)
    A += 1.0

    for i in range(len(dt)):
        dti = float(dt[i])
        E = np.exp(-be_v * dti)
        A = E * A
        B = E * B - dti * A
        lam = mu_v + al_v * A
        w = 1.0 / lam
        ll += np.log(lam)
        s_w += w
        s_Aw += A * w
        s_Bw += B * w
        A += 1.0

    dt_T = float(T - t_arr[-1])
    E_T = np.exp(-be_v * dt_T)
    S0 = E_T * A
    S1 = E_T * B - dt_T * S0
    N_f = float(len(t_arr))
    N_m_S0 = N_f - S0
    inv_b = 1.0 / be_v
    K0 = N_m_S0 * inv_b
    K1 = N_m_S0 * (inv_b * inv_b) + S1 * inv_b

    # Cancellation-free small-argument refinement for any parameter set with small beta*(T - t_i)
    u_max = float(T - t_arr[0])
    small_mask = (be_v * u_max <= 0.1) | (N_m_S0 < 0.1 * N_f)
    if np.any(small_mask):
        for idx in np.flatnonzero(small_mask):
            k0_s, k1_s, _ = _exact_comp_k012(t_arr, T, float(be_v[idx]))
            K0[idx] = k0_s
            K1[idx] = k1_s

    ll = ll - mu_v * T - al_v * K0
    d_mu = s_w - T
    d_alpha = s_Aw - K0
    d_beta = al_v * s_Bw + al_v * K1
    return np.vstack([ll, d_mu, d_alpha, d_beta])


def univ_mle_scipy(
    t: np.ndarray,
    T: float,
    mu0: float,
    alpha0: float,
    beta0: float,
    *,
    stationary: bool = False,
) -> dict:
    """Independent SciPy L-BFGS-B MLE in log-parameterized space + observed-information Hessian SEs."""
    t_arr = np.asarray(t, dtype=np.float64)

    def _unpack(theta: np.ndarray) -> tuple[float, float, float]:
        mu = math.exp(float(theta[0]))
        beta = math.exp(float(theta[2]))
        if stationary:
            s = 1.0 / (1.0 + math.exp(-float(theta[1])))
            alpha = s * beta
        else:
            alpha = math.exp(float(theta[1]))
        return mu, alpha, beta

    def _neg_ll_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        mu, alpha, beta = _unpack(theta)
        ll, g, _ = univ_ll_grad_hess(t_arr, T, mu, alpha, beta)
        if stationary:
            s = 1.0 / (1.0 + math.exp(-float(theta[1])))
            sp = s * (1.0 - s)
            gt = np.array([mu * g[0], beta * sp * g[1], alpha * g[1] + beta * g[2]], dtype=np.float64)
        else:
            gt = np.array([mu * g[0], alpha * g[1], beta * g[2]], dtype=np.float64)
        return -ll, -gt

    if stationary:
        n0 = min(max(alpha0 / beta0, 1e-6), 1.0 - 1e-6)
        th0 = np.array([math.log(mu0), math.log(n0 / (1.0 - n0)), math.log(beta0)], dtype=np.float64)
    else:
        th0 = np.array([math.log(mu0), math.log(alpha0), math.log(beta0)], dtype=np.float64)

    bounds = [(-25.0, 25.0), (-25.0, 25.0), (-25.0, 25.0)]
    res = optimize.minimize(
        _neg_ll_and_grad,
        th0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"ftol": 1e-15, "gtol": 1e-11, "maxiter": 200},
    )
    mu_h, al_h, be_h = _unpack(res.x)
    ll_h, _, H = univ_ll_grad_hess(t_arr, T, mu_h, al_h, be_h)
    info = -H
    try:
        cov = np.linalg.inv(info)
        se_mu = math.sqrt(max(0.0, float(cov[0, 0])))
        se_al = math.sqrt(max(0.0, float(cov[1, 1])))
        se_be = math.sqrt(max(0.0, float(cov[2, 2])))
        dn = np.array([0.0, 1.0 / be_h, -al_h / (be_h * be_h)], dtype=np.float64)
        var_n = float(dn @ cov @ dn)
        se_n = math.sqrt(max(0.0, var_n))
    except np.linalg.LinAlgError:
        se_mu = se_al = se_be = se_n = 0.0

    return {
        "mu": mu_h,
        "alpha": al_h,
        "beta": be_h,
        "ll": ll_h,
        "branching_ratio": al_h / be_h,
        "se_mu": se_mu,
        "se_alpha": se_al,
        "se_beta": se_be,
        "se_n": se_n,
        "converged": bool(res.success),
        "nit": int(res.nit),
    }


def compensator_gof_oracle(
    t: np.ndarray,
    T: float,
    mu: float,
    alpha: float,
    beta: float,
) -> dict:
    """Exact Ogata compensator transform tau_i = Lambda(t_i) - Lambda(t_{i-1}) and Exp(1) GOF diagnostics."""
    t_arr = np.asarray(t, dtype=np.float64)
    n = len(t_arr)
    dt = np.diff(t_arr)
    E = np.exp(-beta * dt)
    tau = np.empty(n - 1, dtype=np.float64)
    ratio = alpha / beta
    A = 0.0
    ll_sum = math.log(mu)
    for i in range(n - 1):
        A_plus = A + 1.0
        dti = float(dt[i])
        x = beta * dti
        if x <= 0.1:
            tau[i] = mu * dti + alpha * (dti * _phi1_scalar(x)) * A_plus
        else:
            tau[i] = mu * dti + ratio * (1.0 - E[i]) * A_plus
        A = E[i] * A_plus
        ll_sum += math.log(mu + alpha * A)
    A_T = math.exp(-beta * (T - t_arr[-1])) * (A + 1.0)
    if beta * float(T - t_arr[0]) <= 0.1 or (float(n) - A_T) < 0.1 * float(n):
        k0_t, _, _ = _exact_comp_k012(t_arr, T, beta)
        lam_T = mu * T + alpha * k0_t
    else:
        lam_T = mu * T + ratio * (float(n) - A_T)

    m = len(tau)
    mean_tau = float(np.mean(tau))
    centered = tau - mean_tau
    ss = float(np.dot(centered, centered))
    var_tau = ss / float(m)
    dispersion = var_tau / (mean_tau * mean_tau) if mean_tau > 0.0 else 0.0
    lag1_ac = float(np.dot(centered[:-1], centered[1:]) / ss) if ss > 0.0 and m > 1 else 0.0

    # Ljung-Box Q(10) statistic on residuals
    max_lag = min(10, m - 1)
    q_lb = 0.0
    if ss > 0.0 and max_lag >= 1:
        for lag in range(1, max_lag + 1):
            rk = float(np.dot(centered[:-lag], centered[lag:]) / ss)
            q_lb += (rk * rk) / float(m - lag)
        q_lb *= float(m) * float(m + 2)
    lb_pval = float(stats.chi2.sf(q_lb, df=max_lag)) if max_lag >= 1 else 1.0

    ks_res = stats.kstest(tau, "expon")
    return {
        "ks_stat": float(ks_res.statistic),
        "ks_pvalue": float(ks_res.pvalue),
        "mean_tau": mean_tau,
        "var_tau": var_tau,
        "dispersion_ratio": dispersion,
        "lag1_autocorr": lag1_ac,
        "ljung_box_q10": float(q_lb),
        "ljung_box_p10": lb_pval,
        "lambda_T": float(lam_T),
        "mean_ll_contrib": float(ll_sum / float(n)),
        "min_tau": float(np.min(tau)),
        "tau": tau,
    }


def biv_ll_grad_oracle(
    t: np.ndarray,
    marks: np.ndarray,
    T: float,
    params: np.ndarray,
) -> np.ndarray:
    """Exact O(N) Bivariate 2x2 exponential-kernel Hawkes log-likelihood, spectral radius, & 10-element gradient.

    params: [mu0, mu1, a00, a01, a10, a11, b00, b01, b10, b11]
    Returns 12-vector: [ll, rho, d_mu0, d_mu1, d_a00, d_a01, d_a10, d_a11, d_b00, d_b01, d_b10, d_b11].
    """
    mu0, mu1, a00, a01, a10, a11, b00, b01, b10, b11 = [float(x) for x in params]
    t_arr = np.asarray(t, dtype=np.float64)
    m_arr = np.asarray(marks, dtype=np.float64)
    n = len(t_arr)

    A = np.zeros((2, 2), dtype=np.float64)
    B = np.zeros((2, 2), dtype=np.float64)
    s_w = np.zeros(2, dtype=np.float64)
    s_Aw = np.zeros((2, 2), dtype=np.float64)
    s_Bw = np.zeros((2, 2), dtype=np.float64)
    counts = np.zeros(2, dtype=np.float64)
    ll = 0.0

    beta_mat = np.array([[b00, b01], [b10, b11]], dtype=np.float64)
    alpha_mat = np.array([[a00, a01], [a10, a11]], dtype=np.float64)
    mu_vec = np.array([mu0, mu1], dtype=np.float64)

    for i in range(n):
        if i > 0:
            dt = float(t_arr[i] - t_arr[i - 1])
            E = np.exp(-beta_mat * dt)
            A = E * A
            B = E * B - dt * A
        d = 1 if m_arr[i] >= 0.5 else 0
        lam = mu_vec[d] + alpha_mat[d, 0] * A[d, 0] + alpha_mat[d, 1] * A[d, 1]
        w = 1.0 / lam
        ll += math.log(lam)
        s_w[d] += w
        s_Aw[d, 0] += A[d, 0] * w
        s_Aw[d, 1] += A[d, 1] * w
        s_Bw[d, 0] += B[d, 0] * w
        s_Bw[d, 1] += B[d, 1] * w
        A[0, d] += 1.0
        A[1, d] += 1.0
        counts[d] += 1.0

    dt_T = float(T - t_arr[n - 1])
    E_T = np.exp(-beta_mat * dt_T)
    S0 = E_T * A
    S1 = E_T * B - dt_T * S0

    comp = (mu0 + mu1) * T
    d_alpha = np.zeros((2, 2), dtype=np.float64)
    d_beta = np.zeros((2, 2), dtype=np.float64)
    u_max = float(T - t_arr[0])
    for d in range(2):
        for j in range(2):
            nj_m_s0 = counts[j] - S0[d, j]
            b_dj = float(beta_mat[d, j])
            if counts[j] > 0.0 and (b_dj * u_max <= 0.1 or nj_m_s0 < 0.1 * counts[j]):
                t_j = t_arr[m_arr < 0.5] if j == 0 else t_arr[m_arr >= 0.5]
                k0_dj, k1_dj, _ = _exact_comp_k012(t_j, T, b_dj)
            else:
                inv_b = 1.0 / b_dj
                k0_dj = nj_m_s0 * inv_b
                k1_dj = nj_m_s0 * (inv_b * inv_b) + S1[d, j] * inv_b
            comp += alpha_mat[d, j] * k0_dj
            d_alpha[d, j] = s_Aw[d, j] - k0_dj
            d_beta[d, j] = alpha_mat[d, j] * s_Bw[d, j] + alpha_mat[d, j] * k1_dj
    ll -= comp
    d_mu = s_w - T

    g00, g01, g10, g11 = a00 / b00, a01 / b01, a10 / b10, a11 / b11
    disc = (g00 - g11) ** 2 + 4.0 * g01 * g10
    rho = 0.5 * ((g00 + g11) + math.sqrt(max(0.0, disc)))

    return np.array(
        [
            ll,
            rho,
            d_mu[0],
            d_mu[1],
            d_alpha[0, 0],
            d_alpha[0, 1],
            d_alpha[1, 0],
            d_alpha[1, 1],
            d_beta[0, 0],
            d_beta[0, 1],
            d_beta[1, 0],
            d_beta[1, 1],
        ],
        dtype=np.float64,
    )


def simulate_ogata_univariate(
    mu: float,
    alpha: float,
    beta: float,
    T: float,
    seed: int = 42,
) -> np.ndarray:
    """Exact Ogata (1981) thinning simulator for univariate exponential-kernel Hawkes process."""
    rng = np.random.default_rng(seed)
    events: list[float] = []
    t = 0.0
    lam_star = mu
    while t < T:
        u1 = rng.random()
        dt = -math.log(max(u1, 1e-300)) / lam_star
        t += dt
        if t >= T:
            break
        # Decay intensity since last accepted/checked time
        lam_t = mu + (lam_star - mu) * math.exp(-beta * dt)
        if rng.random() * lam_star <= lam_t:
            events.append(t)
            lam_star = lam_t + alpha
        else:
            lam_star = lam_t
    return np.asarray(events, dtype=np.float64)
