"""Binary wire protocol, constants, and runners shared across ARM64, C baselines, and Python oracle."""

from __future__ import annotations

import pathlib
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

MAGIC_IN = 0x314B57484C49534E   # "NSILHWK1"
MAGIC_OUT = 0x314F57484C49534E  # "NSILHWO1"

HEADER_BYTES = 64
MAX_EVENTS = 2_000_000
MAX_PARAMS = 65_536
MAX_ITER_LIMIT = 256

# Execution modes
MODE_UNIV_GRID = 0        # Batched 2-wide NEON O(N) LL + exact gradient across M (mu, alpha, beta)
MODE_UNIV_MLE = 1         # Multi-start 2-wide NEON safeguarded damped Newton MLE + Hessian SEs
MODE_COMPENSATOR_GOF = 2  # Exact Ogata compensator tau_i + KS stat + dispersion + lag-1 autocorr
MODE_BIV_EVAL = 3         # Bivariate 2x2 Hawkes LL + exact 10-element gradient + spectral radius
MODE_MATH_PROBE = 4       # Direct --test-math ULP probe of _neon_exp_2d and _neon_log_2d

# Mode 1 flags
FLAG_STATIONARY = 1       # Enforce strict stationarity n = alpha / beta < 1

# Deterministic process exit codes
EXIT_OK = 0
EXIT_BAD_ARGS = 1
EXIT_IN_IO = 2
EXIT_BAD_HEADER = 3
EXIT_OUT_OPEN = 4
EXIT_OUT_WRITE = 5
EXIT_MMAP_FAIL = 6
EXIT_ALIAS_GUARD = 7
EXIT_DOMAIN_ERR = 8

# Number of output columns per parameter set for Modes 0, 1, 3
MODE_UNIV_GRID_COLS = 4   # ll, d_mu, d_alpha, d_beta
MODE_UNIV_MLE_COLS = 10   # mu, alpha, beta, ll, n=alpha/beta, se_mu, se_alpha, se_beta, se_n, status_iters
MODE_COMP_SUMMARY = 8     # ks_stat, mean_tau, var_tau, dispersion, lag1_ac, lambda_T, mean_ll_i, min_tau
MODE_BIV_COLS = 12        # ll, rho, d_mu0, d_mu1, d_a00, d_a01, d_a10, d_a11, d_b00, d_b01, d_b10, d_b11
MODE_MATH_COLS = 2        # exp_2d(x), ln_2d(x)


def ticks_to_ns(ticks: int, cntfrq_hz: int) -> float:
    """Overflow-safe conversion from raw CNTVCT_EL0 ticks + live CNTFRQ_EL0 Hz to nanoseconds."""
    if cntfrq_hz <= 0:
        raise ValueError(f"Invalid CNTFRQ_EL0 frequency: {cntfrq_hz}")
    q, r = divmod(int(ticks), int(cntfrq_hz))
    return q * 1_000_000_000.0 + (r * 1_000_000_000.0) / float(cntfrq_hz)


@dataclass
class KernelResult:
    mode: int
    n_events: int
    n_params: int
    compute_ticks: int
    cntfrq_hz: int
    compute_ns: float
    compute_ms: float
    n_out_doubles: int
    status_flags: int
    data: np.ndarray  # raw 1D float64 output buffer of length n_out_doubles

    def as_matrix(self, n_cols: int) -> np.ndarray:
        """Reshape SoA output into shape (n_cols, n_items)."""
        if self.n_out_doubles % n_cols != 0:
            raise ValueError(f"Cannot reshape {self.n_out_doubles} doubles into {n_cols} rows")
        return self.data.reshape((n_cols, self.n_out_doubles // n_cols))


def pack_univ_grid_input(
    t: np.ndarray,
    T: float,
    mu: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    *,
    mode: int = MODE_UNIV_GRID,
    max_iter: int = 64,
    flags: int = 0,
) -> bytes:
    """Pack Mode 0 (grid LL+grad) or Mode 1 (multi-start MLE) input payload."""
    import numpy as np

    t_arr = np.ascontiguousarray(t, dtype="<f8")
    mu_a = np.ascontiguousarray(mu, dtype="<f8")
    al_a = np.ascontiguousarray(alpha, dtype="<f8")
    be_a = np.ascontiguousarray(beta, dtype="<f8")
    m = len(mu_a)
    if len(al_a) != m or len(be_a) != m:
        raise ValueError("mu, alpha, beta must have identical length")
    hdr = struct.pack("<8Q", MAGIC_IN, mode, len(t_arr), m, max_iter, flags, 0, 0)
    return hdr + struct.pack("<d", float(T)) + t_arr.tobytes() + mu_a.tobytes() + al_a.tobytes() + be_a.tobytes()


def pack_compensator_input(
    t: np.ndarray,
    T: float,
    mu: float,
    alpha: float,
    beta: float,
) -> bytes:
    """Pack Mode 2 (Ogata compensator transform & KS/dispersion/lag-1 GOF) input payload."""
    import numpy as np

    t_arr = np.ascontiguousarray(t, dtype="<f8")
    hdr = struct.pack("<8Q", MAGIC_IN, MODE_COMPENSATOR_GOF, len(t_arr), 1, 0, 0, 0, 0)
    return hdr + struct.pack("<d", float(T)) + t_arr.tobytes() + struct.pack("<3d", float(mu), float(alpha), float(beta))


def pack_biv_input(
    t: np.ndarray,
    marks: np.ndarray,
    T: float,
    params_soa: np.ndarray,
) -> bytes:
    """Pack Mode 3 (bivariate 2x2 Hawkes LL + 10-element gradient) input payload.

    params_soa has shape (10, M): [mu0, mu1, a00, a01, a10, a11, b00, b01, b10, b11].
    """
    import numpy as np

    t_arr = np.ascontiguousarray(t, dtype="<f8")
    m_arr = np.ascontiguousarray(marks, dtype="<f8")
    p_arr = np.ascontiguousarray(params_soa, dtype="<f8")
    if len(t_arr) != len(m_arr):
        raise ValueError("t and marks must have identical length")
    if p_arr.ndim != 2 or p_arr.shape[0] != 10:
        raise ValueError(f"params_soa must have shape (10, M), got {p_arr.shape}")
    m = p_arr.shape[1]
    hdr = struct.pack("<8Q", MAGIC_IN, MODE_BIV_EVAL, len(t_arr), m, 0, 0, 0, 0)
    return hdr + struct.pack("<d", float(T)) + t_arr.tobytes() + m_arr.tobytes() + p_arr.tobytes()


def pack_math_probe_input(x: np.ndarray) -> bytes:
    """Pack Mode 4 (--test-math) direct ULP probe input vector."""
    import numpy as np

    arr = np.ascontiguousarray(x, dtype="<f8")
    hdr = struct.pack("<8Q", MAGIC_IN, MODE_MATH_PROBE, len(arr), 0, 0, 0, 0, 0)
    return hdr + arr.tobytes()


def unpack_output(raw: bytes) -> KernelResult:
    """Parse binary output buffer into KernelResult."""
    import numpy as np

    if len(raw) < HEADER_BYTES:
        raise ValueError(f"Output buffer too short: {len(raw)} bytes")
    magic, mode, n_ev, n_par, ticks, cntfrq, n_out, status_flags = struct.unpack_from("<8Q", raw, 0)
    if magic != MAGIC_OUT:
        raise ValueError(f"Bad output magic: {magic:#x}")
    expected_bytes = HEADER_BYTES + n_out * 8
    if len(raw) != expected_bytes:
        raise ValueError(f"Output size mismatch: got {len(raw)}, expected {expected_bytes}")
    arr = np.frombuffer(raw, dtype="<f8", offset=HEADER_BYTES).copy()
    ns = ticks_to_ns(ticks, cntfrq)
    return KernelResult(
        mode=mode,
        n_events=n_ev,
        n_params=n_par,
        compute_ticks=ticks,
        cntfrq_hz=cntfrq,
        compute_ns=ns,
        compute_ms=ns / 1e6,
        n_out_doubles=n_out,
        status_flags=status_flags,
        data=arr,
    )


def run_binary(
    binary_path: pathlib.Path,
    payload: bytes,
    *,
    test_math: bool = False,
) -> KernelResult:
    """Run any compiled kernel binary (ARM64, NEON-C, Scalar-C) on payload bytes."""
    with tempfile.TemporaryDirectory() as tmpdir:
        in_p = pathlib.Path(tmpdir) / "in.bin"
        out_p = pathlib.Path(tmpdir) / "out.bin"
        in_p.write_bytes(payload)
        cmd = [str(binary_path), "--test-math", str(in_p), str(out_p)] if test_math else [str(binary_path), str(in_p), str(out_p)]
        proc = subprocess.run(cmd, check=False, capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"{binary_path.name} exited with rc={proc.returncode} stderr={proc.stderr.decode(errors='replace')}"
            )
        return unpack_output(out_p.read_bytes())
