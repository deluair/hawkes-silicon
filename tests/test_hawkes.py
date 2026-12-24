"""Comprehensive parity, ULP accuracy, disassembly, and hardened safety test suite for hawkes-silicon."""

from __future__ import annotations

import decimal
import hashlib
import json
import math
import pathlib
import re
import resource
import shutil
import signal
import struct
import subprocess
import tempfile

import numpy as np
import pytest

from baselines.python.hawkes_oracle import (
    biv_ll_grad_oracle,
    compensator_gof_oracle,
    simulate_ogata_univariate,
    univ_grid_oracle,
    univ_mle_scipy,
)
from scripts.fetch_data import read_stream_bin, verify_manifest
from silicon.arm64 import Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.protocol import (
    EXIT_ALIAS_GUARD,
    EXIT_BAD_ARGS,
    EXIT_BAD_HEADER,
    EXIT_DOMAIN_ERR,
    EXIT_IN_IO,
    EXIT_MMAP_FAIL,
    EXIT_OK,
    EXIT_OUT_OPEN,
    EXIT_OUT_WRITE,
    FLAG_STATIONARY,
    MAGIC_IN,
    MODE_UNIV_GRID,
    MODE_UNIV_MLE,
    pack_biv_input,
    pack_compensator_input,
    pack_math_probe_input,
    pack_univ_grid_input,
    run_binary,
)
from silicon.runtime_helpers import emit_exit, emit_mmap_anon

ROOT = pathlib.Path(__file__).resolve().parent.parent
ARM_BIN = ROOT / "dist" / "hawkes_arm64"
C_SCALAR_BIN = ROOT / "build" / "hawkes_c_scalar"
C_SIMD_BIN = ROOT / "build" / "hawkes_c_simd"
ALL_BINS = [ARM_BIN, C_SIMD_BIN, C_SCALAR_BIN]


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


def _run_raw(bin_path: pathlib.Path, args: list[str]) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run([str(bin_path), *args], check=False, capture_output=True)


# ==============================================================================
# 1. BINARY HYGIENE, CODESIGN, NM -U, & FULL OTOOL -TVJ DISASSEMBLY AUDIT
# ==============================================================================


def test_binary_hygiene_and_disasm() -> None:
    assert ARM_BIN.exists(), f"Missing binary {ARM_BIN}"
    size = ARM_BIN.stat().st_size
    assert size <= 65_536, f"Binary exceeds 65,536 B cap: {size}"

    # Zero undefined libc/libm symbols
    nm = subprocess.run(["nm", "-u", str(ARM_BIN)], check=False, capture_output=True, text=True)
    assert nm.returncode == 0, f"nm -u failed with rc={nm.returncode}: {nm.stderr}"
    non_empty = [ln for ln in (nm.stdout + "\n" + nm.stderr).splitlines() if ln.strip() and "no symbols" not in ln]
    assert not non_empty, f"Undefined symbols detected: {non_empty}"

    # Valid ad-hoc SHA-256 Mach-O code signature
    cs = subprocess.run(["codesign", "-vvv", str(ARM_BIN)], check=False, capture_output=True, text=True)
    assert cs.returncode == 0, f"codesign -vvv failed: {cs.stderr}"

    # Full otool -tvj disassembly audit
    dis = subprocess.run(["otool", "-tvj", str(ARM_BIN)], check=True, capture_output=True, text=True).stdout
    lines = dis.splitlines()
    neon_count = sum(1 for ln in lines if ".2d" in ln or ".16b" in ln)
    assert neon_count >= 250, f"Expected >= 250 genuine NEON .2d/.16b instructions, got {neon_count}"

    mov_sp = [ln for ln in lines if re.search(r"(^|\s)mov\s+x\d+,\s*sp($|\s)", ln)]
    any_xzr = [ln for ln in lines if re.search(r"(^|[^a-zA-Z0-9_])[xw]zr([^a-zA-Z0-9_]|$)", ln)]
    any_x18 = [ln for ln in lines if re.search(r"(^|[^a-zA-Z0-9_])[xw]18([^a-zA-Z0-9_]|$)", ln)]
    bad_long = [ln for ln in lines if "\t.long\t" in ln]
    bad_udf = [ln for ln in lines if re.search(r"\tudf(\s|$)", ln)]
    sp_lines = [ln for ln in lines if re.search(r"(^|[^a-zA-Z0-9_])sp([^a-zA-Z0-9_]|$)", ln)]
    bad_sp = [
        ln
        for ln in sp_lines
        if not re.search(r"(add|sub)\s+sp,\s*sp,\s*#|\[sp(,|\])|add\s+x\d+,\s*sp,\s*#", ln)
    ]

    assert not mov_sp, f"Forbidden mov x*, sp: {mov_sp[:5]}"
    assert not any_xzr, f"Forbidden explicit xzr/wzr: {any_xzr[:5]}"
    assert not any_x18, f"Forbidden macOS reserved x18/w18: {any_x18[:5]}"
    assert not bad_sp, f"Forbidden SP usage: {bad_sp[:5]}"
    assert not bad_long, f"Invalid .long encoding in __text: {bad_long[:5]}"
    assert not bad_udf, f"Undefined udf instruction in __text: {bad_udf[:5]}"


# ==============================================================================
# 2. DIRECT --test-math BINARY ULP AUDIT (EXP_2D & LN_2D, NEGATIVES & SUBNORMALS)
# ==============================================================================


@pytest.mark.parametrize("bin_path", [ARM_BIN, C_SIMD_BIN])
def test_direct_math_ulp_probe(bin_path: pathlib.Path) -> None:
    rng = np.random.default_rng(20261224)
    exp_normals = np.concatenate(
        [
            np.linspace(-708.0, 709.0, 400),
            rng.uniform(-20.0, 20.0, 400),
            np.linspace(-1e-6, 1e-6, 100),
        ]
    )
    exp_subnormals = np.linspace(-745.1, -708.4, 100)
    log_pos_normals = np.concatenate(
        [
            np.exp(np.linspace(-700.0, 700.0, 400)),
            1.0 + np.linspace(-1e-9, 1e-9, 100),
            np.array([1e-300, 2.2250738585072014e-308, 0.5, 1.0, math.e, 1e100, 1e300]),
        ]
    )
    log_pos_subnormals = np.array(
        [5e-324, 1e-322, 1e-320, 1e-318, 1e-315, 1e-312, 1e-310, 1e-309, 2.225073858507201e-308]
    )
    specials = np.array([-1e100, -750.0, -746.5, -1.0, -1e-300, -0.0, 0.0, 710.0, 1000.0, float("inf"), float("-inf"), float("nan")])

    xs = np.concatenate([exp_normals, exp_subnormals, log_pos_normals, log_pos_subnormals, specials])
    res = run_binary(bin_path, pack_math_probe_input(xs), test_math=True)
    assert res.cntfrq_hz > 0
    mat = res.as_matrix(2)
    exp_got, log_got = mat[0], mat[1]

    max_ulp_exp_norm = 0
    max_ulp_exp_sub = 0
    max_ulp_log_norm = 0
    max_ulp_log_sub = 0

    for x, eg, lg in zip(xs, exp_got, log_got, strict=True):
        xf = float(x)
        if math.isnan(xf):
            assert math.isnan(eg)
            assert math.isnan(lg)
            continue
        # Verify exp_2d
        if xf < -746.0:
            assert eg == 0.0, f"exp({xf}) expected 0.0, got {eg}"
        elif xf > 709.782712893384:
            assert math.isinf(eg) and eg > 0, f"exp({xf}) expected +Inf, got {eg}"
        else:
            eref = math.exp(xf)
            u = _ulp_diff(float(eg), eref)
            if -745.1 <= xf <= -708.4:
                max_ulp_exp_sub = max(max_ulp_exp_sub, u)
            else:
                max_ulp_exp_norm = max(max_ulp_exp_norm, u)

        # Verify ln_2d (including negatives & subnormals!)
        if xf < 0.0:
            assert math.isnan(lg), f"ln({xf}) MUST be NaN for negative input, got {lg}"
        elif xf == 0.0:
            assert math.isinf(lg) and lg < 0, f"ln(0) MUST be -Inf, got {lg}"
        elif math.isinf(xf) and xf > 0:
            assert math.isinf(lg) and lg > 0, f"ln(+Inf) MUST be +Inf, got {lg}"
        else:
            lref = math.log(xf)
            u = _ulp_diff(float(lg), lref)
            if xf < 2.2250738585072014e-308:
                max_ulp_log_sub = max(max_ulp_log_sub, u)
            else:
                max_ulp_log_norm = max(max_ulp_log_norm, u)

    assert max_ulp_exp_norm <= 2, f"exp_2d normal max ULP too high: {max_ulp_exp_norm}"
    assert max_ulp_exp_sub <= 2, f"exp_2d subnormal max ULP too high: {max_ulp_exp_sub}"
    assert max_ulp_log_norm <= 2, f"ln_2d normal max ULP too high: {max_ulp_log_norm}"
    assert max_ulp_log_sub <= 2, f"ln_2d subnormal max ULP too high: {max_ulp_log_sub}"


# ==============================================================================
# 3. MODE 0: BATCHED 2-WIDE NEON O(N) LL & ANALYTICAL GRADIENT (CLASS A < 1e-12)
# ==============================================================================


@pytest.mark.parametrize("stream_file", ["btcusdt_us_open_agg.bin", "btcusdt_us_open_raw.bin"])
def test_mode0_univ_grid_class_a_parity(stream_file: str) -> None:
    t, _, _, _ = read_stream_bin(ROOT / "data" / "streams" / stream_file)
    t_sub = t[:1500]
    T_sub = float(t_sub[-1] + 0.25)

    # Odd count M=7 spanning Poisson (alpha=0), sub-critical, near-critical (n=0.99), super-critical (n=1.5)
    mu = np.array([1.0, 5.0, 12.0, 0.5, 20.0, 3.3, 8.0])
    al = np.array([0.0, 10.0, 150.0, 99.0, 15.0, 30.0, 45.0])
    be = np.array([10.0, 20.0, 250.0, 100.0, 10.0, 60.0, 50.0])

    payload = pack_univ_grid_input(t_sub, T_sub, mu, al, be, mode=MODE_UNIV_GRID)
    ref = univ_grid_oracle(t_sub, T_sub, mu, al, be)

    for bpath in ALL_BINS:
        res = run_binary(bpath, payload)
        assert res.cntfrq_hz > 0
        got = res.as_matrix(4)
        rel = np.max(np.abs(got - ref) / np.maximum(np.abs(ref), 1.0))
        assert rel < 1e-12, f"{bpath.name} Mode 0 on {stream_file} rel err={rel:.3e}"

    # Finite-difference analytical gradient verification on index 2 (optimal h ~ 1e-5 * |x|)
    for j, base_val in enumerate((mu[2], al[2], be[2])):
        h = 1e-5 * max(1.0, abs(float(base_val)))
        dm, da, db = (h if j == 0 else 0.0), (h if j == 1 else 0.0), (h if j == 2 else 0.0)
        p_hi = pack_univ_grid_input(t_sub, T_sub, np.array([mu[2] + dm]), np.array([al[2] + da]), np.array([be[2] + db]))
        p_lo = pack_univ_grid_input(t_sub, T_sub, np.array([mu[2] - dm]), np.array([al[2] - da]), np.array([be[2] - db]))
        fd = (run_binary(ARM_BIN, p_hi).data[0] - run_binary(ARM_BIN, p_lo).data[0]) / (2.0 * h)
        ana = float(ref[1 + j, 2])
        assert abs(fd - ana) / max(abs(ana), 1.0) < 1e-6


# ==============================================================================
# 4. MODE 1: MULTI-START LOG-PARAMETERIZED MLE + HESSIAN SEs (CLASS B)
# ==============================================================================


@pytest.mark.parametrize("stationary", [False, True])
def test_mode1_univ_mle_synthetic_and_real(stationary: bool) -> None:
    # A. Exact synthetic Ogata Hawkes process (true mu=1.5, alpha=4.0, beta=6.0, n=0.667)
    t_syn = simulate_ogata_univariate(1.5, 4.0, 6.0, T=600.0, seed=12345)
    mu0 = np.array([0.8, 2.5, 1.2])
    al0 = np.array([2.0, 5.0, 1.5])
    be0 = np.array([4.0, 10.0, 3.0])
    flags = FLAG_STATIONARY if stationary else 0

    payload = pack_univ_grid_input(t_syn, 600.0, mu0, al0, be0, mode=MODE_UNIV_MLE, max_iter=64, flags=flags)
    arm_res = run_binary(ARM_BIN, payload)
    simd_res = run_binary(C_SIMD_BIN, payload)
    scal_res = run_binary(C_SCALAR_BIN, payload)

    assert arm_res.status_flags == 3, f"Expected 3/3 starts converged, got {arm_res.status_flags}"
    arm_m = arm_res.as_matrix(10)
    simd_m = simd_res.as_matrix(10)
    scal_m = scal_res.as_matrix(10)

    # All 3 starts converge to the same global optimum (Class B < 1e-6 params, < 1e-12 LL)
    for row in range(9):
        tol = 1e-12 if row == 3 else 1e-6
        assert np.ptp(arm_m[row]) / max(abs(arm_m[row, 0]), 1.0) < tol
    assert np.max(np.abs(arm_m[:9] - simd_m[:9]) / np.maximum(np.abs(simd_m[:9]), 1.0)) < 1e-6
    assert np.max(np.abs(arm_m[:9] - scal_m[:9]) / np.maximum(np.abs(scal_m[:9]), 1.0)) < 1e-6

    # Independent SciPy L-BFGS-B oracle parity (Class B)
    ref = univ_mle_scipy(t_syn, 600.0, 0.8, 2.0, 4.0, stationary=stationary)
    assert abs(arm_m[0, 0] - ref["mu"]) / ref["mu"] < 1e-6
    assert abs(arm_m[1, 0] - ref["alpha"]) / ref["alpha"] < 1e-6
    assert abs(arm_m[2, 0] - ref["beta"]) / ref["beta"] < 1e-6
    assert abs(arm_m[3, 0] - ref["ll"]) / abs(ref["ll"]) < 1e-10
    assert abs(arm_m[4, 0] - ref["branching_ratio"]) < 1e-6
    assert abs(arm_m[8, 0] - ref["se_n"]) / ref["se_n"] < 1e-5
    if stationary:
        assert np.all(arm_m[4] < 1.0)

    # B. Real BTCUSDT US-open burst-aggregated stream
    t_btc, _, _, _ = read_stream_bin(ROOT / "data" / "streams" / "btcusdt_us_open_agg.bin")
    t_sub = t_btc[:4000]
    T_sub = float(t_sub[-1] + 0.1)
    p_btc = pack_univ_grid_input(
        t_sub, T_sub, np.array([5.0, 15.0]), np.array([50.0, 150.0]), np.array([100.0, 300.0]),
        mode=MODE_UNIV_MLE, flags=flags,
    )
    rb = run_binary(ARM_BIN, p_btc)
    assert rb.status_flags == 2
    mb = rb.as_matrix(10)
    ref_b = univ_mle_scipy(t_sub, T_sub, 5.0, 50.0, 100.0, stationary=stationary)
    assert abs(mb[3, 0] - ref_b["ll"]) / abs(ref_b["ll"]) < 1e-10
    assert abs(mb[4, 0] - ref_b["branching_ratio"]) < 1e-6


# ==============================================================================
# 5. MODE 2: EXACT OGATA COMPENSATOR & TIME-RESCALING GOF (CLASS A < 1e-12)
# ==============================================================================


def test_mode2_compensator_ks_class_a_parity() -> None:
    # A. Well-specified synthetic Hawkes -> residuals should be close to Exp(1)
    t_syn = simulate_ogata_univariate(1.5, 4.0, 6.0, T=600.0, seed=777)
    payload = pack_compensator_input(t_syn, 600.0, 1.5, 4.0, 6.0)
    ref = compensator_gof_oracle(t_syn, 600.0, 1.5, 4.0, 6.0)
    ref_sum = np.array(
        [
            ref["ks_stat"],
            ref["mean_tau"],
            ref["var_tau"],
            ref["dispersion_ratio"],
            ref["lag1_autocorr"],
            ref["lambda_T"],
            ref["mean_ll_contrib"],
            ref["min_tau"],
        ]
    )
    for bpath in ALL_BINS:
        res = run_binary(bpath, payload)
        got_sum = res.data[:8]
        got_tau = res.data[8:]
        rel_sum = np.max(np.abs(got_sum - ref_sum) / np.maximum(np.abs(ref_sum), 1.0))
        rel_tau = np.max(np.abs(got_tau - ref["tau"]) / np.maximum(np.abs(ref["tau"]), 1.0))
        assert rel_sum < 1e-12, f"{bpath.name} Mode 2 summary rel err={rel_sum:.3e}"
        assert rel_tau < 1e-12, f"{bpath.name} Mode 2 tau rel err={rel_tau:.3e}"

    # Under true parameters, synthetic Exp(1) residuals pass KS cleanly
    assert ref["ks_stat"] < 0.04
    assert 0.90 < ref["mean_tau"] < 1.10
    assert 0.85 < ref["dispersion_ratio"] < 1.15
    assert abs(ref["lag1_autocorr"]) < 0.06


# ==============================================================================
# 6. MODE 3: BIVARIATE 2x2 BUY/SELL CROSS-EXCITATION HAWKES (CLASS A < 1e-12)
# ==============================================================================


def test_mode3_bivariate_class_a_parity() -> None:
    t, marks, _, _ = read_stream_bin(ROOT / "data" / "streams" / "btcusdt_us_open_agg.bin")
    t_sub, m_sub = t[:2000], marks[:2000]
    T_sub = float(t_sub[-1] + 0.25)

    params = np.array(
        [
            [5.0, 8.0, 2.0],    # mu0
            [4.5, 7.0, 3.0],    # mu1
            [80.0, 40.0, 0.0],  # a00
            [25.0, 15.0, 5.0],  # a01
            [20.0, 10.0, 5.0],  # a10
            [90.0, 45.0, 0.0],  # a11
            [200.0, 120.0, 50.0],  # b00
            [180.0, 100.0, 40.0],  # b01
            [170.0, 90.0, 45.0],   # b10
            [210.0, 130.0, 55.0],  # b11
        ],
        dtype=np.float64,
    )
    payload = pack_biv_input(t_sub, m_sub, T_sub, params)
    ref = np.column_stack([biv_ll_grad_oracle(t_sub, m_sub, T_sub, params[:, k]) for k in range(3)])

    for bpath in ALL_BINS:
        res = run_binary(bpath, payload)
        got = res.as_matrix(12)
        rel = np.max(np.abs(got - ref) / np.maximum(np.abs(ref), 1.0))
        assert rel < 1e-12, f"{bpath.name} Mode 3 rel err={rel:.3e}"

    # Finite-difference check on all 10 bivariate gradient entries (column 0)
    for idx in range(10):
        h = 1e-5 * max(1.0, abs(float(params[idx, 0])))
        p_hi = params[:, :1].copy()
        p_lo = params[:, :1].copy()
        p_hi[idx, 0] += h
        p_lo[idx, 0] -= h
        fd = (
            run_binary(ARM_BIN, pack_biv_input(t_sub, m_sub, T_sub, p_hi)).data[0]
            - run_binary(ARM_BIN, pack_biv_input(t_sub, m_sub, T_sub, p_lo)).data[0]
        ) / (2.0 * h)
        ana = float(ref[2 + idx, 0])
        assert abs(fd - ana) / max(abs(ana), 1.0) < 1e-6, f"Biv grad[{idx}] fd={fd} vs ana={ana}"


# ==============================================================================
# 7. HARDENED SAFETY & EXACT DETERMINISTIC EXIT CODES (NEVER returncode != 0!)
# ==============================================================================


@pytest.mark.parametrize("bin_path", ALL_BINS)
def test_exact_exit_codes_and_safety_guards(bin_path: pathlib.Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        valid_t = np.array([0.1, 0.5, 1.2, 2.0], dtype=np.float64)
        valid_payload = pack_univ_grid_input(valid_t, 3.0, np.array([1.0]), np.array([0.5]), np.array([2.0]))
        in_ok = tmp / "ok.bin"
        in_ok.write_bytes(valid_payload)
        out_ok = tmp / "out.bin"

        # Baseline OK -> exact EXIT_OK (0)
        assert _run_raw(bin_path, [str(in_ok), str(out_ok)]).returncode == EXIT_OK

        # 1. EXIT_BAD_ARGS (1)
        assert _run_raw(bin_path, []).returncode == EXIT_BAD_ARGS
        assert _run_raw(bin_path, [str(in_ok)]).returncode == EXIT_BAD_ARGS
        assert _run_raw(bin_path, ["--wrong-flag", str(in_ok), str(out_ok)]).returncode == EXIT_BAD_ARGS
        assert _run_raw(bin_path, [str(in_ok), str(out_ok), "extra", "arg"]).returncode == EXIT_BAD_ARGS

        # 2. EXIT_IN_IO (2)
        assert _run_raw(bin_path, [str(tmp / "nonexistent.bin"), str(out_ok)]).returncode == EXIT_IN_IO
        short_f = tmp / "short.bin"
        short_f.write_bytes(b"short")
        assert _run_raw(bin_path, [str(short_f), str(out_ok)]).returncode == EXIT_IN_IO

        # 3. EXIT_BAD_HEADER (3)
        bad_magic = bytearray(valid_payload)
        bad_magic[0] ^= 0xFF
        p_bm = tmp / "bad_magic.bin"
        p_bm.write_bytes(bytes(bad_magic))
        assert _run_raw(bin_path, [str(p_bm), str(out_ok)]).returncode == EXIT_BAD_HEADER

        bad_mode = tmp / "bad_mode.bin"
        bad_mode.write_bytes(struct.pack("<8Q", MAGIC_IN, 99, 4, 1, 0, 0, 0, 0))
        assert _run_raw(bin_path, [str(bad_mode), str(out_ok)]).returncode == EXIT_BAD_HEADER

        bad_len = tmp / "bad_len.bin"
        bad_len.write_bytes(valid_payload[:-8])
        assert _run_raw(bin_path, [str(bad_len), str(out_ok)]).returncode == EXIT_BAD_HEADER

        # --test-math with non-MODE_MATH_PROBE header -> EXIT_BAD_HEADER (3)
        assert _run_raw(bin_path, ["--test-math", str(in_ok), str(out_ok)]).returncode == EXIT_BAD_HEADER

        # MODE_MATH_PROBE WITHOUT --test-math MUST be gated -> EXIT_BAD_HEADER (3)
        m4_file = tmp / "m4.bin"
        m4_file.write_bytes(pack_math_probe_input(np.array([1.0, 2.0])))
        assert _run_raw(bin_path, [str(m4_file), str(out_ok)]).returncode == EXIT_BAD_HEADER

        # Bad flags bit in Mode 1 -> EXIT_BAD_HEADER (3)
        bad_flags = tmp / "bad_flags.bin"
        bad_flags.write_bytes(
            pack_univ_grid_input(valid_t, 3.0, np.array([1.0]), np.array([0.5]), np.array([2.0]), mode=MODE_UNIV_MLE, flags=2)
        )
        assert _run_raw(bin_path, [str(bad_flags), str(out_ok)]).returncode == EXIT_BAD_HEADER

        # 4. EXIT_OUT_OPEN (4)
        assert _run_raw(bin_path, [str(in_ok), str(tmp / "no_such_dir" / "out.bin")]).returncode == EXIT_OUT_OPEN

        # 5. EXIT_OUT_WRITE (5) — enforce RLIMIT_FSIZE=1 with SIGXFSZ ignored so write() fails cleanly with EFBIG
        out_fsize = tmp / "fsize_out.bin"

        def _limit_fsize() -> None:
            signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
            resource.setrlimit(resource.RLIMIT_FSIZE, (1, 1))

        proc_w = subprocess.run(
            [str(bin_path), str(in_ok), str(out_fsize)],
            check=False,
            capture_output=True,
            preexec_fn=_limit_fsize,
        )
        assert proc_w.returncode == EXIT_OUT_WRITE

        # 6. EXIT_ALIAS_GUARD (7) — direct same path AND symlink, verifying zero truncation!
        orig_sha = hashlib.sha256(in_ok.read_bytes()).hexdigest()
        assert _run_raw(bin_path, [str(in_ok), str(in_ok)]).returncode == EXIT_ALIAS_GUARD
        assert hashlib.sha256(in_ok.read_bytes()).hexdigest() == orig_sha

        sym_out = tmp / "sym_alias.bin"
        sym_out.symlink_to(in_ok)
        assert _run_raw(bin_path, [str(in_ok), str(sym_out)]).returncode == EXIT_ALIAS_GUARD
        assert hashlib.sha256(in_ok.read_bytes()).hexdigest() == orig_sha

        # 7. EXIT_DOMAIN_ERR (8) — NaN, +Inf, -Inf, non-monotonic timestamps, out-of-window, invalid params,
        #    AND finite-input overflow to +Inf in BOTH 1-set (2-wide tail) and 4-set (4-wide main loop)!
        bad_cases = [
            pack_univ_grid_input(np.array([0.1, float("nan"), 1.0, 2.0]), 3.0, np.array([1.0]), np.array([0.5]), np.array([2.0])),
            pack_univ_grid_input(np.array([0.1, float("inf"), 1.0, 2.0]), 3.0, np.array([1.0]), np.array([0.5]), np.array([2.0])),
            pack_univ_grid_input(np.array([0.1, float("-inf"), 1.0, 2.0]), 3.0, np.array([1.0]), np.array([0.5]), np.array([2.0])),
            pack_univ_grid_input(valid_t, float("nan"), np.array([1.0]), np.array([0.5]), np.array([2.0])),
            pack_univ_grid_input(valid_t, float("inf"), np.array([1.0]), np.array([0.5]), np.array([2.0])),
            pack_univ_grid_input(valid_t, 3.0, np.array([float("nan")]), np.array([0.5]), np.array([2.0])),
            pack_univ_grid_input(valid_t, 3.0, np.array([1.0]), np.array([float("inf")]), np.array([2.0])),
            pack_univ_grid_input(valid_t, 3.0, np.array([1.0]), np.array([0.5]), np.array([float("-inf")])),
            # Strictly decreasing timestamps t[2] < t[1]
            pack_univ_grid_input(np.array([0.1, 1.5, 1.2, 2.0]), 3.0, np.array([1.0]), np.array([0.5]), np.array([2.0])),
            # Negative timestamp
            pack_univ_grid_input(np.array([-0.1, 0.5, 1.2, 2.0]), 3.0, np.array([1.0]), np.array([0.5]), np.array([2.0])),
            # Timestamp > T
            pack_univ_grid_input(np.array([0.1, 0.5, 1.2, 3.5]), 3.0, np.array([1.0]), np.array([0.5]), np.array([2.0])),
            # Invalid parameters mu <= 0, alpha < 0, beta <= 0
            pack_univ_grid_input(valid_t, 3.0, np.array([0.0]), np.array([0.5]), np.array([2.0])),
            pack_univ_grid_input(valid_t, 3.0, np.array([1.0]), np.array([-0.1]), np.array([2.0])),
            pack_univ_grid_input(valid_t, 3.0, np.array([1.0]), np.array([0.5]), np.array([0.0])),
            # Mode 1 stationary start with alpha >= beta
            pack_univ_grid_input(valid_t, 3.0, np.array([1.0]), np.array([2.0]), np.array([2.0]), mode=MODE_UNIV_MLE, flags=FLAG_STATIONARY),
            # Mode 3 invalid mark (not 0.0 or 1.0)
            pack_biv_input(valid_t, np.array([0.0, 0.5, 1.0, 0.0]), 3.0, np.ones((10, 1))),
            # Finite-input intensity overflow (+Inf) with 1 AND 4 AND 5 parameter sets -> MUST exit 8!
            pack_univ_grid_input(np.array([1.0, 1.0, 1.0]), 1.0, np.ones(1), np.full(1, 1e308), np.full(1, 1e308)),
            pack_univ_grid_input(np.array([1.0, 1.0, 1.0]), 1.0, np.ones(4), np.full(4, 1e308), np.full(4, 1e308)),
            pack_univ_grid_input(np.array([1.0, 1.0, 1.0]), 1.0, np.ones(5), np.full(5, 1e308), np.full(5, 1e308)),
        ]
        for idx, bp in enumerate(bad_cases):
            f_bad = tmp / f"dom_{idx}.bin"
            f_bad.write_bytes(bp)
            rc = _run_raw(bin_path, [str(f_bad), str(out_ok)]).returncode
            assert rc == EXIT_DOMAIN_ERR, f"{bin_path.name} dom case {idx}: expected {EXIT_DOMAIN_ERR}, got {rc}"


def test_exit_mmap_fail_xnu_oom() -> None:
    """Directly verify `emit_mmap_anon` exits with exact EXIT_MMAP_FAIL (6) on real XNU SYS_mmap ENOMEM."""
    with tempfile.TemporaryDirectory() as td:
        bin_p = pathlib.Path(td) / "mmap_oom_probe"
        asm = Arm64Asm()
        asm.label("_start")
        asm.mov_imm64(9, 1 << 50)  # 1 PiB -> guaranteed XNU SYS_mmap ENOMEM (carry flag set)
        emit_mmap_anon(asm, 9, 10, err_code=EXIT_MMAP_FAIL)
        emit_exit(asm, 0)
        raw, code_len = asm.assemble()
        emit_macho_arm64(raw, code_len, bin_p, identifier="mmap_oom_probe")
        rc = subprocess.run([str(bin_p)], check=False, capture_output=True).returncode
        assert rc == EXIT_MMAP_FAIL, f"Expected EXIT_MMAP_FAIL (6), got {rc}"


# ==============================================================================
# 8. AUDIT REGRESSION TESTS: NaN REJECTION, SMALL-ARG CANCELLATION, RAW BTC MLE,
#    AND FAIL-CLOSED MANIFEST INTEGRITY
# ==============================================================================


@pytest.mark.parametrize("bin_path", ALL_BINS)
def test_mode1_nan_rejection_never_declares_convergence(bin_path: pathlib.Path) -> None:
    """Regression: stationary start with mu=5e-324 overflows 1/lam to +Inf -> NaN grad/Hess; MUST never converge."""
    payload = pack_univ_grid_input(
        np.array([0.0, 1000.0]),
        1000.0,
        np.array([5e-324]),
        np.array([0.5]),
        np.array([1.0]),
        mode=MODE_UNIV_MLE,
        max_iter=64,
        flags=FLAG_STATIONARY,
    )
    res = run_binary(bin_path, payload)
    mat = res.as_matrix(10)
    assert res.status_flags == 0, f"{bin_path.name} falsely declared convergence on NaN!"
    assert mat[9, 0] >= 1000.0, f"{bin_path.name} missing unconverged flag (+1000), got {mat[9, 0]}"


@pytest.mark.parametrize("bin_path", ALL_BINS)
def test_small_argument_catastrophic_cancellation_fix(bin_path: pathlib.Path) -> None:
    """Regression: t=[t0, t1] real BTC bursts, T=2, mu=1, alpha=5e-21, beta=1e-20 -> dLL/dalpha = -2.711429."""
    t_agg, _, _, _ = read_stream_bin(ROOT / "data" / "streams" / "btcusdt_us_open_agg.bin")
    t2 = t_agg[:2]
    T = 2.0
    mu_v, al_v, be_v = 1.0, 5e-21, 1e-20

    # Independent 100-digit decimal truth for dLL/dalpha
    with decimal.localcontext() as ctx:
        ctx.prec = 100
        dT = decimal.Decimal(str(T))
        dbe = decimal.Decimal(str(be_v))
        dal = decimal.Decimal(str(al_v))
        dmu = decimal.Decimal(str(mu_v))
        dt0 = decimal.Decimal(str(float(t2[0])))
        dt1 = decimal.Decimal(str(float(t2[1])))
        e01 = (-dbe * (dt1 - dt0)).exp()
        A1 = e01
        lam1 = dmu + dal * A1
        s_Aw = A1 / lam1
        k0 = ((1 - (-dbe * (dT - dt0)).exp()) + (1 - (-dbe * (dT - dt1)).exp())) / dbe
        d_alpha_true = float(s_Aw - k0)

    assert abs(d_alpha_true - (-2.711429)) < 1e-6

    # Test both 1-set (2-wide tail) AND 4-set (4-wide main loop)
    for m in (1, 4):
        mu = np.full(m, mu_v)
        al = np.full(m, al_v)
        be = np.full(m, be_v)
        ref = univ_grid_oracle(t2, T, mu, al, be)
        got = run_binary(bin_path, pack_univ_grid_input(t2, T, mu, al, be)).as_matrix(4)
        assert abs(got[2, 0] - d_alpha_true) < 1e-12, f"{bin_path.name} M={m} dLL/dalpha={got[2,0]} vs {d_alpha_true}"
        rel = np.max(np.abs(got - ref) / np.maximum(np.abs(ref), 1.0))
        assert rel < 1e-12, f"{bin_path.name} M={m} cancellation rel_err={rel:.3e}"

    # Also verify Mode 2 compensator & Mode 3 bivariate under tiny beta = 1e-20
    r2 = run_binary(bin_path, pack_compensator_input(t2, T, mu_v, al_v, be_v))
    ref2 = compensator_gof_oracle(t2, T, mu_v, al_v, be_v)
    assert abs(r2.data[5] - ref2["lambda_T"]) / max(abs(ref2["lambda_T"]), 1.0) < 1e-12
    assert abs(r2.data[8] - ref2["tau"][0]) / max(abs(ref2["tau"][0]), 1.0) < 1e-12

    p_biv = np.array([[1.0], [1.0], [5e-21], [2e-21], [2e-21], [5e-21], [1e-20], [1e-20], [1e-20], [1e-20]])
    m2 = np.array([0.0, 1.0])
    r3 = run_binary(bin_path, pack_biv_input(t2, m2, T, p_biv))
    ref3 = biv_ll_grad_oracle(t2, m2, T, p_biv[:, 0])
    rel3 = np.max(np.abs(r3.data - ref3) / np.maximum(np.abs(ref3), 1.0))
    assert rel3 < 1e-12, f"{bin_path.name} Mode 3 cancellation rel_err={rel3:.3e}"


@pytest.mark.parametrize("stationary", [False, True])
@pytest.mark.parametrize("bin_path", ALL_BINS)
def test_raw_btc_box_constrained_mle_converges(bin_path: pathlib.Path, stationary: bool) -> None:
    """Regression: raw BTC tied fills MUST converge (4/4 starts) to LL >= 5,382,371.37, n ~ 0.8784."""
    t_raw, _, T_raw, _ = read_stream_bin(ROOT / "data" / "streams" / "btcusdt_us_open_raw.bin")
    mu0 = np.array([5.0, 15.0, 50.0, 10.0])
    be0 = np.array([500.0, 5000.0, 50000.0, 200000.0])
    al0 = np.array([400.0, 4000.0, 40000.0, 160000.0])
    flags = FLAG_STATIONARY if stationary else 0
    res = run_binary(
        bin_path,
        pack_univ_grid_input(t_raw, T_raw, mu0, al0, be0, mode=MODE_UNIV_MLE, max_iter=96, flags=flags),
    )
    mat = res.as_matrix(10)
    assert res.status_flags == 4, f"{bin_path.name} stat={stationary} converged {res.status_flags}/4"
    best = int(np.argmax(mat[3]))
    assert mat[3, best] >= 5_382_371.37, f"{bin_path.name} LL too low: {mat[3, best]}"
    assert abs(mat[4, best] - 0.878411) < 1e-4, f"{bin_path.name} branching ratio wrong: {mat[4, best]}"
    assert mat[8, best] > 0.0, f"{bin_path.name} zero se_n!"


def test_manifest_verifier_fails_closed_on_redirection_and_nested_files() -> None:
    """Regression: verify_manifest MUST fail closed on path redirection and nested untracked files."""
    with tempfile.TemporaryDirectory() as td:
        tmp_root = pathlib.Path(td)
        shutil.copytree(ROOT / "data" / "streams", tmp_root / "data" / "streams")
        shutil.copy2(ROOT / "data" / "manifest.json", tmp_root / "data" / "manifest.json")

        # Clean copy passes
        verify_manifest(root=tmp_root)

        # Case A: nested untracked file inside data/streams/sub/ -> MUST fail!
        sub = tmp_root / "data" / "streams" / "sub"
        sub.mkdir()
        (sub / "extra.bin").write_bytes(b"untracked")
        with pytest.raises(SystemExit):
            verify_manifest(root=tmp_root)
        shutil.rmtree(sub)

        # Case B: path redirection in manifest.json + emptied stream file -> MUST fail!
        m_path = tmp_root / "data" / "manifest.json"
        m = json.loads(m_path.read_text())
        m["pinned_files"]["btcusdt_us_open_raw.bin"] = dict(m["pinned_files"]["btcusdt_us_open_agg.bin"])
        m_path.write_text(json.dumps(m))
        (tmp_root / "data" / "streams" / "btcusdt_us_open_raw.bin").write_bytes(b"")
        with pytest.raises(SystemExit):
            verify_manifest(root=tmp_root)
