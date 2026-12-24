#!/usr/bin/env python3
"""Raw Apple Silicon ARM64 + 128-bit NEON FP64 Mach-O emitter for hawkes-silicon.

Emits a standalone macOS Apple Silicon executable (`dist/hawkes_arm64`, <= 65,536 B)
directly from pure-Python 32-bit AArch64 instruction words:
  - Zero C compiler, zero assembler, zero linker, zero libc/libm imports (`nm -u` empty)
  - Direct XNU BSD syscalls (`svc #0x80`), private anonymous RAM input copy (no mutable
    mmap TOCTOU), TOCTOU-free descriptor-based `(st_dev, st_ino)` input==output aliasing
    guard (open without O_TRUNC -> fstat64 -> ftruncate), strict IEEE-754 finiteness
    (exponent mask 0x7FF) on inputs AND outputs, strictly non-decreasing timestamp check
  - Hardware `ISB` + `CNTVCT_EL0` / `CNTFRQ_EL0` compute-only tick timing
  - Custom branch-free 2-wide NEON FP64 transcendentals verified directly via `--test-math`:
      * `_neon_exp_2d` (Cody-Waite split + degree-13 Horner FMA + split-k subnormals/overflow)
      * `_neon_log_2d` (subnormal-safe 2^54 scaling + centered degree-19 odd Horner + NaN for x<0)
  - 5 execution modes:
      * Mode 0 (`MODE_UNIV_GRID`): 2-wide NEON across-grid O(N) Ogata LL + exact analytical gradient
      * Mode 1 (`MODE_UNIV_MLE`): 2-wide NEON multi-start log-parameterized safeguarded damped
        Newton (Levenberg-Marquardt) MLE (unconstrained & stationary alpha/beta<1) + Hessian SEs
      * Mode 2 (`MODE_COMPENSATOR_GOF`): Exact Ogata compensator residuals tau_i + in-place
        O(M log M) heapsort + 2-wide NEON KS statistic, dispersion ratio, lag-1 autocorrelation
      * Mode 3 (`MODE_BIV_EVAL`): Bivariate 2x2 exponential-kernel Hawkes LL + exact 10-element
        gradient + spectral radius rho(G) using native 2-wide NEON across excitation columns
      * Mode 4 (`MODE_MATH_PROBE` / `--test-math`): Direct ULP audit of `_neon_exp_2d` & `_neon_log_2d`
"""

from __future__ import annotations

import math
import pathlib
import struct

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.protocol import (
    EXIT_BAD_ARGS,
    EXIT_BAD_HEADER,
    EXIT_DOMAIN_ERR,
    EXIT_MMAP_FAIL,
    HEADER_BYTES,
    MAGIC_IN,
    MAGIC_OUT,
    MAX_EVENTS,
    MAX_ITER_LIMIT,
    MAX_PARAMS,
    MODE_BIV_EVAL,
    MODE_COMPENSATOR_GOF,
    MODE_MATH_PROBE,
    MODE_UNIV_GRID,
    MODE_UNIV_MLE,
)
from silicon.runtime_helpers import (
    SYS_MUNMAP,
    emit_exit,
    emit_mmap_anon,
    emit_open_read_private_copy_subroutine,
    emit_write_file_subroutine,
)

# Callee-saved workspace pointer (NEVER use x18!)
WS = 28
WS_SIZE = 0x4000  # 16 KiB Apple Silicon VM page

# Scalar workspace fields [WS + 0x000 .. 0x1F8]
WS_IN_BUF = 0x000
WS_IN_SIZE = 0x008
WS_IN_DEV = 0x010
WS_IN_INO = 0x018
WS_OUT_PATH = 0x020
WS_MODE = 0x028
WS_N_EV = 0x030
WS_N_PAR = 0x038
WS_MAX_ITER = 0x040
WS_FLAGS = 0x048
WS_FORCE_M = 0x050
WS_OUT_BUF = 0x058
WS_OUT_BYTES = 0x060
WS_N_OUT_DBL = 0x068
WS_OUT_DATA = 0x070
WS_STATUS = 0x078
WS_CNTFRQ = 0x080
WS_T0 = 0x088
WS_T_WIN = 0x090
WS_T_PTR = 0x098
WS_SCRATCH = 0x0A0
WS_SCRATCH_SZ = 0x0A8

# Vector workspace slots [WS + 0x200 .. 0x7F0] (16-byte aligned)
WS_VMU = 0x200
WS_VAL = 0x210
WS_VBE = 0x220
WS_VLL = 0x230
WS_VG0 = 0x240
WS_VG1 = 0x250
WS_VG2 = 0x260
WS_VH0 = 0x270
WS_VH1 = 0x280
WS_VH2 = 0x290
WS_VH3 = 0x2A0
WS_VH4 = 0x2B0
WS_VH5 = 0x2C0

# Mode 0 4-wide (2x .2d) extra pair slots [WS + 0x2D0 .. 0x350]
WS_VMU_B = 0x2D0
WS_VAL_B = 0x2E0
WS_VBE_B = 0x2F0
WS_VLL_B = 0x300
WS_VG0_B = 0x310
WS_VG1_B = 0x320
WS_VG2_B = 0x330
WS_TPREV_4D = 0x340
WS_K0_2D = 0x350
WS_K1_2D = 0x360
WS_K2_2D = 0x370
WS_K0_2D_B = 0x380
WS_K1_2D_B = 0x390

# Mode 1 per-pair MLE state [WS + 0x400 .. 0x7F0]
WS_TH_L0 = 0x400   # 3 doubles (24B)
WS_TH_L1 = 0x420   # 3 doubles (24B)
WS_MU_L = 0x440    # 2 doubles (lane 0, lane 1)
WS_AL_L = 0x450    # 2 doubles
WS_BE_L = 0x460    # 2 doubles
WS_LL_L = 0x470    # 2 doubles
WS_G_L0 = 0x480    # 3 doubles
WS_G_L1 = 0x4A0    # 3 doubles
WS_H_L0 = 0x4C0    # 6 doubles (48B)
WS_H_L1 = 0x500    # 6 doubles (48B)
WS_DAMP = 0x540    # 2 doubles
WS_CONV = 0x550    # 2 u64
WS_DONE = 0x560    # 2 u64
WS_ITER = 0x570    # 2 u64
WS_THC_L0 = 0x580  # 3 doubles
WS_THC_L1 = 0x5A0  # 3 doubles
WS_MUC_L = 0x5C0   # 2 doubles
WS_ALC_L = 0x5D0   # 2 doubles
WS_BEC_L = 0x5E0   # 2 doubles
WS_SMAX_L = 0x5F0  # 2 doubles
WS_GT = 0x600      # 3 doubles (temp grad_theta)
WS_HT = 0x620      # 6 doubles (temp hess_theta)
WS_STEP = 0x660    # 3 doubles (temp step)
WS_ACT = 0x678     # u64 active box-bound bitmask (bits 0..2)
WS_MAT_A = 0x680   # 6 doubles (SPD 3x3 input)
WS_RHS_B = 0x6C0   # 3 doubles (SPD RHS)
WS_SOL_X = 0x6E0   # 3 doubles (SPD solution)
WS_COV_C0 = 0x700  # 3 doubles
WS_COV_C1 = 0x720  # 3 doubles
WS_COV_C2 = 0x740  # 3 doubles
WS_SES_OUT = 0x760  # 4 doubles (se_mu, se_al, se_be, se_n)
WS_GPROJ = 0x780   # 3 doubles (projected gradient)

# Mode 3 bivariate scratchpad [WS + 0x800 .. 0x8F0]
WS_BIV_VA0 = 0x800
WS_BIV_VA1 = 0x810
WS_BIV_VB0 = 0x820
WS_BIV_VB1 = 0x830
WS_BIV_MU0 = 0x840
WS_BIV_MU1 = 0x848
WS_BIV_SW0 = 0x850
WS_BIV_SW1 = 0x858
WS_BIV_CNT = 0x860  # 2 doubles: cnt0, cnt1
WS_BIV_LL = 0x870

# Mathematical constants
LN2 = math.log(2.0)
LN2_HI = 0.6931471803691238
LN2_LO = 1.9082149292705877e-10
INV_LN2 = 1.0 / LN2


def _vmov(asm: Arm64Asm, vd: int, vs: int) -> None:
    if vd != vs:
        asm.orr_v16b(vd, vs, vs)


def _add_rodata_constants(asm: Arm64Asm) -> None:
    # 1. Table for _neon_exp_2d (16-byte aligned)
    exp_tbl = bytearray()
    for v in (-746.0, 709.782712893384, INV_LN2, LN2_HI, LN2_LO):
        exp_tbl.extend(struct.pack("<dd", v, v))
    exp_tbl.extend(struct.pack("<qq", 1023, 1023))
    exp_tbl.extend(struct.pack("<QQ", 0x7FF0000000000000, 0x7FF0000000000000))
    for k in range(13, 0, -1):
        c = 1.0 / math.factorial(k)
        exp_tbl.extend(struct.pack("<dd", c, c))
    exp_tbl.extend(struct.pack("<dd", 1.0, 1.0))
    asm.add_rodata("c_exp_tbl", bytes(exp_tbl), align=16)

    # 2. Table for _neon_log_2d (16-byte aligned)
    # [0]=sqrt(1/2) bits, [16]=1.0, [32]=LN2_HI, [48]=LN2_LO, [64]=DBL_MIN,
    # [80]=2^54, [96]=54.0, [112]=-Inf, [128]=qNaN, [144]=+Inf, [160..304]=2/19..2/1
    log_tbl = bytearray()
    log_tbl.extend(struct.pack("<QQ", 0x3FE6A09E667F3BCD, 0x3FE6A09E667F3BCD))
    log_tbl.extend(struct.pack("<dd", 1.0, 1.0))
    log_tbl.extend(struct.pack("<dd", LN2_HI, LN2_HI))
    log_tbl.extend(struct.pack("<dd", LN2_LO, LN2_LO))
    log_tbl.extend(struct.pack("<QQ", 0x0010000000000000, 0x0010000000000000))
    log_tbl.extend(struct.pack("<dd", float(1 << 54), float(1 << 54)))
    log_tbl.extend(struct.pack("<dd", 54.0, 54.0))
    log_tbl.extend(struct.pack("<QQ", 0xFFF0000000000000, 0xFFF0000000000000))
    log_tbl.extend(struct.pack("<QQ", 0x7FF8000000000000, 0x7FF8000000000000))
    log_tbl.extend(struct.pack("<QQ", 0x7FF0000000000000, 0x7FF0000000000000))
    for denom in (19, 17, 15, 13, 11, 9, 7, 5, 3, 1):
        c = 2.0 / denom
        log_tbl.extend(struct.pack("<dd", c, c))
    asm.add_rodata("c_log_tbl", bytes(log_tbl), align=16)

    # 3. Vector constants
    asm.add_f64x2_const("v_one", 1.0, 1.0)
    asm.add_f64x2_const("v_two", 2.0, 2.0)
    asm.add_f64x2_const("v_inc0", 1.0, 0.0)
    asm.add_f64x2_const("v_inc1", 0.0, 1.0)

    # 4. Scalar constants
    asm.add_f64_const("s_zero", 0.0)
    asm.add_f64_const("s_tenth", 0.1)
    asm.add_f64_const("s_half", 0.5)
    asm.add_f64_const("s_one", 1.0)
    asm.add_f64_const("s_two", 2.0)
    asm.add_f64_const("s_four", 4.0)
    asm.add_f64_const("s_ten", 10.0)
    asm.add_f64_const("s_quarter", 0.25)
    asm.add_f64_const("s_neg25", -25.0)
    asm.add_f64_const("s_pos25", 25.0)
    asm.add_f64_const("s_1000", 1000.0)
    asm.add_f64_const("s_damp0", 1e-4)
    asm.add_f64_const("s_damp_min", 1e-12)
    asm.add_f64_const("s_damp_max", 1e12)
    asm.add_f64_const("s_gtol", 1e-10)
    asm.add_f64_const("s_stol", 1e-10)
    asm.add_f64_const("s_act_tol", 1e-12)
    asm.add_f64_const("s_spd_eps", 1e-18)
    asm.add_f64_const("s_big", 1e300)

    # Small-argument Taylor tables (degree 8, high-to-low) for phi1, phi2, phi3 (x <= 0.1)
    phi1_tbl = b"".join(struct.pack("<d", 1.0 / math.factorial(j + 1)) for j in range(8, -1, -1))
    phi2_tbl = b"".join(struct.pack("<d", (j + 1) / math.factorial(j + 2)) for j in range(8, -1, -1))
    phi3_tbl = b"".join(struct.pack("<d", ((j + 1) * (j + 2)) / math.factorial(j + 3)) for j in range(8, -1, -1))
    asm.add_rodata("c_phi1_tbl", phi1_tbl, align=8)
    asm.add_rodata("c_phi2_tbl", phi2_tbl, align=8)
    asm.add_rodata("c_phi3_tbl", phi3_tbl, align=8)

    # 5. CLI flag string
    asm.add_rodata("str_test_math", b"--test-math\x00", align=8)


# ==============================================================================
# PART 1: BRANCH-FREE 2-WIDE NEON FP64 TRANSCENDENTALS (_neon_exp_2d, _neon_log_2d)
# ==============================================================================


def _emit_inline_exp_2d_body(asm: Arm64Asm, tbl_reg: int = 9) -> None:
    """Inlined body of v0.2d = exp(v0.2d) via Cody-Waite split + 2-way even/odd Horner + split-k scaling.

    Expects `tbl_reg` to hold address of `c_exp_tbl`.
    Clobbers v0..v7. Preserves v8..v31 and all GP registers.
    """
    asm.ldr_q(1, tbl_reg, 0)    # -746.0
    asm.ldr_q(2, tbl_reg, 16)   # +709.782712893384
    asm.fcmgt_2d(7, 1, 0)       # under = (-746.0 > x)
    asm.fcmgt_2d(6, 0, 2)       # over  = (x > 709.782712893384)
    asm.fmax_2d(0, 0, 1)
    asm.fmin_2d(0, 0, 2)

    asm.ldr_q(1, tbl_reg, 32)   # INV_LN2
    asm.fmul_2d(2, 0, 1)
    asm.frintn_2d(2, 2)         # kf
    asm.fcvtns_2d(3, 2)         # ki
    asm.ldr_q(4, tbl_reg, 48)   # LN2_HI
    asm.ldr_q(5, tbl_reg, 64)   # LN2_LO
    asm.fmls_2d(0, 2, 4)
    asm.fmls_2d(0, 2, 5)        # r

    asm.fmul_2d(1, 0, 0)        # v1 = r^2
    asm.ldr_q(2, tbl_reg, 112)  # po = 1/13!
    asm.ldr_q(4, tbl_reg, 128)  # pe = 1/12!
    for off_o, off_e in ((144, 160), (176, 192), (208, 224), (240, 256), (272, 288), (304, 320)):
        asm.ldr_q(5, tbl_reg, off_o)
        asm.fmla_2d(5, 2, 1)
        _vmov(asm, 2, 5)
        asm.ldr_q(5, tbl_reg, off_e)
        asm.fmla_2d(5, 4, 1)
        _vmov(asm, 4, 5)
    asm.fmla_2d(4, 2, 0)        # p = pe + po * r

    asm.sshr_2d(1, 3, 1)        # k1 = ki >> 1
    asm.sub_2d(2, 3, 1)         # k2 = ki - k1
    asm.ldr_q(5, tbl_reg, 80)   # 1023
    asm.add_2d(1, 1, 5)
    asm.shl_2d(1, 1, 52)        # 2^k1
    asm.add_2d(2, 2, 5)
    asm.shl_2d(2, 2, 52)        # 2^k2
    asm.fmul_2d(0, 4, 1)
    asm.fmul_2d(0, 0, 2)

    asm.eor_v16b(1, 1, 1)       # 0.0
    asm.bsl_v16b(7, 1, 0)       # under ? 0.0 : res
    asm.ldr_q(2, tbl_reg, 96)   # +Inf
    asm.bsl_v16b(6, 2, 7)       # over ? +Inf : v7
    _vmov(asm, 0, 6)


def _emit_neon_exp_2d(asm: Arm64Asm) -> None:
    """v0.2d = exp(v0.2d) via Cody-Waite split + degree-13 2-way Horner FMA + split-k scaling (<= 2 ULP).

    Clobbers v0..v7, x9. Preserves v8..v31, x0..x8, x10..x28.
    """
    asm.label("_neon_exp_2d")
    asm.adr(9, "c_exp_tbl")
    _emit_inline_exp_2d_body(asm, tbl_reg=9)
    asm.ret()


def _emit_inline_log_2d_body(asm: Arm64Asm, tbl_reg: int = 9) -> None:
    """Inlined body of v0.2d = ln(v0.2d) with full IEEE-754 special-case & subnormal handling.

    Expects `tbl_reg` to hold address of `c_log_tbl`.
    Clobbers v0..v7. Preserves v8..v31 and all GP registers.
    """
    # Classify special lanes before modifying v0:
    # v7 = is_bad = (x < 0) | isnan(x)
    asm.fcmlt_2d_zero(7, 0)         # x < 0
    asm.fcmeq_2d(1, 0, 0)           # x == x (all-1s if not NaN)
    asm.not_v16b(1, 1)              # isnan(x)
    asm.orr_v16b(7, 7, 1)           # is_bad = (x < 0) | isnan

    asm.fcmeq_2d_zero(6, 0)         # is_zero = (x == 0.0)
    asm.ldr_q(1, tbl_reg, 144)      # +Inf
    asm.fcmeq_2d(5, 0, 1)           # is_pinf = (x == +Inf)

    # Replace bad/zero/+Inf lanes temporarily with 1.0 so math stays clean
    asm.orr_v16b(2, 7, 6)
    asm.orr_v16b(2, 2, 5)           # is_special
    asm.ldr_q(1, tbl_reg, 16)       # 1.0
    asm.bsl_v16b(2, 1, 0)           # x_safe = is_special ? 1.0 : x

    # Subnormal normalization: if x_safe < DBL_MIN, multiply by 2^54 and set e_bias = 54.0
    asm.ldr_q(1, tbl_reg, 64)       # DBL_MIN
    asm.fcmgt_2d(3, 1, 2)           # is_sub = (DBL_MIN > x_safe)
    asm.ldr_q(4, tbl_reg, 80)       # 2^54
    asm.fmul_2d(4, 2, 4)            # x_safe * 2^54
    _vmov(asm, 0, 3)
    asm.bsl_v16b(0, 4, 2)           # v0 = x_norm

    asm.ldr_q(4, tbl_reg, 96)       # 54.0
    asm.eor_v16b(1, 1, 1)           # 0.0
    asm.bsl_v16b(3, 4, 1)           # v3 = e_bias (54.0 or 0.0)

    # Extract centered mantissa m in [sqrt(1/2), sqrt(2)] and integer exponent e
    asm.ldr_q(1, tbl_reg, 0)        # sqrt(1/2) bit pattern
    asm.sub_2d(2, 0, 1)
    asm.sshr_2d(2, 2, 52)           # e
    asm.shl_2d(4, 2, 52)
    asm.sub_2d(0, 0, 4)             # m
    asm.scvtf_2d(2, 2)              # ef_raw
    asm.fsub_2d(2, 2, 3)            # v2 = ef = ef_raw - e_bias

    # z = (m - 1) / (m + 1), s = z^2
    asm.ldr_q(1, tbl_reg, 16)       # 1.0
    asm.fsub_2d(3, 0, 1)
    asm.fadd_2d(4, 0, 1)
    asm.fdiv_2d(3, 3, 4)            # v3 = z
    asm.fmul_2d(4, 3, 3)            # v4 = s = z^2

    # Save special masks v5 (+Inf), v6 (zero), v7 (bad) while evaluating Horner in v0, v1
    asm.ldr_q(0, tbl_reg, 160)      # 2/19
    for off in range(176, 320, 16):
        asm.ldr_q(1, tbl_reg, off)
        asm.fmla_2d(1, 0, 4)
        _vmov(asm, 0, 1)

    # Cody-Waite recombination: res = ef * LN2_HI + (ef * LN2_LO + p * z)
    asm.ldr_q(1, tbl_reg, 48)       # LN2_LO
    asm.fmul_2d(1, 2, 1)            # ef * LN2_LO
    asm.fmla_2d(1, 0, 3)            # ef * LN2_LO + p * z
    asm.ldr_q(0, tbl_reg, 32)       # LN2_HI
    asm.fmla_2d(1, 2, 0)            # v1 = ef * LN2_HI + (ef * LN2_LO + p * z)

    # Apply IEEE-754 special-case masks: +Inf, then -Inf (zero), then qNaN (neg/NaN)
    asm.ldr_q(0, tbl_reg, 144)      # +Inf
    asm.bsl_v16b(5, 0, 1)           # is_pinf ? +Inf : res
    asm.ldr_q(0, tbl_reg, 112)      # -Inf
    asm.bsl_v16b(6, 0, 5)           # is_zero ? -Inf : v5
    asm.ldr_q(0, tbl_reg, 128)      # qNaN
    asm.bsl_v16b(7, 0, 6)           # is_bad ? qNaN : v6
    _vmov(asm, 0, 7)


def _emit_neon_log_2d(asm: Arm64Asm) -> None:
    """v0.2d = ln(v0.2d) via subnormal-safe 2^54 scaling + centered degree-19 odd Horner + Cody-Waite LN2.

    Exact IEEE-754 special cases:
      - x < 0 or NaN -> quiet NaN
      - x == 0.0     -> -Inf
      - x == +Inf    -> +Inf
      - positive subnormals (0 < x < 2^-1022) -> <= 1 ULP via branchless 2^54 normalization
    Clobbers v0..v7, x9. Preserves v8..v31, x0..x8, x10..x28.
    """
    asm.label("_neon_log_2d")
    asm.adr(9, "c_log_tbl")
    _emit_inline_log_2d_body(asm, tbl_reg=9)
    asm.ret()


def _emit_phi1_scalar(asm: Arm64Asm) -> None:
    """Scalar helper: d0 = (1 - exp(-d0)) / d0 via degree-8 alternating Taylor for 0 <= d0 <= 0.1.

    Clobbers d0..d2, x9. Preserves all other GP and FP/NEON registers.
    """
    asm.label("_phi1_scalar")
    asm.adr(9, "c_phi1_tbl")
    asm.ldr_d(1, 9, 0)
    for off in range(8, 72, 8):
        asm.ldr_d(2, 9, off)
        asm.fmsub_d(1, 0, 1, 2)
    asm.fmov_d(0, 1)
    asm.ret()


def _emit_exact_comp_k012(asm: Arm64Asm) -> None:
    """Cancellation-free compensator sums (K0, K1, K2) for small beta*(T - t_i).

    Input:  x0 = t_ptr, x1 = N, x2 = marks_ptr (0 for univariate), x3 = target_mark (0 or 1),
            d0 = T, d1 = beta
    Output: d0 = K0, d1 = K1, d2 = K2
    Preserves x19..x28, v8..v31, FP, LR!
    """
    asm.label("_exact_comp_k012")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.sub_imm(SP, SP, 256)
    for idx, reg in enumerate(range(8, 24, 2)):
        asm.stp_q(reg, reg + 1, SP, idx * 32)

    asm.mov(19, 0)              # x19 = t_ptr
    asm.mov(20, 1)              # x20 = N
    asm.mov(21, 2)              # x21 = marks_ptr (0 = all events)
    asm.mov(22, 3)              # x22 = target_mark (0 or 1)

    asm.fmov_d(8, 0)            # d8  = T
    asm.fmov_d(9, 1)            # d9  = beta
    asm.ldr_d_lit(10, "s_one")  # d10 = 1.0
    asm.fdiv_d(11, 10, 9)       # d11 = inv_b
    asm.fmul_d(12, 11, 11)      # d12 = inv_b2
    asm.fmul_d(13, 12, 11)      # d13 = inv_b3
    asm.ldr_d_lit(14, "s_tenth")  # d14 = 0.1
    asm.ldr_d_lit(15, "s_two")  # d15 = 2.0
    asm.ldr_d_lit(16, "s_zero")  # d16 = K0
    asm.ldr_d_lit(17, "s_zero")  # d17 = K1
    asm.ldr_d_lit(18, "s_zero")  # d18 = K2
    asm.ldr_d_lit(19, "s_half")  # d19 = 0.5

    asm.movz(10, 0)             # i = 0
    asm.label("_ek_loop")
    asm.cmp(10, 20)
    asm.b_cond("hs", "_ek_done")

    # Optional mark filter (for Mode 3 bivariate)
    asm.cbz(21, "_ek_take")
    asm.ldr_d_reg_lsl3(0, 21, 10)
    asm.fcmp_d(0, 19)           # mark < 0.5 ?
    asm.cbnz(22, "_ek_want1")
    asm.b_cond("ge", "_ek_next")
    asm.b("_ek_take")
    asm.label("_ek_want1")
    asm.b_cond("lt", "_ek_next")

    asm.label("_ek_take")
    asm.ldr_d_reg_lsl3(0, 19, 10)
    asm.fsub_d(20, 8, 0)        # d20 = u = T - t[i] >= 0
    asm.fmul_d(21, 9, 20)       # d21 = x = beta * u
    asm.fcmp_d(21, 14)          # x <= 0.1 ?
    asm.b_cond("hi", "_ek_large")

    # Small-argument Taylor: K0 += u*phi1(x), K1 += u^2*phi2(x), K2 += u^3*phi3(x)
    asm.adr(11, "c_phi1_tbl")
    asm.ldr_d(1, 11, 0)
    for off in range(8, 72, 8):
        asm.ldr_d(2, 11, off)
        asm.fmsub_d(1, 21, 1, 2)
    asm.fmadd_d(16, 20, 1, 16)

    asm.adr(11, "c_phi2_tbl")
    asm.ldr_d(1, 11, 0)
    for off in range(8, 72, 8):
        asm.ldr_d(2, 11, off)
        asm.fmsub_d(1, 21, 1, 2)
    asm.fmul_d(22, 20, 20)      # d22 = u^2
    asm.fmadd_d(17, 22, 1, 17)

    asm.adr(11, "c_phi3_tbl")
    asm.ldr_d(1, 11, 0)
    for off in range(8, 72, 8):
        asm.ldr_d(2, 11, off)
        asm.fmsub_d(1, 21, 1, 2)
    asm.fmul_d(22, 22, 20)      # u^3
    asm.fmadd_d(18, 22, 1, 18)
    asm.b("_ek_next")

    asm.label("_ek_large")
    asm.fneg_d(0, 21)
    asm.stp_pre(10, 10, SP, -16)
    asm.bl("_scalar_exp")       # d0 = e = exp(-x)
    asm.ldp_post(10, 11, SP, 16)
    asm.fsub_d(1, 10, 0)        # d1 = om = 1 - e
    asm.fmadd_d(16, 1, 11, 16)  # K0 += om * inv_b
    asm.fmsub_d(2, 21, 0, 1)    # om - x * e
    asm.fmadd_d(17, 2, 12, 17)  # K1 += (om - x*e) * inv_b2
    asm.fmul_d(3, 15, 21)       # 2*x
    asm.fmadd_d(3, 21, 21, 3)   # 2*x + x^2
    asm.fmul_d(4, 15, 1)        # 2*om
    asm.fmsub_d(4, 3, 0, 4)     # 2*om - (2*x + x^2)*e
    asm.fmadd_d(18, 4, 13, 18)  # K2 += ... * inv_b3

    asm.label("_ek_next")
    asm.add_imm(10, 10, 1)
    asm.b("_ek_loop")

    asm.label("_ek_done")
    asm.fmov_d(0, 16)
    asm.fmov_d(1, 17)
    asm.fmov_d(2, 18)

    for idx, reg in enumerate(range(8, 24, 2)):
        asm.ldp_q(reg, reg + 1, SP, idx * 32)
    asm.add_imm(SP, SP, 256)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_pretouch_buf(asm: Arm64Asm) -> None:
    """Explicitly pre-touch every 16 KiB page of [x0 .. x0+x1) to avoid lazy page-fault timing skew.

    Input: x0 = ptr, x1 = byte_len. Clobbers x9, x10. Preserves x0, x1, x19..x28.
    """
    asm.label("_pretouch_buf")
    asm.cbz(1, "_pt_done")
    asm.movz(9, 0)
    asm.movz(10, 0)
    asm.label("_pt_loop")
    asm.cmp(9, 1)
    asm.b_cond("hs", "_pt_last")
    asm.strb_reg(10, 0, 9)
    asm.add_imm(9, 9, 4, shift12=True)  # + 0x4000 (16 KiB Apple Silicon page)
    asm.b("_pt_loop")
    asm.label("_pt_last")
    asm.sub_imm(9, 1, 1)
    asm.strb_reg(10, 0, 9)
    asm.label("_pt_done")
    asm.ret()


# ==============================================================================
# PART 2: FINITENESS GUARD, SPD 3x3 CHOLESKY, OBSERVED-INFO SEs, & HEAPSORT
# ==============================================================================


def _emit_check_finite_buf(asm: Arm64Asm) -> None:
    """Verify count doubles at [x0] are all finite (exponent != 0x7FF). Exits 8 on NaN/±Inf.

    Input: x0 = ptr, x1 = count. Clobbers x0, x1, x9, x10. Preserves x19..x28.
    """
    asm.label("_check_finite_buf")
    asm.mov_imm64(10, 0x7FF0000000000000)
    asm.label("_cf_loop")
    asm.cbz(1, "_cf_done")
    asm.ldr(9, 0, 0)
    asm.and_reg(9, 9, 10)
    asm.cmp(9, 10)
    asm.b_cond("ne", "_cf_ok")
    emit_exit(asm, EXIT_DOMAIN_ERR)
    asm.label("_cf_ok")
    asm.add_imm(0, 0, 8)
    asm.sub_imm(1, 1, 1)
    asm.b("_cf_loop")
    asm.label("_cf_done")
    asm.ret()


def _emit_is_buf_finite(asm: Arm64Asm) -> None:
    """Return x0 = 1 iff all `x1` doubles at `[x0]` are finite (exponent != 0x7FF), else x0 = 0.

    Clobbers x0, x1, x9, x10. Preserves x19..x28 and all FP/NEON registers.
    """
    asm.label("_is_buf_finite")
    asm.mov_imm64(10, 0x7FF0000000000000)
    asm.label("_ibf_loop")
    asm.cbz(1, "_ibf_yes")
    asm.ldr(9, 0, 0)
    asm.and_reg(9, 9, 10)
    asm.cmp(9, 10)
    asm.b_cond("eq", "_ibf_no")
    asm.add_imm(0, 0, 8)
    asm.sub_imm(1, 1, 1)
    asm.b("_ibf_loop")
    asm.label("_ibf_yes")
    asm.movz(0, 1)
    asm.ret()
    asm.label("_ibf_no")
    asm.movz(0, 0)
    asm.ret()


def _emit_solve_spd3(asm: Arm64Asm) -> None:
    """Solve 3x3 symmetric positive-definite system A*x = b via Cholesky (rejecting NaN/±Inf).

    Reads:  [WS + WS_MAT_A] = (a00, a01, a02, a11, a12, a22)
            [WS + WS_RHS_B] = (b0, b1, b2)
    Writes: [WS + WS_SOL_X] = (x0, x1, x2)
    Returns: x0 = 1 if SPD success and all solution entries finite, 0 otherwise.
    Clobbers d0..d15, x0, x9, x10. Preserves x19..x28.
    """
    asm.label("_solve_spd3")
    asm.ldr_d_lit(15, "s_spd_eps")
    # Load a00..a22 -> d0..d5
    asm.ldr_d(0, WS, WS_MAT_A + 0)   # a00
    asm.ldr_d(1, WS, WS_MAT_A + 8)   # a01
    asm.ldr_d(2, WS, WS_MAT_A + 16)  # a02
    asm.ldr_d(3, WS, WS_MAT_A + 24)  # a11
    asm.ldr_d(4, WS, WS_MAT_A + 32)  # a12
    asm.ldr_d(5, WS, WS_MAT_A + 40)  # a22

    # Note: ARM64 b.le branches if (<= OR unordered/NaN), so NaN pivots always fail!
    asm.fcmp_d(0, 15)
    asm.b_cond("le", "_spd3_fail")
    asm.fsqrt_d(6, 0)   # d6 = l00
    asm.fdiv_d(7, 1, 6)  # d7 = l10 = a01 / l00
    asm.fdiv_d(8, 2, 6)  # d8 = l20 = a02 / l00

    # d1 = a11 - l10^2
    asm.fmsub_d(9, 7, 7, 3)
    asm.fcmp_d(9, 15)
    asm.b_cond("le", "_spd3_fail")
    asm.fsqrt_d(9, 9)   # d9 = l11

    # l21 = (a12 - l20*l10) / l11
    asm.fmsub_d(10, 8, 7, 4)
    asm.fdiv_d(10, 10, 9)  # d10 = l21

    # d2 = a22 - l20^2 - l21^2
    asm.fmsub_d(11, 8, 8, 5)
    asm.fmsub_d(11, 10, 10, 11)
    asm.fcmp_d(11, 15)
    asm.b_cond("le", "_spd3_fail")
    asm.fsqrt_d(11, 11)  # d11 = l22

    # Forward solve L*y = b
    asm.ldr_d(12, WS, WS_RHS_B + 0)
    asm.ldr_d(13, WS, WS_RHS_B + 8)
    asm.ldr_d(14, WS, WS_RHS_B + 16)
    asm.fdiv_d(12, 12, 6)           # y0
    asm.fmsub_d(13, 7, 12, 13)
    asm.fdiv_d(13, 13, 9)           # y1
    asm.fmsub_d(14, 8, 12, 14)
    asm.fmsub_d(14, 10, 13, 14)
    asm.fdiv_d(14, 14, 11)          # y2

    # Backward solve L^T * x = y
    asm.fdiv_d(14, 14, 11)          # x2
    asm.fmsub_d(13, 10, 14, 13)
    asm.fdiv_d(13, 13, 9)           # x1
    asm.fmsub_d(12, 7, 13, 12)
    asm.fmsub_d(12, 8, 14, 12)
    asm.fdiv_d(12, 12, 6)           # x0

    # Verify all 3 solution entries are finite (exponent != 0x7FF)
    asm.mov_imm64(10, 0x7FF0000000000000)
    for dreg in (12, 13, 14):
        asm.fmov_x_d(9, dreg)
        asm.and_reg(9, 9, 10)
        asm.cmp(9, 10)
        asm.b_cond("eq", "_spd3_fail")

    asm.str_d(12, WS, WS_SOL_X + 0)
    asm.str_d(13, WS, WS_SOL_X + 8)
    asm.str_d(14, WS, WS_SOL_X + 16)
    asm.movz(0, 1)
    asm.ret()

    asm.label("_spd3_fail")
    asm.movz(0, 0)
    asm.ret()


def _emit_compute_obs_ses(asm: Arm64Asm) -> None:
    """Compute observed-information Hessian inverse SEs (se_mu, se_al, se_be, se_n) via delta method.

    Input:  d0 = alpha, d1 = beta, x0 = ptr to 6-double Hessian h[0..5]
    Writes: [WS + WS_SES_OUT + 0..24] = (se_mu, se_al, se_be, se_n)
    Preserves x19..x28, FP, LR.
    """
    asm.label("_compute_obs_ses")
    asm.stp_pre(FP, LR, SP, -16)
    asm.fmov_d(16, 0)  # d16 = alpha
    asm.fmov_d(17, 1)  # d17 = beta

    # Load I = -H into WS_MAT_A
    for j in range(6):
        asm.ldr_d(2, 0, j * 8)
        asm.fneg_d(2, 2)
        asm.str_d(2, WS, WS_MAT_A + j * 8)

    asm.ldr_d_lit(18, "s_zero")
    asm.ldr_d_lit(19, "s_one")

    # Solve I * c0 = e0, I * c1 = e1, I * c2 = e2
    for col, dst_off in ((0, WS_COV_C0), (1, WS_COV_C1), (2, WS_COV_C2)):
        for r in range(3):
            asm.str_d(19 if r == col else 18, WS, WS_RHS_B + r * 8)
        asm.bl("_solve_spd3")
        asm.cbz(0, "_ses_zero")
        for r in range(3):
            asm.ldr_d(2, WS, WS_SOL_X + r * 8)
            asm.str_d(2, WS, dst_off + r * 8)

    # se_mu = sqrt(max(0, c0[0])), se_al = sqrt(max(0, c1[1])), se_be = sqrt(max(0, c2[2]))
    asm.ldr_d_lit(18, "s_zero")
    asm.ldr_d(0, WS, WS_COV_C0 + 0)
    asm.fmax_d(0, 0, 18)
    asm.fsqrt_d(0, 0)
    asm.str_d(0, WS, WS_SES_OUT + 0)

    asm.ldr_d(1, WS, WS_COV_C1 + 8)
    asm.fmax_d(2, 1, 18)
    asm.fsqrt_d(2, 2)
    asm.str_d(2, WS, WS_SES_OUT + 8)

    asm.ldr_d(3, WS, WS_COV_C2 + 16)
    asm.fmax_d(4, 3, 18)
    asm.fsqrt_d(4, 4)
    asm.str_d(4, WS, WS_SES_OUT + 16)

    # Delta method: Var(alpha/beta) = (1/beta)^2 * c11 + 2*(1/beta)*(-alpha/beta^2)*c12 + (-alpha/beta^2)^2 * c22
    asm.ldr_d_lit(5, "s_one")
    asm.fdiv_d(5, 5, 17)         # g1 = 1 / beta
    asm.fmul_d(6, 5, 5)          # 1 / beta^2
    asm.fmul_d(6, 6, 16)
    asm.fneg_d(6, 6)             # g2 = -alpha / beta^2
    asm.ldr_d(7, WS, WS_COV_C1 + 16)  # c12
    asm.fmul_d(8, 5, 5)
    asm.fmul_d(8, 8, 1)          # g1^2 * c11
    asm.ldr_d_lit(9, "s_two")
    asm.fmul_d(9, 9, 5)
    asm.fmul_d(9, 9, 6)
    asm.fmadd_d(8, 9, 7, 8)      # + 2*g1*g2*c12
    asm.fmul_d(9, 6, 6)
    asm.fmadd_d(8, 9, 3, 8)      # + g2^2 * c22
    asm.fmax_d(8, 8, 18)
    asm.fsqrt_d(8, 8)
    asm.str_d(8, WS, WS_SES_OUT + 24)

    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label("_ses_zero")
    asm.ldr_d_lit(18, "s_zero")
    for j in range(4):
        asm.str_d(18, WS, WS_SES_OUT + j * 8)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_heapsort_f64(asm: Arm64Asm) -> None:
    """In-place iterative O(M log M) heapsort on float64 array `a[0..n-1]`.

    Input: x0 = ptr, x1 = n. Clobbers x9..x15, d0..d2. Preserves x19..x28.
    """
    asm.label("_heapsort_f64")
    asm.cmp_imm(1, 2)
    asm.b_cond("lo", "_hs_ret")

    # Phase 1: build max-heap (start = n // 2 down to 1)
    asm.lsr_imm(9, 1, 1)  # x9 = start
    asm.label("_hs_build_loop")
    asm.cbz(9, "_hs_sort_init")
    asm.sub_imm(10, 9, 1)  # x10 = root = start - 1
    asm.label("_hs_sift1")
    asm.lsl_imm(11, 10, 1)
    asm.add_imm(11, 11, 1)  # child = 2*root + 1
    asm.cmp(11, 1)
    asm.b_cond("hs", "_hs_build_next")
    asm.add_imm(12, 11, 1)  # child + 1
    asm.cmp(12, 1)
    asm.b_cond("hs", "_hs_s1_noc")
    asm.ldr_d_reg_lsl3(0, 0, 11)
    asm.ldr_d_reg_lsl3(1, 0, 12)
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_hs_s1_noc")
    asm.mov(11, 12)
    asm.label("_hs_s1_noc")
    asm.ldr_d_reg_lsl3(0, 0, 10)
    asm.ldr_d_reg_lsl3(1, 0, 11)
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_hs_build_next")
    asm.str_d_reg_lsl3(1, 0, 10)
    asm.str_d_reg_lsl3(0, 0, 11)
    asm.mov(10, 11)
    asm.b("_hs_sift1")
    asm.label("_hs_build_next")
    asm.sub_imm(9, 9, 1)
    asm.b("_hs_build_loop")

    # Phase 2: extract max (end = n - 1 down to 1)
    asm.label("_hs_sort_init")
    asm.sub_imm(9, 1, 1)  # x9 = end
    asm.label("_hs_sort_loop")
    asm.cbz(9, "_hs_ret")
    asm.ldr_d(0, 0, 0)
    asm.ldr_d_reg_lsl3(1, 0, 9)
    asm.str_d(1, 0, 0)
    asm.str_d_reg_lsl3(0, 0, 9)

    asm.movz(10, 0)  # root = 0
    asm.label("_hs_sift2")
    asm.lsl_imm(11, 10, 1)
    asm.add_imm(11, 11, 1)
    asm.cmp(11, 9)
    asm.b_cond("hs", "_hs_sort_next")
    asm.add_imm(12, 11, 1)
    asm.cmp(12, 9)
    asm.b_cond("hs", "_hs_s2_noc")
    asm.ldr_d_reg_lsl3(0, 0, 11)
    asm.ldr_d_reg_lsl3(1, 0, 12)
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_hs_s2_noc")
    asm.mov(11, 12)
    asm.label("_hs_s2_noc")
    asm.ldr_d_reg_lsl3(0, 0, 10)
    asm.ldr_d_reg_lsl3(1, 0, 11)
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_hs_sort_next")
    asm.str_d_reg_lsl3(1, 0, 10)
    asm.str_d_reg_lsl3(0, 0, 11)
    asm.mov(10, 11)
    asm.b("_hs_sift2")
    asm.label("_hs_sort_next")
    asm.sub_imm(9, 9, 1)
    asm.b("_hs_sort_loop")

    asm.label("_hs_ret")
    asm.ret()


# ==============================================================================
# PART 3: 2-WIDE NEON O(N) OGATA EVALUATORS (LL+GRAD AND LL+GRAD+3x3 HESSIAN)
# ==============================================================================


def _emit_refine_k012_pair(
    asm: Arm64Asm,
    prefix: str,
    vbe_off: int,
    k0_off: int,
    k1_off: int,
    k2_off: int | None,
    nms0_ws_off: int,
) -> None:
    """Refine (K0, K1[, K2]) for lanes 0 and 1 if beta*(T - t[0]) <= 0.1 or (N - S0) < 0.1*N.

    Clobbers x0..x3, x9..x11, v0..v7. Preserves v8..v31 and x19..x28.
    """
    for lane in (0, 1):
        lbl_call = f"{prefix}_ref_call_{lane}"
        lbl_skip = f"{prefix}_ref_skip_{lane}"
        asm.ldr(10, WS, WS_T_PTR)
        asm.ldr_d(0, WS, WS_T_WIN)
        asm.ldr_d(1, 10, 0)         # t[0]
        asm.fsub_d(0, 0, 1)         # u_max = T - t[0]
        asm.ldr_d(1, WS, vbe_off + lane * 8)
        asm.fmul_d(2, 1, 0)         # x_max = beta * u_max
        asm.ldr_d_lit(3, "s_tenth")
        asm.fcmp_d(2, 3)
        asm.b_cond("ls", lbl_call)  # ordered <= 0.1 -> refine!

        asm.ldr_d(4, WS, nms0_ws_off + lane * 8)  # N - S0
        asm.ldr(11, WS, WS_N_EV)
        asm.ucvtf_d_x(5, 11)
        asm.fmul_d(5, 5, 3)         # 0.1 * N
        asm.fcmp_d(4, 5)
        asm.b_cond("pl", lbl_skip)  # >= 0.1*N (or NaN) -> keep fast value

        asm.label(lbl_call)
        asm.ldr(0, WS, WS_T_PTR)
        asm.ldr(1, WS, WS_N_EV)
        asm.movz(2, 0)
        asm.movz(3, 0)
        asm.ldr_d(0, WS, WS_T_WIN)
        asm.ldr_d(1, WS, vbe_off + lane * 8)
        asm.bl("_exact_comp_k012")
        asm.str_d(0, WS, k0_off + lane * 8)
        asm.str_d(1, WS, k1_off + lane * 8)
        if k2_off is not None:
            asm.str_d(2, WS, k2_off + lane * 8)
        asm.label(lbl_skip)


def _emit_univ_eval_grad_2d(asm: Arm64Asm) -> None:
    """Zero-spill 2-wide NEON O(N) Ogata LL + exact 3-element gradient evaluator (Mode 0 tail).

    Reads:  [WS+WS_VMU], [WS+WS_VAL], [WS+WS_VBE], [WS+WS_T_PTR], [WS+WS_N_EV], [WS+WS_T_WIN]
    Writes: [WS+WS_VLL], [WS+WS_VG0..WS_VG2]
    Preserves x19..x28, FP, LR. All hot accumulators stay in v8..v19 (zero loop spills!).
    """
    asm.label("_univ_eval_grad_2d")
    asm.stp_pre(FP, LR, SP, -16)

    asm.ldr_q(8, WS, WS_VMU)   # v8 = mu
    asm.ldr_q(9, WS, WS_VAL)   # v9 = alpha
    asm.ldr_q(10, WS, WS_VBE)
    asm.fneg_2d(10, 10)        # v10 = -beta
    asm.ldr_q_lit(11, "v_one")  # v11 = 1.0

    # Zero state & accumulators: v12=A, v13=B, v14=ll, v15=sw, v16=sAw, v17=sBw
    for r in (12, 13, 14, 15, 16, 17):
        asm.eor_v16b(r, r, r)

    asm.ldr(10, WS, WS_T_PTR)  # x10 = t_ptr
    asm.ldr(11, WS, WS_N_EV)   # x11 = N

    # i = 0 (A = 0, B = 0, lam = mu):
    _vmov(asm, 0, 8)
    asm.bl("_neon_log_2d")
    _vmov(asm, 14, 0)          # ll = ln(mu)
    asm.fdiv_2d(15, 11, 8)     # sw = 1.0 / mu
    _vmov(asm, 12, 11)         # A = 1.0

    asm.ldr_d(19, 10, 0)       # d19 = t_prev = t[0]
    asm.add_imm(10, 10, 8)
    asm.sub_imm(11, 11, 1)     # rem = N - 1

    asm.label("_ug_loop")
    asm.cbz(11, "_ug_end_win")
    asm.ldr_d_post(0, 10, 8)   # d0 = t[i]
    asm.fsub_d(1, 0, 19)       # d1 = dt = t[i] - t_prev
    asm.fmov_d(19, 0)          # t_prev = t[i]
    asm.dup_2d_elem0(18, 1)    # v18 = vdt

    asm.fmul_2d(0, 10, 18)     # -beta * dt
    asm.bl("_neon_exp_2d")     # v0 = E

    asm.fmul_2d(12, 0, 12)     # A = E * A
    asm.fmul_2d(13, 0, 13)     # E * B
    asm.fmls_2d(13, 18, 12)    # B = E * B - dt * A

    _vmov(asm, 0, 8)
    asm.fmla_2d(0, 9, 12)      # v0 = lam = mu + alpha * A
    asm.fdiv_2d(18, 11, 0)     # v18 = w = 1.0 / lam
    asm.bl("_neon_log_2d")     # v0 = ln(lam)

    asm.fadd_2d(14, 14, 0)     # ll += ln(lam)
    asm.fadd_2d(15, 15, 18)    # sw += w
    asm.fmla_2d(16, 12, 18)    # sAw += A * w
    asm.fmla_2d(17, 13, 18)    # sBw += B * w
    asm.fadd_2d(12, 12, 11)    # A += 1.0

    asm.sub_imm(11, 11, 1)
    asm.b("_ug_loop")

    # End-of-window compensator: dt_T = T - t[N-1]
    asm.label("_ug_end_win")
    asm.ldr_d(0, WS, WS_T_WIN)
    asm.fsub_d(1, 0, 19)       # dt_T
    asm.dup_2d_elem0(18, 1)    # v18 = vdtT
    asm.fmul_2d(0, 10, 18)     # -beta * dt_T
    asm.bl("_neon_exp_2d")     # v0 = E_T

    asm.fmul_2d(12, 0, 12)     # S0 = E_T * A
    asm.fmul_2d(13, 0, 13)     # E_T * B
    asm.fmls_2d(13, 18, 12)    # S1 = E_T * B - dt_T * S0

    asm.ldr(10, WS, WS_N_EV)
    asm.ucvtf_d_x(2, 10)
    asm.dup_2d_elem0(2, 2)     # v2 = (double)N
    asm.fsub_2d(2, 2, 12)      # v2 = N - S0
    asm.str_q(2, WS, WS_K2_2D)  # save N - S0 for small-arg check

    asm.ldr_q(3, WS, WS_VBE)   # beta
    asm.fdiv_2d(3, 11, 3)      # v3 = inv_b = 1 / beta
    asm.fmul_2d(4, 2, 3)       # K0 = (N - S0) * inv_b
    asm.str_q(4, WS, WS_K0_2D)
    asm.fmul_2d(5, 4, 3)       # (N - S0) * inv_b^2
    asm.fmla_2d(5, 13, 3)      # K1 = (N - S0)*inv_b^2 + S1*inv_b
    asm.str_q(5, WS, WS_K1_2D)

    _emit_refine_k012_pair(asm, "_ug2", WS_VBE, WS_K0_2D, WS_K1_2D, None, WS_K2_2D)

    asm.ldr_d(0, WS, WS_T_WIN)
    asm.dup_2d_elem0(1, 0)     # v1 = T
    asm.ldr_q(4, WS, WS_K0_2D)  # K0
    asm.ldr_q(5, WS, WS_K1_2D)  # K1

    # ll = ll - mu*T - alpha*K0
    asm.fmls_2d(14, 8, 1)
    asm.fmls_2d(14, 9, 4)
    asm.str_q(14, WS, WS_VLL)

    # d_mu = sw - T
    asm.fsub_2d(6, 15, 1)
    asm.str_q(6, WS, WS_VG0)

    # d_alpha = sAw - K0
    asm.fsub_2d(16, 16, 4)
    asm.str_q(16, WS, WS_VG1)

    # d_beta = alpha * (sBw + K1)
    asm.fadd_2d(6, 17, 5)
    asm.fmul_2d(6, 9, 6)
    asm.str_q(6, WS, WS_VG2)

    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_univ_eval_full_2d(asm: Arm64Asm) -> None:
    """Zero-spill, zero-call inlined 2-wide NEON O(N) Ogata LL + 3-Grad + 3x3 Hessian (Mode 1).

    Reads:  [WS+WS_VMU], [WS+WS_VAL], [WS+WS_VBE], [WS+WS_T_PTR], [WS+WS_N_EV], [WS+WS_T_WIN]
    Writes: [WS+WS_VLL], [WS+WS_VG0..WS_VG2], [WS+WS_VH0..WS_VH5]
    Uses v8..v31 completely register-resident across the entire N-event loop (ZERO loop spills,
    ZERO per-event function calls!).
    """
    asm.label("_univ_eval_full_2d")
    asm.stp_pre(FP, LR, SP, -16)

    # Params & constants in v8..v12
    asm.ldr_q(8, WS, WS_VMU)   # v8  = mu
    asm.ldr_q(9, WS, WS_VAL)   # v9  = alpha
    asm.ldr_q(10, WS, WS_VBE)
    asm.fneg_2d(10, 10)        # v10 = -beta
    asm.ldr_q_lit(11, "v_one")  # v11 = 1.0
    asm.ldr_q_lit(12, "v_two")  # v12 = 2.0

    # Zero state & accumulators: v13=A, v14=B, v15=C, v16=ll, v17=sw, v18=sAw, v19=sBw,
    # v20=sCw, v21=sw2, v22=sAw2, v23=sA2w2, v24=sBw2, v25=sABw2, v26=sB2w2
    for r in range(13, 27):
        asm.eor_v16b(r, r, r)

    asm.ldr(10, WS, WS_T_PTR)
    asm.ldr(11, WS, WS_N_EV)
    asm.adr(12, "c_exp_tbl")
    asm.adr(13, "c_log_tbl")

    # i = 0: A=B=C=0, lam=mu
    _vmov(asm, 0, 8)
    asm.bl("_neon_log_2d")
    _vmov(asm, 16, 0)          # ll = ln(mu)
    asm.fdiv_2d(17, 11, 8)     # sw = 1/mu
    asm.fmul_2d(21, 17, 17)    # sw2 = 1/mu^2
    _vmov(asm, 13, 11)         # A = 1.0

    asm.ldr_d(31, 10, 0)       # d31 = t_prev = t[0]
    asm.add_imm(10, 10, 8)
    asm.sub_imm(11, 11, 1)

    asm.label("_uf_loop")
    asm.cbz(11, "_uf_end_win")
    asm.ldr_d_post(0, 10, 8)
    asm.fsub_d(1, 0, 31)       # dt
    asm.fmov_d(31, 0)          # t_prev = t[i]
    asm.dup_2d_elem0(27, 1)    # v27 = vdt

    asm.fmul_2d(0, 10, 27)     # -beta * dt
    _emit_inline_exp_2d_body(asm, tbl_reg=12)  # v0 = E (inlined, zero call overhead)

    asm.fmul_2d(29, 0, 14)     # v29 = B_dec = E * B
    asm.fmul_2d(13, 0, 13)     # A = E * A
    _vmov(asm, 14, 29)
    asm.fmls_2d(14, 27, 13)    # B = B_dec - dt * A
    # C = E * C - 2*dt*B_dec + dt^2 * A
    asm.fmul_2d(15, 0, 15)
    asm.fmul_2d(28, 12, 27)    # 2*dt
    asm.fmls_2d(15, 28, 29)    # E*C - 2*dt*B_dec
    asm.fmul_2d(28, 27, 27)    # dt^2
    asm.fmla_2d(15, 28, 13)    # + dt^2 * A

    _vmov(asm, 0, 8)
    asm.fmla_2d(0, 9, 13)      # v0 = lam = mu + alpha * A
    asm.fdiv_2d(28, 11, 0)     # v28 = w = 1 / lam
    _emit_inline_log_2d_body(asm, tbl_reg=13)  # v0 = ln(lam) (inlined, full IEEE-754 guards)

    asm.fadd_2d(16, 16, 0)     # ll += ln(lam)
    asm.fadd_2d(17, 17, 28)    # sw += w
    asm.fmla_2d(18, 13, 28)    # sAw += A * w
    asm.fmla_2d(19, 14, 28)    # sBw += B * w
    asm.fmla_2d(20, 15, 28)    # sCw += C * w

    asm.fmul_2d(30, 28, 28)    # v30 = w2
    asm.fadd_2d(21, 21, 30)    # sw2 += w2
    asm.fmla_2d(22, 13, 30)    # sAw2 += A * w2
    asm.fmul_2d(29, 13, 13)
    asm.fmla_2d(23, 29, 30)    # sA2w2 += A^2 * w2
    asm.fmla_2d(24, 14, 30)    # sBw2 += B * w2
    asm.fmul_2d(29, 13, 14)
    asm.fmla_2d(25, 29, 30)    # sABw2 += A*B * w2
    asm.fmul_2d(29, 14, 14)
    asm.fmla_2d(26, 29, 30)    # sB2w2 += B^2 * w2

    asm.fadd_2d(13, 13, 11)    # A += 1.0
    asm.sub_imm(11, 11, 1)
    asm.b("_uf_loop")

    asm.label("_uf_end_win")
    asm.ldr_d(0, WS, WS_T_WIN)
    asm.fsub_d(1, 0, 31)       # dt_T
    asm.dup_2d_elem0(27, 1)    # v27 = dt_T
    asm.fmul_2d(0, 10, 27)
    asm.bl("_neon_exp_2d")     # v0 = E_T

    asm.fmul_2d(29, 0, 14)     # B_dec_T = E_T * B
    asm.fmul_2d(13, 0, 13)     # S0 = E_T * A
    _vmov(asm, 14, 29)
    asm.fmls_2d(14, 27, 13)    # S1 = B_dec_T - dt_T * S0
    asm.fmul_2d(15, 0, 15)
    asm.fmul_2d(28, 12, 27)
    asm.fmls_2d(15, 28, 29)
    asm.fmul_2d(28, 27, 27)
    asm.fmla_2d(15, 28, 13)    # S2

    asm.ldr(10, WS, WS_N_EV)
    asm.ucvtf_d_x(2, 10)
    asm.dup_2d_elem0(2, 2)     # N
    asm.fsub_2d(2, 2, 13)      # v2 = N - S0
    asm.str_q(2, WS, WS_K0_2D_B)  # temp save N - S0

    asm.ldr_q(3, WS, WS_VBE)
    asm.fdiv_2d(3, 11, 3)      # v3 = inv_b
    asm.fmul_2d(4, 3, 3)       # v4 = inv_b2
    asm.fmul_2d(5, 4, 3)       # v5 = inv_b3

    # Fast K0 = (N-S0)*inv_b, K1 = (N-S0)*inv_b2 + S1*inv_b, K2 = 2*(N-S0)*inv_b3 + 2*S1*inv_b2 - S2*inv_b
    asm.fmul_2d(6, 2, 3)
    asm.str_q(6, WS, WS_K0_2D)
    asm.fmul_2d(6, 2, 4)
    asm.fmla_2d(6, 14, 3)
    asm.str_q(6, WS, WS_K1_2D)
    asm.fmul_2d(6, 12, 5)      # 2*inv_b3
    asm.fmul_2d(6, 6, 2)       # 2*(N-S0)*inv_b3
    asm.fmul_2d(7, 12, 4)      # 2*inv_b2
    asm.fmla_2d(6, 7, 14)      # + 2*S1*inv_b2
    asm.fmls_2d(6, 15, 3)      # - S2*inv_b
    asm.str_q(6, WS, WS_K2_2D)

    _emit_refine_k012_pair(asm, "_uf2", WS_VBE, WS_K0_2D, WS_K1_2D, WS_K2_2D, WS_K0_2D_B)

    asm.ldr_d(0, WS, WS_T_WIN)
    asm.dup_2d_elem0(1, 0)     # v1 = T
    asm.ldr_q(4, WS, WS_K0_2D)
    asm.ldr_q(5, WS, WS_K1_2D)
    asm.ldr_q(6, WS, WS_K2_2D)

    # ll = ll - mu*T - alpha*K0
    asm.fmls_2d(16, 8, 1)
    asm.fmls_2d(16, 9, 4)
    asm.str_q(16, WS, WS_VLL)

    # g0, g1, g2
    asm.fsub_2d(7, 17, 1)
    asm.str_q(7, WS, WS_VG0)

    asm.fsub_2d(7, 18, 4)
    asm.str_q(7, WS, WS_VG1)

    asm.fadd_2d(7, 19, 5)
    asm.fmul_2d(7, 9, 7)
    asm.str_q(7, WS, WS_VG2)

    # h0 = -sw2, h1 = -sAw2, h2 = -alpha*sBw2, h3 = -sA2w2
    asm.fneg_2d(7, 21)
    asm.str_q(7, WS, WS_VH0)
    asm.fneg_2d(7, 22)
    asm.str_q(7, WS, WS_VH1)
    asm.fmul_2d(7, 9, 24)
    asm.fneg_2d(7, 7)
    asm.str_q(7, WS, WS_VH2)
    asm.fneg_2d(7, 23)
    asm.str_q(7, WS, WS_VH3)

    # h4 = sBw - alpha*sABw2 + K1
    _vmov(asm, 7, 19)
    asm.fmls_2d(7, 9, 25)
    asm.fadd_2d(7, 7, 5)
    asm.str_q(7, WS, WS_VH4)

    # h5 = alpha*sCw - alpha^2*sB2w2 - alpha*K2
    asm.fmul_2d(7, 9, 20)
    asm.fmul_2d(28, 9, 9)
    asm.fmls_2d(7, 28, 26)
    asm.fmls_2d(7, 9, 6)
    asm.str_q(7, WS, WS_VH5)

    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


# ==============================================================================
# PART 4: MODE 0 (BATCHED GRID), MODE 1 (MULTI-START 2-WIDE NEON MLE),
#         MODE 2 (COMPENSATOR + HEAPSORT KS), MODE 3 (BIVARIATE 2x2), MODE 4 (MATH)
# ==============================================================================


def _emit_univ_eval_grad_4d(asm: Arm64Asm) -> None:
    """Zero-call, 4-wide (2x 128-bit NEON .2d interleaved) O(N) Ogata LL + exact gradient kernel.

    Evaluates 4 parameter sets simultaneously (pair A in WS_VMU..VBE, pair B in WS_VMU_B..VBE_B)
    per single streaming pass over t[0..N-1], using 2-way even/odd Estrin-Horner pipelines for
    both exp and ln, explicit IEEE-754 +Inf/NaN overflow guards, and cancellation-free small-arg
    compensator refinement.
    """
    asm.label("_univ_eval_grad_4d")
    asm.stp_pre(FP, LR, SP, -16)

    asm.ldr_q(8, WS, WS_VMU)
    asm.ldr_q(9, WS, WS_VMU_B)
    asm.ldr_q(10, WS, WS_VAL)
    asm.ldr_q(11, WS, WS_VAL_B)
    asm.ldr_q(12, WS, WS_VBE)
    asm.fneg_2d(12, 12)
    asm.ldr_q(13, WS, WS_VBE_B)
    asm.fneg_2d(13, 13)
    asm.ldr_q_lit(26, "v_one")

    # Zero state & accumulators: v14/v15=A, v16/v17=B, v18/v19=ll, v20/v21=sw, v22/v23=sAw, v24/v25=sBw
    for r in range(14, 26):
        asm.eor_v16b(r, r, r)

    # i = 0: ll = ln(mu), sw = 1/mu, A = 1.0
    _vmov(asm, 0, 8)
    asm.bl("_neon_log_2d")
    _vmov(asm, 18, 0)
    _vmov(asm, 0, 9)
    asm.bl("_neon_log_2d")
    _vmov(asm, 19, 0)
    asm.fdiv_2d(20, 26, 8)
    asm.fdiv_2d(21, 26, 9)
    _vmov(asm, 14, 26)
    _vmov(asm, 15, 26)

    asm.ldr(10, WS, WS_T_PTR)
    asm.ldr(11, WS, WS_N_EV)
    asm.ldr_d(0, 10, 0)
    asm.fmov_x_d(14, 0)              # x14 = t_prev bits (zero memory spills in hot loop!)
    asm.add_imm(10, 10, 8)
    asm.sub_imm(11, 11, 1)

    asm.adr(12, "c_exp_tbl")
    asm.adr(13, "c_log_tbl")

    asm.label("_ug4_loop")
    asm.cbz(11, "_ug4_end_win")

    asm.ldr_d_post(0, 10, 8)         # t[i]
    asm.fmov_d_x(1, 14)              # t_prev
    asm.fmov_x_d(14, 0)              # t_prev = t[i]
    asm.fsub_d(1, 0, 1)              # dt
    asm.dup_2d_elem0(27, 1)          # v27 = vdt

    # --- Inlined 4-wide exp(-beA*dt) in v0 & exp(-beB*dt) in v1 (2-way even/odd Horner!) ---
    asm.fmul_2d(0, 12, 27)           # xA <= 0
    asm.fmul_2d(1, 13, 27)           # xB <= 0
    asm.ldr_q(2, 12, 0)              # -746.0
    asm.fcmgt_2d(28, 2, 0)           # underA
    asm.fcmgt_2d(29, 2, 1)           # underB
    asm.fmax_2d(0, 0, 2)
    asm.fmax_2d(1, 1, 2)

    asm.ldr_q(2, 12, 32)             # INV_LN2
    asm.fmul_2d(3, 0, 2)
    asm.fmul_2d(4, 1, 2)
    asm.frintn_2d(3, 3)              # kfA
    asm.frintn_2d(4, 4)              # kfB
    asm.fcvtns_2d(30, 3)             # kiA
    asm.fcvtns_2d(31, 4)             # kiB
    asm.ldp_q(5, 6, 12, 48)          # LN2_HI (v5), LN2_LO (v6)
    asm.fmls_2d(0, 3, 5)
    asm.fmls_2d(1, 4, 5)
    asm.fmls_2d(0, 3, 6)             # rA
    asm.fmls_2d(1, 4, 6)             # rB

    # 2-way even/odd Horner across pair A (v2=poA, v4=peA, v6=rA^2) & pair B (v3=poB, v5=peB, v7=rB^2)
    asm.fmul_2d(6, 0, 0)             # rA^2
    asm.fmul_2d(7, 1, 1)             # rB^2
    asm.ldp_q(2, 4, 12, 112)         # v2 = 1/13! (poA), v4 = 1/12! (peA)
    _vmov(asm, 3, 2)                 # poB
    _vmov(asm, 5, 4)                 # peB
    for off_o, off_e in ((144, 160), (176, 192), (208, 224), (240, 256), (272, 288), (304, 320)):
        asm.ldr_q(26, 12, off_o)
        asm.fmla_2d(26, 2, 6)
        _vmov(asm, 2, 26)
        asm.ldr_q(26, 12, off_o)
        asm.fmla_2d(26, 3, 7)
        _vmov(asm, 3, 26)
        asm.ldr_q(26, 12, off_e)
        asm.fmla_2d(26, 4, 6)
        _vmov(asm, 4, 26)
        asm.ldr_q(26, 12, off_e)
        asm.fmla_2d(26, 5, 7)
        _vmov(asm, 5, 26)
    asm.fmla_2d(4, 2, 0)             # pA = peA + poA * rA
    asm.fmla_2d(5, 3, 1)             # pB = peB + poB * rB

    # Split-k scaling for pair A (v30) & pair B (v31)
    asm.ldr_q(6, 12, 80)             # 1023
    asm.sshr_2d(2, 30, 1)
    asm.sshr_2d(3, 31, 1)
    asm.sub_2d(0, 30, 2)
    asm.sub_2d(1, 31, 3)
    asm.add_2d(2, 2, 6)
    asm.add_2d(3, 3, 6)
    asm.add_2d(0, 0, 6)
    asm.add_2d(1, 1, 6)
    asm.shl_2d(2, 2, 52)
    asm.shl_2d(3, 3, 52)
    asm.shl_2d(0, 0, 52)
    asm.shl_2d(1, 1, 52)
    asm.fmul_2d(4, 4, 2)
    asm.fmul_2d(5, 5, 3)
    asm.fmul_2d(0, 4, 0)
    asm.fmul_2d(1, 5, 1)
    asm.eor_v16b(4, 4, 4)
    asm.bsl_v16b(28, 4, 0)           # v28 = E_A
    asm.bsl_v16b(29, 4, 1)           # v29 = E_B
    asm.ldr_q(26, 13, 16)            # restore v26 = 1.0

    # Update state A & B for both pairs
    asm.fmul_2d(14, 28, 14)          # A_A *= E_A
    asm.fmul_2d(15, 29, 15)          # A_B *= E_B
    asm.fmul_2d(16, 28, 16)
    asm.fmul_2d(17, 29, 17)
    asm.fmls_2d(16, 27, 14)          # B_A = E_A*B_A - dt*A_A
    asm.fmls_2d(17, 27, 15)          # B_B = E_B*B_B - dt*A_B

    # lam = mu + alpha * A; w = 1 / lam -> v28 (wA), v29 (wB)
    _vmov(asm, 0, 8)
    _vmov(asm, 1, 9)
    asm.fmla_2d(0, 10, 14)           # v0 = lamA
    asm.fmla_2d(1, 11, 15)           # v1 = lamB
    asm.fdiv_2d(28, 26, 0)           # v28 = wA
    asm.fdiv_2d(29, 26, 1)           # v29 = wB

    # STRICT IEEE-754 +Inf/NaN OVERFLOW GUARD:
    # (lam - lam) is +0.0 for every finite double, and qNaN for +Inf/-Inf/NaN!
    # Adding it to llA/llB is an exact identity on finite intensities and permanently
    # poisons llA/llB with NaN on overflow, triggering deterministic EXIT_DOMAIN_ERR (8).
    asm.fsub_2d(27, 0, 0)
    asm.fadd_2d(18, 18, 27)
    asm.fsub_2d(27, 1, 1)
    asm.fadd_2d(19, 19, 27)

    # Accumulate gradient sums & A += 1 while lamA/lamB sit in v0/v1
    asm.fadd_2d(20, 20, 28)
    asm.fadd_2d(21, 21, 29)
    asm.fmla_2d(22, 14, 28)
    asm.fmla_2d(23, 15, 29)
    asm.fmla_2d(24, 16, 28)
    asm.fmla_2d(25, 17, 29)
    asm.fadd_2d(14, 14, 26)
    asm.fadd_2d(15, 15, 26)

    # --- Inlined 4-wide ln(lamA) in v0 & ln(lamB) in v1 (2-way even/odd Horner + split LN2) ---
    asm.ldp_q(2, 3, 13, 64)          # v2 = DBL_MIN, v3 = 2^54
    asm.fcmgt_2d(28, 2, 0)           # is_subA
    asm.fcmgt_2d(29, 2, 1)           # is_subB
    asm.fmul_2d(4, 0, 3)
    asm.fmul_2d(5, 1, 3)
    _vmov(asm, 6, 28)
    _vmov(asm, 7, 29)
    asm.bsl_v16b(6, 4, 0)            # xnormA
    asm.bsl_v16b(7, 5, 1)            # xnormB
    asm.ldr_q(3, 13, 96)             # 54.0
    asm.eor_v16b(4, 4, 4)
    asm.bsl_v16b(28, 3, 4)           # e_biasA
    asm.bsl_v16b(29, 3, 4)           # e_biasB

    asm.ldr_q(2, 13, 0)              # sqrt(1/2) bits
    asm.sub_2d(30, 6, 2)
    asm.sub_2d(31, 7, 2)
    asm.sshr_2d(30, 30, 52)          # eA
    asm.sshr_2d(31, 31, 52)          # eB
    asm.shl_2d(4, 30, 52)
    asm.shl_2d(5, 31, 52)
    asm.sub_2d(6, 6, 4)              # mA
    asm.sub_2d(7, 7, 5)              # mB
    asm.scvtf_2d(30, 30)
    asm.scvtf_2d(31, 31)
    asm.fsub_2d(30, 30, 28)          # efA
    asm.fsub_2d(31, 31, 29)          # efB

    asm.fsub_2d(0, 6, 26)
    asm.fsub_2d(1, 7, 26)
    asm.fadd_2d(2, 6, 26)
    asm.fadd_2d(3, 7, 26)
    asm.fdiv_2d(0, 0, 2)             # zA
    asm.fdiv_2d(1, 1, 3)             # zB
    asm.fmul_2d(28, 0, 0)            # sA = zA^2
    asm.fmul_2d(29, 1, 1)            # sB = zB^2
    asm.fmul_2d(6, 28, 28)           # sA^2
    asm.fmul_2d(7, 29, 29)           # sB^2

    # 2-way even/odd Horner: po = 2/19..2/3 (odd powers of s), pe = 2/17..2/1 (even powers of s)
    asm.ldp_q(2, 4, 13, 160)         # v2 = 2/19 (poA), v4 = 2/17 (peA)
    _vmov(asm, 3, 2)                 # poB
    _vmov(asm, 5, 4)                 # peB
    for off_o, off_e in ((192, 208), (224, 240), (256, 272), (288, 304)):
        asm.ldr_q(27, 13, off_o)
        asm.fmla_2d(27, 2, 6)
        _vmov(asm, 2, 27)
        asm.ldr_q(27, 13, off_o)
        asm.fmla_2d(27, 3, 7)
        _vmov(asm, 3, 27)
        asm.ldr_q(27, 13, off_e)
        asm.fmla_2d(27, 4, 6)
        _vmov(asm, 4, 27)
        asm.ldr_q(27, 13, off_e)
        asm.fmla_2d(27, 5, 7)
        _vmov(asm, 5, 27)
    asm.fmla_2d(4, 2, 28)            # pA = peA + poA * sA
    asm.fmla_2d(5, 3, 29)            # pB = peB + poB * sB

    asm.ldp_q(3, 2, 13, 32)          # v3 = LN2_HI, v2 = LN2_LO
    asm.fmul_2d(6, 30, 2)
    asm.fmul_2d(7, 31, 2)
    asm.fmla_2d(6, 4, 0)
    asm.fmla_2d(7, 5, 1)
    asm.fmla_2d(6, 30, 3)            # ln(lamA)
    asm.fmla_2d(7, 31, 3)            # ln(lamB)

    asm.fadd_2d(18, 18, 6)           # llA += ln(lamA)
    asm.fadd_2d(19, 19, 7)           # llB += ln(lamB)

    asm.sub_imm(11, 11, 1)
    asm.b("_ug4_loop")

    # End-of-window compensator for pair A & pair B
    asm.label("_ug4_end_win")
    asm.ldr_d(0, WS, WS_T_WIN)
    asm.fmov_d_x(1, 14)              # t[N-1]
    asm.fsub_d(1, 0, 1)
    asm.dup_2d_elem0(27, 1)          # v27 = dt_T

    asm.fmul_2d(0, 12, 27)
    asm.bl("_neon_exp_2d")           # E_TA
    asm.fmul_2d(14, 0, 14)           # S0_A
    asm.fmul_2d(16, 0, 16)
    asm.fmls_2d(16, 27, 14)          # S1_A

    asm.fmul_2d(0, 13, 27)
    asm.bl("_neon_exp_2d")           # E_TB
    asm.fmul_2d(15, 0, 15)           # S0_B
    asm.fmul_2d(17, 0, 17)
    asm.fmls_2d(17, 27, 15)          # S1_B

    asm.ldr(10, WS, WS_N_EV)
    asm.ucvtf_d_x(2, 10)
    asm.dup_2d_elem0(2, 2)           # v2 = N

    for (
        tag, mu_r, al_r, s0_r, s1_r, ll_r, sw_r, saw_r, sbw_r,
        vbe_off, k0_off, k1_off, vll_off, g0_off, g1_off, g2_off,
    ) in (
        ("_ug4a", 8, 10, 14, 16, 18, 20, 22, 24, WS_VBE, WS_K0_2D, WS_K1_2D, WS_VLL, WS_VG0, WS_VG1, WS_VG2),
        ("_ug4b", 9, 11, 15, 17, 19, 21, 23, 25, WS_VBE_B, WS_K0_2D_B, WS_K1_2D_B, WS_VLL_B, WS_VG0_B, WS_VG1_B, WS_VG2_B),
    ):
        asm.ldr(10, WS, WS_N_EV)
        asm.ucvtf_d_x(2, 10)
        asm.dup_2d_elem0(2, 2)       # v2 = N
        asm.fsub_2d(3, 2, s0_r)      # N - S0
        asm.str_q(3, WS, WS_K2_2D)   # temp N - S0 for small-arg check
        asm.ldr_q(4, WS, vbe_off)
        asm.fdiv_2d(4, 26, 4)        # inv_b
        asm.fmul_2d(5, 3, 4)         # K0
        asm.str_q(5, WS, k0_off)
        asm.fmul_2d(6, 5, 4)         # (N-S0)*inv_b^2
        asm.fmla_2d(6, s1_r, 4)      # K1 = (N-S0)*inv_b^2 + S1*inv_b
        asm.str_q(6, WS, k1_off)

        _emit_refine_k012_pair(asm, tag, vbe_off, k0_off, k1_off, None, WS_K2_2D)

        asm.ldr_d(0, WS, WS_T_WIN)
        asm.dup_2d_elem0(1, 0)       # v1 = T
        asm.ldr_q(5, WS, k0_off)     # K0
        asm.ldr_q(6, WS, k1_off)     # K1

        asm.fmls_2d(ll_r, mu_r, 1)
        asm.fmls_2d(ll_r, al_r, 5)
        asm.str_q(ll_r, WS, vll_off)
        asm.fsub_2d(7, sw_r, 1)
        asm.str_q(7, WS, g0_off)
        asm.fsub_2d(saw_r, saw_r, 5)
        asm.str_q(saw_r, WS, g1_off)
        asm.fadd_2d(7, sbw_r, 6)
        asm.fmul_2d(7, al_r, 7)
        asm.str_q(7, WS, g2_off)

    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_mode0_univ_grid(asm: Arm64Asm) -> None:
    """Mode 0: evaluate M parameter triples in 4-wide interleaved NEON quads + 2-wide tail."""
    asm.label("_run_mode0")
    asm.stp_pre(FP, LR, SP, -16)

    asm.ldr(19, WS, WS_N_EV)
    asm.ldr(20, WS, WS_N_PAR)
    asm.ldr(21, WS, WS_T_PTR)
    asm.add(21, 21, 19, shift_lsl=3)  # x21 = mu_a
    asm.add(22, 21, 20, shift_lsl=3)  # x22 = al_a
    asm.add(23, 22, 20, shift_lsl=3)  # x23 = be_a
    asm.ldr(24, WS, WS_OUT_DATA)      # x24 = out_ll
    asm.movz(25, 0)                   # k = 0

    # 4-wide main loop (k + 4 <= M)
    asm.label("_m0_loop4")
    asm.add_imm(26, 25, 4)
    asm.cmp(26, 20)
    asm.b_cond("hi", "_m0_loop")

    for base_reg, off_a, off_b in ((21, WS_VMU, WS_VMU_B), (22, WS_VAL, WS_VAL_B), (23, WS_VBE, WS_VBE_B)):
        asm.add(12, base_reg, 25, shift_lsl=3)
        asm.ldr_q(0, 12, 0)
        asm.ldr_q(1, 12, 16)
        asm.str_q(0, WS, off_a)
        asm.str_q(1, WS, off_b)

    asm.bl("_univ_eval_grad_4d")

    for col, (off_a, off_b) in enumerate(
        ((WS_VLL, WS_VLL_B), (WS_VG0, WS_VG0_B), (WS_VG1, WS_VG1_B), (WS_VG2, WS_VG2_B))
    ):
        asm.movz(12, col)
        asm.mul(12, 12, 20)
        asm.add(12, 12, 25)
        asm.add(13, 24, 12, shift_lsl=3)
        asm.ldr_q(0, WS, off_a)
        asm.ldr_q(1, WS, off_b)
        asm.str_q(0, 13, 0)
        asm.str_q(1, 13, 16)

    asm.add_imm(25, 25, 4)
    asm.b("_m0_loop4")

    # 2-wide tail loop
    asm.label("_m0_loop")
    asm.cmp(25, 20)
    asm.b_cond("hs", "_m0_done")
    asm.add_imm(26, 25, 1)            # k1 = min(k+1, M-1)
    asm.cmp(26, 20)
    asm.b_cond("lo", "_m0_has2")
    asm.mov(26, 25)
    asm.label("_m0_has2")

    # Pack lane 0 (k=x25) & lane 1 (k1=x26) into WS_VMU, WS_VAL, WS_VBE
    for base_reg, ws_off in ((21, WS_VMU), (22, WS_VAL), (23, WS_VBE)):
        asm.ldr_d_reg_lsl3(0, base_reg, 25)
        asm.ldr_d_reg_lsl3(1, base_reg, 26)
        asm.str_d(0, WS, ws_off)
        asm.str_d(1, WS, ws_off + 8)

    asm.bl("_univ_eval_grad_2d")

    # Store outputs for lane 0 (and lane 1 if k+1 < M)
    for col, ws_off in enumerate((WS_VLL, WS_VG0, WS_VG1, WS_VG2)):
        asm.movz(12, col)
        asm.mul(12, 12, 20)
        asm.add(13, 12, 25)
        asm.ldr_d(0, WS, ws_off)
        asm.str_d_reg_lsl3(0, 24, 13)
        asm.cmp(25, 26)
        lbl = f"_m0_skip1_{col}"
        asm.b_cond("eq", lbl)
        asm.add(13, 12, 26)
        asm.ldr_d(1, WS, ws_off + 8)
        asm.str_d_reg_lsl3(1, 24, 13)
        asm.label(lbl)

    asm.add_imm(25, 25, 2)
    asm.b("_m0_loop")

    asm.label("_m0_done")
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_scalar_exp_d0(asm: Arm64Asm) -> None:
    """Scalar helper: d0 = exp(d0) via _neon_exp_2d. Preserves x19..x28, v8..v31."""
    asm.label("_scalar_exp")
    asm.stp_pre(FP, LR, SP, -16)
    asm.dup_2d_elem0(0, 0)
    asm.bl("_neon_exp_2d")
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_scalar_log_d0(asm: Arm64Asm) -> None:
    """Scalar helper: d0 = ln(d0) via _neon_log_2d. Preserves x19..x28, v8..v31."""
    asm.label("_scalar_log")
    asm.stp_pre(FP, LR, SP, -16)
    asm.dup_2d_elem0(0, 0)
    asm.bl("_neon_log_2d")
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_mode1_univ_mle(asm: Arm64Asm) -> None:
    """Mode 1: Multi-start 2-wide NEON safeguarded damped Newton MLE + observed-information Hessian SEs."""
    asm.label("_run_mode1")
    asm.stp_pre(FP, LR, SP, -16)

    asm.ldr(19, WS, WS_N_EV)
    asm.ldr(20, WS, WS_N_PAR)
    asm.ldr(21, WS, WS_T_PTR)
    asm.add(21, 21, 19, shift_lsl=3)  # x21 = mu0_a
    asm.add(22, 21, 20, shift_lsl=3)  # x22 = al0_a
    asm.add(23, 22, 20, shift_lsl=3)  # x23 = be0_a
    asm.ldr(24, WS, WS_OUT_DATA)      # x24 = out_data
    asm.movz(25, 0)                   # x25 = k (start pair index)

    asm.label("_m1_pair_loop")
    asm.cmp(25, 20)
    asm.b_cond("hs", "_m1_all_done")

    asm.add_imm(26, 25, 1)            # x26 = k1
    asm.movz(12, 2)                   # lanes = 2
    asm.cmp(26, 20)
    asm.b_cond("lo", "_m1_lanes_ok")
    asm.mov(26, 25)
    asm.movz(12, 1)                   # lanes = 1
    asm.label("_m1_lanes_ok")
    asm.mov(27, 12)                   # x27 = lanes (1 or 2)

    # Initialize both lanes: mu, al, be, th, damp=1e-4, conv, done, iter=0
    asm.ldr_d_lit(8, "s_damp0")
    asm.str_d(8, WS, WS_DAMP + 0)
    asm.str_d(8, WS, WS_DAMP + 8)
    asm.movz(9, 0)
    asm.str(9, WS, WS_CONV + 0)
    asm.str(9, WS, WS_DONE + 0)
    asm.str(9, WS, WS_ITER + 0)
    asm.str(9, WS, WS_ITER + 8)
    asm.cmp_imm(27, 1)
    asm.cset(9, "eq")
    asm.str(9, WS, WS_CONV + 8)
    asm.str(9, WS, WS_DONE + 8)

    # Load mu0, al0, be0 for lanes 0 & 1 and compute initial theta
    for lane, idx_reg, th_off in ((0, 25, WS_TH_L0), (1, 26, WS_TH_L1)):
        asm.ldr_d_reg_lsl3(16, 21, idx_reg)  # mu
        asm.ldr_d_reg_lsl3(17, 22, idx_reg)  # al
        asm.ldr_d_reg_lsl3(18, 23, idx_reg)  # be
        asm.str_d(16, WS, WS_MU_L + lane * 8)
        asm.str_d(17, WS, WS_AL_L + lane * 8)
        asm.str_d(18, WS, WS_BE_L + lane * 8)
        asm.str_d(16, WS, WS_VMU + lane * 8)
        asm.str_d(17, WS, WS_VAL + lane * 8)
        asm.str_d(18, WS, WS_VBE + lane * 8)

        asm.fmov_d(0, 16)
        asm.bl("_scalar_log")
        asm.str_d(0, WS, th_off + 0)

        asm.ldr(10, WS, WS_FLAGS)
        asm.tbz(10, 0, f"_m1_init_uncon_{lane}")
        # Stationary: th1 = log((al/be) / (1 - al/be))
        asm.fdiv_d(0, 17, 18)        # r0 = al/be
        asm.ldr_d_lit(1, "s_one")
        asm.fsub_d(1, 1, 0)
        asm.fdiv_d(0, 0, 1)
        asm.bl("_scalar_log")
        asm.str_d(0, WS, th_off + 8)
        asm.b(f"_m1_init_th2_{lane}")

        asm.label(f"_m1_init_uncon_{lane}")
        asm.fmov_d(0, 17)
        asm.bl("_scalar_log")
        asm.str_d(0, WS, th_off + 8)

        asm.label(f"_m1_init_th2_{lane}")
        asm.fmov_d(0, 18)
        asm.bl("_scalar_log")
        asm.str_d(0, WS, th_off + 16)

    # Initial 2-wide evaluation
    asm.bl("_univ_eval_full_2d")
    # Save initial ll, g, h per lane
    asm.ldr_q(0, WS, WS_VLL)
    asm.str_q(0, WS, WS_LL_L)
    for j, goff in enumerate((WS_VG0, WS_VG1, WS_VG2)):
        asm.ldr_d(0, WS, goff + 0)
        asm.ldr_d(1, WS, goff + 8)
        asm.str_d(0, WS, WS_G_L0 + j * 8)
        asm.str_d(1, WS, WS_G_L1 + j * 8)
    for j, hoff in enumerate((WS_VH0, WS_VH1, WS_VH2, WS_VH3, WS_VH4, WS_VH5)):
        asm.ldr_d(0, WS, hoff + 0)
        asm.ldr_d(1, WS, hoff + 8)
        asm.str_d(0, WS, WS_H_L0 + j * 8)
        asm.str_d(1, WS, WS_H_L1 + j * 8)

    # Outer Newton iteration loop: step_no in x19 (saved on stack or reuse x19 since WS_N_EV is in WS!)
    asm.movz(19, 0)  # x19 = step_no
    asm.label("_m1_iter_loop")
    asm.ldr(10, WS, WS_MAX_ITER)
    asm.cmp(19, 10)
    asm.b_cond("hs", "_m1_pair_finish")

    # Propose candidate for lane 0 and lane 1; x15 tracks any_active
    asm.movz(15, 0)  # x15 = any_active (preserved manually via stack across calls)
    asm.stp_pre(15, 19, SP, -16)

    for lane, th_off, g_off, h_off, thc_off in (
        (0, WS_TH_L0, WS_G_L0, WS_H_L0, WS_THC_L0),
        (1, WS_TH_L1, WS_G_L1, WS_H_L1, WS_THC_L1),
    ):
        # Default candidate = current
        asm.ldr_d(0, WS, WS_MU_L + lane * 8)
        asm.str_d(0, WS, WS_MUC_L + lane * 8)
        asm.ldr_d(0, WS, WS_AL_L + lane * 8)
        asm.str_d(0, WS, WS_ALC_L + lane * 8)
        asm.ldr_d(0, WS, WS_BE_L + lane * 8)
        asm.str_d(0, WS, WS_BEC_L + lane * 8)
        for j in range(3):
            asm.ldr_d(0, WS, th_off + j * 8)
            asm.str_d(0, WS, thc_off + j * 8)

        asm.ldr(10, WS, WS_DONE + lane * 8)
        asm.cbnz(10, f"_m1_prop_next_{lane}")

        # Load mu(d16), al(d17), be(d18), g0..g2(d19..d21), h0..h5(d22..d27)
        asm.ldr_d(16, WS, WS_MU_L + lane * 8)
        asm.ldr_d(17, WS, WS_AL_L + lane * 8)
        asm.ldr_d(18, WS, WS_BE_L + lane * 8)
        asm.ldr_d(19, WS, g_off + 0)
        asm.ldr_d(20, WS, g_off + 8)
        asm.ldr_d(21, WS, g_off + 16)
        asm.ldr_d(22, WS, h_off + 0)
        asm.ldr_d(23, WS, h_off + 8)
        asm.ldr_d(24, WS, h_off + 16)
        asm.ldr_d(25, WS, h_off + 24)
        asm.ldr_d(26, WS, h_off + 32)
        asm.ldr_d(27, WS, h_off + 40)

        asm.ldr(10, WS, WS_FLAGS)
        asm.tbnz(10, 0, f"_m1_prop_stat_{lane}")

        # Unconstrained chain rule: gt & ht
        asm.fmul_d(0, 16, 19)  # gt0 = mu*g0
        asm.fmul_d(1, 17, 20)  # gt1 = al*g1
        asm.fmul_d(2, 18, 21)  # gt2 = be*g2
        asm.str_d(0, WS, WS_GT + 0)
        asm.str_d(1, WS, WS_GT + 8)
        asm.str_d(2, WS, WS_GT + 16)

        asm.fmul_d(3, 16, 16)
        asm.fmadd_d(3, 3, 22, 0)  # ht0 = mu^2*h0 + gt0
        asm.fmul_d(4, 16, 17)
        asm.fmul_d(4, 4, 23)      # ht1 = mu*al*h1
        asm.fmul_d(5, 16, 18)
        asm.fmul_d(5, 5, 24)      # ht2 = mu*be*h2
        asm.fmul_d(6, 17, 17)
        asm.fmadd_d(6, 6, 25, 1)  # ht3 = al^2*h3 + gt1
        asm.fmul_d(7, 17, 18)
        asm.fmul_d(7, 7, 26)      # ht4 = al*be*h4
        asm.fmul_d(8, 18, 18)
        asm.fmadd_d(8, 8, 27, 2)  # ht5 = be^2*h5 + gt2
        asm.str_d(3, WS, WS_HT + 0)
        asm.str_d(4, WS, WS_HT + 8)
        asm.str_d(5, WS, WS_HT + 16)
        asm.str_d(6, WS, WS_HT + 24)
        asm.str_d(7, WS, WS_HT + 32)
        asm.str_d(8, WS, WS_HT + 40)
        asm.b(f"_m1_prop_solve_{lane}")

        # Stationary chain rule: s = 1/(1 + exp(-th1)), sp = s*(1-s), spp = sp*(1 - 2s)
        asm.label(f"_m1_prop_stat_{lane}")
        asm.ldr_d(0, WS, th_off + 8)
        asm.fneg_d(0, 0)
        asm.bl("_scalar_exp")  # d0 = exp(-th1)
        asm.ldr_d_lit(1, "s_one")
        asm.fadd_d(2, 1, 0)
        asm.fdiv_d(28, 1, 2)          # d28 = s
        asm.fsub_d(3, 1, 28)          # 1 - s
        asm.fmul_d(29, 28, 3)         # d29 = sp
        asm.ldr_d_lit(4, "s_two")
        asm.fmsub_d(4, 4, 28, 1)      # 1 - 2s
        asm.fmul_d(30, 29, 4)         # d30 = spp
        asm.fmul_d(31, 18, 29)        # d31 = bsp = be * sp

        asm.fmul_d(0, 16, 19)         # gt0 = mu*g0
        asm.fmul_d(1, 31, 20)         # gt1 = bsp*g1
        asm.fmul_d(2, 17, 20)
        asm.fmadd_d(2, 18, 21, 2)     # gt2 = al*g1 + be*g2
        asm.str_d(0, WS, WS_GT + 0)
        asm.str_d(1, WS, WS_GT + 8)
        asm.str_d(2, WS, WS_GT + 16)

        # ht0 = mu^2*h0 + gt0
        asm.fmul_d(3, 16, 16)
        asm.fmadd_d(3, 3, 22, 0)
        # ht1 = mu*bsp*h1
        asm.fmul_d(4, 16, 31)
        asm.fmul_d(4, 4, 23)
        # ht2 = mu*(al*h1 + be*h2)
        asm.fmul_d(5, 17, 23)
        asm.fmadd_d(5, 18, 24, 5)
        asm.fmul_d(5, 16, 5)
        # ht3 = bsp^2*h3 + be*spp*g1
        asm.fmul_d(6, 31, 31)
        asm.fmul_d(6, 6, 25)
        asm.fmul_d(7, 18, 30)
        asm.fmadd_d(6, 7, 20, 6)
        # ht4 = bsp*(al*h3 + be*h4) + bsp*g1
        asm.fmul_d(7, 17, 25)
        asm.fmadd_d(7, 18, 26, 7)
        asm.fmadd_d(7, 31, 7, 1)
        # ht5 = al^2*h3 + 2*al*be*h4 + be^2*h5 + gt2
        asm.fmul_d(8, 17, 17)
        asm.fmadd_d(8, 8, 25, 2)
        asm.ldr_d_lit(9, "s_two")
        asm.fmul_d(9, 9, 17)
        asm.fmul_d(9, 9, 18)
        asm.fmadd_d(8, 9, 26, 8)
        asm.fmul_d(9, 18, 18)
        asm.fmadd_d(8, 9, 27, 8)

        asm.str_d(3, WS, WS_HT + 0)
        asm.str_d(4, WS, WS_HT + 8)
        asm.str_d(5, WS, WS_HT + 16)
        asm.str_d(6, WS, WS_HT + 24)
        asm.str_d(7, WS, WS_HT + 32)
        asm.str_d(8, WS, WS_HT + 40)

        asm.label(f"_m1_prop_solve_{lane}")
        # 1. Strictly reject NaN/±Inf in ll, gt[0..2], or ht[0..5] before any convergence test!
        asm.add_imm(0, WS, WS_LL_L + lane * 8)
        asm.movz(1, 1)
        asm.bl("_is_buf_finite")
        asm.cbz(0, f"_m1_damp_fail_{lane}")
        asm.add_imm(0, WS, WS_GT)
        asm.movz(1, 3)
        asm.bl("_is_buf_finite")
        asm.cbz(0, f"_m1_damp_fail_{lane}")
        asm.add_imm(0, WS, WS_HT)
        asm.movz(1, 6)
        asm.bl("_is_buf_finite")
        asm.cbz(0, f"_m1_damp_fail_{lane}")

        # 2. Active-set box projection on [-25, 25]^3:
        #    coord j is active if (th[j] <= -25 && gt[j] < 0) || (th[j] >= 25 && gt[j] > 0)
        asm.movz(14, 0)  # active bitmask
        asm.ldr_d_lit(10, "s_neg25")
        asm.ldr_d_lit(11, "s_pos25")
        asm.ldr_d_lit(12, "s_zero")
        for j in range(3):
            lbl_chk_hi = f"_m1_act_hi_{lane}_{j}"
            lbl_set_act = f"_m1_act_set_{lane}_{j}"
            lbl_not_act = f"_m1_act_free_{lane}_{j}"
            lbl_j_done = f"_m1_act_done_{lane}_{j}"
            asm.ldr_d(0, WS, th_off + j * 8)
            asm.ldr_d(1, WS, WS_GT + j * 8)
            asm.fcmp_d(0, 10)
            asm.b_cond("hi", lbl_chk_hi)       # th[j] > -25 (or NaN) -> check upper bound
            asm.fcmp_d_zero(1)
            asm.b_cond("mi", lbl_set_act)      # ordered gt[j] < 0 -> lower active
            asm.label(lbl_chk_hi)
            asm.fcmp_d(0, 11)
            asm.b_cond("lt", lbl_not_act)      # th[j] < 25 (or NaN) -> free
            asm.fcmp_d_zero(1)
            asm.b_cond("gt", lbl_set_act)      # ordered gt[j] > 0 -> upper active
            asm.b(lbl_not_act)
            asm.label(lbl_set_act)
            asm.movz(9, 1 << j)
            asm.orr_reg(14, 14, 9)
            asm.str_d(12, WS, WS_GPROJ + j * 8)
            asm.b(lbl_j_done)
            asm.label(lbl_not_act)
            asm.str_d(1, WS, WS_GPROJ + j * 8)
            asm.label(lbl_j_done)
        asm.str(14, WS, WS_ACT)

        # 3. Check projected KKT gradient convergence: max(|g_proj|) < 1e-10 * max(1, |ll|)
        #    Use b.pl (>= OR NaN) so NaN NEVER falls through into convergence!
        asm.ldr_d(0, WS, WS_GPROJ + 0)
        asm.ldr_d(1, WS, WS_GPROJ + 8)
        asm.ldr_d(2, WS, WS_GPROJ + 16)
        asm.fabs_d(3, 0)
        asm.fabs_d(4, 1)
        asm.fabs_d(5, 2)
        asm.fmax_d(3, 3, 4)
        asm.fmax_d(3, 3, 5)
        asm.ldr_d_lit(6, "s_gtol")
        asm.ldr_d(7, WS, WS_LL_L + lane * 8)
        asm.fabs_d(7, 7)
        asm.ldr_d_lit(8, "s_one")
        asm.fmax_d(7, 7, 8)
        asm.fmul_d(6, 6, 7)
        asm.fcmp_d(3, 6)
        asm.b_cond("pl", f"_m1_damp_loop_{lane}")
        asm.movz(10, 1)
        asm.str(10, WS, WS_CONV + lane * 8)
        asm.str(10, WS, WS_DONE + lane * 8)
        asm.b(f"_m1_prop_next_{lane}")

        # 4. Projected damped SPD solve loop: A_proj * step = g_proj
        asm.label(f"_m1_damp_loop_{lane}")
        asm.ldr_d(16, WS, WS_DAMP + lane * 8)
        asm.ldr_d_lit(17, "s_damp_max")
        asm.fcmp_d(16, 17)
        asm.b_cond("hi", f"_m1_damp_fail_{lane}")  # > damp_max OR NaN -> fail

        # Populate WS_MAT_A = -ht + damp*I, WS_RHS_B = g_proj
        for j, diag in ((0, True), (1, False), (2, False), (3, True), (4, False), (5, True)):
            asm.ldr_d(0, WS, WS_HT + j * 8)
            asm.fneg_d(0, 0)
            if diag:
                asm.fadd_d(0, 0, 16)
            asm.str_d(0, WS, WS_MAT_A + j * 8)
        for j in range(3):
            asm.ldr_d(0, WS, WS_GPROJ + j * 8)
            asm.str_d(0, WS, WS_RHS_B + j * 8)

        # Project out active box coordinates: set row/col j to identity, rhs[j] = 0
        asm.ldr(14, WS, WS_ACT)
        asm.ldr_d_lit(1, "s_zero")
        asm.ldr_d_lit(2, "s_one")
        asm.tbz(14, 0, f"_m1_pa0_{lane}")
        asm.str_d(2, WS, WS_MAT_A + 0)
        asm.str_d(1, WS, WS_MAT_A + 8)
        asm.str_d(1, WS, WS_MAT_A + 16)
        asm.str_d(1, WS, WS_RHS_B + 0)
        asm.label(f"_m1_pa0_{lane}")
        asm.tbz(14, 1, f"_m1_pa1_{lane}")
        asm.str_d(1, WS, WS_MAT_A + 8)
        asm.str_d(2, WS, WS_MAT_A + 24)
        asm.str_d(1, WS, WS_MAT_A + 32)
        asm.str_d(1, WS, WS_RHS_B + 8)
        asm.label(f"_m1_pa1_{lane}")
        asm.tbz(14, 2, f"_m1_pa2_{lane}")
        asm.str_d(1, WS, WS_MAT_A + 16)
        asm.str_d(1, WS, WS_MAT_A + 32)
        asm.str_d(2, WS, WS_MAT_A + 40)
        asm.str_d(1, WS, WS_RHS_B + 16)
        asm.label(f"_m1_pa2_{lane}")

        asm.bl("_solve_spd3")
        asm.cbnz(0, f"_m1_step_ok_{lane}")
        asm.ldr_d(16, WS, WS_DAMP + lane * 8)
        asm.ldr_d_lit(17, "s_ten")
        asm.fmul_d(16, 16, 17)
        asm.str_d(16, WS, WS_DAMP + lane * 8)
        asm.b(f"_m1_damp_loop_{lane}")

        asm.label(f"_m1_damp_fail_{lane}")
        asm.movz(10, 1)
        asm.str(10, WS, WS_DONE + lane * 8)
        asm.b(f"_m1_prop_next_{lane}")

        asm.label(f"_m1_step_ok_{lane}")
        asm.ldr_d(16, WS, WS_SOL_X + 0)
        asm.ldr_d(17, WS, WS_SOL_X + 8)
        asm.ldr_d(18, WS, WS_SOL_X + 16)
        asm.fabs_d(19, 16)
        asm.fabs_d(20, 17)
        asm.fabs_d(21, 18)
        asm.fmax_d(19, 19, 20)
        asm.fmax_d(19, 19, 21)  # d19 = smax
        # If full Newton step (damp <= 1.0) is already < 1e-10 (strictly ordered!), converged!
        asm.ldr_d(22, WS, WS_DAMP + lane * 8)
        asm.ldr_d_lit(23, "s_one")
        asm.fcmp_d(22, 23)
        asm.b_cond("hi", f"_m1_chk_clip_{lane}")   # > 1.0 OR NaN -> skip conv
        asm.ldr_d_lit(23, "s_stol")
        asm.fcmp_d(19, 23)
        asm.b_cond("pl", f"_m1_chk_clip_{lane}")   # >= 1e-10 OR NaN -> skip conv
        asm.movz(10, 1)
        asm.str(10, WS, WS_CONV + lane * 8)
        asm.str(10, WS, WS_DONE + lane * 8)
        asm.b(f"_m1_prop_next_{lane}")
        asm.label(f"_m1_chk_clip_{lane}")
        asm.ldr_d_lit(22, "s_two")
        asm.fcmp_d(19, 22)
        asm.b_cond("ls", f"_m1_no_scale_{lane}")   # ordered <= 2.0 -> no scale
        asm.fdiv_d(22, 22, 19)  # sc = 2.0 / smax
        asm.fmul_d(16, 16, 22)
        asm.fmul_d(17, 17, 22)
        asm.fmul_d(18, 18, 22)
        asm.label(f"_m1_no_scale_{lane}")

        # Clamp th_c = clamp(th + step, [-25, 25]) and compute actual projected step max
        asm.ldr_d_lit(23, "s_neg25")
        asm.ldr_d_lit(24, "s_pos25")
        asm.ldr_d_lit(21, "s_zero")  # d21 = actual_smax
        for j, reg in ((0, 16), (1, 17), (2, 18)):
            asm.ldr_d(20, WS, th_off + j * 8)
            asm.fadd_d(0, 20, reg)
            asm.fmax_d(0, 0, 23)
            asm.fmin_d(0, 0, 24)
            asm.str_d(0, WS, thc_off + j * 8)
            asm.fsub_d(1, 0, 20)
            asm.fabs_d(1, 1)
            asm.fmax_d(21, 21, 1)
        asm.str_d(21, WS, WS_SMAX_L + lane * 8)

        # If clamped projected move is < 1e-12 with damp <= 1.0 (strictly ordered!), converged!
        asm.ldr_d(22, WS, WS_DAMP + lane * 8)
        asm.ldr_d_lit(23, "s_one")
        asm.fcmp_d(22, 23)
        asm.b_cond("hi", f"_m1_unpack_{lane}")
        asm.ldr_d_lit(23, "s_act_tol")
        asm.fcmp_d(21, 23)
        asm.b_cond("pl", f"_m1_unpack_{lane}")
        asm.movz(10, 1)
        asm.str(10, WS, WS_CONV + lane * 8)
        asm.str(10, WS, WS_DONE + lane * 8)
        asm.b(f"_m1_prop_next_{lane}")

        asm.label(f"_m1_unpack_{lane}")

        # Unpack candidate (mu_c, al_c, be_c)
        asm.ldr_d(0, WS, thc_off + 0)
        asm.bl("_scalar_exp")
        asm.str_d(0, WS, WS_MUC_L + lane * 8)

        asm.ldr_d(0, WS, thc_off + 16)
        asm.bl("_scalar_exp")
        asm.fmov_d(25, 0)  # d25 = be_c
        asm.str_d(25, WS, WS_BEC_L + lane * 8)

        asm.ldr(10, WS, WS_FLAGS)
        asm.tbnz(10, 0, f"_m1_cand_stat_{lane}")
        asm.ldr_d(0, WS, thc_off + 8)
        asm.bl("_scalar_exp")
        asm.str_d(0, WS, WS_ALC_L + lane * 8)
        asm.b(f"_m1_mark_act_{lane}")

        asm.label(f"_m1_cand_stat_{lane}")
        asm.ldr_d(0, WS, thc_off + 8)
        asm.fneg_d(0, 0)
        asm.bl("_scalar_exp")
        asm.ldr_d_lit(1, "s_one")
        asm.fadd_d(0, 0, 1)
        asm.fdiv_d(0, 25, 0)  # be_c / (1 + exp(-th1_c))
        asm.str_d(0, WS, WS_ALC_L + lane * 8)

        asm.label(f"_m1_mark_act_{lane}")
        asm.movz(10, 1)
        asm.str(10, SP, 0)  # set saved any_active = 1

        asm.label(f"_m1_prop_next_{lane}")

    asm.ldp_post(15, 19, SP, 16)  # restore any_active (x15), step_no (x19)
    asm.cbz(15, "_m1_pair_finish")

    # Evaluate BOTH candidates simultaneously in ONE 2-wide NEON pass!
    asm.ldr_q(0, WS, WS_MUC_L)
    asm.str_q(0, WS, WS_VMU)
    asm.ldr_q(0, WS, WS_ALC_L)
    asm.str_q(0, WS, WS_VAL)
    asm.ldr_q(0, WS, WS_BEC_L)
    asm.str_q(0, WS, WS_VBE)
    asm.bl("_univ_eval_full_2d")

    # Accept / reject per lane
    asm.mov_imm64(14, 0x7FF0000000000000)
    for lane, th_off, g_off, h_off, thc_off in (
        (0, WS_TH_L0, WS_G_L0, WS_H_L0, WS_THC_L0),
        (1, WS_TH_L1, WS_G_L1, WS_H_L1, WS_THC_L1),
    ):
        asm.ldr(10, WS, WS_DONE + lane * 8)
        asm.cbnz(10, f"_m1_ar_next_{lane}")
        asm.ldr(11, WS, WS_ITER + lane * 8)
        asm.add_imm(11, 11, 1)
        asm.str(11, WS, WS_ITER + lane * 8)

        # Check finiteness of ll_c and ll_c > ll
        asm.ldr(12, WS, WS_VLL + lane * 8)
        asm.and_reg(13, 12, 14)
        asm.cmp(13, 14)
        asm.b_cond("eq", f"_m1_reject_{lane}")

        asm.ldr_d(0, WS, WS_VLL + lane * 8)
        asm.ldr_d(1, WS, WS_LL_L + lane * 8)
        asm.fcmp_d(0, 1)
        asm.b_cond("le", f"_m1_reject_{lane}")

        # Accept candidate!
        asm.str_d(0, WS, WS_LL_L + lane * 8)
        for j in range(3):
            asm.ldr_d(2, WS, thc_off + j * 8)
            asm.str_d(2, WS, th_off + j * 8)
        asm.ldr_d(2, WS, WS_MUC_L + lane * 8)
        asm.str_d(2, WS, WS_MU_L + lane * 8)
        asm.ldr_d(2, WS, WS_ALC_L + lane * 8)
        asm.str_d(2, WS, WS_AL_L + lane * 8)
        asm.ldr_d(2, WS, WS_BEC_L + lane * 8)
        asm.str_d(2, WS, WS_BE_L + lane * 8)
        for j, goff in enumerate((WS_VG0, WS_VG1, WS_VG2)):
            asm.ldr_d(2, WS, goff + lane * 8)
            asm.str_d(2, WS, g_off + j * 8)
        for j, hoff in enumerate((WS_VH0, WS_VH1, WS_VH2, WS_VH3, WS_VH4, WS_VH5)):
            asm.ldr_d(2, WS, hoff + lane * 8)
            asm.str_d(2, WS, h_off + j * 8)

        asm.ldr_d(2, WS, WS_DAMP + lane * 8)
        asm.ldr_d_lit(3, "s_quarter")
        asm.ldr_d_lit(4, "s_damp_min")
        asm.fmul_d(2, 2, 3)
        asm.fmax_d(2, 2, 4)
        asm.str_d(2, WS, WS_DAMP + lane * 8)

        # Check step tolerance smax < 1e-10 (strictly ordered: b.pl rejects >= and NaN)
        asm.ldr_d(2, WS, WS_SMAX_L + lane * 8)
        asm.ldr_d_lit(3, "s_stol")
        asm.fcmp_d(2, 3)
        asm.b_cond("pl", f"_m1_ar_next_{lane}")
        asm.movz(10, 1)
        asm.str(10, WS, WS_CONV + lane * 8)
        asm.str(10, WS, WS_DONE + lane * 8)
        asm.b(f"_m1_ar_next_{lane}")

        asm.label(f"_m1_reject_{lane}")
        asm.ldr_d(2, WS, WS_DAMP + lane * 8)
        asm.ldr_d_lit(3, "s_ten")
        asm.ldr_d_lit(4, "s_damp_max")
        asm.fmul_d(2, 2, 3)
        asm.str_d(2, WS, WS_DAMP + lane * 8)
        asm.fcmp_d(2, 4)
        asm.b_cond("ls", f"_m1_ar_next_{lane}")   # ordered <= damp_max -> continue
        asm.movz(10, 1)
        asm.str(10, WS, WS_DONE + lane * 8)

        asm.label(f"_m1_ar_next_{lane}")

    asm.add_imm(19, 19, 1)
    asm.b("_m1_iter_loop")

    # Finish pair: compute Hessian SEs & write 10 output columns per active lane
    asm.label("_m1_pair_finish")
    for lane, idx_reg, h_off in ((0, 25, WS_H_L0), (1, 26, WS_H_L1)):
        if lane == 1:
            asm.cmp_imm(27, 2)
            asm.b_cond("lo", "_m1_pair_next")
        asm.ldr(10, WS, WS_CONV + lane * 8)
        asm.ldr(11, WS, WS_STATUS)
        asm.add(11, 11, 10)
        asm.str(11, WS, WS_STATUS)

        asm.ldr_d(0, WS, WS_AL_L + lane * 8)
        asm.ldr_d(1, WS, WS_BE_L + lane * 8)
        asm.add_imm(0, WS, h_off)
        asm.bl("_compute_obs_ses")

        # Write 10 SoA columns at index idx_reg
        asm.ldr_d(0, WS, WS_MU_L + lane * 8)
        asm.ldr_d(1, WS, WS_AL_L + lane * 8)
        asm.ldr_d(2, WS, WS_BE_L + lane * 8)
        asm.ldr_d(3, WS, WS_LL_L + lane * 8)
        asm.fdiv_d(4, 1, 2)  # branching ratio n = alpha / beta
        asm.ldr_d(5, WS, WS_SES_OUT + 0)
        asm.ldr_d(6, WS, WS_SES_OUT + 8)
        asm.ldr_d(7, WS, WS_SES_OUT + 16)
        asm.ldr_d(8, WS, WS_SES_OUT + 24)
        asm.ldr(10, WS, WS_ITER + lane * 8)
        asm.ucvtf_d_x(9, 10)
        asm.ldr(11, WS, WS_CONV + lane * 8)
        asm.cbnz(11, f"_m1_conv_ok_{lane}")
        asm.ldr_d_lit(10, "s_1000")
        asm.fadd_d(9, 9, 10)
        asm.label(f"_m1_conv_ok_{lane}")

        for col in range(10):
            asm.movz(12, col)
            asm.mul(12, 12, 20)
            asm.add(12, 12, idx_reg)
            asm.str_d_reg_lsl3(col, 24, 12)

    asm.label("_m1_pair_next")
    asm.add_imm(25, 25, 2)
    asm.b("_m1_pair_loop")

    asm.label("_m1_all_done")
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_mode2_compensator_gof(asm: Arm64Asm) -> None:
    """Mode 2: Exact Ogata compensator tau_i + 2-wide NEON exp/ln + O(M log M) heapsort KS + dispersion + lag-1.

    Scratch buffer `[WS + WS_SCRATCH]` (`16 * (N - 1)` bytes) is pre-allocated and pre-touched
    outside the CNTVCT_EL0 compute timer (matching C baselines).
    """
    asm.label("_run_mode2")
    asm.stp_pre(FP, LR, SP, -16)

    asm.ldr(19, WS, WS_N_EV)          # N
    asm.sub_imm(20, 19, 1)            # M = N - 1
    asm.ldr(21, WS, WS_T_PTR)         # t_ptr
    asm.add(22, 21, 19, shift_lsl=3)  # param_ptr: [mu, alpha, beta]
    asm.ldr(23, WS, WS_OUT_DATA)      # out_data (summary[8] + tau[M])
    asm.add_imm(24, 23, 64)           # tau_ptr = out_data + 8

    asm.ldr(26, WS, WS_SCRATCH)       # x26 = evals_ptr (also reused for lam[i] before Pass 2b)
    asm.add(27, 26, 20, shift_lsl=3)  # x27 = sorted_ptr

    # Pass 1: 2-wide NEON batch-precompute evals[i] = exp(-beta * (t[i+1] - t[i])) (inlined!)
    asm.adr(14, "c_exp_tbl")
    asm.ldr_d(8, 22, 16)              # d8 = beta
    asm.fneg_d(8, 8)
    asm.dup_2d_elem0(8, 8)            # v8 = -beta
    asm.movz(10, 0)                   # i = 0
    asm.label("_m2_exp_loop")
    asm.add_imm(11, 10, 1)
    asm.cmp(11, 20)
    asm.b_cond("hs", "_m2_exp_tail")
    asm.ldr_d_reg_lsl3(0, 21, 10)     # t[i]
    asm.ldr_d_reg_lsl3(1, 21, 11)     # t[i+1]
    asm.add_imm(12, 10, 2)
    asm.ldr_d_reg_lsl3(2, 21, 12)     # t[i+2]
    asm.fsub_d(3, 1, 0)               # dt0
    asm.fsub_d(4, 2, 1)               # dt1
    asm.ins_d_from_d0(3, 1, 4)        # v3 = [dt0, dt1]
    asm.fmul_2d(0, 8, 3)
    _emit_inline_exp_2d_body(asm, tbl_reg=14)
    asm.add(13, 26, 10, shift_lsl=3)
    asm.str_q(0, 13, 0)
    asm.add_imm(10, 10, 2)
    asm.b("_m2_exp_loop")

    asm.label("_m2_exp_tail")
    asm.cmp(10, 20)
    asm.b_cond("hs", "_m2_rec_init")
    asm.ldr_d_reg_lsl3(0, 21, 10)
    asm.add_imm(11, 10, 1)
    asm.ldr_d_reg_lsl3(1, 21, 11)
    asm.fsub_d(0, 1, 0)
    asm.fmul_d(0, 8, 0)
    asm.bl("_scalar_exp")
    asm.str_d_reg_lsl3(0, 26, 10)

    # Pass 2: exact serial recurrence for tau[i], sum_tau, min_tau; store lam[i] into evals[i]
    # Uses small-argument Taylor phi1(beta*dt) whenever beta*dt <= 0.1 (zero cancellation!).
    asm.label("_m2_rec_init")
    asm.ldr_d(8, 22, 0)               # d8 = mu
    asm.ldr_d(9, 22, 8)               # d9 = alpha
    asm.ldr_d(10, 22, 16)             # d10 = beta
    asm.fdiv_d(11, 9, 10)             # d11 = ratio = alpha / beta
    asm.ldr_d_lit(12, "s_one")        # d12 = 1.0
    asm.ldr_d_lit(13, "s_zero")       # d13 = A = 0.0
    asm.fmov_d(0, 8)
    asm.bl("_scalar_log")
    asm.fmov_d(14, 0)                 # d14 = ll_sum = ln(mu)
    asm.ldr_d_lit(15, "s_zero")       # d15 = sum_tau = 0.0
    asm.ldr_d_lit(16, "s_big")        # d16 = min_tau = 1e300
    asm.ldr_d_lit(17, "s_tenth")      # d17 = 0.1

    asm.movz(10, 0)                   # i = 0
    asm.label("_m2_rec_loop")
    asm.cmp(10, 20)
    asm.b_cond("hs", "_m2_log_init")
    asm.ldr_d_reg_lsl3(1, 21, 10)     # t[i]
    asm.add_imm(11, 10, 1)
    asm.ldr_d_reg_lsl3(2, 21, 11)     # t[i+1]
    asm.fsub_d(18, 2, 1)              # d18 = dt
    asm.ldr_d_reg_lsl3(19, 26, 10)    # d19 = E = evals[i]
    asm.fadd_d(20, 13, 12)            # d20 = A_plus = A + 1.0

    asm.fmul_d(0, 10, 18)             # x = beta * dt
    asm.fcmp_d(0, 17)                 # x <= 0.1 ?
    asm.b_cond("hi", "_m2_rec_large")
    asm.bl("_phi1_scalar")            # d0 = phi1(x) (preserves d8..d20, x10..x27)
    asm.fmul_d(4, 18, 0)              # dt * phi1(x)
    asm.fmul_d(4, 9, 4)               # alpha * dt * phi1(x)
    asm.b("_m2_rec_tau")

    asm.label("_m2_rec_large")
    asm.fsub_d(4, 12, 19)             # 1 - E
    asm.fmul_d(4, 4, 11)              # ratio * (1 - E)

    asm.label("_m2_rec_tau")
    asm.fmul_d(5, 8, 18)              # mu * dt
    asm.fmadd_d(5, 4, 20, 5)          # tau_i = mu*dt + ... * A_plus
    asm.str_d_reg_lsl3(5, 24, 10)     # tau[i]
    asm.str_d_reg_lsl3(5, 27, 10)     # sorted[i]
    asm.fadd_d(15, 15, 5)             # sum_tau += tau_i
    asm.fmin_d(16, 16, 5)             # min_tau
    asm.fmul_d(13, 19, 20)            # A = E * (A + 1)
    asm.fmadd_d(0, 9, 13, 8)          # lam = mu + alpha * A
    asm.str_d_reg_lsl3(0, 26, 10)     # store lam into evals[i] for 2-wide NEON log batch
    asm.add_imm(10, 10, 1)
    asm.b("_m2_rec_loop")

    # Pass 2b: 2-wide NEON batch ln(lam[0..M-1]) -> accumulate into ll_sum (d14)
    asm.label("_m2_log_init")
    asm.adr(14, "c_log_tbl")
    asm.eor_v16b(18, 18, 18)          # v18 = [0.0, 0.0]
    asm.movz(10, 0)
    asm.label("_m2_log_loop")
    asm.add_imm(11, 10, 1)
    asm.cmp(11, 20)
    asm.b_cond("hs", "_m2_log_tail")
    asm.add(12, 26, 10, shift_lsl=3)
    asm.ldr_q(0, 12, 0)
    _emit_inline_log_2d_body(asm, tbl_reg=14)
    asm.fadd_2d(18, 18, 0)
    asm.add_imm(10, 10, 2)
    asm.b("_m2_log_loop")

    asm.label("_m2_log_tail")
    asm.faddp_d(0, 18)
    asm.fadd_d(14, 14, 0)
    asm.cmp(10, 20)
    asm.b_cond("hs", "_m2_rec_done")
    asm.ldr_d_reg_lsl3(0, 26, 10)
    asm.bl("_scalar_log")
    asm.fadd_d(14, 14, 0)

    asm.label("_m2_rec_done")
    # lam_T = mu*T + alpha*K0 (with small-argument cancellation guard!)
    asm.ldr_d(1, WS, WS_T_WIN)
    asm.ldr_d_reg_lsl3(2, 21, 20)     # t[N-1]
    asm.fsub_d(2, 1, 2)               # dt_T
    asm.fmul_d(0, 10, 2)
    asm.fneg_d(0, 0)
    asm.bl("_scalar_exp")             # E_T
    asm.fadd_d(3, 13, 12)             # A + 1
    asm.fmul_d(0, 0, 3)               # A_T
    asm.ucvtf_d_x(4, 19)              # (double)N
    asm.fsub_d(4, 4, 0)               # d4 = N - A_T

    asm.ldr_d(1, WS, WS_T_WIN)
    asm.ldr_d(2, 21, 0)               # t[0]
    asm.fsub_d(2, 1, 2)               # T - t[0]
    asm.fmul_d(2, 10, 2)              # beta * (T - t[0])
    asm.fcmp_d(2, 17)
    asm.b_cond("ls", "_m2_lamt_exact")
    asm.ucvtf_d_x(3, 19)
    asm.fmul_d(3, 3, 17)              # 0.1 * N
    asm.fcmp_d(4, 3)
    asm.b_cond("pl", "_m2_lamt_fast")

    asm.label("_m2_lamt_exact")
    asm.mov(0, 21)
    asm.mov(1, 19)
    asm.movz(2, 0)
    asm.movz(3, 0)
    asm.ldr_d(0, WS, WS_T_WIN)
    asm.fmov_d(1, 10)
    asm.bl("_exact_comp_k012")        # d0 = K0
    asm.ldr_d(1, WS, WS_T_WIN)
    asm.fmul_d(5, 8, 1)               # mu * T
    asm.fmadd_d(5, 9, 0, 5)           # lam_T = mu*T + alpha*K0
    asm.b("_m2_lamt_store")

    asm.label("_m2_lamt_fast")
    asm.ldr_d(1, WS, WS_T_WIN)
    asm.fmul_d(5, 8, 1)               # mu * T
    asm.fmadd_d(5, 11, 4, 5)          # lam_T = mu*T + ratio*(N - A_T)

    asm.label("_m2_lamt_store")
    asm.str_d(5, 23, 40)              # out[5] = lam_T
    asm.ucvtf_d_x(4, 19)
    asm.fdiv_d(6, 14, 4)              # mean_ll_contrib = ll_sum / N
    asm.str_d(6, 23, 48)              # out[6] = mean_ll_contrib
    asm.str_d(16, 23, 56)             # out[7] = min_tau

    # Pass 3: mean_tau, var_tau, dispersion, lag1_ac
    asm.ucvtf_d_x(17, 20)             # d17 = (double)M
    asm.fdiv_d(18, 15, 17)            # d18 = mean_tau
    asm.str_d(18, 23, 8)              # out[1] = mean_tau

    asm.ldr_d_lit(19, "s_zero")       # ss = 0
    asm.ldr_d_lit(20, "s_zero")       # cov1 = 0
    asm.movz(10, 0)
    asm.label("_m2_mom_loop")
    asm.cmp(10, 20)
    asm.b_cond("hs", "_m2_mom_done")
    asm.ldr_d_reg_lsl3(0, 24, 10)
    asm.fsub_d(0, 0, 18)              # d0
    asm.fmadd_d(19, 0, 0, 19)         # ss += d0^2
    asm.add_imm(11, 10, 1)
    asm.cmp(11, 20)
    asm.b_cond("hs", "_m2_mom_next")
    asm.ldr_d_reg_lsl3(1, 24, 11)
    asm.fsub_d(1, 1, 18)              # d1
    asm.fmadd_d(20, 0, 1, 20)         # cov1 += d0 * d1
    asm.label("_m2_mom_next")
    asm.add_imm(10, 10, 1)
    asm.b("_m2_mom_loop")

    asm.label("_m2_mom_done")
    asm.fdiv_d(21, 19, 17)            # var_tau = ss / M
    asm.str_d(21, 23, 16)             # out[2] = var_tau
    asm.ldr_d_lit(22, "s_zero")       # disp = 0
    asm.fcmp_d_zero(18)
    asm.b_cond("le", "_m2_disp_z")
    asm.fmul_d(0, 18, 18)
    asm.fdiv_d(22, 21, 0)
    asm.label("_m2_disp_z")
    asm.str_d(22, 23, 24)             # out[3] = dispersion

    asm.ldr_d_lit(23, "s_zero")       # lag1 = 0
    asm.fcmp_d_zero(19)
    asm.b_cond("le", "_m2_lag_z")
    asm.cmp_imm(20, 2)
    asm.b_cond("lo", "_m2_lag_z")
    asm.fdiv_d(23, 20, 19)
    asm.label("_m2_lag_z")
    asm.str_d(23, 23, 32)             # out[4] = lag1_ac

    # Pass 4: O(M log M) in-place heapsort + 2-wide NEON KS supremum scan (inlined exp!)
    asm.mov(0, 27)
    asm.mov(1, 20)
    asm.bl("_heapsort_f64")

    asm.adr(14, "c_exp_tbl")
    asm.ldr_d_lit(8, "s_zero")        # d8 = ks = 0.0
    asm.ldr_q_lit(9, "v_one")         # v9 = [1.0, 1.0]
    asm.ucvtf_d_x(10, 20)
    asm.fdiv_d(10, 9, 10)             # d10 = inv_m = 1.0 / M
    asm.movz(10, 0)                   # k = 0
    asm.label("_m2_ks_loop")
    asm.add_imm(11, 10, 1)
    asm.cmp(11, 20)
    asm.b_cond("hs", "_m2_ks_tail")
    asm.add(12, 27, 10, shift_lsl=3)
    asm.ldr_q(0, 12, 0)
    asm.fneg_2d(0, 0)
    _emit_inline_exp_2d_body(asm, tbl_reg=14)
    asm.fsub_2d(0, 9, 0)              # v0 = [F0, F1] = 1 - exp(-sorted)
    asm.dup_d_elem1(1, 0)             # d1 = F1

    # Lane 0: k and k+1
    asm.ucvtf_d_x(2, 10)
    asm.fmul_d(2, 2, 10)              # k / M
    asm.add_imm(11, 10, 1)
    asm.ucvtf_d_x(3, 11)
    asm.fmul_d(3, 3, 10)              # (k+1) / M
    asm.fsub_d(4, 2, 0)
    asm.fabs_d(4, 4)
    asm.fsub_d(5, 3, 0)
    asm.fabs_d(5, 5)
    asm.fmax_d(8, 8, 4)
    asm.fmax_d(8, 8, 5)

    # Lane 1: k+1 and k+2
    asm.add_imm(12, 10, 2)
    asm.ucvtf_d_x(4, 12)
    asm.fmul_d(4, 4, 10)              # (k+2) / M
    asm.fsub_d(5, 3, 1)
    asm.fabs_d(5, 5)
    asm.fsub_d(6, 4, 1)
    asm.fabs_d(6, 6)
    asm.fmax_d(8, 8, 5)
    asm.fmax_d(8, 8, 6)

    asm.add_imm(10, 10, 2)
    asm.b("_m2_ks_loop")

    asm.label("_m2_ks_tail")
    asm.cmp(10, 20)
    asm.b_cond("hs", "_m2_ks_done")
    asm.ldr_d_reg_lsl3(0, 27, 10)
    asm.fneg_d(0, 0)
    asm.bl("_scalar_exp")
    asm.ldr_d_lit(1, "s_one")
    asm.fsub_d(0, 1, 0)
    asm.ucvtf_d_x(2, 10)
    asm.fmul_d(2, 2, 10)
    asm.add_imm(11, 10, 1)
    asm.ucvtf_d_x(3, 11)
    asm.fmul_d(3, 3, 10)
    asm.fsub_d(4, 2, 0)
    asm.fabs_d(4, 4)
    asm.fsub_d(5, 3, 0)
    asm.fabs_d(5, 5)
    asm.fmax_d(8, 8, 4)
    asm.fmax_d(8, 8, 5)

    asm.label("_m2_ks_done")
    asm.str_d(8, 23, 0)               # out[0] = ks_stat

    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_mode3_biv_eval(asm: Arm64Asm) -> None:
    """Mode 3: Zero-call inlined 2-wide NEON Bivariate 2x2 Hawkes LL + exact 10-element gradient + rho(G)."""
    asm.label("_run_mode3")
    asm.stp_pre(FP, LR, SP, -16)

    asm.ldr(19, WS, WS_N_EV)
    asm.ldr(20, WS, WS_N_PAR)
    asm.ldr(21, WS, WS_T_PTR)          # t_ptr
    asm.add(22, 21, 19, shift_lsl=3)   # m_ptr
    asm.add(23, 22, 19, shift_lsl=3)   # p_base (10 * M SoA)
    asm.ldr(24, WS, WS_OUT_DATA)       # out_data (12 * M SoA)
    asm.movz(25, 0)                    # k = 0

    asm.label("_m3_param_loop")
    asm.cmp(25, 20)
    asm.b_cond("hs", "_m3_done")

    # Load 10 params for index k: mu0, mu1, a00, a01, a10, a11, b00, b01, b10, b11
    def _ld_param(dreg: int, col: int) -> None:
        asm.movz(12, col)
        asm.mul(12, 12, 20)
        asm.add(12, 12, 25)
        asm.ldr_d_reg_lsl3(dreg, 23, 12)

    _ld_param(0, 0)
    asm.str_d(0, WS, WS_BIV_MU0)
    _ld_param(0, 1)
    asm.str_d(0, WS, WS_BIV_MU1)
    _ld_param(8, 2)
    _ld_param(1, 3)
    asm.ins_d_from_d0(8, 1, 1)   # v8 = va0 = [a00, a01]
    _ld_param(9, 4)
    _ld_param(1, 5)
    asm.ins_d_from_d0(9, 1, 1)   # v9 = va1 = [a10, a11]
    _ld_param(10, 6)
    _ld_param(1, 7)
    asm.ins_d_from_d0(10, 1, 1)  # vb0 = [b00, b01]
    asm.str_q(10, WS, WS_BIV_VB0)
    asm.fneg_2d(10, 10)          # v10 = -vb0
    _ld_param(11, 8)
    _ld_param(1, 9)
    asm.ins_d_from_d0(11, 1, 1)  # vb1 = [b10, b11]
    asm.str_q(11, WS, WS_BIV_VB1)
    asm.fneg_2d(11, 11)          # v11 = -vb1

    # Zero state & accumulators: v12=A0, v13=A1, v14=B0, v15=B1, v16=sAw0, v17=sAw1, v18=sBw0, v19=sBw1
    for r in range(12, 20):
        asm.eor_v16b(r, r, r)
    asm.ldr_q_lit(20, "v_inc0")   # [1.0, 0.0]
    asm.ldr_q_lit(21, "v_inc1")   # [0.0, 1.0]
    asm.ldr_d(22, WS, WS_BIV_MU0)  # d22 = mu0
    asm.ldr_d(23, WS, WS_BIV_MU1)  # d23 = mu1
    asm.ldr_d_lit(24, "s_zero")   # d24 = ll
    asm.ldr_d_lit(25, "s_zero")   # d25 = sw0
    asm.ldr_d_lit(26, "s_zero")   # d26 = sw1
    asm.ldr_d_lit(27, "s_zero")   # d27 = cnt0
    asm.ldr_d_lit(28, "s_zero")   # d28 = cnt1
    asm.ldr_d_lit(29, "s_one")    # d29 = 1.0
    asm.ldr_d_lit(30, "s_half")   # d30 = 0.5

    asm.mov(10, 21)               # t_cur
    asm.mov(11, 22)               # m_cur
    asm.movz(12, 0)               # i = 0
    asm.adr(13, "c_exp_tbl")
    asm.adr(14, "c_log_tbl")

    asm.label("_m3_ev_loop")
    asm.cmp(12, 19)
    asm.b_cond("hs", "_m3_ev_done")

    asm.ldr_d_post(0, 10, 8)      # d0 = t[i]
    asm.cbz(12, "_m3_first_ev")
    asm.fsub_d(1, 0, 31)          # dt
    asm.fmov_d(31, 0)
    asm.dup_2d_elem0(3, 1)        # v3 = vdt
    asm.str_q(3, WS, WS_BIV_VA0)  # save vdt across inlined exp

    asm.fmul_2d(0, 10, 3)         # -vb0 * dt
    _emit_inline_exp_2d_body(asm, tbl_reg=13)
    asm.ldr_q(3, WS, WS_BIV_VA0)  # reload vdt
    asm.fmul_2d(12, 0, 12)        # A0 *= E0
    asm.fmul_2d(14, 0, 14)        # E0 * B0
    asm.fmls_2d(14, 3, 12)        # B0 = E0*B0 - dt*A0

    asm.fmul_2d(0, 11, 3)         # -vb1 * dt
    _emit_inline_exp_2d_body(asm, tbl_reg=13)
    asm.ldr_q(3, WS, WS_BIV_VA0)
    asm.fmul_2d(13, 0, 13)        # A1 *= E1
    asm.fmul_2d(15, 0, 15)        # E1 * B1
    asm.fmls_2d(15, 3, 13)        # B1 = E1*B1 - dt*A1
    asm.b("_m3_eval_mark")

    asm.label("_m3_first_ev")
    asm.fmov_d(31, 0)             # t_prev = t[0]

    asm.label("_m3_eval_mark")
    asm.ldr_d_post(0, 11, 8)      # d0 = mark[i]
    asm.fcmp_d(0, 30)             # mark < 0.5 ?
    asm.b_cond("ge", "_m3_mark1")

    # Mark 0 (buyer-initiated)
    asm.fmul_2d(1, 8, 12)         # va0 * vA0
    asm.faddp_d(0, 1)             # a00*A00 + a01*A01
    asm.fadd_d(0, 0, 22)          # lam = mu0 + ...
    asm.fdiv_d(1, 29, 0)          # w = 1 / lam
    asm.fadd_d(25, 25, 1)         # sw0 += w
    asm.dup_2d_elem0(2, 1)        # vw
    asm.fmla_2d(16, 12, 2)        # sAw0 += A0 * w
    asm.fmla_2d(18, 14, 2)        # sBw0 += B0 * w
    asm.dup_2d_elem0(0, 0)
    _emit_inline_log_2d_body(asm, tbl_reg=14)
    asm.fadd_d(24, 24, 0)         # ll += ln(lam)
    asm.fadd_2d(12, 12, 20)       # A0 += [1, 0]
    asm.fadd_2d(13, 13, 20)       # A1 += [1, 0]
    asm.fadd_d(27, 27, 29)        # cnt0 += 1
    asm.b("_m3_ev_next")

    # Mark 1 (seller-initiated)
    asm.label("_m3_mark1")
    asm.fmul_2d(1, 9, 13)         # va1 * vA1
    asm.faddp_d(0, 1)             # a10*A10 + a11*A11
    asm.fadd_d(0, 0, 23)          # lam = mu1 + ...
    asm.fdiv_d(1, 29, 0)          # w = 1 / lam
    asm.fadd_d(26, 26, 1)         # sw1 += w
    asm.dup_2d_elem0(2, 1)
    asm.fmla_2d(17, 13, 2)        # sAw1 += A1 * w
    asm.fmla_2d(19, 15, 2)        # sBw1 += B1 * w
    asm.dup_2d_elem0(0, 0)
    _emit_inline_log_2d_body(asm, tbl_reg=14)
    asm.fadd_d(24, 24, 0)         # ll += ln(lam)
    asm.fadd_2d(12, 12, 21)       # A0 += [0, 1]
    asm.fadd_2d(13, 13, 21)       # A1 += [0, 1]
    asm.fadd_d(28, 28, 29)        # cnt1 += 1

    asm.label("_m3_ev_next")
    asm.add_imm(12, 12, 1)
    asm.b("_m3_ev_loop")

    # End-of-window compensator & 12 outputs (with cancellation-free small-arg guard!)
    asm.label("_m3_ev_done")
    asm.ldr_d(0, WS, WS_T_WIN)
    asm.fsub_d(1, 0, 31)          # dt_T
    asm.dup_2d_elem0(3, 1)
    asm.str_q(3, WS, WS_BIV_VA0)

    asm.fmul_2d(0, 10, 3)
    asm.bl("_neon_exp_2d")        # E0_T
    asm.ldr_q(3, WS, WS_BIV_VA0)
    asm.fmul_2d(12, 0, 12)        # S0
    asm.fmul_2d(14, 0, 14)
    asm.fmls_2d(14, 3, 12)        # T0

    asm.fmul_2d(0, 11, 3)
    asm.bl("_neon_exp_2d")        # E1_T
    asm.ldr_q(3, WS, WS_BIV_VA0)
    asm.fmul_2d(13, 0, 13)        # S1
    asm.fmul_2d(15, 0, 15)
    asm.fmls_2d(15, 3, 13)        # T1

    # vcnt = [cnt0, cnt1] -> v20; save counts to WS_BIV_CNT
    asm.str_d(27, WS, WS_BIV_CNT + 0)
    asm.str_d(28, WS, WS_BIV_CNT + 8)
    asm.fmov_d(20, 27)
    asm.ins_d_from_d0(20, 1, 28)
    asm.fsub_2d(12, 20, 12)       # vn0 = vcnt - S0
    asm.fsub_2d(13, 20, 13)       # vn1 = vcnt - S1
    asm.str_q(12, WS, WS_VLL)     # temp vn0
    asm.str_q(13, WS, WS_VLL_B)   # temp vn1

    asm.ldr_q_lit(0, "v_one")
    asm.ldr_q(1, WS, WS_BIV_VB0)
    asm.ldr_q(2, WS, WS_BIV_VB1)
    asm.fdiv_2d(1, 0, 1)          # v1 = vib0
    asm.fdiv_2d(2, 0, 2)          # v2 = vib1

    # Fast K0_0, K1_0, K0_1, K1_1
    asm.fmul_2d(3, 12, 1)         # K0_0 = vn0 * vib0
    asm.str_q(3, WS, WS_K0_2D)
    asm.fmul_2d(4, 3, 1)
    asm.fmla_2d(4, 14, 1)         # K1_0 = vn0*vib0^2 + T0*vib0
    asm.str_q(4, WS, WS_K1_2D)

    asm.fmul_2d(3, 13, 2)         # K0_1 = vn1 * vib1
    asm.str_q(3, WS, WS_K0_2D_B)
    asm.fmul_2d(4, 3, 2)
    asm.fmla_2d(4, 15, 2)         # K1_1 = vn1*vib1^2 + T1*vib1
    asm.str_q(4, WS, WS_K1_2D_B)

    # Small-arg cancellation refinement for each (d, j) in ((0,0), (0,1), (1,0), (1,1))
    for d_idx, vb_off, vn_off, k0_off, k1_off in (
        (0, WS_BIV_VB0, WS_VLL, WS_K0_2D, WS_K1_2D),
        (1, WS_BIV_VB1, WS_VLL_B, WS_K0_2D_B, WS_K1_2D_B),
    ):
        for j_idx in (0, 1):
            lbl_call = f"_m3_ref_call_{d_idx}_{j_idx}"
            lbl_skip = f"_m3_ref_skip_{d_idx}_{j_idx}"
            asm.ldr_d(4, WS, WS_BIV_CNT + j_idx * 8)  # cnt_j
            asm.fcmp_d_zero(4)
            asm.b_cond("le", lbl_skip)
            asm.ldr_d(0, WS, WS_T_WIN)
            asm.ldr_d(1, 21, 0)         # t[0]
            asm.fsub_d(0, 0, 1)         # u_max = T - t[0]
            asm.ldr_d(1, WS, vb_off + j_idx * 8)
            asm.fmul_d(2, 1, 0)         # b_dj * u_max
            asm.ldr_d_lit(3, "s_tenth")
            asm.fcmp_d(2, 3)
            asm.b_cond("ls", lbl_call)
            asm.ldr_d(5, WS, vn_off + j_idx * 8)
            asm.fmul_d(4, 4, 3)         # 0.1 * cnt_j
            asm.fcmp_d(5, 4)
            asm.b_cond("pl", lbl_skip)
            asm.label(lbl_call)
            asm.mov(0, 21)              # t_ptr
            asm.mov(1, 19)              # N
            asm.mov(2, 22)              # marks_ptr
            asm.movz(3, j_idx)          # target_mark
            asm.ldr_d(0, WS, WS_T_WIN)
            asm.ldr_d(1, WS, vb_off + j_idx * 8)
            asm.bl("_exact_comp_k012")
            asm.str_d(0, WS, k0_off + j_idx * 8)
            asm.str_d(1, WS, k1_off + j_idx * 8)
            asm.label(lbl_skip)

    asm.ldr_q_lit(0, "v_one")
    asm.ldr_q(1, WS, WS_BIV_VB0)
    asm.ldr_q(2, WS, WS_BIV_VB1)
    asm.fdiv_2d(1, 0, 1)          # vib0
    asm.fdiv_2d(2, 0, 2)          # vib1
    asm.fmul_2d(3, 8, 1)          # v3 = vg0 = va0 / vb0
    asm.fmul_2d(4, 9, 2)          # v4 = vg1 = va1 / vb1
    asm.ldr_q(12, WS, WS_K0_2D)
    asm.ldr_q(13, WS, WS_K0_2D_B)
    asm.ldr_q(14, WS, WS_K1_2D)
    asm.ldr_q(15, WS, WS_K1_2D_B)

    # ll -= (mu0+mu1)*T + sum(va0*K0_0) + sum(va1*K0_1)
    asm.ldr_d(5, WS, WS_T_WIN)
    asm.fadd_d(6, 22, 23)
    asm.fmsub_d(24, 6, 5, 24)
    asm.fmul_2d(6, 8, 12)
    asm.faddp_d(6, 6)
    asm.fsub_d(24, 24, 6)
    asm.fmul_2d(6, 9, 13)
    asm.faddp_d(6, 6)
    asm.fsub_d(24, 24, 6)         # d24 = final ll

    # Spectral radius rho = 0.5 * ((g00 + g11) + sqrt((g00 - g11)^2 + 4*g01*g10))
    asm.fmov_d(5, 3)              # g00
    asm.dup_d_elem1(6, 3)         # g01
    asm.fmov_d(7, 4)              # g10
    asm.dup_d_elem1(20, 4)        # g11
    asm.fsub_d(21, 5, 20)
    asm.fmul_d(21, 21, 21)        # (g00 - g11)^2
    asm.ldr_d_lit(22, "s_four")
    asm.fmul_d(22, 22, 6)
    asm.fmadd_d(21, 22, 7, 21)    # disc
    asm.ldr_d_lit(22, "s_zero")
    asm.fmax_d(21, 21, 22)
    asm.fsqrt_d(21, 21)
    asm.fadd_d(22, 5, 20)
    asm.fadd_d(22, 22, 21)
    asm.fmul_d(22, 22, 30)        # d22 = rho

    # Gradients: da = sAw - K0, db = va * (sBw + K1)
    asm.fsub_2d(16, 16, 12)       # da0
    asm.fsub_2d(17, 17, 13)       # da1
    asm.fadd_2d(18, 18, 14)
    asm.fmul_2d(18, 8, 18)        # db0
    asm.fadd_2d(19, 19, 15)
    asm.fmul_2d(19, 9, 19)        # db1

    # d_mu0 = sw0 - T, d_mu1 = sw1 - T
    asm.ldr_d(5, WS, WS_T_WIN)
    asm.fsub_d(25, 25, 5)
    asm.fsub_d(26, 26, 5)

    # Store all 12 SoA columns at index k (x25)
    def _st_out(dreg: int, col: int) -> None:
        asm.movz(12, col)
        asm.mul(12, 12, 20)
        asm.add(12, 12, 25)
        asm.str_d_reg_lsl3(dreg, 24, 12)

    _st_out(24, 0)  # ll
    _st_out(22, 1)  # rho
    _st_out(25, 2)  # d_mu0
    _st_out(26, 3)  # d_mu1
    _st_out(16, 4)  # d_a00
    asm.dup_d_elem1(0, 16)
    _st_out(0, 5)   # d_a01
    _st_out(17, 6)  # d_a10
    asm.dup_d_elem1(0, 17)
    _st_out(0, 7)   # d_a11
    _st_out(18, 8)  # d_b00
    asm.dup_d_elem1(0, 18)
    _st_out(0, 9)   # d_b01
    _st_out(19, 10)  # d_b10
    asm.dup_d_elem1(0, 19)
    _st_out(0, 11)  # d_b11

    asm.add_imm(25, 25, 1)
    asm.b("_m3_param_loop")

    asm.label("_m3_done")
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_mode4_math_probe(asm: Arm64Asm) -> None:
    """Mode 4 (--test-math): directly probe `_neon_exp_2d` & `_neon_log_2d` on N doubles."""
    asm.label("_run_mode4")
    asm.stp_pre(FP, LR, SP, -16)

    asm.ldr(19, WS, WS_N_EV)
    asm.ldr(20, WS, WS_IN_BUF)
    asm.add_imm(20, 20, HEADER_BYTES)  # x_ptr
    asm.ldr(21, WS, WS_OUT_DATA)       # exp_out
    asm.add(22, 21, 19, shift_lsl=3)   # log_out
    asm.movz(23, 0)

    asm.label("_m4_loop")
    asm.add_imm(10, 23, 1)
    asm.cmp(10, 19)
    asm.b_cond("hs", "_m4_tail")
    asm.add(11, 20, 23, shift_lsl=3)
    asm.ldr_q(8, 11, 0)
    _vmov(asm, 0, 8)
    asm.bl("_neon_exp_2d")
    asm.add(12, 21, 23, shift_lsl=3)
    asm.str_q(0, 12, 0)
    _vmov(asm, 0, 8)
    asm.bl("_neon_log_2d")
    asm.add(12, 22, 23, shift_lsl=3)
    asm.str_q(0, 12, 0)
    asm.add_imm(23, 23, 2)
    asm.b("_m4_loop")

    asm.label("_m4_tail")
    asm.cmp(23, 19)
    asm.b_cond("hs", "_m4_done")
    asm.ldr_d_reg_lsl3(8, 20, 23)
    asm.ldr_d_lit(9, "s_one")
    asm.ins_d_from_d0(8, 1, 9)
    _vmov(asm, 0, 8)
    asm.bl("_neon_exp_2d")
    asm.str_d_reg_lsl3(0, 21, 23)
    _vmov(asm, 0, 8)
    asm.bl("_neon_log_2d")
    asm.str_d_reg_lsl3(0, 22, 23)

    asm.label("_m4_done")
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


# ==============================================================================
# PART 5: ENTRY POINT (_start): CLI PARSE, PRIVATE COPY, VALIDATE, DISPATCH, WRITE
# ==============================================================================


def _emit_start(asm: Arm64Asm) -> None:
    asm.label("_start")
    # Save argc (x0) and argv (x1) in callee-saved x19, x20
    asm.mov(19, 0)
    asm.mov(20, 1)

    # Allocate 16 KiB anonymous workspace -> WS (x28)
    asm.mov_imm64(9, WS_SIZE)
    emit_mmap_anon(asm, 9, WS, err_code=EXIT_MMAP_FAIL)

    # Parse CLI: either `<in> <out>` (argc==3) or `--test-math <in> <out>` (argc==4)
    asm.cmp_imm(19, 3)
    asm.b_cond("eq", "_cli_argc3")
    asm.cmp_imm(19, 4)
    asm.b_cond("ne", "_cli_bad_args")

    # Compare argv[1] against "--test-math\0"
    asm.ldr(10, 20, 8)
    asm.adr(11, "str_test_math")
    asm.label("_cli_cmp")
    asm.ldrb(12, 10, 0)
    asm.ldrb(13, 11, 0)
    asm.cmp(12, 13)
    asm.b_cond("ne", "_cli_bad_args")
    asm.cbz(12, "_cli_argc4_ok")
    asm.add_imm(10, 10, 1)
    asm.add_imm(11, 11, 1)
    asm.b("_cli_cmp")

    asm.label("_cli_argc4_ok")
    asm.movz(10, 1)
    asm.str(10, WS, WS_FORCE_M)
    asm.ldr(21, 20, 16)  # in_path
    asm.ldr(22, 20, 24)  # out_path
    asm.b("_cli_done")

    asm.label("_cli_argc3")
    asm.movz(10, 0)
    asm.str(10, WS, WS_FORCE_M)
    asm.ldr(21, 20, 8)   # in_path
    asm.ldr(22, 20, 16)  # out_path
    asm.b("_cli_done")

    asm.label("_cli_bad_args")
    emit_exit(asm, EXIT_BAD_ARGS)

    asm.label("_cli_done")
    asm.str(22, WS, WS_OUT_PATH)

    # Open input, fstat64, static alias fast-fail, and read private RAM copy (NO mutable mmap TOCTOU!)
    asm.mov(0, 21)
    asm.mov(1, 22)
    asm.movz(2, HEADER_BYTES)
    asm.add_imm(3, WS, WS_IN_DEV)
    asm.bl("_open_read_private")
    asm.str(0, WS, WS_IN_BUF)
    asm.str(1, WS, WS_IN_SIZE)
    asm.mov(21, 0)  # x21 = in_buf
    asm.mov(22, 1)  # x22 = in_size

    # Validate 64-byte header
    asm.ldr(10, 21, 0)
    asm.mov_imm64(11, MAGIC_IN)
    asm.cmp(10, 11)
    asm.b_cond("ne", "_bad_hdr")
    asm.ldr(10, 21, 48)
    asm.cbnz(10, "_bad_hdr")
    asm.ldr(10, 21, 56)
    asm.cbnz(10, "_bad_hdr")

    asm.ldr(23, 21, 8)   # x23 = mode
    asm.ldr(24, 21, 16)  # x24 = n_ev
    asm.ldr(25, 21, 24)  # x25 = n_par
    asm.ldr(26, 21, 32)  # x26 = max_iter
    asm.ldr(27, 21, 40)  # x27 = flags
    asm.str(23, WS, WS_MODE)
    asm.str(24, WS, WS_N_EV)
    asm.str(25, WS, WS_N_PAR)
    asm.str(26, WS, WS_MAX_ITER)
    asm.str(27, WS, WS_FLAGS)

    asm.cmp_imm(23, MODE_MATH_PROBE)
    asm.b_cond("hi", "_bad_hdr")
    # Strictly gate Mode 4: require --test-math iff mode == MODE_MATH_PROBE!
    asm.ldr(10, WS, WS_FORCE_M)
    asm.cbz(10, "_hdr_no_test_math")
    asm.cmp_imm(23, MODE_MATH_PROBE)
    asm.b_cond("ne", "_bad_hdr")
    asm.b("_hdr_mode_dispatch")
    asm.label("_hdr_no_test_math")
    asm.cmp_imm(23, MODE_MATH_PROBE)
    asm.b_cond("eq", "_bad_hdr")

    asm.label("_hdr_mode_dispatch")
    asm.cmp_imm(23, MODE_UNIV_GRID)
    asm.b_cond("eq", "_hdr_m01")
    asm.cmp_imm(23, MODE_UNIV_MLE)
    asm.b_cond("eq", "_hdr_m01")
    asm.cmp_imm(23, MODE_COMPENSATOR_GOF)
    asm.b_cond("eq", "_hdr_m2")
    asm.cmp_imm(23, MODE_BIV_EVAL)
    asm.b_cond("eq", "_hdr_m3")
    asm.b("_hdr_m4")

    # Mode 0 / 1 header checks
    asm.label("_hdr_m01")
    asm.cmp_imm(24, 2)
    asm.b_cond("lo", "_bad_hdr")
    asm.mov_imm64(10, MAX_EVENTS)
    asm.cmp(24, 10)
    asm.b_cond("hi", "_bad_hdr")
    asm.cbz(25, "_bad_hdr")
    asm.mov_imm64(10, MAX_PARAMS)
    asm.cmp(25, 10)
    asm.b_cond("hi", "_bad_hdr")
    asm.cmp_imm(23, MODE_UNIV_MLE)
    asm.b_cond("ne", "_hdr_m0_sz")
    asm.cbz(26, "_bad_hdr")
    asm.cmp_imm(26, MAX_ITER_LIMIT)
    asm.b_cond("hi", "_bad_hdr")
    asm.lsr_imm(10, 27, 1)
    asm.cbnz(10, "_bad_hdr")
    asm.label("_hdr_m0_sz")
    # expected_in = 64 + (1 + n_ev + 3*n_par)*8
    asm.add_imm(10, 24, 1)
    asm.add(10, 10, 25)
    asm.add(10, 10, 25, shift_lsl=1)
    asm.lsl_imm(10, 10, 3)
    asm.add_imm(10, 10, HEADER_BYTES)
    asm.cmp(22, 10)
    asm.b_cond("ne", "_bad_hdr")
    asm.movz(11, 4)
    asm.cmp_imm(23, MODE_UNIV_MLE)
    asm.b_cond("ne", "_hdr_m0_nout")
    asm.movz(11, 10)
    asm.label("_hdr_m0_nout")
    asm.mul(11, 11, 25)  # n_out_doubles
    asm.b("_hdr_ok")

    # Mode 2 header checks
    asm.label("_hdr_m2")
    asm.cmp_imm(24, 2)
    asm.b_cond("lo", "_bad_hdr")
    asm.mov_imm64(10, MAX_EVENTS)
    asm.cmp(24, 10)
    asm.b_cond("hi", "_bad_hdr")
    asm.cmp_imm(25, 1)
    asm.b_cond("ne", "_bad_hdr")
    asm.add_imm(10, 24, 4)  # 1 + N + 3
    asm.lsl_imm(10, 10, 3)
    asm.add_imm(10, 10, HEADER_BYTES)
    asm.cmp(22, 10)
    asm.b_cond("ne", "_bad_hdr")
    asm.add_imm(11, 24, 7)  # 8 + (N - 1)
    asm.b("_hdr_ok")

    # Mode 3 header checks
    asm.label("_hdr_m3")
    asm.cmp_imm(24, 2)
    asm.b_cond("lo", "_bad_hdr")
    asm.mov_imm64(10, MAX_EVENTS)
    asm.cmp(24, 10)
    asm.b_cond("hi", "_bad_hdr")
    asm.cbz(25, "_bad_hdr")
    asm.mov_imm64(10, MAX_PARAMS)
    asm.cmp(25, 10)
    asm.b_cond("hi", "_bad_hdr")
    # expected_in = 64 + (1 + 2*N + 10*M)*8
    asm.lsl_imm(10, 24, 1)
    asm.add_imm(10, 10, 1)
    asm.movz(12, 10)
    asm.madd(10, 12, 25, 10)
    asm.lsl_imm(10, 10, 3)
    asm.add_imm(10, 10, HEADER_BYTES)
    asm.cmp(22, 10)
    asm.b_cond("ne", "_bad_hdr")
    asm.movz(11, 12)
    asm.mul(11, 11, 25)
    asm.b("_hdr_ok")

    # Mode 4 header checks
    asm.label("_hdr_m4")
    asm.cbz(24, "_bad_hdr")
    asm.mov_imm64(10, MAX_EVENTS)
    asm.cmp(24, 10)
    asm.b_cond("hi", "_bad_hdr")
    asm.lsl_imm(10, 24, 3)
    asm.add_imm(10, 10, HEADER_BYTES)
    asm.cmp(22, 10)
    asm.b_cond("ne", "_bad_hdr")
    asm.lsl_imm(11, 24, 1)  # 2 * N
    asm.b("_hdr_ok")

    asm.label("_bad_hdr")
    emit_exit(asm, EXIT_BAD_HEADER)

    # Header valid! Save n_out_doubles, allocate output buffer, validate input domain
    asm.label("_hdr_ok")
    asm.str(11, WS, WS_N_OUT_DBL)
    asm.lsl_imm(12, 11, 3)
    asm.add_imm(12, 12, HEADER_BYTES)
    asm.str(12, WS, WS_OUT_BYTES)
    emit_mmap_anon(asm, 12, 13, err_code=EXIT_MMAP_FAIL)
    asm.str(13, WS, WS_OUT_BUF)
    asm.add_imm(14, 13, HEADER_BYTES)
    asm.str(14, WS, WS_OUT_DATA)

    asm.cmp_imm(23, MODE_MATH_PROBE)
    asm.b_cond("eq", "_skip_domain_val")

    # Validate ALL input payload doubles are finite (0x7FF mask)
    asm.add_imm(0, 21, HEADER_BYTES)
    asm.sub_imm(1, 22, HEADER_BYTES)
    asm.lsr_imm(1, 1, 3)
    asm.bl("_check_finite_buf")

    # Validate T_win > 0, t[0] >= 0, non-decreasing t[i] >= t[i-1], t[N-1] <= T_win
    asm.add_imm(10, 21, HEADER_BYTES)
    asm.ldr_d(8, 10, 0)         # d8 = T_win
    asm.str_d(8, WS, WS_T_WIN)
    asm.fcmp_d_zero(8)
    asm.b_cond("le", "_dom_err")

    asm.add_imm(10, 10, 8)      # t_ptr
    asm.str(10, WS, WS_T_PTR)
    asm.ldr_d(9, 10, 0)         # t[0]
    asm.fcmp_d_zero(9)
    asm.b_cond("lt", "_dom_err")
    asm.fcmp_d(9, 8)
    asm.b_cond("gt", "_dom_err")

    asm.movz(11, 1)
    asm.label("_val_t_loop")
    asm.cmp(11, 24)
    asm.b_cond("hs", "_val_t_done")
    asm.ldr_d_reg_lsl3(10, 10, 11)  # t[i]
    asm.fcmp_d(10, 9)               # t[i] < t[i-1] -> fail!
    asm.b_cond("lt", "_dom_err")
    asm.fcmp_d(10, 8)               # t[i] > T_win -> fail!
    asm.b_cond("gt", "_dom_err")
    asm.fmov_d(9, 10)
    asm.add_imm(11, 11, 1)
    asm.b("_val_t_loop")

    asm.label("_val_t_done")
    # Mode-specific parameter domain checks
    asm.cmp_imm(23, MODE_UNIV_GRID)
    asm.b_cond("eq", "_val_m01")
    asm.cmp_imm(23, MODE_UNIV_MLE)
    asm.b_cond("eq", "_val_m01")
    asm.cmp_imm(23, MODE_COMPENSATOR_GOF)
    asm.b_cond("eq", "_val_m2")
    asm.b("_val_m3")

    asm.label("_val_m01")
    asm.ldr(10, WS, WS_T_PTR)
    asm.add(10, 10, 24, shift_lsl=3)  # mu_a
    asm.add(11, 10, 25, shift_lsl=3)  # al_a
    asm.add(12, 11, 25, shift_lsl=3)  # be_a
    asm.movz(13, 0)
    asm.label("_val_m01_loop")
    asm.cmp(13, 25)
    asm.b_cond("hs", "_skip_domain_val")
    asm.ldr_d_reg_lsl3(0, 10, 13)     # mu
    asm.ldr_d_reg_lsl3(1, 11, 13)     # al
    asm.ldr_d_reg_lsl3(2, 12, 13)     # be
    asm.fcmp_d_zero(0)
    asm.b_cond("le", "_dom_err")
    asm.fcmp_d_zero(2)
    asm.b_cond("le", "_dom_err")
    asm.cmp_imm(23, MODE_UNIV_GRID)
    asm.b_cond("ne", "_val_m1_al")
    asm.fcmp_d_zero(1)
    asm.b_cond("lt", "_dom_err")
    asm.b("_val_m01_next")
    asm.label("_val_m1_al")
    asm.fcmp_d_zero(1)
    asm.b_cond("le", "_dom_err")
    asm.tbz(27, 0, "_val_m01_next")
    asm.fcmp_d(1, 2)                  # stationary requires al < be
    asm.b_cond("ge", "_dom_err")
    asm.label("_val_m01_next")
    asm.add_imm(13, 13, 1)
    asm.b("_val_m01_loop")

    asm.label("_val_m2")
    asm.ldr(10, WS, WS_T_PTR)
    asm.add(10, 10, 24, shift_lsl=3)
    asm.ldr_d(0, 10, 0)
    asm.ldr_d(1, 10, 8)
    asm.ldr_d(2, 10, 16)
    asm.fcmp_d_zero(0)
    asm.b_cond("le", "_dom_err")
    asm.fcmp_d_zero(1)
    asm.b_cond("lt", "_dom_err")
    asm.fcmp_d_zero(2)
    asm.b_cond("le", "_dom_err")
    asm.b("_skip_domain_val")

    asm.label("_val_m3")
    asm.ldr(10, WS, WS_T_PTR)
    asm.add(10, 10, 24, shift_lsl=3)  # marks
    asm.ldr_d_lit(8, "s_one")
    asm.movz(11, 0)
    asm.label("_val_m3_marks")
    asm.cmp(11, 24)
    asm.b_cond("hs", "_val_m3_pars")
    asm.ldr_d_reg_lsl3(0, 10, 11)
    asm.fcmp_d_zero(0)
    asm.b_cond("eq", "_val_m3_mok")
    asm.fcmp_d(0, 8)
    asm.b_cond("ne", "_dom_err")
    asm.label("_val_m3_mok")
    asm.add_imm(11, 11, 1)
    asm.b("_val_m3_marks")

    asm.label("_val_m3_pars")
    asm.add(10, 10, 24, shift_lsl=3)  # p_base (10 * M)
    asm.movz(11, 0)                   # col = 0..9
    asm.label("_val_m3_col")
    asm.cmp_imm(11, 10)
    asm.b_cond("hs", "_skip_domain_val")
    asm.movz(12, 0)                   # k = 0..M-1
    asm.label("_val_m3_k")
    asm.cmp(12, 25)
    asm.b_cond("hs", "_val_m3_col_next")
    asm.mul(13, 11, 25)
    asm.add(13, 13, 12)
    asm.ldr_d_reg_lsl3(0, 10, 13)
    asm.cmp_imm(11, 2)
    asm.b_cond("lo", "_val_m3_pos")
    asm.cmp_imm(11, 6)
    asm.b_cond("hs", "_val_m3_pos")
    asm.fcmp_d_zero(0)
    asm.b_cond("lt", "_dom_err")
    asm.b("_val_m3_k_next")
    asm.label("_val_m3_pos")
    asm.fcmp_d_zero(0)
    asm.b_cond("le", "_dom_err")
    asm.label("_val_m3_k_next")
    asm.add_imm(12, 12, 1)
    asm.b("_val_m3_k")
    asm.label("_val_m3_col_next")
    asm.add_imm(11, 11, 1)
    asm.b("_val_m3_col")

    asm.label("_dom_err")
    emit_exit(asm, EXIT_DOMAIN_ERR)

    # ---------------- Pre-touch Output & Mode 2 Scratch Outside Timer ----------------
    asm.label("_skip_domain_val")
    asm.ldr(0, WS, WS_OUT_BUF)
    asm.ldr(1, WS, WS_OUT_BYTES)
    asm.bl("_pretouch_buf")

    asm.movz(10, 0)
    asm.str(10, WS, WS_SCRATCH)
    asm.str(10, WS, WS_SCRATCH_SZ)
    asm.ldr(10, WS, WS_MODE)
    asm.cmp_imm(10, MODE_COMPENSATOR_GOF)
    asm.b_cond("ne", "_skip_m2_alloc")
    asm.ldr(10, WS, WS_N_EV)
    asm.sub_imm(10, 10, 1)
    asm.lsl_imm(11, 10, 4)            # 16 * (N - 1) bytes
    asm.str(11, WS, WS_SCRATCH_SZ)
    emit_mmap_anon(asm, 11, 12, err_code=EXIT_MMAP_FAIL)
    asm.str(12, WS, WS_SCRATCH)
    asm.mov(0, 12)
    asm.ldr(1, WS, WS_SCRATCH_SZ)
    asm.bl("_pretouch_buf")
    asm.label("_skip_m2_alloc")

    # ---------------- Compute-Only Timed Section ----------------
    asm.movz(10, 0)
    asm.str(10, WS, WS_STATUS)

    asm.mrs_cntfrq(10)
    asm.str(10, WS, WS_CNTFRQ)
    asm.isb()
    asm.mrs_cntvct(10)
    asm.str(10, WS, WS_T0)

    asm.ldr(10, WS, WS_MODE)
    asm.cmp_imm(10, MODE_UNIV_GRID)
    asm.b_cond("eq", "_disp_m0")
    asm.cmp_imm(10, MODE_UNIV_MLE)
    asm.b_cond("eq", "_disp_m1")
    asm.cmp_imm(10, MODE_COMPENSATOR_GOF)
    asm.b_cond("eq", "_disp_m2")
    asm.cmp_imm(10, MODE_BIV_EVAL)
    asm.b_cond("eq", "_disp_m3")
    asm.bl("_run_mode4")
    asm.b("_compute_done")

    asm.label("_disp_m0")
    asm.bl("_run_mode0")
    asm.b("_compute_done")
    asm.label("_disp_m1")
    asm.bl("_run_mode1")
    asm.b("_compute_done")
    asm.label("_disp_m2")
    asm.bl("_run_mode2")
    asm.b("_compute_done")
    asm.label("_disp_m3")
    asm.bl("_run_mode3")

    asm.label("_compute_done")
    asm.isb()
    asm.mrs_cntvct(11)
    asm.ldr(10, WS, WS_T0)
    asm.sub(11, 11, 10)  # x11 = elapsed compute ticks

    # Unmap Mode 2 scratch outside the compute timer
    asm.ldr(10, WS, WS_SCRATCH)
    asm.cbz(10, "_skip_m2_free")
    asm.stp_pre(11, 11, SP, -16)
    asm.mov(0, 10)
    asm.ldr(1, WS, WS_SCRATCH_SZ)
    asm.movz(16, SYS_MUNMAP)
    asm.svc(0x80)
    asm.ldp_post(11, 12, SP, 16)
    asm.label("_skip_m2_free")

    # Strict finiteness guard on ALL outputs (except MODE_MATH_PROBE)
    asm.ldr(10, WS, WS_MODE)
    asm.cmp_imm(10, MODE_MATH_PROBE)
    asm.b_cond("eq", "_skip_out_fin")
    asm.stp_pre(11, 11, SP, -16)
    asm.ldr(0, WS, WS_OUT_DATA)
    asm.ldr(1, WS, WS_N_OUT_DBL)
    asm.bl("_check_finite_buf")
    asm.ldp_post(11, 12, SP, 16)

    asm.label("_skip_out_fin")
    # Populate 64-byte output header
    asm.ldr(12, WS, WS_OUT_BUF)
    asm.mov_imm64(10, MAGIC_OUT)
    asm.str(10, 12, 0)
    asm.ldr(10, WS, WS_MODE)
    asm.str(10, 12, 8)
    asm.ldr(10, WS, WS_N_EV)
    asm.str(10, 12, 16)
    asm.ldr(10, WS, WS_N_PAR)
    asm.str(10, 12, 24)
    asm.str(11, 12, 32)  # compute_ticks
    asm.ldr(10, WS, WS_CNTFRQ)
    asm.str(10, 12, 40)
    asm.ldr(10, WS, WS_N_OUT_DBL)
    asm.str(10, 12, 48)
    asm.ldr(10, WS, WS_STATUS)
    asm.str(10, 12, 56)

    # TOCTOU-free write output (open WITHOUT O_TRUNC -> fstat64 alias check -> ftruncate -> write)
    asm.ldr(0, WS, WS_OUT_PATH)
    asm.ldr(1, WS, WS_OUT_BUF)
    asm.ldr(2, WS, WS_OUT_BYTES)
    asm.ldr(3, WS, WS_IN_DEV)
    asm.ldr(4, WS, WS_IN_INO)
    asm.bl("_write_file")

    emit_exit(asm, 0)


def build(out_path: pathlib.Path) -> dict:
    asm = Arm64Asm()
    _add_rodata_constants(asm)

    # Entry point MUST be at offset 0 of __text
    _emit_start(asm)

    # Core transcendentals & runtime helpers
    _emit_neon_exp_2d(asm)
    _emit_neon_log_2d(asm)
    _emit_phi1_scalar(asm)
    _emit_exact_comp_k012(asm)
    _emit_pretouch_buf(asm)
    _emit_scalar_exp_d0(asm)
    _emit_scalar_log_d0(asm)
    _emit_check_finite_buf(asm)
    _emit_is_buf_finite(asm)
    _emit_solve_spd3(asm)
    _emit_compute_obs_ses(asm)
    _emit_heapsort_f64(asm)
    emit_open_read_private_copy_subroutine(asm)
    emit_write_file_subroutine(asm)

    # Core Hawkes evaluators & modes
    _emit_univ_eval_grad_2d(asm)
    _emit_univ_eval_grad_4d(asm)
    _emit_univ_eval_full_2d(asm)
    _emit_mode0_univ_grid(asm)
    _emit_mode1_univ_mle(asm)
    _emit_mode2_compensator_gof(asm)
    _emit_mode3_biv_eval(asm)
    _emit_mode4_math_probe(asm)

    machine_bytes, code_len = asm.assemble()
    info = emit_macho_arm64(machine_bytes, code_len, out_path, identifier="hawkes_arm64")
    return info


if __name__ == "__main__":
    root = pathlib.Path(__file__).resolve().parent.parent
    out = root / "dist" / "hawkes_arm64"
    res = build(out)
    print(
        f"Built {res['binary']}: total={res['total_bytes']:,} B "
        f"(code={res['code_bytes']:,} B, {res['instruction_count']:,} insns, "
        f"rodata={res['rodata_bytes']:,} B), sha256={res['sha256'][:16]}..."
    )
