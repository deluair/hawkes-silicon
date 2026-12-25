/*
 * Matched NEON-C SIMD baseline for hawkes-silicon.
 * Compiled with: clang -O3 -mcpu=native -Wall -Wextra -Werror
 *
 * Uses explicit ARM64 NEON float64x2_t intrinsics (<arm_neon.h>) on AArch64 with
 * the EXACT same 2-way even/odd Estrin-Horner Cody-Waite exp_2d & split-LN2 centered
 * odd-series ln_2d (generic full-guard routines for Mode 4 `--test-math` and Modes 1-3,
 * plus domain-specialized interleaved 4-wide non-positive exp + positive ln with exact
 * IEEE-754 (lam - lam) NaN-poison guard in Mode 0 `univ_eval_grad_4d`), identical
 * 4-wide Mode 0 grid evaluation + 2-wide Mode 1/2/3 dataflow, identical cancellation-free
 * small-argument Taylor compensator integration, identical pre-touched output & untimed
 * Mode 2 scratch, checked close() returns, and identical CNTVCT_EL0 timer boundaries
 * as dist/hawkes_arm64.
 */

#if !defined(__aarch64__)
#error "baselines/c/hawkes_c_simd.c requires AArch64 NEON intrinsics; compile baselines/c/hawkes_c.c on non-ARM targets."
#endif

#include <arm_neon.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define MAGIC_IN  0x314B57484C49534EULL
#define MAGIC_OUT 0x314F57484C49534EULL
#define HEADER_BYTES 64U
#define MAX_EVENTS 2000000ULL
#define MAX_PARAMS 65536ULL
#define MAX_ITER_LIMIT 256ULL
#define MAX_INPUT_BYTES (256ULL * 1024ULL * 1024ULL)

#define MODE_UNIV_GRID       0ULL
#define MODE_UNIV_MLE        1ULL
#define MODE_COMPENSATOR_GOF 2ULL
#define MODE_BIV_EVAL        3ULL
#define MODE_MATH_PROBE      4ULL

#define FLAG_STATIONARY 1ULL

#define EXIT_OK          0
#define EXIT_BAD_ARGS    1
#define EXIT_IN_IO       2
#define EXIT_BAD_HEADER  3
#define EXIT_OUT_OPEN    4
#define EXIT_OUT_WRITE   5
#define EXIT_MMAP_FAIL   6
#define EXIT_ALIAS_GUARD 7
#define EXIT_DOMAIN_ERR  8

static inline uint64_t read_cntvct(void) {
    uint64_t v;
    __asm__ __volatile__("isb\n\tmrs %0, cntvct_el0" : "=r"(v) :: "memory");
    return v;
}

static inline uint64_t read_cntfrq(void) {
    uint64_t v;
    __asm__ __volatile__("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
}

static inline int is_finite_f64(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return (bits & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

static void pretouch_buf(unsigned char *buf, size_t len) {
    if (len == 0) return;
    volatile unsigned char *p = (volatile unsigned char *)buf;
    for (size_t off = 0; off < len; off += 16384U) {
        p[off] = 0;
    }
    p[len - 1U] = 0;
}

/* Exact match to ARM64 `_neon_exp_2d`: Cody-Waite split + 2-way even/odd Horner + split-k scaling. */
static inline float64x2_t neon_exp_2d(float64x2_t x) {
    const float64x2_t vmin = vdupq_n_f64(-746.0);
    const float64x2_t vmax = vdupq_n_f64(709.782712893384);
    const uint64x2_t under = vcgtq_f64(vmin, x);
    const uint64x2_t over = vcgtq_f64(x, vmax);
    x = vmaxq_f64(x, vmin);
    x = vminq_f64(x, vmax);

    const float64x2_t inv_ln2 = vdupq_n_f64(1.44269504088896340736);
    const float64x2_t ln2_hi = vdupq_n_f64(0.6931471803691238);
    const float64x2_t ln2_lo = vdupq_n_f64(1.9082149292705877e-10);

    float64x2_t kf = vrndnq_f64(vmulq_f64(x, inv_ln2));
    int64x2_t ki = vcvtnq_s64_f64(kf);
    float64x2_t r = vfmsq_f64(x, kf, ln2_hi);
    r = vfmsq_f64(r, kf, ln2_lo);

    float64x2_t r2 = vmulq_f64(r, r);
    float64x2_t po = vdupq_n_f64(1.0 / 6227020800.0);
    float64x2_t pe = vdupq_n_f64(1.0 / 479001600.0);
    po = vfmaq_f64(vdupq_n_f64(1.0 / 39916800.0), po, r2);
    pe = vfmaq_f64(vdupq_n_f64(1.0 / 3628800.0),  pe, r2);
    po = vfmaq_f64(vdupq_n_f64(1.0 / 362880.0),   po, r2);
    pe = vfmaq_f64(vdupq_n_f64(1.0 / 40320.0),    pe, r2);
    po = vfmaq_f64(vdupq_n_f64(1.0 / 5040.0),     po, r2);
    pe = vfmaq_f64(vdupq_n_f64(1.0 / 720.0),      pe, r2);
    po = vfmaq_f64(vdupq_n_f64(1.0 / 120.0),      po, r2);
    pe = vfmaq_f64(vdupq_n_f64(1.0 / 24.0),       pe, r2);
    po = vfmaq_f64(vdupq_n_f64(1.0 / 6.0),        po, r2);
    pe = vfmaq_f64(vdupq_n_f64(0.5),              pe, r2);
    po = vfmaq_f64(vdupq_n_f64(1.0),              po, r2);
    pe = vfmaq_f64(vdupq_n_f64(1.0),              pe, r2);
    float64x2_t p = vfmaq_f64(pe, po, r);

    int64x2_t k1 = vshrq_n_s64(ki, 1);
    int64x2_t k2 = vsubq_s64(ki, k1);
    int64x2_t bias = vdupq_n_s64(1023);
    float64x2_t s1 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k1, bias), 52));
    float64x2_t s2 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k2, bias), 52));
    float64x2_t res = vmulq_f64(vmulq_f64(p, s1), s2);

    res = vbslq_f64(under, vdupq_n_f64(0.0), res);
    res = vbslq_f64(over, vdupq_n_f64(INFINITY), res);
    return res;
}

/* Exact match to ARM64 `_neon_log_2d`: full +Inf/NaN/0/neg/subnormal guards + 2-way Horner + split LN2. */
static inline float64x2_t neon_log_2d(float64x2_t x) {
    const uint64x2_t is_neg = vcltzq_f64(x);
    const uint64x2_t is_not_nan = vceqq_f64(x, x);
    const uint64x2_t is_nan = vreinterpretq_u64_u8(vmvnq_u8(vreinterpretq_u8_u64(is_not_nan)));
    const uint64x2_t is_bad = vorrq_u64(is_neg, is_nan);
    const uint64x2_t is_zero = vceqzq_f64(x);
    const float64x2_t vpinf = vdupq_n_f64(INFINITY);
    const uint64x2_t is_pinf = vceqq_f64(x, vpinf);

    const uint64x2_t is_special = vorrq_u64(vorrq_u64(is_bad, is_zero), is_pinf);
    const float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t xs = vbslq_f64(is_special, one, x);

    const float64x2_t dbl_min = vreinterpretq_f64_u64(vdupq_n_u64(0x0010000000000000ULL));
    const uint64x2_t is_sub = vcgtq_f64(dbl_min, xs);
    float64x2_t xn = vbslq_f64(is_sub, vmulq_f64(xs, vdupq_n_f64(18014398509481984.0)), xs);
    float64x2_t e_bias = vbslq_f64(is_sub, vdupq_n_f64(54.0), vdupq_n_f64(0.0));

    int64x2_t sq = vreinterpretq_s64_u64(vdupq_n_u64(0x3FE6A09E667F3BCDULL));
    int64x2_t xi = vreinterpretq_s64_f64(xn);
    int64x2_t e = vshrq_n_s64(vsubq_s64(xi, sq), 52);
    float64x2_t m = vreinterpretq_f64_s64(vsubq_s64(xi, vshlq_n_s64(e, 52)));
    float64x2_t ef = vsubq_f64(vcvtq_f64_s64(e), e_bias);

    float64x2_t z = vdivq_f64(vsubq_f64(m, one), vaddq_f64(m, one));
    float64x2_t s = vmulq_f64(z, z);
    float64x2_t s2 = vmulq_f64(s, s);

    float64x2_t po = vdupq_n_f64(2.0 / 19.0);
    float64x2_t pe = vdupq_n_f64(2.0 / 17.0);
    po = vfmaq_f64(vdupq_n_f64(2.0 / 15.0), po, s2);
    pe = vfmaq_f64(vdupq_n_f64(2.0 / 13.0), pe, s2);
    po = vfmaq_f64(vdupq_n_f64(2.0 / 11.0), po, s2);
    pe = vfmaq_f64(vdupq_n_f64(2.0 / 9.0),  pe, s2);
    po = vfmaq_f64(vdupq_n_f64(2.0 / 7.0),  po, s2);
    pe = vfmaq_f64(vdupq_n_f64(2.0 / 5.0),  pe, s2);
    po = vfmaq_f64(vdupq_n_f64(2.0 / 3.0),  po, s2);
    pe = vfmaq_f64(vdupq_n_f64(2.0),        pe, s2);
    float64x2_t p = vfmaq_f64(pe, po, s);

    const float64x2_t ln2_hi = vdupq_n_f64(0.6931471803691238);
    const float64x2_t ln2_lo = vdupq_n_f64(1.9082149292705877e-10);
    float64x2_t res = vfmaq_f64(vfmaq_f64(vmulq_f64(ef, ln2_lo), p, z), ef, ln2_hi);
    res = vbslq_f64(is_pinf, vpinf, res);
    res = vbslq_f64(is_zero, vdupq_n_f64(-INFINITY), res);
    res = vbslq_f64(is_bad, vdupq_n_f64(NAN), res);
    return res;
}

static inline double neon_exp_scalar(double x) {
    return vgetq_lane_f64(neon_exp_2d(vdupq_n_f64(x)), 0);
}

static inline double neon_log_scalar(double x) {
    return vgetq_lane_f64(neon_log_2d(vdupq_n_f64(x)), 0);
}

static inline double phi1_scalar(double x) {
    static const double c[9] = {
        1.0 / 362880.0, 1.0 / 40320.0, 1.0 / 5040.0, 1.0 / 720.0,
        1.0 / 120.0,    1.0 / 24.0,    1.0 / 6.0,    0.5,         1.0
    };
    double p = c[0];
    for (int i = 1; i < 9; i++) p = c[i] - x * p;
    return p;
}

static inline double phi2_scalar(double x) {
    static const double c[9] = {
        9.0 / 3628800.0, 8.0 / 362880.0, 7.0 / 40320.0, 6.0 / 5040.0,
        5.0 / 720.0,     4.0 / 120.0,    3.0 / 24.0,    2.0 / 6.0,     0.5
    };
    double p = c[0];
    for (int i = 1; i < 9; i++) p = c[i] - x * p;
    return p;
}

static inline double phi3_scalar(double x) {
    static const double c[9] = {
        90.0 / 39916800.0, 72.0 / 3628800.0, 56.0 / 362880.0, 42.0 / 40320.0,
        30.0 / 5040.0,     20.0 / 720.0,     12.0 / 120.0,    6.0 / 24.0,     2.0 / 6.0
    };
    double p = c[0];
    for (int i = 1; i < 9; i++) p = c[i] - x * p;
    return p;
}

static void exact_comp_k012(
    const double *t,
    size_t n,
    const double *marks,
    int target_mark,
    double T,
    double beta,
    double *out_k0,
    double *out_k1,
    double *out_k2
) {
    double k0 = 0.0, k1 = 0.0, k2 = 0.0;
    double inv_b = 1.0 / beta;
    double inv_b2 = inv_b * inv_b;
    double inv_b3 = inv_b2 * inv_b;
    for (size_t i = 0; i < n; i++) {
        if (marks) {
            int mk = (marks[i] >= 0.5) ? 1 : 0;
            if (mk != target_mark) continue;
        }
        double u = T - t[i];
        double x = beta * u;
        if (x <= 0.1) {
            double u2 = u * u;
            k0 += u * phi1_scalar(x);
            k1 += u2 * phi2_scalar(x);
            k2 += (u2 * u) * phi3_scalar(x);
        } else {
            double e = neon_exp_scalar(-x);
            double om = 1.0 - e;
            k0 += om * inv_b;
            k1 += (om - x * e) * inv_b2;
            k2 += (2.0 * om - (2.0 * x + x * x) * e) * inv_b3;
        }
    }
    *out_k0 = k0;
    if (out_k1) *out_k1 = k1;
    if (out_k2) *out_k2 = k2;
}

static unsigned char *read_private_copy(
    const char *in_path,
    const char *out_path,
    size_t *out_size,
    dev_t *out_dev,
    ino_t *out_ino
) {
    int fd;
    do {
        fd = open(in_path, O_RDONLY);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) exit(EXIT_IN_IO);

    struct stat st_in;
    int rc;
    do {
        rc = fstat(fd, &st_in);
    } while (rc < 0 && errno == EINTR);
    if (rc < 0) {
        (void)close(fd);
        exit(EXIT_IN_IO);
    }
    *out_dev = st_in.st_dev;
    *out_ino = st_in.st_ino;

    struct stat st_out;
    if (stat(out_path, &st_out) == 0) {
        if (st_out.st_dev == st_in.st_dev && st_out.st_ino == st_in.st_ino) {
            (void)close(fd);
            exit(EXIT_ALIAS_GUARD);
        }
    }

    if (st_in.st_size < (off_t)HEADER_BYTES || (uint64_t)st_in.st_size > MAX_INPUT_BYTES) {
        (void)close(fd);
        exit(EXIT_IN_IO);
    }
    size_t sz = (size_t)st_in.st_size;
    unsigned char *buf = (unsigned char *)malloc(sz);
    if (!buf) {
        (void)close(fd);
        exit(EXIT_MMAP_FAIL);
    }
    size_t got = 0;
    while (got < sz) {
        ssize_t n = read(fd, buf + got, sz - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            free(buf);
            (void)close(fd);
            exit(EXIT_IN_IO);
        }
        if (n == 0) {
            free(buf);
            (void)close(fd);
            exit(EXIT_IN_IO);
        }
        got += (size_t)n;
    }
    unsigned char probe = 0;
    ssize_t extra;
    do {
        extra = read(fd, &probe, 1);
    } while (extra < 0 && errno == EINTR);
    if (extra != 0) {
        free(buf);
        (void)close(fd);
        exit(EXIT_IN_IO);
    }
    if (close(fd) != 0) {
        free(buf);
        exit(EXIT_IN_IO);
    }
    *out_size = sz;
    return buf;
}

static void write_output_safe(
    const char *out_path,
    const unsigned char *buf,
    size_t len,
    dev_t in_dev,
    ino_t in_ino
) {
    int fd;
    do {
        fd = open(out_path, O_WRONLY | O_CREAT, 0644);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) exit(EXIT_OUT_OPEN);

    struct stat st_out;
    int rc;
    do {
        rc = fstat(fd, &st_out);
    } while (rc < 0 && errno == EINTR);
    if (rc < 0) {
        (void)close(fd);
        exit(EXIT_OUT_OPEN);
    }
    if (st_out.st_dev == in_dev && st_out.st_ino == in_ino) {
        (void)close(fd);
        exit(EXIT_ALIAS_GUARD);
    }
    do {
        rc = ftruncate(fd, 0);
    } while (rc < 0 && errno == EINTR);
    if (rc < 0) {
        (void)close(fd);
        exit(EXIT_OUT_WRITE);
    }
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = write(fd, buf + sent, len - sent);
        if (n < 0) {
            if (errno == EINTR) continue;
            (void)close(fd);
            exit(EXIT_OUT_WRITE);
        }
        if (n == 0) {
            (void)close(fd);
            exit(EXIT_OUT_WRITE);
        }
        sent += (size_t)n;
    }
    if (close(fd) != 0) {
        exit(EXIT_OUT_WRITE);
    }
}

static int solve_spd3(
    double a00, double a01, double a02,
    double a11, double a12, double a22,
    const double rhs[3],
    double x[3]
) {
    if (!(a00 > 1e-18)) return 0;
    double l00 = sqrt(a00);
    double l10 = a01 / l00;
    double l20 = a02 / l00;
    double d1 = a11 - l10 * l10;
    if (!(d1 > 1e-18)) return 0;
    double l11 = sqrt(d1);
    double l21 = (a12 - l20 * l10) / l11;
    double d2 = a22 - l20 * l20 - l21 * l21;
    if (!(d2 > 1e-18)) return 0;
    double l22 = sqrt(d2);
    double y0 = rhs[0] / l00;
    double y1 = (rhs[1] - l10 * y0) / l11;
    double y2 = (rhs[2] - l20 * y0 - l21 * y1) / l22;
    x[2] = y2 / l22;
    x[1] = (y1 - l21 * x[2]) / l11;
    x[0] = (y0 - l10 * x[1] - l20 * x[2]) / l00;
    if (!is_finite_f64(x[0]) || !is_finite_f64(x[1]) || !is_finite_f64(x[2])) return 0;
    return 1;
}

static void compute_obs_ses(
    double alpha, double beta,
    const double h[6],
    double *se_mu, double *se_al, double *se_be, double *se_n
) {
    double i00 = -h[0], i01 = -h[1], i02 = -h[2];
    double i11 = -h[3], i12 = -h[4], i22 = -h[5];
    double e0[3] = {1.0, 0.0, 0.0}, c0[3];
    double e1[3] = {0.0, 1.0, 0.0}, c1[3];
    double e2[3] = {0.0, 0.0, 1.0}, c2[3];
    if (!solve_spd3(i00, i01, i02, i11, i12, i22, e0, c0) ||
        !solve_spd3(i00, i01, i02, i11, i12, i22, e1, c1) ||
        !solve_spd3(i00, i01, i02, i11, i12, i22, e2, c2)) {
        *se_mu = *se_al = *se_be = *se_n = 0.0;
        return;
    }
    *se_mu = c0[0] > 0.0 ? sqrt(c0[0]) : 0.0;
    *se_al = c1[1] > 0.0 ? sqrt(c1[1]) : 0.0;
    *se_be = c2[2] > 0.0 ? sqrt(c2[2]) : 0.0;
    double inv_b = 1.0 / beta;
    double g1 = inv_b;
    double g2 = -alpha * inv_b * inv_b;
    double vn = g1 * g1 * c1[1] + 2.0 * g1 * g2 * c1[2] + g2 * g2 * c2[2];
    *se_n = vn > 0.0 ? sqrt(vn) : 0.0;
}

static void heapsort_f64(double *a, size_t n) {
    if (n < 2) return;
    for (size_t start = n / 2; start > 0; start--) {
        size_t root = start - 1;
        while (2 * root + 1 < n) {
            size_t child = 2 * root + 1;
            if (child + 1 < n && a[child] < a[child + 1]) child++;
            if (a[root] < a[child]) {
                double tmp = a[root]; a[root] = a[child]; a[child] = tmp;
                root = child;
            } else break;
        }
    }
    for (size_t end = n - 1; end > 0; end--) {
        double tmp = a[end]; a[end] = a[0]; a[0] = tmp;
        size_t root = 0;
        while (2 * root + 1 < end) {
            size_t child = 2 * root + 1;
            if (child + 1 < end && a[child] < a[child + 1]) child++;
            if (a[root] < a[child]) {
                double t2 = a[root]; a[root] = a[child]; a[child] = t2;
                root = child;
            } else break;
        }
    }
}

static inline void refine_k012_2d(
    const double *t,
    size_t n,
    double T,
    float64x2_t vbe,
    float64x2_t vNmS0,
    float64x2_t *vK0,
    float64x2_t *vK1,
    float64x2_t *vK2
) {
    double u_max = T - t[0];
    double be_s[2], nms_s[2], k0_s[2], k1_s[2], k2_s[2];
    vst1q_f64(be_s, vbe);
    vst1q_f64(nms_s, vNmS0);
    int need0 = (be_s[0] * u_max <= 0.1 || nms_s[0] < 0.1 * (double)n);
    int need1 = (be_s[1] * u_max <= 0.1 || nms_s[1] < 0.1 * (double)n);
    if (!need0 && !need1) return;
    vst1q_f64(k0_s, *vK0);
    vst1q_f64(k1_s, *vK1);
    if (vK2) vst1q_f64(k2_s, *vK2);
    if (need0) exact_comp_k012(t, n, NULL, 0, T, be_s[0], &k0_s[0], &k1_s[0], vK2 ? &k2_s[0] : NULL);
    if (need1) exact_comp_k012(t, n, NULL, 0, T, be_s[1], &k0_s[1], &k1_s[1], vK2 ? &k2_s[1] : NULL);
    *vK0 = vld1q_f64(k0_s);
    *vK1 = vld1q_f64(k1_s);
    if (vK2) *vK2 = vld1q_f64(k2_s);
}

/* Exact 4-wide (2x float64x2_t) Mode 0 grid evaluator — algorithm-matched to ARM64 `_univ_eval_grad_4d`:
 * domain-specialized interleaved 4-wide non-positive exp (-beta*dt <= 0, omitting +Inf clamp)
 * and positive ln (omitting 5 special-case guards via exact IEEE-754 (lam - lam) NaN-poison guard).
 * Generic neon_exp_2d / neon_log_2d remain intact for Mode 4 (--test-math) and Modes 1-3. */
static void univ_eval_grad_4d(
    const double * restrict t,
    size_t n,
    double T,
    float64x2_t vmuA, float64x2_t vmuB,
    float64x2_t valA, float64x2_t valB,
    float64x2_t vbeA, float64x2_t vbeB,
    float64x2_t *out_llA, float64x2_t *out_llB,
    float64x2_t out_gA[3], float64x2_t out_gB[3]
) {
    const float64x2_t vone = vdupq_n_f64(1.0);
    const float64x2_t vzero = vdupq_n_f64(0.0);
    const float64x2_t vneg_beA = vnegq_f64(vbeA);
    const float64x2_t vneg_beB = vnegq_f64(vbeB);

    const float64x2_t vmin = vdupq_n_f64(-746.0);
    const float64x2_t inv_ln2 = vdupq_n_f64(1.44269504088896340736);
    const float64x2_t ln2_hi = vdupq_n_f64(0.6931471803691238);
    const float64x2_t ln2_lo = vdupq_n_f64(1.9082149292705877e-10);
    const int64x2_t exp_bias = vdupq_n_s64(1023);

    const float64x2_t dbl_min = vreinterpretq_f64_u64(vdupq_n_u64(0x0010000000000000ULL));
    const float64x2_t pow2_54 = vdupq_n_f64(18014398509481984.0);
    const float64x2_t v54 = vdupq_n_f64(54.0);
    const int64x2_t log_sq = vreinterpretq_s64_u64(vdupq_n_u64(0x3FE6A09E667F3BCDULL));

    float64x2_t vAA = vone, vAB = vone;
    float64x2_t vBA = vzero, vBB = vzero;
    float64x2_t vllA = neon_log_2d(vmuA), vllB = neon_log_2d(vmuB);
    float64x2_t swA = vdivq_f64(vone, vmuA), swB = vdivq_f64(vone, vmuB);
    float64x2_t sAwA = vzero, sAwB = vzero;
    float64x2_t sBwA = vzero, sBwB = vzero;

    double t_prev = t[0];
    for (size_t i = 1; i < n; i++) {
        double t_cur = t[i];
        float64x2_t vdt = vdupq_n_f64(t_cur - t_prev);
        t_prev = t_cur;

        /* Interleaved 4-wide non-positive exp(-be*dt <= 0) across pairs A & B */
        float64x2_t xA = vmulq_f64(vneg_beA, vdt);
        float64x2_t xB = vmulq_f64(vneg_beB, vdt);
        uint64x2_t underA = vcgtq_f64(vmin, xA);
        uint64x2_t underB = vcgtq_f64(vmin, xB);
        xA = vmaxq_f64(xA, vmin);
        xB = vmaxq_f64(xB, vmin);

        float64x2_t kfA = vrndnq_f64(vmulq_f64(xA, inv_ln2));
        float64x2_t kfB = vrndnq_f64(vmulq_f64(xB, inv_ln2));
        int64x2_t kiA = vcvtnq_s64_f64(kfA);
        int64x2_t kiB = vcvtnq_s64_f64(kfB);
        float64x2_t rA = vfmsq_f64(vfmsq_f64(xA, kfA, ln2_hi), kfA, ln2_lo);
        float64x2_t rB = vfmsq_f64(vfmsq_f64(xB, kfB, ln2_hi), kfB, ln2_lo);

        float64x2_t r2A = vmulq_f64(rA, rA);
        float64x2_t r2B = vmulq_f64(rB, rB);
        float64x2_t poA = vdupq_n_f64(1.0 / 6227020800.0);
        float64x2_t poB = poA;
        float64x2_t peA = vdupq_n_f64(1.0 / 479001600.0);
        float64x2_t peB = peA;

        float64x2_t c;
        c = vdupq_n_f64(1.0 / 39916800.0); poA = vfmaq_f64(c, poA, r2A); poB = vfmaq_f64(c, poB, r2B);
        c = vdupq_n_f64(1.0 / 3628800.0);  peA = vfmaq_f64(c, peA, r2A); peB = vfmaq_f64(c, peB, r2B);
        c = vdupq_n_f64(1.0 / 362880.0);   poA = vfmaq_f64(c, poA, r2A); poB = vfmaq_f64(c, poB, r2B);
        c = vdupq_n_f64(1.0 / 40320.0);    peA = vfmaq_f64(c, peA, r2A); peB = vfmaq_f64(c, peB, r2B);
        c = vdupq_n_f64(1.0 / 5040.0);     poA = vfmaq_f64(c, poA, r2A); poB = vfmaq_f64(c, poB, r2B);
        c = vdupq_n_f64(1.0 / 720.0);      peA = vfmaq_f64(c, peA, r2A); peB = vfmaq_f64(c, peB, r2B);
        c = vdupq_n_f64(1.0 / 120.0);      poA = vfmaq_f64(c, poA, r2A); poB = vfmaq_f64(c, poB, r2B);
        c = vdupq_n_f64(1.0 / 24.0);       peA = vfmaq_f64(c, peA, r2A); peB = vfmaq_f64(c, peB, r2B);
        c = vdupq_n_f64(1.0 / 6.0);        poA = vfmaq_f64(c, poA, r2A); poB = vfmaq_f64(c, poB, r2B);
        c = vdupq_n_f64(0.5);              peA = vfmaq_f64(c, peA, r2A); peB = vfmaq_f64(c, peB, r2B);
        poA = vfmaq_f64(vone, poA, r2A);   poB = vfmaq_f64(vone, poB, r2B);
        peA = vfmaq_f64(vone, peA, r2A);   peB = vfmaq_f64(vone, peB, r2B);
        float64x2_t pA = vfmaq_f64(peA, poA, rA);
        float64x2_t pB = vfmaq_f64(peB, poB, rB);

        int64x2_t k1A = vshrq_n_s64(kiA, 1), k1B = vshrq_n_s64(kiB, 1);
        int64x2_t k2A = vsubq_s64(kiA, k1A), k2B = vsubq_s64(kiB, k1B);
        float64x2_t s1A = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k1A, exp_bias), 52));
        float64x2_t s1B = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k1B, exp_bias), 52));
        float64x2_t s2A = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k2A, exp_bias), 52));
        float64x2_t s2B = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k2B, exp_bias), 52));
        float64x2_t vEA = vbslq_f64(underA, vzero, vmulq_f64(vmulq_f64(pA, s1A), s2A));
        float64x2_t vEB = vbslq_f64(underB, vzero, vmulq_f64(vmulq_f64(pB, s1B), s2B));

        vAA = vmulq_f64(vEA, vAA);
        vAB = vmulq_f64(vEB, vAB);
        vBA = vfmsq_f64(vmulq_f64(vEA, vBA), vdt, vAA);
        vBB = vfmsq_f64(vmulq_f64(vEB, vBB), vdt, vAB);

        float64x2_t vlamA = vfmaq_f64(vmuA, valA, vAA);
        float64x2_t vlamB = vfmaq_f64(vmuB, valB, vAB);
        float64x2_t vwA = vdivq_f64(vone, vlamA);
        float64x2_t vwB = vdivq_f64(vone, vlamB);

        /* Strict IEEE-754 +Inf/NaN overflow guard: (lam - lam) is +0.0 if finite, qNaN if +Inf/NaN. */
        vllA = vaddq_f64(vllA, vsubq_f64(vlamA, vlamA));
        vllB = vaddq_f64(vllB, vsubq_f64(vlamB, vlamB));

        swA = vaddq_f64(swA, vwA);
        swB = vaddq_f64(swB, vwB);
        sAwA = vfmaq_f64(sAwA, vAA, vwA);
        sAwB = vfmaq_f64(sAwB, vAB, vwB);
        sBwA = vfmaq_f64(sBwA, vBA, vwA);
        sBwB = vfmaq_f64(sBwB, vBB, vwB);
        vAA = vaddq_f64(vAA, vone);
        vAB = vaddq_f64(vAB, vone);

        /* Interleaved 4-wide positive ln(lam > 0) across pairs A & B */
        uint64x2_t is_subA = vcgtq_f64(dbl_min, vlamA);
        uint64x2_t is_subB = vcgtq_f64(dbl_min, vlamB);
        float64x2_t xnA = vbslq_f64(is_subA, vmulq_f64(vlamA, pow2_54), vlamA);
        float64x2_t xnB = vbslq_f64(is_subB, vmulq_f64(vlamB, pow2_54), vlamB);
        float64x2_t ebA = vbslq_f64(is_subA, v54, vzero);
        float64x2_t ebB = vbslq_f64(is_subB, v54, vzero);

        int64x2_t xiA = vreinterpretq_s64_f64(xnA), xiB = vreinterpretq_s64_f64(xnB);
        int64x2_t eA = vshrq_n_s64(vsubq_s64(xiA, log_sq), 52);
        int64x2_t eB = vshrq_n_s64(vsubq_s64(xiB, log_sq), 52);
        float64x2_t mA = vreinterpretq_f64_s64(vsubq_s64(xiA, vshlq_n_s64(eA, 52)));
        float64x2_t mB = vreinterpretq_f64_s64(vsubq_s64(xiB, vshlq_n_s64(eB, 52)));
        float64x2_t efA = vsubq_f64(vcvtq_f64_s64(eA), ebA);
        float64x2_t efB = vsubq_f64(vcvtq_f64_s64(eB), ebB);

        float64x2_t zA = vdivq_f64(vsubq_f64(mA, vone), vaddq_f64(mA, vone));
        float64x2_t zB = vdivq_f64(vsubq_f64(mB, vone), vaddq_f64(mB, vone));
        float64x2_t lsA = vmulq_f64(zA, zA), lsB = vmulq_f64(zB, zB);
        float64x2_t ls2A = vmulq_f64(lsA, lsA), ls2B = vmulq_f64(lsB, lsB);

        float64x2_t lpoA = vdupq_n_f64(2.0 / 19.0), lpoB = lpoA;
        float64x2_t lpeA = vdupq_n_f64(2.0 / 17.0), lpeB = lpeA;
        c = vdupq_n_f64(2.0 / 15.0); lpoA = vfmaq_f64(c, lpoA, ls2A); lpoB = vfmaq_f64(c, lpoB, ls2B);
        c = vdupq_n_f64(2.0 / 13.0); lpeA = vfmaq_f64(c, lpeA, ls2A); lpeB = vfmaq_f64(c, lpeB, ls2B);
        c = vdupq_n_f64(2.0 / 11.0); lpoA = vfmaq_f64(c, lpoA, ls2A); lpoB = vfmaq_f64(c, lpoB, ls2B);
        c = vdupq_n_f64(2.0 / 9.0);  lpeA = vfmaq_f64(c, lpeA, ls2A); lpeB = vfmaq_f64(c, lpeB, ls2B);
        c = vdupq_n_f64(2.0 / 7.0);  lpoA = vfmaq_f64(c, lpoA, ls2A); lpoB = vfmaq_f64(c, lpoB, ls2B);
        c = vdupq_n_f64(2.0 / 5.0);  lpeA = vfmaq_f64(c, lpeA, ls2A); lpeB = vfmaq_f64(c, lpeB, ls2B);
        c = vdupq_n_f64(2.0 / 3.0);  lpoA = vfmaq_f64(c, lpoA, ls2A); lpoB = vfmaq_f64(c, lpoB, ls2B);
        c = vdupq_n_f64(2.0);        lpeA = vfmaq_f64(c, lpeA, ls2A); lpeB = vfmaq_f64(c, lpeB, ls2B);
        float64x2_t lpA = vfmaq_f64(lpeA, lpoA, lsA);
        float64x2_t lpB = vfmaq_f64(lpeB, lpoB, lsB);

        float64x2_t lnA = vfmaq_f64(vfmaq_f64(vmulq_f64(efA, ln2_lo), lpA, zA), efA, ln2_hi);
        float64x2_t lnB = vfmaq_f64(vfmaq_f64(vmulq_f64(efB, ln2_lo), lpB, zB), efB, ln2_hi);
        vllA = vaddq_f64(vllA, lnA);
        vllB = vaddq_f64(vllB, lnB);
    }

    float64x2_t vdtT = vdupq_n_f64(T - t[n - 1]);
    float64x2_t vETA = neon_exp_2d(vmulq_f64(vneg_beA, vdtT));
    float64x2_t vETB = neon_exp_2d(vmulq_f64(vneg_beB, vdtT));
    float64x2_t vS0A = vmulq_f64(vETA, vAA), vS0B = vmulq_f64(vETB, vAB);
    float64x2_t vS1A = vfmsq_f64(vmulq_f64(vETA, vBA), vdtT, vS0A);
    float64x2_t vS1B = vfmsq_f64(vmulq_f64(vETB, vBB), vdtT, vS0B);

    float64x2_t vT = vdupq_n_f64(T);
    float64x2_t vN = vdupq_n_f64((double)n);
    float64x2_t vNmS0A = vsubq_f64(vN, vS0A), vNmS0B = vsubq_f64(vN, vS0B);
    float64x2_t vibA = vdivq_f64(vone, vbeA), vibB = vdivq_f64(vone, vbeB);

    float64x2_t vK0A = vmulq_f64(vNmS0A, vibA);
    float64x2_t vK1A = vfmaq_f64(vmulq_f64(vK0A, vibA), vS1A, vibA);
    refine_k012_2d(t, n, T, vbeA, vNmS0A, &vK0A, &vK1A, NULL);

    float64x2_t vK0B = vmulq_f64(vNmS0B, vibB);
    float64x2_t vK1B = vfmaq_f64(vmulq_f64(vK0B, vibB), vS1B, vibB);
    refine_k012_2d(t, n, T, vbeB, vNmS0B, &vK0B, &vK1B, NULL);

    *out_llA = vfmsq_f64(vfmsq_f64(vllA, vmuA, vT), valA, vK0A);
    out_gA[0] = vsubq_f64(swA, vT);
    out_gA[1] = vsubq_f64(sAwA, vK0A);
    out_gA[2] = vmulq_f64(valA, vaddq_f64(sBwA, vK1A));

    *out_llB = vfmsq_f64(vfmsq_f64(vllB, vmuB, vT), valB, vK0B);
    out_gB[0] = vsubq_f64(swB, vT);
    out_gB[1] = vsubq_f64(sAwB, vK0B);
    out_gB[2] = vmulq_f64(valB, vaddq_f64(sBwB, vK1B));
}

static void univ_eval_2d(
    const double *t,
    size_t n,
    double T,
    float64x2_t vmu,
    float64x2_t val,
    float64x2_t vbe,
    float64x2_t *out_ll,
    float64x2_t out_g[3],
    float64x2_t out_h[6]
) {
    const float64x2_t vone = vdupq_n_f64(1.0);
    const float64x2_t vtwo = vdupq_n_f64(2.0);
    const float64x2_t vneg_be = vnegq_f64(vbe);

    float64x2_t vA = vone;
    float64x2_t vB = vdupq_n_f64(0.0);
    float64x2_t vC = vdupq_n_f64(0.0);
    float64x2_t vll = neon_log_2d(vmu);
    float64x2_t sw = vdivq_f64(vone, vmu);
    float64x2_t sAw = vdupq_n_f64(0.0), sBw = vdupq_n_f64(0.0), sCw = vdupq_n_f64(0.0);
    float64x2_t sw2 = vmulq_f64(sw, sw);
    float64x2_t sAw2 = vdupq_n_f64(0.0), sA2w2 = vdupq_n_f64(0.0);
    float64x2_t sBw2 = vdupq_n_f64(0.0), sABw2 = vdupq_n_f64(0.0), sB2w2 = vdupq_n_f64(0.0);

    for (size_t i = 1; i < n; i++) {
        float64x2_t vdt = vdupq_n_f64(t[i] - t[i - 1]);
        float64x2_t vE = neon_exp_2d(vmulq_f64(vneg_be, vdt));
        float64x2_t vBdec = vmulq_f64(vE, vB);
        vA = vmulq_f64(vE, vA);
        vB = vfmsq_f64(vBdec, vdt, vA);
        if (out_h) {
            float64x2_t vdt2 = vmulq_f64(vdt, vdt);
            vC = vfmaq_f64(vfmsq_f64(vmulq_f64(vE, vC), vmulq_f64(vtwo, vdt), vBdec), vdt2, vA);
        }
        float64x2_t vlam = vfmaq_f64(vmu, val, vA);
        float64x2_t vw = vdivq_f64(vone, vlam);
        vll = vaddq_f64(vll, neon_log_2d(vlam));
        sw = vaddq_f64(sw, vw);
        sAw = vfmaq_f64(sAw, vA, vw);
        sBw = vfmaq_f64(sBw, vB, vw);
        if (out_h) {
            float64x2_t vw2 = vmulq_f64(vw, vw);
            sCw = vfmaq_f64(sCw, vC, vw);
            sw2 = vaddq_f64(sw2, vw2);
            sAw2 = vfmaq_f64(sAw2, vA, vw2);
            sA2w2 = vfmaq_f64(sA2w2, vmulq_f64(vA, vA), vw2);
            sBw2 = vfmaq_f64(sBw2, vB, vw2);
            sABw2 = vfmaq_f64(sABw2, vmulq_f64(vA, vB), vw2);
            sB2w2 = vfmaq_f64(sB2w2, vmulq_f64(vB, vB), vw2);
        }
        vA = vaddq_f64(vA, vone);
    }

    float64x2_t vdtT = vdupq_n_f64(T - t[n - 1]);
    float64x2_t vET = neon_exp_2d(vmulq_f64(vneg_be, vdtT));
    float64x2_t vBdecT = vmulq_f64(vET, vB);
    float64x2_t vS0 = vmulq_f64(vET, vA);
    float64x2_t vS1 = vfmsq_f64(vBdecT, vdtT, vS0);

    float64x2_t vT = vdupq_n_f64(T);
    float64x2_t vN = vdupq_n_f64((double)n);
    float64x2_t vNmS0 = vsubq_f64(vN, vS0);
    float64x2_t vib = vdivq_f64(vone, vbe);
    float64x2_t vib2 = vmulq_f64(vib, vib);

    float64x2_t vK0 = vmulq_f64(vNmS0, vib);
    float64x2_t vK1 = vfmaq_f64(vmulq_f64(vNmS0, vib2), vS1, vib);
    float64x2_t vK2 = vdupq_n_f64(0.0);
    if (out_h) {
        float64x2_t vS2 = vfmaq_f64(
            vfmsq_f64(vmulq_f64(vET, vC), vmulq_f64(vtwo, vdtT), vBdecT),
            vmulq_f64(vdtT, vdtT),
            vS0
        );
        float64x2_t vib3 = vmulq_f64(vib2, vib);
        vK2 = vfmsq_f64(
            vfmaq_f64(vmulq_f64(vmulq_f64(vtwo, vib3), vNmS0), vmulq_f64(vtwo, vib2), vS1),
            vS2,
            vib
        );
        refine_k012_2d(t, n, T, vbe, vNmS0, &vK0, &vK1, &vK2);
    } else {
        refine_k012_2d(t, n, T, vbe, vNmS0, &vK0, &vK1, NULL);
    }

    *out_ll = vfmsq_f64(vfmsq_f64(vll, vmu, vT), val, vK0);
    out_g[0] = vsubq_f64(sw, vT);
    out_g[1] = vsubq_f64(sAw, vK0);
    out_g[2] = vmulq_f64(val, vaddq_f64(sBw, vK1));

    if (out_h) {
        out_h[0] = vnegq_f64(sw2);
        out_h[1] = vnegq_f64(sAw2);
        out_h[2] = vnegq_f64(vmulq_f64(val, sBw2));
        out_h[3] = vnegq_f64(sA2w2);
        out_h[4] = vaddq_f64(vfmsq_f64(sBw, val, sABw2), vK1);
        out_h[5] = vfmsq_f64(vfmsq_f64(vmulq_f64(val, sCw), vmulq_f64(val, val), sB2w2), val, vK2);
    }
}

int main(int argc, char **argv) {
    int force_math = 0;
    const char *in_path = NULL;
    const char *out_path = NULL;
    if (argc == 3) {
        in_path = argv[1];
        out_path = argv[2];
    } else if (argc == 4 && strcmp(argv[1], "--test-math") == 0) {
        force_math = 1;
        in_path = argv[2];
        out_path = argv[3];
    } else {
        return EXIT_BAD_ARGS;
    }

    size_t in_size = 0;
    dev_t in_dev = 0;
    ino_t in_ino = 0;
    unsigned char *in_buf = read_private_copy(in_path, out_path, &in_size, &in_dev, &in_ino);

    uint64_t hdr[8];
    memcpy(hdr, in_buf, HEADER_BYTES);
    uint64_t magic = hdr[0], mode = hdr[1], n_ev = hdr[2], n_par = hdr[3];
    uint64_t max_iter = hdr[4], flags = hdr[5];
    if (magic != MAGIC_IN || hdr[6] != 0 || hdr[7] != 0 || mode > MODE_MATH_PROBE) {
        free(in_buf);
        return EXIT_BAD_HEADER;
    }
    if ((force_math && mode != MODE_MATH_PROBE) || (!force_math && mode == MODE_MATH_PROBE)) {
        free(in_buf);
        return EXIT_BAD_HEADER;
    }

    size_t expected_in = HEADER_BYTES;
    uint64_t n_out_doubles = 0;
    if (mode == MODE_UNIV_GRID || mode == MODE_UNIV_MLE) {
        if (n_ev < 2 || n_ev > MAX_EVENTS || n_par < 1 || n_par > MAX_PARAMS) {
            free(in_buf);
            return EXIT_BAD_HEADER;
        }
        if (mode == MODE_UNIV_MLE && (max_iter < 1 || max_iter > MAX_ITER_LIMIT || (flags & ~1ULL) != 0)) {
            free(in_buf);
            return EXIT_BAD_HEADER;
        }
        expected_in = HEADER_BYTES + (1 + n_ev + 3 * n_par) * 8ULL;
        n_out_doubles = (mode == MODE_UNIV_GRID ? 4ULL : 10ULL) * n_par;
    } else if (mode == MODE_COMPENSATOR_GOF) {
        if (n_ev < 2 || n_ev > MAX_EVENTS || n_par != 1) {
            free(in_buf);
            return EXIT_BAD_HEADER;
        }
        expected_in = HEADER_BYTES + (1 + n_ev + 3) * 8ULL;
        n_out_doubles = 8ULL + (n_ev - 1ULL);
    } else if (mode == MODE_BIV_EVAL) {
        if (n_ev < 2 || n_ev > MAX_EVENTS || n_par < 1 || n_par > MAX_PARAMS) {
            free(in_buf);
            return EXIT_BAD_HEADER;
        }
        expected_in = HEADER_BYTES + (1 + 2 * n_ev + 10 * n_par) * 8ULL;
        n_out_doubles = 12ULL * n_par;
    } else {
        if (n_ev < 1 || n_ev > MAX_EVENTS) {
            free(in_buf);
            return EXIT_BAD_HEADER;
        }
        expected_in = HEADER_BYTES + n_ev * 8ULL;
        n_out_doubles = 2ULL * n_ev;
    }
    if (in_size != expected_in) {
        free(in_buf);
        return EXIT_BAD_HEADER;
    }

    const double *body = (const double *)(in_buf + HEADER_BYTES);
    double T_win = 0.0;
    const double *t_arr = NULL;
    if (mode != MODE_MATH_PROBE) {
        T_win = body[0];
        t_arr = body + 1;
        if (!is_finite_f64(T_win) || T_win <= 0.0) { free(in_buf); return EXIT_DOMAIN_ERR; }
        for (size_t i = 0; i < (size_t)n_ev; i++) {
            double ti = t_arr[i];
            if (!is_finite_f64(ti) || ti < 0.0 || ti > T_win || (i > 0 && ti < t_arr[i - 1])) {
                free(in_buf);
                return EXIT_DOMAIN_ERR;
            }
        }
        if (mode == MODE_UNIV_GRID || mode == MODE_UNIV_MLE) {
            const double *mu_a = t_arr + n_ev;
            const double *al_a = mu_a + n_par;
            const double *be_a = al_a + n_par;
            for (size_t k = 0; k < (size_t)n_par; k++) {
                if (!is_finite_f64(mu_a[k]) || !is_finite_f64(al_a[k]) || !is_finite_f64(be_a[k]) ||
                    mu_a[k] <= 0.0 || be_a[k] <= 0.0 ||
                    (mode == MODE_UNIV_GRID ? al_a[k] < 0.0 : al_a[k] <= 0.0) ||
                    (mode == MODE_UNIV_MLE && (flags & FLAG_STATIONARY) && al_a[k] >= be_a[k])) {
                    free(in_buf);
                    return EXIT_DOMAIN_ERR;
                }
            }
        } else if (mode == MODE_COMPENSATOR_GOF) {
            const double *p = t_arr + n_ev;
            if (!is_finite_f64(p[0]) || !is_finite_f64(p[1]) || !is_finite_f64(p[2]) ||
                p[0] <= 0.0 || p[1] < 0.0 || p[2] <= 0.0) {
                free(in_buf);
                return EXIT_DOMAIN_ERR;
            }
        } else if (mode == MODE_BIV_EVAL) {
            const double *m_arr = t_arr + n_ev;
            for (size_t i = 0; i < (size_t)n_ev; i++) {
                if (!is_finite_f64(m_arr[i]) || (m_arr[i] != 0.0 && m_arr[i] != 1.0)) {
                    free(in_buf);
                    return EXIT_DOMAIN_ERR;
                }
            }
            const double *p_base = m_arr + n_ev;
            for (size_t c = 0; c < 10; c++) {
                for (size_t k = 0; k < (size_t)n_par; k++) {
                    double v = p_base[c * n_par + k];
                    if (!is_finite_f64(v) || ((c < 2 || c >= 6) ? v <= 0.0 : v < 0.0)) {
                        free(in_buf);
                        return EXIT_DOMAIN_ERR;
                    }
                }
            }
        }
    }

    size_t out_bytes = HEADER_BYTES + (size_t)n_out_doubles * 8U;
    unsigned char *out_buf = (unsigned char *)calloc(1, out_bytes);
    if (!out_buf) {
        free(in_buf);
        return EXIT_MMAP_FAIL;
    }
    pretouch_buf(out_buf, out_bytes);
    double *out_data = (double *)(out_buf + HEADER_BYTES);
    uint64_t status_flags = 0;

    /* Pre-allocate and pre-touch Mode 2 scratch outside the compute timer (matching ARM64) */
    double *m2_scratch = NULL;
    if (mode == MODE_COMPENSATOR_GOF) {
        size_t m = (size_t)n_ev - 1U;
        m2_scratch = (double *)malloc(2U * m * sizeof(double));
        if (!m2_scratch) {
            free(out_buf);
            free(in_buf);
            return EXIT_MMAP_FAIL;
        }
        pretouch_buf((unsigned char *)m2_scratch, 2U * m * sizeof(double));
    }

    uint64_t cntfrq = read_cntfrq();
    uint64_t t0 = read_cntvct();

    if (mode == MODE_UNIV_GRID) {
        const double *mu_a = t_arr + n_ev;
        const double *al_a = mu_a + n_par;
        const double *be_a = al_a + n_par;
        size_t k = 0;
        for (; k + 4 <= (size_t)n_par; k += 4) {
            float64x2_t vllA, vllB, vgA[3], vgB[3];
            univ_eval_grad_4d(
                t_arr, (size_t)n_ev, T_win,
                vld1q_f64(mu_a + k), vld1q_f64(mu_a + k + 2),
                vld1q_f64(al_a + k), vld1q_f64(al_a + k + 2),
                vld1q_f64(be_a + k), vld1q_f64(be_a + k + 2),
                &vllA, &vllB, vgA, vgB
            );
            vst1q_f64(out_data + 0 * n_par + k, vllA);
            vst1q_f64(out_data + 0 * n_par + k + 2, vllB);
            vst1q_f64(out_data + 1 * n_par + k, vgA[0]);
            vst1q_f64(out_data + 1 * n_par + k + 2, vgB[0]);
            vst1q_f64(out_data + 2 * n_par + k, vgA[1]);
            vst1q_f64(out_data + 2 * n_par + k + 2, vgB[1]);
            vst1q_f64(out_data + 3 * n_par + k, vgA[2]);
            vst1q_f64(out_data + 3 * n_par + k + 2, vgB[2]);
        }
        for (; k < (size_t)n_par; k += 2) {
            size_t k1 = (k + 1 < (size_t)n_par) ? (k + 1) : k;
            double m2[2] = {mu_a[k], mu_a[k1]};
            double a2[2] = {al_a[k], al_a[k1]};
            double b2[2] = {be_a[k], be_a[k1]};
            float64x2_t vll, vg[3];
            univ_eval_2d(t_arr, (size_t)n_ev, T_win, vld1q_f64(m2), vld1q_f64(a2), vld1q_f64(b2), &vll, vg, NULL);
            out_data[0 * n_par + k] = vgetq_lane_f64(vll, 0);
            out_data[1 * n_par + k] = vgetq_lane_f64(vg[0], 0);
            out_data[2 * n_par + k] = vgetq_lane_f64(vg[1], 0);
            out_data[3 * n_par + k] = vgetq_lane_f64(vg[2], 0);
            if (k + 1 < (size_t)n_par) {
                out_data[0 * n_par + k1] = vgetq_lane_f64(vll, 1);
                out_data[1 * n_par + k1] = vgetq_lane_f64(vg[0], 1);
                out_data[2 * n_par + k1] = vgetq_lane_f64(vg[1], 1);
                out_data[3 * n_par + k1] = vgetq_lane_f64(vg[2], 1);
            }
        }
    } else if (mode == MODE_UNIV_MLE) {
        const double *mu_a = t_arr + n_ev;
        const double *al_a = mu_a + n_par;
        const double *be_a = al_a + n_par;
        int stat_mode = (int)(flags & FLAG_STATIONARY);

        for (size_t k = 0; k < (size_t)n_par; k += 2) {
            int lanes = (k + 1 < (size_t)n_par) ? 2 : 1;
            size_t idx[2] = {k, (lanes == 2) ? (k + 1) : k};
            double th[2][3], mu[2], al[2], be[2], ll[2], g[2][3], h[2][6];
            double damp[2] = {1e-4, 1e-4};
            int conv[2] = {0, (lanes == 1) ? 1 : 0};
            int done[2] = {0, (lanes == 1) ? 1 : 0};
            uint64_t iters[2] = {0, 0};

            for (int l = 0; l < 2; l++) {
                mu[l] = mu_a[idx[l]];
                al[l] = al_a[idx[l]];
                be[l] = be_a[idx[l]];
                th[l][0] = neon_log_scalar(mu[l]);
                th[l][1] = stat_mode
                    ? neon_log_scalar((al[l] / be[l]) / (1.0 - al[l] / be[l]))
                    : neon_log_scalar(al[l]);
                th[l][2] = neon_log_scalar(be[l]);
            }
            float64x2_t vll, vg[3], vh[6];
            univ_eval_2d(t_arr, (size_t)n_ev, T_win, vld1q_f64(mu), vld1q_f64(al), vld1q_f64(be), &vll, vg, vh);
            for (int l = 0; l < 2; l++) {
                ll[l] = (l == 0) ? vgetq_lane_f64(vll, 0) : vgetq_lane_f64(vll, 1);
                for (int j = 0; j < 3; j++) g[l][j] = (l == 0) ? vgetq_lane_f64(vg[j], 0) : vgetq_lane_f64(vg[j], 1);
                for (int j = 0; j < 6; j++) h[l][j] = (l == 0) ? vgetq_lane_f64(vh[j], 0) : vgetq_lane_f64(vh[j], 1);
            }

            for (uint64_t step_no = 0; step_no < max_iter; step_no++) {
                double th_c[2][3], mu_c[2], al_c[2], be_c[2], smax_v[2] = {0.0, 0.0};
                int any_active = 0;
                for (int l = 0; l < 2; l++) {
                    mu_c[l] = mu[l]; al_c[l] = al[l]; be_c[l] = be[l];
                    th_c[l][0] = th[l][0]; th_c[l][1] = th[l][1]; th_c[l][2] = th[l][2];
                    if (done[l]) continue;
                    double gt[3], ht[6];
                    if (!stat_mode) {
                        gt[0] = mu[l] * g[l][0]; gt[1] = al[l] * g[l][1]; gt[2] = be[l] * g[l][2];
                        ht[0] = mu[l] * mu[l] * h[l][0] + gt[0];
                        ht[1] = mu[l] * al[l] * h[l][1];
                        ht[2] = mu[l] * be[l] * h[l][2];
                        ht[3] = al[l] * al[l] * h[l][3] + gt[1];
                        ht[4] = al[l] * be[l] * h[l][4];
                        ht[5] = be[l] * be[l] * h[l][5] + gt[2];
                    } else {
                        double s = 1.0 / (1.0 + neon_exp_scalar(-th[l][1]));
                        double sp = s * (1.0 - s), spp = sp * (1.0 - 2.0 * s);
                        double bsp = be[l] * sp;
                        gt[0] = mu[l] * g[l][0]; gt[1] = bsp * g[l][1]; gt[2] = al[l] * g[l][1] + be[l] * g[l][2];
                        ht[0] = mu[l] * mu[l] * h[l][0] + gt[0];
                        ht[1] = mu[l] * bsp * h[l][1];
                        ht[2] = mu[l] * (al[l] * h[l][1] + be[l] * h[l][2]);
                        ht[3] = bsp * bsp * h[l][3] + be[l] * spp * g[l][1];
                        ht[4] = bsp * (al[l] * h[l][3] + be[l] * h[l][4]) + bsp * g[l][1];
                        ht[5] = al[l] * al[l] * h[l][3] + 2.0 * al[l] * be[l] * h[l][4] + be[l] * be[l] * h[l][5] + gt[2];
                    }
                    if (!is_finite_f64(ll[l]) ||
                        !is_finite_f64(gt[0]) || !is_finite_f64(gt[1]) || !is_finite_f64(gt[2]) ||
                        !is_finite_f64(ht[0]) || !is_finite_f64(ht[1]) || !is_finite_f64(ht[2]) ||
                        !is_finite_f64(ht[3]) || !is_finite_f64(ht[4]) || !is_finite_f64(ht[5])) {
                        done[l] = 1; continue;
                    }

                    int act[3] = {0, 0, 0};
                    double gp[3];
                    for (int j = 0; j < 3; j++) {
                        if ((th[l][j] <= -25.0 && gt[j] < 0.0) || (th[l][j] >= 25.0 && gt[j] > 0.0)) {
                            act[j] = 1; gp[j] = 0.0;
                        } else {
                            gp[j] = gt[j];
                        }
                    }
                    double gtol = 1e-10 * (fabs(ll[l]) > 1.0 ? fabs(ll[l]) : 1.0);
                    if (fabs(gp[0]) < gtol && fabs(gp[1]) < gtol && fabs(gp[2]) < gtol) {
                        conv[l] = 1; done[l] = 1; continue;
                    }
                    double step[3];
                    int ok = 0;
                    while (damp[l] <= 1e12) {
                        double a00 = -ht[0] + damp[l], a01 = -ht[1], a02 = -ht[2];
                        double a11 = -ht[3] + damp[l], a12 = -ht[4], a22 = -ht[5] + damp[l];
                        double rhs[3] = {gp[0], gp[1], gp[2]};
                        if (act[0]) { a00 = 1.0; a01 = 0.0; a02 = 0.0; rhs[0] = 0.0; }
                        if (act[1]) { a01 = 0.0; a11 = 1.0; a12 = 0.0; rhs[1] = 0.0; }
                        if (act[2]) { a02 = 0.0; a12 = 0.0; a22 = 1.0; rhs[2] = 0.0; }
                        ok = solve_spd3(a00, a01, a02, a11, a12, a22, rhs, step);
                        if (ok) break;
                        damp[l] *= 10.0;
                    }
                    if (!ok) { done[l] = 1; continue; }
                    double smax = fabs(step[0]);
                    if (fabs(step[1]) > smax) smax = fabs(step[1]);
                    if (fabs(step[2]) > smax) smax = fabs(step[2]);
                    if (damp[l] <= 1.0 && smax < 1e-10) {
                        conv[l] = 1; done[l] = 1; continue;
                    }
                    if (smax > 2.0) { double sc = 2.0 / smax; step[0] *= sc; step[1] *= sc; step[2] *= sc; }
                    double actual_smax = 0.0;
                    for (int j = 0; j < 3; j++) {
                        double v = th[l][j] + step[j];
                        if (v < -25.0) v = -25.0;
                        if (v > 25.0) v = 25.0;
                        th_c[l][j] = v;
                        double dv = fabs(v - th[l][j]);
                        if (dv > actual_smax) actual_smax = dv;
                    }
                    smax_v[l] = actual_smax;
                    if (damp[l] <= 1.0 && actual_smax < 1e-12) {
                        conv[l] = 1; done[l] = 1; continue;
                    }
                    mu_c[l] = neon_exp_scalar(th_c[l][0]);
                    be_c[l] = neon_exp_scalar(th_c[l][2]);
                    al_c[l] = stat_mode ? (be_c[l] / (1.0 + neon_exp_scalar(-th_c[l][1]))) : neon_exp_scalar(th_c[l][1]);
                    any_active = 1;
                }
                if (!any_active) break;

                univ_eval_2d(t_arr, (size_t)n_ev, T_win, vld1q_f64(mu_c), vld1q_f64(al_c), vld1q_f64(be_c), &vll, vg, vh);
                for (int l = 0; l < 2; l++) {
                    if (done[l]) continue;
                    iters[l]++;
                    double ll_c = (l == 0) ? vgetq_lane_f64(vll, 0) : vgetq_lane_f64(vll, 1);
                    if (is_finite_f64(ll_c) && ll_c > ll[l]) {
                        th[l][0] = th_c[l][0]; th[l][1] = th_c[l][1]; th[l][2] = th_c[l][2];
                        mu[l] = mu_c[l]; al[l] = al_c[l]; be[l] = be_c[l];
                        ll[l] = ll_c;
                        for (int j = 0; j < 3; j++) g[l][j] = (l == 0) ? vgetq_lane_f64(vg[j], 0) : vgetq_lane_f64(vg[j], 1);
                        for (int j = 0; j < 6; j++) h[l][j] = (l == 0) ? vgetq_lane_f64(vh[j], 0) : vgetq_lane_f64(vh[j], 1);
                        damp[l] = damp[l] * 0.25;
                        if (damp[l] < 1e-12) damp[l] = 1e-12;
                        if (smax_v[l] < 1e-10) { conv[l] = 1; done[l] = 1; }
                    } else {
                        damp[l] *= 10.0;
                        if (!(damp[l] <= 1e12)) done[l] = 1;
                    }
                }
            }

            for (int l = 0; l < lanes; l++) {
                if (conv[l]) status_flags++;
                double se_mu, se_al, se_be, se_n;
                compute_obs_ses(al[l], be[l], h[l], &se_mu, &se_al, &se_be, &se_n);
                size_t kk = idx[l];
                out_data[0 * n_par + kk] = mu[l];
                out_data[1 * n_par + kk] = al[l];
                out_data[2 * n_par + kk] = be[l];
                out_data[3 * n_par + kk] = ll[l];
                out_data[4 * n_par + kk] = al[l] / be[l];
                out_data[5 * n_par + kk] = se_mu;
                out_data[6 * n_par + kk] = se_al;
                out_data[7 * n_par + kk] = se_be;
                out_data[8 * n_par + kk] = se_n;
                out_data[9 * n_par + kk] = (double)iters[l] + (conv[l] ? 0.0 : 1000.0);
            }
        }
    } else if (mode == MODE_COMPENSATOR_GOF) {
        const double *p = t_arr + n_ev;
        double mu = p[0], al = p[1], be = p[2];
        size_t m = (size_t)n_ev - 1U;
        double *tau = out_data + 8;
        double *evals = m2_scratch;
        double *sorted = m2_scratch + m;

        float64x2_t vneg_be = vdupq_n_f64(-be);
        size_t i = 0;
        for (; i + 1 < m; i += 2) {
            double dt2[2] = {t_arr[i + 1] - t_arr[i], t_arr[i + 2] - t_arr[i + 1]};
            vst1q_f64(evals + i, neon_exp_2d(vmulq_f64(vneg_be, vld1q_f64(dt2))));
        }
        if (i < m) evals[i] = neon_exp_scalar(-be * (t_arr[i + 1] - t_arr[i]));

        double ratio = al / be, A = 0.0, ll_sum = neon_log_scalar(mu), sum_tau = 0.0, min_tau = 1e300;
        for (i = 0; i < m; i++) {
            double dt = t_arr[i + 1] - t_arr[i];
            double E = evals[i];
            double A_plus = A + 1.0;
            double x = be * dt;
            double ti = (x <= 0.1)
                ? (mu * dt + al * (dt * phi1_scalar(x)) * A_plus)
                : (mu * dt + ratio * (1.0 - E) * A_plus);
            tau[i] = ti;
            sorted[i] = ti;
            sum_tau += ti;
            if (ti < min_tau) min_tau = ti;
            A = E * A_plus;
            evals[i] = mu + al * A;
        }
        /* Batch 2-wide NEON ln(lam[0..m-1]) matching ARM64 Mode 2 Pass 2b */
        float64x2_t vll_acc = vdupq_n_f64(0.0);
        for (i = 0; i + 1 < m; i += 2) {
            vll_acc = vaddq_f64(vll_acc, neon_log_2d(vld1q_f64(evals + i)));
        }
        ll_sum += vaddvq_f64(vll_acc);
        if (i < m) ll_sum += neon_log_scalar(evals[i]);

        double A_T = neon_exp_scalar(-be * (T_win - t_arr[n_ev - 1])) * (A + 1.0);
        double lam_T;
        if (be * (T_win - t_arr[0]) <= 0.1 || ((double)n_ev - A_T) < 0.1 * (double)n_ev) {
            double k0_t = 0.0;
            exact_comp_k012(t_arr, (size_t)n_ev, NULL, 0, T_win, be, &k0_t, NULL, NULL);
            lam_T = mu * T_win + al * k0_t;
        } else {
            lam_T = mu * T_win + ratio * ((double)n_ev - A_T);
        }

        double mean_tau = sum_tau / (double)m;
        double ss = 0.0, cov1 = 0.0;
        for (i = 0; i < m; i++) {
            double d0 = tau[i] - mean_tau;
            ss += d0 * d0;
            if (i + 1 < m) cov1 += d0 * (tau[i + 1] - mean_tau);
        }
        double var_tau = ss / (double)m;
        double disp = (mean_tau > 0.0) ? (var_tau / (mean_tau * mean_tau)) : 0.0;
        double lag1 = (ss > 0.0 && m > 1) ? (cov1 / ss) : 0.0;

        heapsort_f64(sorted, m);
        double ks = 0.0;
        double inv_m = 1.0 / (double)m;
        const float64x2_t vone = vdupq_n_f64(1.0);
        for (i = 0; i + 1 < m; i += 2) {
            float64x2_t vF = vsubq_f64(vone, neon_exp_2d(vnegq_f64(vld1q_f64(sorted + i))));
            double f0 = vgetq_lane_f64(vF, 0), f1 = vgetq_lane_f64(vF, 1);
            double d0 = fmax(fabs((double)(i + 1) * inv_m - f0), fabs((double)i * inv_m - f0));
            double d1 = fmax(fabs((double)(i + 2) * inv_m - f1), fabs((double)(i + 1) * inv_m - f1));
            if (d0 > ks) ks = d0;
            if (d1 > ks) ks = d1;
        }
        if (i < m) {
            double F = 1.0 - neon_exp_scalar(-sorted[i]);
            double d = fmax(fabs((double)(i + 1) * inv_m - F), fabs((double)i * inv_m - F));
            if (d > ks) ks = d;
        }
        out_data[0] = ks; out_data[1] = mean_tau; out_data[2] = var_tau;
        out_data[3] = disp; out_data[4] = lag1; out_data[5] = lam_T;
        out_data[6] = ll_sum / (double)n_ev; out_data[7] = min_tau;
    } else if (mode == MODE_BIV_EVAL) {
        const double *m_arr = t_arr + n_ev;
        const double *p_base = m_arr + n_ev;
        const float64x2_t vone = vdupq_n_f64(1.0);
        for (size_t k = 0; k < (size_t)n_par; k++) {
            double mu0 = p_base[0 * n_par + k], mu1 = p_base[1 * n_par + k];
            double a0_arr[2] = {p_base[2 * n_par + k], p_base[3 * n_par + k]};
            double a1_arr[2] = {p_base[4 * n_par + k], p_base[5 * n_par + k]};
            double b0_arr[2] = {p_base[6 * n_par + k], p_base[7 * n_par + k]};
            double b1_arr[2] = {p_base[8 * n_par + k], p_base[9 * n_par + k]};
            float64x2_t va0 = vld1q_f64(a0_arr), va1 = vld1q_f64(a1_arr);
            float64x2_t vb0 = vld1q_f64(b0_arr), vb1 = vld1q_f64(b1_arr);
            float64x2_t vnb0 = vnegq_f64(vb0), vnb1 = vnegq_f64(vb1);

            float64x2_t vA0 = vdupq_n_f64(0.0), vA1 = vdupq_n_f64(0.0);
            float64x2_t vB0 = vdupq_n_f64(0.0), vB1 = vdupq_n_f64(0.0);
            float64x2_t sAw0 = vdupq_n_f64(0.0), sAw1 = vdupq_n_f64(0.0);
            float64x2_t sBw0 = vdupq_n_f64(0.0), sBw1 = vdupq_n_f64(0.0);
            double sw0 = 0.0, sw1 = 0.0, cnt0 = 0.0, cnt1 = 0.0, ll = 0.0;
            const double inc0[2] = {1.0, 0.0}, inc1[2] = {0.0, 1.0};
            const float64x2_t vinc0 = vld1q_f64(inc0), vinc1 = vld1q_f64(inc1);

            for (size_t i = 0; i < (size_t)n_ev; i++) {
                if (i > 0) {
                    float64x2_t vdt = vdupq_n_f64(t_arr[i] - t_arr[i - 1]);
                    float64x2_t vE0 = neon_exp_2d(vmulq_f64(vnb0, vdt));
                    float64x2_t vE1 = neon_exp_2d(vmulq_f64(vnb1, vdt));
                    vA0 = vmulq_f64(vE0, vA0);
                    vA1 = vmulq_f64(vE1, vA1);
                    vB0 = vfmsq_f64(vmulq_f64(vE0, vB0), vdt, vA0);
                    vB1 = vfmsq_f64(vmulq_f64(vE1, vB1), vdt, vA1);
                }
                if (m_arr[i] < 0.5) {
                    double lam = mu0 + vaddvq_f64(vmulq_f64(va0, vA0));
                    double w = 1.0 / lam;
                    float64x2_t vw = vdupq_n_f64(w);
                    ll += neon_log_scalar(lam);
                    sw0 += w;
                    sAw0 = vfmaq_f64(sAw0, vA0, vw);
                    sBw0 = vfmaq_f64(sBw0, vB0, vw);
                    vA0 = vaddq_f64(vA0, vinc0);
                    vA1 = vaddq_f64(vA1, vinc0);
                    cnt0 += 1.0;
                } else {
                    double lam = mu1 + vaddvq_f64(vmulq_f64(va1, vA1));
                    double w = 1.0 / lam;
                    float64x2_t vw = vdupq_n_f64(w);
                    ll += neon_log_scalar(lam);
                    sw1 += w;
                    sAw1 = vfmaq_f64(sAw1, vA1, vw);
                    sBw1 = vfmaq_f64(sBw1, vB1, vw);
                    vA0 = vaddq_f64(vA0, vinc1);
                    vA1 = vaddq_f64(vA1, vinc1);
                    cnt1 += 1.0;
                }
            }
            float64x2_t vdtT = vdupq_n_f64(T_win - t_arr[n_ev - 1]);
            float64x2_t vE0 = neon_exp_2d(vmulq_f64(vnb0, vdtT));
            float64x2_t vE1 = neon_exp_2d(vmulq_f64(vnb1, vdtT));
            float64x2_t vS0 = vmulq_f64(vE0, vA0), vS1 = vmulq_f64(vE1, vA1);
            float64x2_t vT0 = vfmsq_f64(vmulq_f64(vE0, vB0), vdtT, vS0);
            float64x2_t vT1 = vfmsq_f64(vmulq_f64(vE1, vB1), vdtT, vS1);

            double cnts[2] = {cnt0, cnt1};
            float64x2_t vcnt = vld1q_f64(cnts);
            float64x2_t vn0 = vsubq_f64(vcnt, vS0), vn1 = vsubq_f64(vcnt, vS1);
            float64x2_t vib0 = vdivq_f64(vone, vb0), vib1 = vdivq_f64(vone, vb1);
            float64x2_t vg0 = vmulq_f64(va0, vib0), vg1 = vmulq_f64(va1, vib1);

            double k0_0[2], k1_0[2], k0_1[2], k1_1[2], vn0_s[2], vn1_s[2];
            vst1q_f64(k0_0, vmulq_f64(vn0, vib0));
            vst1q_f64(k1_0, vfmaq_f64(vmulq_f64(vmulq_f64(vn0, vib0), vib0), vT0, vib0));
            vst1q_f64(k0_1, vmulq_f64(vn1, vib1));
            vst1q_f64(k1_1, vfmaq_f64(vmulq_f64(vmulq_f64(vn1, vib1), vib1), vT1, vib1));
            vst1q_f64(vn0_s, vn0);
            vst1q_f64(vn1_s, vn1);

            double u_max = T_win - t_arr[0];
            for (int j = 0; j < 2; j++) {
                if (cnts[j] > 0.0 && (b0_arr[j] * u_max <= 0.1 || vn0_s[j] < 0.1 * cnts[j])) {
                    exact_comp_k012(t_arr, (size_t)n_ev, m_arr, j, T_win, b0_arr[j], &k0_0[j], &k1_0[j], NULL);
                }
                if (cnts[j] > 0.0 && (b1_arr[j] * u_max <= 0.1 || vn1_s[j] < 0.1 * cnts[j])) {
                    exact_comp_k012(t_arr, (size_t)n_ev, m_arr, j, T_win, b1_arr[j], &k0_1[j], &k1_1[j], NULL);
                }
            }
            float64x2_t vK0_0 = vld1q_f64(k0_0), vK1_0 = vld1q_f64(k1_0);
            float64x2_t vK0_1 = vld1q_f64(k0_1), vK1_1 = vld1q_f64(k1_1);

            ll -= (mu0 + mu1) * T_win + vaddvq_f64(vmulq_f64(va0, vK0_0)) + vaddvq_f64(vmulq_f64(va1, vK0_1));
            float64x2_t da0 = vsubq_f64(sAw0, vK0_0);
            float64x2_t da1 = vsubq_f64(sAw1, vK0_1);
            float64x2_t db0 = vmulq_f64(va0, vaddq_f64(sBw0, vK1_0));
            float64x2_t db1 = vmulq_f64(va1, vaddq_f64(sBw1, vK1_1));

            double g00 = vgetq_lane_f64(vg0, 0), g01 = vgetq_lane_f64(vg0, 1);
            double g10 = vgetq_lane_f64(vg1, 0), g11 = vgetq_lane_f64(vg1, 1);
            double disc = (g00 - g11) * (g00 - g11) + 4.0 * g01 * g10;
            double rho = 0.5 * ((g00 + g11) + sqrt(disc > 0.0 ? disc : 0.0));

            out_data[0 * n_par + k] = ll;
            out_data[1 * n_par + k] = rho;
            out_data[2 * n_par + k] = sw0 - T_win;
            out_data[3 * n_par + k] = sw1 - T_win;
            out_data[4 * n_par + k] = vgetq_lane_f64(da0, 0);
            out_data[5 * n_par + k] = vgetq_lane_f64(da0, 1);
            out_data[6 * n_par + k] = vgetq_lane_f64(da1, 0);
            out_data[7 * n_par + k] = vgetq_lane_f64(da1, 1);
            out_data[8 * n_par + k] = vgetq_lane_f64(db0, 0);
            out_data[9 * n_par + k] = vgetq_lane_f64(db0, 1);
            out_data[10 * n_par + k] = vgetq_lane_f64(db1, 0);
            out_data[11 * n_par + k] = vgetq_lane_f64(db1, 1);
        }
    } else {
        size_t i = 0;
        for (; i + 1 < (size_t)n_ev; i += 2) {
            float64x2_t vx = vld1q_f64(body + i);
            vst1q_f64(out_data + i, neon_exp_2d(vx));
            vst1q_f64(out_data + n_ev + i, neon_log_2d(vx));
        }
        if (i < (size_t)n_ev) {
            double x2[2] = {body[i], 1.0};
            float64x2_t vx = vld1q_f64(x2);
            out_data[i] = vgetq_lane_f64(neon_exp_2d(vx), 0);
            out_data[n_ev + i] = vgetq_lane_f64(neon_log_2d(vx), 0);
        }
    }

    uint64_t t1 = read_cntvct();
    uint64_t ticks = t1 - t0;

    free(m2_scratch);

    if (mode != MODE_MATH_PROBE) {
        for (size_t i = 0; i < (size_t)n_out_doubles; i++) {
            if (!is_finite_f64(out_data[i])) {
                free(out_buf);
                free(in_buf);
                return EXIT_DOMAIN_ERR;
            }
        }
    }

    uint64_t out_hdr[8] = {
        MAGIC_OUT, mode, n_ev, n_par, ticks, cntfrq, n_out_doubles, status_flags
    };
    memcpy(out_buf, out_hdr, HEADER_BYTES);
    write_output_safe(out_path, out_buf, out_bytes, in_dev, in_ino);

    free(out_buf);
    free(in_buf);
    return EXIT_OK;
}
