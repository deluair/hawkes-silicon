/*
 * Matched NEON-C SIMD baseline for hawkes-silicon.
 * Compiled with: clang -O3 -Wall -Wextra -Werror
 *
 * Uses explicit ARM64 NEON float64x2_t intrinsics (<arm_neon.h>) on AArch64 with
 * the EXACT same 2-wide Cody-Waite exp_2d & centered odd-series ln_2d vector math,
 * identical 2-wide across-starts / across-grid / bivariate NEON dataflow, identical
 * timer boundaries, private input copy, aliasing guard, and binary wire protocol
 * as dist/hawkes_arm64.
 */

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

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
#if defined(__aarch64__)
    uint64_t v;
    __asm__ __volatile__("isb\n\tmrs %0, cntvct_el0" : "=r"(v) :: "memory");
    return v;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static inline uint64_t read_cntfrq(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ __volatile__("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
#else
    return 1000000000ULL;
#endif
}

static inline int is_finite_f64(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return (bits & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

#if defined(__aarch64__)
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

    static const double coeffs[14] = {
        1.0 / 6227020800.0, 1.0 / 479001600.0, 1.0 / 39916800.0, 1.0 / 3628800.0,
        1.0 / 362880.0,     1.0 / 40320.0,     1.0 / 5040.0,     1.0 / 720.0,
        1.0 / 120.0,        1.0 / 24.0,        1.0 / 6.0,        0.5,
        1.0,                1.0
    };
    float64x2_t p = vdupq_n_f64(coeffs[0]);
    for (int i = 1; i < 14; i++) {
        p = vfmaq_f64(vdupq_n_f64(coeffs[i]), p, r);
    }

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

static inline float64x2_t neon_log_2d(float64x2_t x) {
    const uint64x2_t is_neg = vcltzq_f64(x);
    const uint64x2_t is_zero = vceqzq_f64(x);
    const float64x2_t dbl_min = vreinterpretq_f64_u64(vdupq_n_u64(0x0010000000000000ULL));
    const uint64x2_t is_sub = vcgtq_f64(dbl_min, x);
    float64x2_t xn = vbslq_f64(is_sub, vmulq_f64(x, vdupq_n_f64(18014398509481984.0)), x);
    float64x2_t e_bias = vbslq_f64(is_sub, vdupq_n_f64(54.0), vdupq_n_f64(0.0));

    int64x2_t sq = vreinterpretq_s64_u64(vdupq_n_u64(0x3FE6A09E667F3BCDULL));
    int64x2_t xi = vreinterpretq_s64_f64(xn);
    int64x2_t e = vshrq_n_s64(vsubq_s64(xi, sq), 52);
    float64x2_t m = vreinterpretq_f64_s64(vsubq_s64(xi, vshlq_n_s64(e, 52)));
    float64x2_t ef = vsubq_f64(vcvtq_f64_s64(e), e_bias);

    const float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t z = vdivq_f64(vsubq_f64(m, one), vaddq_f64(m, one));
    float64x2_t s = vmulq_f64(z, z);

    static const double coeffs[10] = {
        2.0 / 19.0, 2.0 / 17.0, 2.0 / 15.0, 2.0 / 13.0, 2.0 / 11.0,
        2.0 / 9.0,  2.0 / 7.0,  2.0 / 5.0,  2.0 / 3.0,  2.0
    };
    float64x2_t p = vdupq_n_f64(coeffs[0]);
    for (int i = 1; i < 10; i++) {
        p = vfmaq_f64(vdupq_n_f64(coeffs[i]), p, s);
    }
    float64x2_t res = vfmaq_f64(vmulq_f64(ef, vdupq_n_f64(0.69314718055994530942)), p, z);
    res = vbslq_f64(is_zero, vdupq_n_f64(-INFINITY), res);
    res = vbslq_f64(is_neg, vdupq_n_f64(NAN), res);
    return res;
}
#endif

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
        close(fd);
        exit(EXIT_IN_IO);
    }
    *out_dev = st_in.st_dev;
    *out_ino = st_in.st_ino;

    struct stat st_out;
    if (stat(out_path, &st_out) == 0) {
        if (st_out.st_dev == st_in.st_dev && st_out.st_ino == st_in.st_ino) {
            close(fd);
            exit(EXIT_ALIAS_GUARD);
        }
    }

    if (st_in.st_size < (off_t)HEADER_BYTES || (uint64_t)st_in.st_size > MAX_INPUT_BYTES) {
        close(fd);
        exit(EXIT_IN_IO);
    }
    size_t sz = (size_t)st_in.st_size;
    unsigned char *buf = (unsigned char *)malloc(sz);
    if (!buf) {
        close(fd);
        exit(EXIT_MMAP_FAIL);
    }
    size_t got = 0;
    while (got < sz) {
        ssize_t n = read(fd, buf + got, sz - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            free(buf);
            close(fd);
            exit(EXIT_IN_IO);
        }
        if (n == 0) {
            free(buf);
            close(fd);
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
        close(fd);
        exit(EXIT_IN_IO);
    }
    close(fd);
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
        close(fd);
        exit(EXIT_OUT_OPEN);
    }
    if (st_out.st_dev == in_dev && st_out.st_ino == in_ino) {
        close(fd);
        exit(EXIT_ALIAS_GUARD);
    }
    do {
        rc = ftruncate(fd, 0);
    } while (rc < 0 && errno == EINTR);
    if (rc < 0) {
        close(fd);
        exit(EXIT_OUT_WRITE);
    }
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = write(fd, buf + sent, len - sent);
        if (n < 0) {
            if (errno == EINTR) continue;
            close(fd);
            exit(EXIT_OUT_WRITE);
        }
        if (n == 0) {
            close(fd);
            exit(EXIT_OUT_WRITE);
        }
        sent += (size_t)n;
    }
    close(fd);
}

static int solve_spd3(
    double a00, double a01, double a02,
    double a11, double a12, double a22,
    const double rhs[3],
    double x[3]
) {
    if (a00 <= 1e-18) return 0;
    double l00 = sqrt(a00);
    double l10 = a01 / l00;
    double l20 = a02 / l00;
    double d1 = a11 - l10 * l10;
    if (d1 <= 1e-18) return 0;
    double l11 = sqrt(d1);
    double l21 = (a12 - l20 * l10) / l11;
    double d2 = a22 - l20 * l20 - l21 * l21;
    if (d2 <= 1e-18) return 0;
    double l22 = sqrt(d2);
    double y0 = rhs[0] / l00;
    double y1 = (rhs[1] - l10 * y0) / l11;
    double y2 = (rhs[2] - l20 * y0 - l21 * y1) / l22;
    x[2] = y2 / l22;
    x[1] = (y1 - l21 * x[2]) / l11;
    x[0] = (y0 - l10 * x[1] - l20 * x[2]) / l00;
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

#if defined(__aarch64__)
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
    float64x2_t vA = vdupq_n_f64(0.0);
    float64x2_t vB = vdupq_n_f64(0.0);
    float64x2_t vC = vdupq_n_f64(0.0);
    float64x2_t vll = vdupq_n_f64(0.0);
    float64x2_t sw = vdupq_n_f64(0.0), sAw = vdupq_n_f64(0.0), sBw = vdupq_n_f64(0.0);
    float64x2_t sCw = vdupq_n_f64(0.0), sw2 = vdupq_n_f64(0.0), sAw2 = vdupq_n_f64(0.0);
    float64x2_t sA2w2 = vdupq_n_f64(0.0), sBw2 = vdupq_n_f64(0.0), sABw2 = vdupq_n_f64(0.0);
    float64x2_t sB2w2 = vdupq_n_f64(0.0);
    const float64x2_t vone = vdupq_n_f64(1.0);
    const float64x2_t vtwo = vdupq_n_f64(2.0);
    const float64x2_t vneg_be = vnegq_f64(vbe);

    for (size_t i = 0; i < n; i++) {
        if (i > 0) {
            float64x2_t vdt = vdupq_n_f64(t[i] - t[i - 1]);
            float64x2_t vE = neon_exp_2d(vmulq_f64(vneg_be, vdt));
            float64x2_t vBdec = vmulq_f64(vE, vB);
            vA = vmulq_f64(vE, vA);
            vB = vfmsq_f64(vBdec, vdt, vA);
            if (out_h) {
                float64x2_t vdt2 = vmulq_f64(vdt, vdt);
                vC = vfmaq_f64(vfmsq_f64(vmulq_f64(vE, vC), vmulq_f64(vtwo, vdt), vBdec), vdt2, vA);
            }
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

    *out_ll = vfmsq_f64(vfmsq_f64(vll, vmu, vT), vmulq_f64(val, vib), vNmS0);
    out_g[0] = vsubq_f64(sw, vT);
    out_g[1] = vfmsq_f64(sAw, vNmS0, vib);
    out_g[2] = vfmaq_f64(vmulq_f64(val, sBw), vmulq_f64(val, vib), vfmaq_f64(vS1, vNmS0, vib));

    if (out_h) {
        float64x2_t vS2 = vfmaq_f64(
            vfmsq_f64(vmulq_f64(vET, vC), vmulq_f64(vtwo, vdtT), vBdecT),
            vmulq_f64(vdtT, vdtT),
            vS0
        );
        float64x2_t vib3 = vmulq_f64(vib2, vib);
        out_h[0] = vnegq_f64(sw2);
        out_h[1] = vnegq_f64(sAw2);
        out_h[2] = vnegq_f64(vmulq_f64(val, sBw2));
        out_h[3] = vnegq_f64(sA2w2);
        out_h[4] = vfmaq_f64(vfmaq_f64(vfmsq_f64(sBw, val, sABw2), vNmS0, vib2), vS1, vib);
        float64x2_t h5 = vfmsq_f64(vmulq_f64(val, sCw), vmulq_f64(val, val), sB2w2);
        h5 = vfmsq_f64(h5, vmulq_f64(vtwo, val), vmulq_f64(vib3, vNmS0));
        h5 = vfmsq_f64(h5, vmulq_f64(vtwo, val), vmulq_f64(vib2, vS1));
        h5 = vfmaq_f64(h5, vmulq_f64(val, vib), vS2);
        out_h[5] = h5;
    }
}
#endif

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
    if (force_math && mode != MODE_MATH_PROBE) {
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
    double *out_data = (double *)(out_buf + HEADER_BYTES);
    uint64_t status_flags = 0;

    uint64_t cntfrq = read_cntfrq();
    uint64_t t0 = read_cntvct();

#if defined(__aarch64__)
    if (mode == MODE_UNIV_GRID) {
        const double *mu_a = t_arr + n_ev;
        const double *al_a = mu_a + n_par;
        const double *be_a = al_a + n_par;
        for (size_t k = 0; k < (size_t)n_par; k += 2) {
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
                th[l][0] = log(mu[l]);
                th[l][1] = stat_mode ? log((al[l] / be[l]) / (1.0 - al[l] / be[l])) : log(al[l]);
                th[l][2] = log(be[l]);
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
                        double s = 1.0 / (1.0 + exp(-th[l][1]));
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
                    double gtol = 1e-10 * fmax(1.0, fabs(ll[l]));
                    if (fmax(fabs(gt[0]), fmax(fabs(gt[1]), fabs(gt[2]))) < gtol) {
                        conv[l] = 1; done[l] = 1; continue;
                    }
                    double step[3];
                    int ok = 0;
                    while (damp[l] <= 1e12) {
                        ok = solve_spd3(-ht[0] + damp[l], -ht[1], -ht[2], -ht[3] + damp[l], -ht[4], -ht[5] + damp[l], gt, step);
                        if (ok) break;
                        damp[l] *= 10.0;
                    }
                    if (!ok) { done[l] = 1; continue; }
                    double smax = fmax(fabs(step[0]), fmax(fabs(step[1]), fabs(step[2])));
                    if (damp[l] <= 1.0 && smax < 1e-10) {
                        conv[l] = 1; done[l] = 1; continue;
                    }
                    if (smax > 2.0) { double sc = 2.0 / smax; step[0] *= sc; step[1] *= sc; step[2] *= sc; }
                    smax_v[l] = smax;
                    for (int j = 0; j < 3; j++) {
                        double v = th[l][j] + step[j];
                        if (v < -25.0) v = -25.0;
                        if (v > 25.0) v = 25.0;
                        th_c[l][j] = v;
                    }
                    mu_c[l] = exp(th_c[l][0]);
                    be_c[l] = exp(th_c[l][2]);
                    al_c[l] = stat_mode ? (be_c[l] / (1.0 + exp(-th_c[l][1]))) : exp(th_c[l][1]);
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
                        damp[l] = fmax(damp[l] * 0.25, 1e-12);
                        if (smax_v[l] < 1e-10) { conv[l] = 1; done[l] = 1; }
                    } else {
                        damp[l] *= 10.0;
                        if (damp[l] > 1e12) done[l] = 1;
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
        double *evals = (double *)malloc(m * sizeof(double));
        double *sorted = (double *)malloc(m * sizeof(double));
        if (!evals || !sorted) {
            free(evals); free(sorted); free(out_buf); free(in_buf);
            return EXIT_MMAP_FAIL;
        }
        float64x2_t vneg_be = vdupq_n_f64(-be);
        size_t i = 0;
        for (; i + 1 < m; i += 2) {
            double dt2[2] = {t_arr[i + 1] - t_arr[i], t_arr[i + 2] - t_arr[i + 1]};
            vst1q_f64(evals + i, neon_exp_2d(vmulq_f64(vneg_be, vld1q_f64(dt2))));
        }
        if (i < m) evals[i] = exp(-be * (t_arr[i + 1] - t_arr[i]));

        double ratio = al / be, A = 0.0, ll_sum = log(mu), sum_tau = 0.0, min_tau = 1e300;
        for (i = 0; i < m; i++) {
            double dt = t_arr[i + 1] - t_arr[i];
            double E = evals[i];
            double A_plus = A + 1.0;
            double ti = mu * dt + ratio * (1.0 - E) * A_plus;
            tau[i] = ti;
            sorted[i] = ti;
            sum_tau += ti;
            if (ti < min_tau) min_tau = ti;
            A = E * A_plus;
            ll_sum += log(mu + al * A);
        }
        free(evals);
        double lam_T = mu * T_win + ratio * ((double)n_ev - exp(-be * (T_win - t_arr[n_ev - 1])) * (A + 1.0));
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
            double F = 1.0 - exp(-sorted[i]);
            double d = fmax(fabs((double)(i + 1) * inv_m - F), fabs((double)i * inv_m - F));
            if (d > ks) ks = d;
        }
        free(sorted);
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
                    ll += log(lam);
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
                    ll += log(lam);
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

            ll -= (mu0 + mu1) * T_win + vaddvq_f64(vmulq_f64(vg0, vn0)) + vaddvq_f64(vmulq_f64(vg1, vn1));
            float64x2_t da0 = vfmsq_f64(sAw0, vn0, vib0);
            float64x2_t da1 = vfmsq_f64(sAw1, vn1, vib1);
            float64x2_t db0 = vfmaq_f64(vmulq_f64(va0, sBw0), vg0, vfmaq_f64(vT0, vn0, vib0));
            float64x2_t db1 = vfmaq_f64(vmulq_f64(va1, sBw1), vg1, vfmaq_f64(vT1, vn1, vib1));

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
#else
    (void)solve_spd3; (void)compute_obs_ses; (void)heapsort_f64;
    for (size_t i = 0; i < (size_t)n_out_doubles; i++) out_data[i] = 0.0;
#endif

    uint64_t t1 = read_cntvct();
    uint64_t ticks = t1 - t0;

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
