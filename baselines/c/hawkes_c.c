/*
 * Matched Scalar-C baseline for hawkes-silicon.
 * Compiled with: clang -O3 -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror
 *
 * Implements the EXACT same binary wire protocol, private input copy, TOCTOU-free
 * (st_dev, st_ino) aliasing guard, checked close() returns, IEEE-754 finiteness +
 * domain validation, cancellation-free small-argument Taylor compensator integration,
 * active-set box-projected damped Newton MLE, pre-touched output/scratch buffers,
 * CNTVCT_EL0 timing boundaries, and all 5 modes as dist/hawkes_arm64.
 *
 * Portable across AArch64 and non-ARM POSIX targets (uses <time.h> CLOCK_MONOTONIC
 * fallback when __aarch64__ is not defined).
 */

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

static void pretouch_buf(unsigned char *buf, size_t len) {
    if (len == 0) return;
    volatile unsigned char *p = (volatile unsigned char *)buf;
    for (size_t off = 0; off < len; off += 16384U) {
        p[off] = 0;
    }
    p[len - 1U] = 0;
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
            double e = exp(-x);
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

/* Mode 0 evaluator: LL + 3-element gradient ONLY (zero wasted Hessian moments!). */
static void univ_eval_grad(
    const double *t,
    size_t n,
    double T,
    double mu,
    double alpha,
    double beta,
    double *out_ll,
    double g[3]
) {
    double A = 0.0, B = 0.0;
    double ll = log(mu);
    double s_w = 1.0 / mu;
    double s_Aw = 0.0, s_Bw = 0.0;
    A = 1.0;

    for (size_t i = 1; i < n; i++) {
        double dt = t[i] - t[i - 1];
        double E = exp(-beta * dt);
        A = E * A;
        B = E * B - dt * A;
        double lam = mu + alpha * A;
        double w = 1.0 / lam;
        ll += log(lam);
        s_w += w;
        s_Aw += A * w;
        s_Bw += B * w;
        A += 1.0;
    }

    double dt_T = T - t[n - 1];
    double E_T = exp(-beta * dt_T);
    double S0 = E_T * A;
    double S1 = E_T * B - dt_T * S0;
    double N_m_S0 = (double)n - S0;

    double K0, K1;
    if (beta * (T - t[0]) <= 0.1 || N_m_S0 < 0.1 * (double)n) {
        exact_comp_k012(t, n, NULL, 0, T, beta, &K0, &K1, NULL);
    } else {
        double inv_b = 1.0 / beta;
        K0 = N_m_S0 * inv_b;
        K1 = N_m_S0 * (inv_b * inv_b) + S1 * inv_b;
    }

    *out_ll = ll - mu * T - alpha * K0;
    g[0] = s_w - T;
    g[1] = s_Aw - K0;
    g[2] = alpha * (s_Bw + K1);
}

/* Mode 1 evaluator: LL + 3-element gradient + exact 3x3 observed-information Hessian. */
static void univ_eval_full(
    const double *t,
    size_t n,
    double T,
    double mu,
    double alpha,
    double beta,
    double *out_ll,
    double g[3],
    double h[6]
) {
    double A = 0.0, B = 0.0, C = 0.0;
    double ll = log(mu);
    double s_w = 1.0 / mu;
    double s_w2 = s_w * s_w;
    double s_Aw = 0.0, s_Bw = 0.0, s_Cw = 0.0;
    double s_Aw2 = 0.0, s_A2w2 = 0.0;
    double s_Bw2 = 0.0, s_ABw2 = 0.0, s_B2w2 = 0.0;
    A = 1.0;

    for (size_t i = 1; i < n; i++) {
        double dt = t[i] - t[i - 1];
        double E = exp(-beta * dt);
        double B_dec = E * B;
        A = E * A;
        B = B_dec - dt * A;
        C = E * C - 2.0 * dt * B_dec + (dt * dt) * A;
        double lam = mu + alpha * A;
        double w = 1.0 / lam;
        double w2 = w * w;
        ll += log(lam);
        s_w += w;
        s_Aw += A * w;
        s_Bw += B * w;
        s_Cw += C * w;
        s_w2 += w2;
        s_Aw2 += A * w2;
        s_A2w2 += (A * A) * w2;
        s_Bw2 += B * w2;
        s_ABw2 += (A * B) * w2;
        s_B2w2 += (B * B) * w2;
        A += 1.0;
    }

    double dt_T = T - t[n - 1];
    double E_T = exp(-beta * dt_T);
    double B_dec_T = E_T * B;
    double S0 = E_T * A;
    double S1 = B_dec_T - dt_T * S0;
    double S2 = E_T * C - 2.0 * dt_T * B_dec_T + (dt_T * dt_T) * S0;
    double N_m_S0 = (double)n - S0;

    double K0, K1, K2;
    if (beta * (T - t[0]) <= 0.1 || N_m_S0 < 0.1 * (double)n) {
        exact_comp_k012(t, n, NULL, 0, T, beta, &K0, &K1, &K2);
    } else {
        double inv_b = 1.0 / beta;
        double inv_b2 = inv_b * inv_b;
        double inv_b3 = inv_b2 * inv_b;
        K0 = N_m_S0 * inv_b;
        K1 = N_m_S0 * inv_b2 + S1 * inv_b;
        K2 = 2.0 * N_m_S0 * inv_b3 + 2.0 * S1 * inv_b2 - S2 * inv_b;
    }

    *out_ll = ll - mu * T - alpha * K0;
    g[0] = s_w - T;
    g[1] = s_Aw - K0;
    g[2] = alpha * (s_Bw + K1);

    h[0] = -s_w2;
    h[1] = -s_Aw2;
    h[2] = -alpha * s_Bw2;
    h[3] = -s_A2w2;
    h[4] = s_Bw - alpha * s_ABw2 + K1;
    h[5] = alpha * s_Cw - (alpha * alpha) * s_B2w2 - alpha * K2;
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
    double inv_b2 = inv_b * inv_b;
    double g1 = inv_b;
    double g2 = -alpha * inv_b2;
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
                double tmp = a[root];
                a[root] = a[child];
                a[child] = tmp;
                root = child;
            } else {
                break;
            }
        }
    }
    for (size_t end = n - 1; end > 0; end--) {
        double tmp = a[end];
        a[end] = a[0];
        a[0] = tmp;
        size_t root = 0;
        while (2 * root + 1 < end) {
            size_t child = 2 * root + 1;
            if (child + 1 < end && a[child] < a[child + 1]) child++;
            if (a[root] < a[child]) {
                double t2 = a[root];
                a[root] = a[child];
                a[child] = t2;
                root = child;
            } else {
                break;
            }
        }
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
    uint64_t magic = hdr[0];
    uint64_t mode = hdr[1];
    uint64_t n_ev = hdr[2];
    uint64_t n_par = hdr[3];
    uint64_t max_iter = hdr[4];
    uint64_t flags = hdr[5];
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
        if (mode == MODE_UNIV_MLE) {
            if (max_iter < 1 || max_iter > MAX_ITER_LIMIT || (flags & ~1ULL) != 0) {
                free(in_buf);
                return EXIT_BAD_HEADER;
            }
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

    /* Domain & finiteness validation (skip for MODE_MATH_PROBE so NaN/-Inf/+Inf can be probed) */
    const double *body = (const double *)(in_buf + HEADER_BYTES);
    double T_win = 0.0;
    const double *t_arr = NULL;
    if (mode != MODE_MATH_PROBE) {
        T_win = body[0];
        t_arr = body + 1;
        if (!is_finite_f64(T_win) || T_win <= 0.0) {
            free(in_buf);
            return EXIT_DOMAIN_ERR;
        }
        for (size_t i = 0; i < (size_t)n_ev; i++) {
            double ti = t_arr[i];
            if (!is_finite_f64(ti) || ti < 0.0 || ti > T_win) {
                free(in_buf);
                return EXIT_DOMAIN_ERR;
            }
            if (i > 0 && ti < t_arr[i - 1]) {
                free(in_buf);
                return EXIT_DOMAIN_ERR;
            }
        }
        if (mode == MODE_UNIV_GRID || mode == MODE_UNIV_MLE) {
            const double *mu_a = t_arr + n_ev;
            const double *al_a = mu_a + n_par;
            const double *be_a = al_a + n_par;
            for (size_t k = 0; k < (size_t)n_par; k++) {
                if (!is_finite_f64(mu_a[k]) || !is_finite_f64(al_a[k]) || !is_finite_f64(be_a[k])) {
                    free(in_buf);
                    return EXIT_DOMAIN_ERR;
                }
                if (mu_a[k] <= 0.0 || be_a[k] <= 0.0) {
                    free(in_buf);
                    return EXIT_DOMAIN_ERR;
                }
                if (mode == MODE_UNIV_GRID) {
                    if (al_a[k] < 0.0) {
                        free(in_buf);
                        return EXIT_DOMAIN_ERR;
                    }
                } else {
                    if (al_a[k] <= 0.0) {
                        free(in_buf);
                        return EXIT_DOMAIN_ERR;
                    }
                    if ((flags & FLAG_STATIONARY) && al_a[k] >= be_a[k]) {
                        free(in_buf);
                        return EXIT_DOMAIN_ERR;
                    }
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
                    if (!is_finite_f64(v)) {
                        free(in_buf);
                        return EXIT_DOMAIN_ERR;
                    }
                    if (c < 2 || c >= 6) {
                        if (v <= 0.0) {
                            free(in_buf);
                            return EXIT_DOMAIN_ERR;
                        }
                    } else {
                        if (v < 0.0) {
                            free(in_buf);
                            return EXIT_DOMAIN_ERR;
                        }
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
    double *m2_sorted = NULL;
    if (mode == MODE_COMPENSATOR_GOF) {
        size_t m = (size_t)n_ev - 1U;
        m2_sorted = (double *)malloc(m * sizeof(double));
        if (!m2_sorted) {
            free(out_buf);
            free(in_buf);
            return EXIT_MMAP_FAIL;
        }
        pretouch_buf((unsigned char *)m2_sorted, m * sizeof(double));
    }

    uint64_t cntfrq = read_cntfrq();
    uint64_t t0 = read_cntvct();

    if (mode == MODE_UNIV_GRID) {
        const double *mu_a = t_arr + n_ev;
        const double *al_a = mu_a + n_par;
        const double *be_a = al_a + n_par;
        for (size_t k = 0; k < (size_t)n_par; k++) {
            double ll, g[3];
            univ_eval_grad(t_arr, (size_t)n_ev, T_win, mu_a[k], al_a[k], be_a[k], &ll, g);
            out_data[0 * n_par + k] = ll;
            out_data[1 * n_par + k] = g[0];
            out_data[2 * n_par + k] = g[1];
            out_data[3 * n_par + k] = g[2];
        }
    } else if (mode == MODE_UNIV_MLE) {
        const double *mu_a = t_arr + n_ev;
        const double *al_a = mu_a + n_par;
        const double *be_a = al_a + n_par;
        int stat_mode = (int)(flags & FLAG_STATIONARY);

        for (size_t k = 0; k < (size_t)n_par; k++) {
            double th[3];
            th[0] = log(mu_a[k]);
            if (stat_mode) {
                double r0 = al_a[k] / be_a[k];
                th[1] = log(r0 / (1.0 - r0));
            } else {
                th[1] = log(al_a[k]);
            }
            th[2] = log(be_a[k]);

            double mu = mu_a[k], al = al_a[k], be = be_a[k];
            double ll, g[3], h[6];
            univ_eval_full(t_arr, (size_t)n_ev, T_win, mu, al, be, &ll, g, h);

            double damp = 1e-4;
            int converged = 0;
            uint64_t it = 0;
            for (; it < max_iter; it++) {
                double gt[3], ht[6];
                if (!stat_mode) {
                    gt[0] = mu * g[0];
                    gt[1] = al * g[1];
                    gt[2] = be * g[2];
                    ht[0] = mu * mu * h[0] + gt[0];
                    ht[1] = mu * al * h[1];
                    ht[2] = mu * be * h[2];
                    ht[3] = al * al * h[3] + gt[1];
                    ht[4] = al * be * h[4];
                    ht[5] = be * be * h[5] + gt[2];
                } else {
                    double s = 1.0 / (1.0 + exp(-th[1]));
                    double sp = s * (1.0 - s);
                    double spp = sp * (1.0 - 2.0 * s);
                    double bsp = be * sp;
                    gt[0] = mu * g[0];
                    gt[1] = bsp * g[1];
                    gt[2] = al * g[1] + be * g[2];
                    ht[0] = mu * mu * h[0] + gt[0];
                    ht[1] = mu * bsp * h[1];
                    ht[2] = mu * (al * h[1] + be * h[2]);
                    ht[3] = bsp * bsp * h[3] + be * spp * g[1];
                    ht[4] = bsp * (al * h[3] + be * h[4]) + bsp * g[1];
                    ht[5] = al * al * h[3] + 2.0 * al * be * h[4] + be * be * h[5] + gt[2];
                }
                if (!is_finite_f64(ll) ||
                    !is_finite_f64(gt[0]) || !is_finite_f64(gt[1]) || !is_finite_f64(gt[2]) ||
                    !is_finite_f64(ht[0]) || !is_finite_f64(ht[1]) || !is_finite_f64(ht[2]) ||
                    !is_finite_f64(ht[3]) || !is_finite_f64(ht[4]) || !is_finite_f64(ht[5])) {
                    break;
                }

                /* Active-set box projection on [-25, 25]^3 */
                int act[3] = {0, 0, 0};
                double gp[3];
                for (int j = 0; j < 3; j++) {
                    if ((th[j] <= -25.0 && gt[j] < 0.0) || (th[j] >= 25.0 && gt[j] > 0.0)) {
                        act[j] = 1;
                        gp[j] = 0.0;
                    } else {
                        gp[j] = gt[j];
                    }
                }
                double gtol = 1e-10 * (fabs(ll) > 1.0 ? fabs(ll) : 1.0);
                if (fabs(gp[0]) < gtol && fabs(gp[1]) < gtol && fabs(gp[2]) < gtol) {
                    converged = 1;
                    break;
                }

                double step[3];
                int ok = 0;
                while (damp <= 1e12) {
                    double a00 = -ht[0] + damp, a01 = -ht[1], a02 = -ht[2];
                    double a11 = -ht[3] + damp, a12 = -ht[4], a22 = -ht[5] + damp;
                    double rhs[3] = {gp[0], gp[1], gp[2]};
                    if (act[0]) { a00 = 1.0; a01 = 0.0; a02 = 0.0; rhs[0] = 0.0; }
                    if (act[1]) { a01 = 0.0; a11 = 1.0; a12 = 0.0; rhs[1] = 0.0; }
                    if (act[2]) { a02 = 0.0; a12 = 0.0; a22 = 1.0; rhs[2] = 0.0; }
                    ok = solve_spd3(a00, a01, a02, a11, a12, a22, rhs, step);
                    if (ok) break;
                    damp *= 10.0;
                }
                if (!ok) break;

                double smax = fabs(step[0]);
                if (fabs(step[1]) > smax) smax = fabs(step[1]);
                if (fabs(step[2]) > smax) smax = fabs(step[2]);
                if (damp <= 1.0 && smax < 1e-10) {
                    converged = 1;
                    break;
                }
                if (smax > 2.0) {
                    double sc = 2.0 / smax;
                    step[0] *= sc;
                    step[1] *= sc;
                    step[2] *= sc;
                }
                double th_c[3];
                double actual_smax = 0.0;
                for (int j = 0; j < 3; j++) {
                    double v = th[j] + step[j];
                    if (v < -25.0) v = -25.0;
                    if (v > 25.0) v = 25.0;
                    th_c[j] = v;
                    double dv = fabs(v - th[j]);
                    if (dv > actual_smax) actual_smax = dv;
                }
                if (damp <= 1.0 && actual_smax < 1e-12) {
                    converged = 1;
                    break;
                }
                double mu_c = exp(th_c[0]);
                double be_c = exp(th_c[2]);
                double al_c = stat_mode ? (be_c / (1.0 + exp(-th_c[1]))) : exp(th_c[1]);
                double ll_c, g_c[3], h_c[6];
                univ_eval_full(t_arr, (size_t)n_ev, T_win, mu_c, al_c, be_c, &ll_c, g_c, h_c);
                if (is_finite_f64(ll_c) && ll_c > ll) {
                    th[0] = th_c[0]; th[1] = th_c[1]; th[2] = th_c[2];
                    mu = mu_c; al = al_c; be = be_c;
                    ll = ll_c;
                    memcpy(g, g_c, sizeof(g));
                    memcpy(h, h_c, sizeof(h));
                    damp = damp * 0.25;
                    if (damp < 1e-12) damp = 1e-12;
                    if (actual_smax < 1e-10) {
                        converged = 1;
                        it++;
                        break;
                    }
                } else {
                    damp *= 10.0;
                    if (!(damp <= 1e12)) break;
                }
            }
            if (converged) status_flags++;
            double se_mu, se_al, se_be, se_n;
            compute_obs_ses(al, be, h, &se_mu, &se_al, &se_be, &se_n);
            out_data[0 * n_par + k] = mu;
            out_data[1 * n_par + k] = al;
            out_data[2 * n_par + k] = be;
            out_data[3 * n_par + k] = ll;
            out_data[4 * n_par + k] = al / be;
            out_data[5 * n_par + k] = se_mu;
            out_data[6 * n_par + k] = se_al;
            out_data[7 * n_par + k] = se_be;
            out_data[8 * n_par + k] = se_n;
            out_data[9 * n_par + k] = (double)it + (converged ? 0.0 : 1000.0);
        }
    } else if (mode == MODE_COMPENSATOR_GOF) {
        const double *p = t_arr + n_ev;
        double mu = p[0], al = p[1], be = p[2];
        size_t m = (size_t)n_ev - 1U;
        double *tau = out_data + 8;
        double *sorted = m2_sorted;
        double ratio = al / be;
        double A = 0.0;
        double ll_sum = log(mu);
        double sum_tau = 0.0;
        double min_tau = 1e300;
        for (size_t i = 0; i < m; i++) {
            double dt = t_arr[i + 1] - t_arr[i];
            double x = be * dt;
            double E = exp(-x);
            double A_plus = A + 1.0;
            double ti = (x <= 0.1)
                ? (mu * dt + al * (dt * phi1_scalar(x)) * A_plus)
                : (mu * dt + ratio * (1.0 - E) * A_plus);
            tau[i] = ti;
            sorted[i] = ti;
            sum_tau += ti;
            if (ti < min_tau) min_tau = ti;
            A = E * A_plus;
            ll_sum += log(mu + al * A);
        }
        double dt_T = T_win - t_arr[n_ev - 1];
        double A_T = exp(-be * dt_T) * (A + 1.0);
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
        for (size_t i = 0; i < m; i++) {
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
        for (size_t k = 0; k < m; k++) {
            double F = 1.0 - exp(-sorted[k]);
            double d_hi = fabs((double)(k + 1) * inv_m - F);
            double d_lo = fabs((double)k * inv_m - F);
            if (d_hi > ks) ks = d_hi;
            if (d_lo > ks) ks = d_lo;
        }
        out_data[0] = ks;
        out_data[1] = mean_tau;
        out_data[2] = var_tau;
        out_data[3] = disp;
        out_data[4] = lag1;
        out_data[5] = lam_T;
        out_data[6] = ll_sum / (double)n_ev;
        out_data[7] = min_tau;
    } else if (mode == MODE_BIV_EVAL) {
        const double *m_arr = t_arr + n_ev;
        const double *p_base = m_arr + n_ev;
        for (size_t k = 0; k < (size_t)n_par; k++) {
            double mu0 = p_base[0 * n_par + k], mu1 = p_base[1 * n_par + k];
            double a00 = p_base[2 * n_par + k], a01 = p_base[3 * n_par + k];
            double a10 = p_base[4 * n_par + k], a11 = p_base[5 * n_par + k];
            double b00 = p_base[6 * n_par + k], b01 = p_base[7 * n_par + k];
            double b10 = p_base[8 * n_par + k], b11 = p_base[9 * n_par + k];

            double A00 = 0.0, A01 = 0.0, A10 = 0.0, A11 = 0.0;
            double B00 = 0.0, B01 = 0.0, B10 = 0.0, B11 = 0.0;
            double sw0 = 0.0, sw1 = 0.0;
            double sAw00 = 0.0, sAw01 = 0.0, sAw10 = 0.0, sAw11 = 0.0;
            double sBw00 = 0.0, sBw01 = 0.0, sBw10 = 0.0, sBw11 = 0.0;
            double cnt0 = 0.0, cnt1 = 0.0;
            double ll = 0.0;

            for (size_t i = 0; i < (size_t)n_ev; i++) {
                if (i > 0) {
                    double dt = t_arr[i] - t_arr[i - 1];
                    double e00 = exp(-b00 * dt), e01 = exp(-b01 * dt);
                    double e10 = exp(-b10 * dt), e11 = exp(-b11 * dt);
                    A00 *= e00; A01 *= e01; A10 *= e10; A11 *= e11;
                    B00 = e00 * B00 - dt * A00; B01 = e01 * B01 - dt * A01;
                    B10 = e10 * B10 - dt * A10; B11 = e11 * B11 - dt * A11;
                }
                if (m_arr[i] < 0.5) {
                    double lam = mu0 + a00 * A00 + a01 * A01;
                    double w = 1.0 / lam;
                    ll += log(lam);
                    sw0 += w;
                    sAw00 += A00 * w; sAw01 += A01 * w;
                    sBw00 += B00 * w; sBw01 += B01 * w;
                    A00 += 1.0; A10 += 1.0;
                    cnt0 += 1.0;
                } else {
                    double lam = mu1 + a10 * A10 + a11 * A11;
                    double w = 1.0 / lam;
                    ll += log(lam);
                    sw1 += w;
                    sAw10 += A10 * w; sAw11 += A11 * w;
                    sBw10 += B10 * w; sBw11 += B11 * w;
                    A01 += 1.0; A11 += 1.0;
                    cnt1 += 1.0;
                }
            }
            double dt_T = T_win - t_arr[n_ev - 1];
            double e00 = exp(-b00 * dt_T), e01 = exp(-b01 * dt_T);
            double e10 = exp(-b10 * dt_T), e11 = exp(-b11 * dt_T);
            double S00 = e00 * A00, S01 = e01 * A01, S10 = e10 * A10, S11 = e11 * A11;
            double T00 = e00 * B00 - dt_T * S00, T01 = e01 * B01 - dt_T * S01;
            double T10 = e10 * B10 - dt_T * S10, T11 = e11 * B11 - dt_T * S11;

            double b_mat[4] = {b00, b01, b10, b11};
            double s_mat[4] = {S00, S01, S10, S11};
            double t_mat[4] = {T00, T01, T10, T11};
            double c_arr[2] = {cnt0, cnt1};
            double K0[4], K1[4];
            double u_max = T_win - t_arr[0];
            for (int idx = 0; idx < 4; idx++) {
                int j = idx & 1;
                double nj_m_s = c_arr[j] - s_mat[idx];
                if (c_arr[j] > 0.0 && (b_mat[idx] * u_max <= 0.1 || nj_m_s < 0.1 * c_arr[j])) {
                    exact_comp_k012(t_arr, (size_t)n_ev, m_arr, j, T_win, b_mat[idx], &K0[idx], &K1[idx], NULL);
                } else {
                    double ib = 1.0 / b_mat[idx];
                    K0[idx] = nj_m_s * ib;
                    K1[idx] = nj_m_s * (ib * ib) + t_mat[idx] * ib;
                }
            }

            ll -= (mu0 + mu1) * T_win + a00 * K0[0] + a01 * K0[1] + a10 * K0[2] + a11 * K0[3];
            double g00 = a00 / b00, g01 = a01 / b01, g10 = a10 / b10, g11 = a11 / b11;
            double disc = (g00 - g11) * (g00 - g11) + 4.0 * g01 * g10;
            double rho = 0.5 * ((g00 + g11) + sqrt(disc > 0.0 ? disc : 0.0));

            out_data[0 * n_par + k] = ll;
            out_data[1 * n_par + k] = rho;
            out_data[2 * n_par + k] = sw0 - T_win;
            out_data[3 * n_par + k] = sw1 - T_win;
            out_data[4 * n_par + k] = sAw00 - K0[0];
            out_data[5 * n_par + k] = sAw01 - K0[1];
            out_data[6 * n_par + k] = sAw10 - K0[2];
            out_data[7 * n_par + k] = sAw11 - K0[3];
            out_data[8 * n_par + k] = a00 * (sBw00 + K1[0]);
            out_data[9 * n_par + k] = a01 * (sBw01 + K1[1]);
            out_data[10 * n_par + k] = a10 * (sBw10 + K1[2]);
            out_data[11 * n_par + k] = a11 * (sBw11 + K1[3]);
        }
    } else {
        for (size_t i = 0; i < (size_t)n_ev; i++) {
            out_data[i] = exp(body[i]);
            out_data[n_ev + i] = log(body[i]);
        }
    }

    uint64_t t1 = read_cntvct();
    uint64_t ticks = t1 - t0;

    free(m2_sorted);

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
