/* Same model as rockfit.track (the reference; tests/analysis/test_rockfit.py compares them).
   Candidates are stepped in blocks with polynomial sin/cos/exp, so the compiler can vectorise the inner loop. */
#include <math.h>
#define G0 9.81
#define W 0.7
#define D 0.95
#define B 32
static inline double lo(double a, double b) { return a < b ? a : b; }
static inline double hi(double a, double b) { return a > b ? a : b; }
/* p: np rows of 5 shared + 4 start values; X, A: np rows of n */
void track(const double *p, int np, double r, double K, double dt, int n, double kap, double *X, double *A) {
    const double PI = 3.14159265358979323846;
    for (int m0 = 0; m0 < np; m0 += B) {
        int nb = np - m0 < B ? np - m0 : B;
        double mr[B], c[B], ph[B], mu[B], a[B], b[B], J[B], x[B], v[B], th[B], om[B], al[B], q[B];
        for (int m = 0; m < nb; m++) {
            const double *u = p + 9 * (m0 + m);
            mr[m] = exp(u[0]); c[m] = exp(u[1]) * r; ph[m] = u[2]; mu[m] = exp(u[3]);
            a[m] = 2 * dt / (D * exp(u[4])); b[m] = 1 - exp(-a[m]);
            double e = c[m] / r;
            J[m] = r * r * ((1 - W) * K + e * e * ((1 - W) + W * (1 / W - 1) * (1 / W - 1)));
            x[m] = u[5]; v[m] = u[6]; th[m] = u[7] + ph[m]; om[m] = u[8]; al[m] = 0; q[m] = 0;
        }
        for (int i = 0; i < n; i++) {
            for (int m = 0; m < nb; m++) {
                X[(long)(m0 + m) * n + i] = x[m];
                A[(long)(m0 + m) * n + i] = th[m] - ph[m];
            }
#pragma clang loop vectorize(enable)
            for (int m = 0; m < nb; m++) {
                double tm = th[m] + 0.5 * dt * om[m];
                double h = rint(tm / PI), z = tm - h * PI, o = h - 2 * rint(0.5 * h), sg = 1 - 2 * o * o, y2 = z * z;
                double s = sg * z * (1 + y2 * (-1. / 6 + y2 * (1. / 120 + y2 * (-1. / 5040 + y2 * (1. / 362880
                         + y2 * (-1. / 39916800 + y2 * (1. / 6227020800.)))))));
                double k = sg * (1 + y2 * (-0.5 + y2 * (1. / 24 + y2 * (-1. / 720 + y2 * (1. / 40320
                         + y2 * (-1. / 3628800 + y2 * (1. / 479001600. - y2 / 87178291200.)))))));
                double cm = c[m], w = om[m], ck = cm * k, cs = cm * s, Jc = J[m] + cm * cm;
                double N = hi(G0 + cs * al[m] + ck * w * w, 0), d = Jc - ck * ck;
                double f1 = -cs * w * w, f2 = -G0 * cs;
                double dv = dt * (Jc * f1 + ck * f2) / d, dw = dt * (ck * f1 + f2) / d;
                double M = Jc + r * r - 2 * r * ck, sl = v[m] - r * w;
                double u1 = mu[m] * sl, u2 = mr[m] * w;
                double sh1 = sqrt(hi(1 - q[m] * q[m], 0)), sh2 = fabs(u2) / sqrt(u1 * u1 + u2 * u2 + 1e-18);
                double share = fabs(q[m]) < 1 ? sh1 : sh2, lim = dt * mr[m] * N * share;
                double g = mu[m] / mr[m], y = 1 / (1 + kap * M * g * g), t = -y * a[m] / 16;
                double ex = 1 + t * (1 + t * (0.5 + t * (1. / 6 + t * (1. / 24 + t / 120))));
                ex *= ex; ex *= ex; ex *= ex; ex *= ex;
                double T = hi(-lim, lo(lim, -M * ((1 - ex) * w - y * dt * G0 * cs / M)));
                dv += ck * T / d;
                dw += T / d;
                double iv = (Jc - ck * r) / d, io = (ck - r) / d;
                double P = -D * (b[m] * sl + dv - r * dw) / (iv - r * io);
                lim = hi(mu[m] * N * dt, 1e-12);
                double qq = hi(-1, lo(1, P / lim)), v1 = v[m] + dv + iv * qq * lim, o1 = w + dw + io * qq * lim;
                q[m] = qq;
                al[m] = (o1 - w) / dt;
                x[m] += 0.5 * dt * (v[m] + v1);
                th[m] += 0.5 * dt * (w + o1);
                v[m] = v1;
                om[m] = o1;
            }
        }
    }
}
