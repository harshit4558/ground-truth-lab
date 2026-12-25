/* Same model as rockfit.track (the reference; tests/analysis/test_rockfit.py compares them). One candidate at a time. */
#include <math.h>
#define G0 9.81
#define W 0.7
#define K 0.5
#define D 0.95
static double lo(double a, double b) { return a < b ? a : b; }
static double hi(double a, double b) { return a > b ? a : b; }
/* p: np rows of 5 shared + 4 start values; X, A: np rows of n */
void track(const double *p, int np, double r, double dt, int n, double kap, double *X, double *A) {
    for (int m = 0; m < np; m++, p += 9, X += n, A += n) {
        double mr = exp(p[0]), c = exp(p[1]) * r, ph = p[2], mu = exp(p[3]);
        double b = 1 - exp(-2 * dt / (D * exp(p[4]))), e = c / r;
        double J = r * r * ((1 - W) * K + e * e * ((1 - W) + W * (1 / W - 1) * (1 / W - 1)));
        double x = p[5], v = p[6], th = p[7] + ph, om = p[8], al = 0, q = 0;
        for (int i = 0; i < n; i++) {
            X[i] = x;
            A[i] = th - ph;
            double tm = th + 0.5 * dt * om, s = sin(tm), k = cos(tm);
            double N = hi(G0 + c * s * al + c * k * om * om, 0), d = J + c * c - c * k * c * k;
            double f1 = -c * s * om * om, f2 = -G0 * c * s;
            double dv = dt * ((J + c * c) * f1 + c * k * f2) / d, dw = dt * (c * k * f1 + f2) / d;
            double M = J + r * r + c * c - 2 * r * c * k, sl = v - r * om, share;
            if (fabs(q) < 1) share = sqrt(1 - q * q);
            else share = fabs(mr * om) / sqrt(mu * sl * mu * sl + mr * om * mr * om + 1e-18);
            double lim = dt * mr * N * share;
            double y = 1 / (1 + kap * M * (mu / mr) * (mu / mr)), br = 1 - pow(1 - b, y);
            double T = hi(-lim, lo(lim, -M * (br * om - y * dt * G0 * c * s / M)));
            dv += c * k * T / d;
            dw += T / d;
            double iv = (J + c * c - c * k * r) / d, io = (c * k - r) / d;
            double P = -D * (b * sl + dv - r * dw) / (iv - r * io);
            lim = hi(mu * N * dt, 1e-12);
            q = hi(-1, lo(1, P / lim));
            double v1 = v + dv + iv * q * lim, o1 = om + dw + io * q * lim;
            al = (o1 - om) / dt;
            x += 0.5 * dt * (v + v1);
            th += 0.5 * dt * (om + o1);
            v = v1;
            om = o1;
        }
    }
}
