"""A plastic bottle of water: rigid shell + grid-based free-surface flow (`fluid.c`), solved together."""

from __future__ import annotations

import ctypes as ct
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
G = 9.81
# inside profile of a 500 ml bottle: (height, radius) in metres
PROFILE = np.array([(0, 0.0315), (0.128, 0.0315), (0.150, 0.0265), (0.168, 0.0170), (0.178, 0.0125), (0.200, 0.0125)])
WALL, HEIGHT = 0.0005, 0.205
SHELL_MASS = 0.026


def _lib():
    src = HERE / "fluid.c"
    flags = ["-O3", "-ffast-math", "-mcpu=apple-m1", "-shared", "-fPIC"]
    key = hashlib.sha256(src.read_bytes() + " ".join(flags).encode()).hexdigest()[:16]
    out = Path(tempfile.gettempdir()) / f"bottlefluid_{os.getuid()}_{key}.so"
    if not out.exists():
        tmp = out.with_suffix(f".{os.getpid()}")
        subprocess.run(["cc", *flags, "-o", str(tmp), str(src), "-lm"], check=True)
        tmp.rename(out)
    lib = ct.CDLL(str(out))
    d, p, i = ct.c_double, ct.POINTER(ct.c_double), ct.c_int
    lib.make.restype, lib.make.argtypes = ct.c_void_p, [ct.POINTER(i), d, p, p, p, d, d, d, p]
    lib.ptr.restype, lib.ptr.argtypes = p, [ct.c_void_p, i]
    lib.start.argtypes, lib.iters.argtypes = [ct.c_void_p], [ct.c_void_p]
    lib.totals.argtypes, lib.keep.argtypes = [ct.c_void_p, p], [ct.c_void_p, i]
    for f in (lib.volume, lib.maxrel):
        f.restype, f.argtypes = d, [ct.c_void_p]
    lib.step.argtypes = [ct.c_void_p, d, p, p, p, p]
    return lib


LIB = _lib()


def _p(a):
    return a.ctypes.data_as(ct.POINTER(ct.c_double))


def wall_distance(r, z, profile):
    """Signed distance to the inside wall (negative inside), from the profile turned about the bottle's axis."""
    pts = np.vstack([[0, profile[0, 0]], profile[:, ::-1], [0, profile[-1, 0]]])
    q = np.stack([r, z], -1)
    d = np.full(r.shape, np.inf)
    for a, b in zip(pts[:-1], pts[1:], strict=True):
        e = b - a
        t = np.clip(((q - a) @ e) / max(e @ e, 1e-18), 0, 1)
        d = np.minimum(d, np.linalg.norm(q - a - t[..., None] * e, axis=-1))
    inside = (z > profile[0, 0]) & (z < profile[-1, 0]) & (r < np.interp(z, profile[:, 0], profile[:, 1]))
    return np.where(inside, -d, d)


def shell_inertia(profile=PROFILE, mass=SHELL_MASS):
    """Centre height and inertia of a shell with even thickness, plus a 3 g cap."""
    z = np.linspace(0, profile[-1, 0], 400)
    r = np.interp(z, profile[:, 0], profile[:, 1])
    ds = np.hypot(np.gradient(z), np.gradient(r))
    m, cap = r * ds, 0.003
    base = profile[0, 1] ** 2 / 2
    tot = m.sum() + base
    m, base = m / tot * (mass - cap), base / tot * (mass - cap)
    zc = (m @ z + cap * profile[-1, 0]) / mass
    rb = profile[0, 1]
    axial = m @ r**2 + base * rb**2 / 2 + cap * 0.0135**2 / 2
    side = m @ (r**2 / 2 + (z - zc) ** 2) + base * (rb**2 / 4 + zc**2) + cap * (profile[-1, 0] - zc) ** 2
    return zc, np.array([side, side, axial])


def quat_mat(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def quat_mul(a, b):
    w, v, x, u = a[0], a[1:], b[0], b[1:]
    return np.r_[w * x - v @ u, w * u + x * v + np.cross(v, u)]


def rot_quat(v):
    t = np.linalg.norm(v)
    return np.r_[np.cos(t / 2), (np.sin(t / 2) / t if t > 1e-12 else 0.5) * np.asarray(v)]


class Bottle:
    """`pos`/`quat`: pose of the shell's mass centre; `v`, `om`: velocity and spin in bottle axes."""

    def __init__(self, fill_height, h=0.0026, profile=PROFILE, mass=SHELL_MASS, tilt=(0, 0), rho=1000.0, nu=1e-6, keep=True):
        self.h, self.mass, self.profile = h, mass, profile
        self.zc, self.I = shell_inertia(profile, mass)
        R, H = profile[:, 1].max(), profile[-1, 0]
        nr, nz = 2 * int(np.ceil(R / h + 1)), int(np.ceil(H / h)) + 2
        self.n = (nr, nr, nz)
        self.org = np.array([-nr * h / 2, -nr * h / 2, -h * 1.0 - self.zc])
        ax = [np.arange(m + 1) * h + o for m, o in zip(self.n, self.org, strict=True)]
        X, Y, Z = np.meshgrid(*ax, indexing="ij")
        sdc = np.ascontiguousarray(wall_distance(np.hypot(X, Y), Z + self.zc, profile))
        self.X = np.meshgrid(*[a[:-1] + h / 2 for a in ax], indexing="ij")
        X, Y, Z = self.X
        self.sd = np.ascontiguousarray(wall_distance(np.hypot(X, Y), Z + self.zc, profile))
        self.g = LIB.make((ct.c_int * 3)(*self.n), h, _p(self.org), _p(sdc), _p(self.sd), rho, nu, mass, _p(self.I))
        view = lambda w, shape: np.ctypeslib.as_array(LIB.ptr(self.g, w), shape)  # noqa: E731
        self.phi, self.vol, self.p = (view(w, self.n) for w in (0, 1, 2))
        self.w = [view(3 + a, tuple(m + (a == b) for b, m in enumerate(self.n))) for a in range(3)]
        self.v, self.om, self.F, self.T = (view(w, (3,)) for w in (6, 7, 8, 9))
        self.fixed = view(13, (2,))  # total size of the momentum and angular momentum corrections
        self._shift, self._vol0 = view(11, (1,)), view(10, (1,))
        self.phi[:] = Z + self.zc - fill_height - tilt[0] * X - tilt[1] * Y
        LIB.start(self.g)
        LIB.keep(self.g, int(keep))  # give back the momentum that the grid loses
        self.pos, self.quat = np.array([0, 0, self.zc + WALL]), np.array([1.0, 0, 0, 0])
        self.t = 0.0

    @property
    def R(self):
        return quat_mat(self.quat)

    @property
    def volume0(self):
        """Water volume that the solver keeps constant."""
        return float(self._vol0[0])

    @volume0.setter
    def volume0(self, v):
        self._vol0[0] = v

    @property
    def surface_shift(self):
        return float(self._shift[0])

    def totals(self):
        o = np.zeros(11)
        LIB.totals(self.g, _p(o))
        return dict(p=o[:3], L=o[3:6], ke=o[6], m=o[7], com=o[8:])

    def set_motion(self, v, om):
        """Start everything (shell and water) in the same rigid motion; `v`, `om` in bottle axes."""
        self.v[:], self.om[:] = v, om
        for a in range(3):
            ax = [np.arange(m) + (0 if b == a else 0.5) for b, m in enumerate(self.w[a].shape)]
            r = np.meshgrid(*[x * self.h + o for x, o in zip(ax, self.org, strict=True)], indexing="ij")
            b, c = (a + 1) % 3, (a + 2) % 3
            self.w[a][:] = v[a] + om[b] * r[c] - om[c] * r[b]

    def _advance(self, dt):
        self.pos = self.pos + dt * self.R @ self.v
        q = quat_mul(self.quat, rot_quat(self.om * dt))
        self.quat = q / np.linalg.norm(q)
        self.t += dt

    def held(self, dt, v1, om1, gravity=G):
        """The hand sets the motion; afterwards `F`, `T` hold the water's push on the shell (bottle axes)."""
        g = self.R.T @ np.array([0, 0, -gravity])
        v1, om1 = np.ascontiguousarray(v1, float), np.ascontiguousarray(om1, float)
        it = LIB.step(self.g, dt, _p(g), _p(v1), _p(om1), None)
        self._advance(dt)
        return it

    def contact_points(self):
        """Points on the outside of the shell (bottle axes, from the shell's centre): base rim, side rings, cap rim."""
        if not hasattr(self, "_cp"):
            a = np.arange(24) * 2 * np.pi / 24
            top = self.profile[-1, 0] + WALL
            rings = [(-WALL, 0.0300), (0.004, 0.0320), (0.06, 0.0320), (0.128, 0.0320), (0.150, 0.0270), (top, 0.0135)]
            self._cp = np.concatenate(
                [np.stack([r * np.cos(a), r * np.sin(a), 0 * a + z - self.zc], 1) for z, r in rings]
            )
        return self._cp

    def free(self, dt, table=None, mu=0.35, k=5e3, c=18.0, gravity=G):
        """The bottle flies or stands on a table at height `table`. Contact: springs with damping and friction, implicit in
        time and solved together with the water. Per point: k from patent press tests of 500 ml bottles; c chosen so that the
        lowest point keeps about 0.2 of its speed, as filmed in real flips (arXiv 2502.12946, fig. 5a). mu is assumed."""
        R = self.R
        g = R.T @ np.array([0, 0, -gravity])
        v, om, L = self.v.copy(), self.om.copy(), self.I * self.om
        M = np.diag(np.r_[np.full(3, self.mass), self.I])
        rhs = np.r_[self.mass * (v + dt * (g - np.cross(om, v))), L - dt * np.cross(om, L)]
        self.contact = 0.0
        if table is not None:
            r = self.contact_points()
            pen = table - (self.pos + r @ R.T)[:, 2]
            for q in np.nonzero(pen > 0)[0]:
                n, x = R.T @ np.array([0, 0, 1.0]), r[q]
                u = v + np.cross(om, x)
                fn = max(0.0, k * pen[q] - c * (u @ n))
                ut = u - (u @ n) * n
                ct_ = min(mu * fn / max(np.linalg.norm(ut), 1e-9), 200.0)
                cn = dt * k + c if fn > 0 else 0.0
                S = np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]])
                J = np.hstack([np.eye(3), -S])  # point velocity from (v, om)
                N = np.outer(n, n)
                M += dt * J.T @ (cn * N + ct_ * (np.eye(3) - N)) @ J
                if fn > 0:
                    rhs += dt * k * pen[q] * (J.T @ n)
                self.contact += fn
        Minv = np.ascontiguousarray(np.linalg.inv(M))
        V = Minv @ rhs
        v1, om1 = np.ascontiguousarray(V[:3]), np.ascontiguousarray(V[3:])
        it = LIB.step(self.g, dt, _p(g), _p(v1), _p(om1), _p(Minv))
        self._advance(dt)
        return it
