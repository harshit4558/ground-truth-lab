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
    lib.totals.argtypes = [ct.c_void_p, p]
    for f in (lib.volume, lib.maxrel):
        f.restype, f.argtypes = d, [ct.c_void_p]
    lib.step.argtypes = [ct.c_void_p, d, p, i, p, p, p, p]
    return lib


LIB = _lib()


def _p(a):
    return a.ctypes.data_as(ct.POINTER(ct.c_double))


def wall_distance(r, z, profile):
    """Signed distance to the inside wall (negative inside), from the profile turned about the bottle's axis."""
    pts = np.vstack([[0, profile[0, 0]], profile[:, ::-1], [0, profile[-1, 0]]])
    q = np.stack([r, z], -1)
    d = np.full(r.shape, np.inf)
    for a, b in zip(pts[:-1], pts[1:]):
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

    def __init__(self, fill_height, h=0.0026, profile=PROFILE, mass=SHELL_MASS, tilt=(0, 0), rho=1000.0, nu=1e-6):
        self.h, self.mass, self.profile = h, mass, profile
        self.zc, self.I = shell_inertia(profile, mass)
        R, H = profile[:, 1].max(), profile[-1, 0]
        nr, nz = 2 * int(np.ceil(R / h + 1)), int(np.ceil(H / h)) + 2
        self.n = (nr, nr, nz)
        self.org = np.array([-nr * h / 2, -nr * h / 2, -h * 1.0 - self.zc])
        ax = [np.arange(m + 1) * h + o for m, o in zip(self.n, self.org)]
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
        self._shift = view(11, (1,))
        self.phi[:] = Z + self.zc - fill_height - tilt[0] * X - tilt[1] * Y
        LIB.start(self.g)
        self.pos, self.quat = np.array([0, 0, self.zc + WALL]), np.array([1.0, 0, 0, 0])
        self.t = 0.0

    @property
    def R(self):
        return quat_mat(self.quat)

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
            r = np.meshgrid(*[x * self.h + o for x, o in zip(ax, self.org)], indexing="ij")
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
        z = np.zeros(3)
        v1, om1 = np.ascontiguousarray(v1, float), np.ascontiguousarray(om1, float)
        it = LIB.step(self.g, dt, _p(g), 1, _p(v1), _p(om1), _p(z), _p(z))
        self._advance(dt)
        return it

    def free(self, dt, force=None, torque=None, gravity=G):
        g = self.R.T @ np.array([0, 0, -gravity])
        f = np.zeros(3) if force is None else np.ascontiguousarray(force, float)
        t = np.zeros(3) if torque is None else np.ascontiguousarray(torque, float)
        it = LIB.step(self.g, dt, _p(g), 0, _p(f), _p(f), _p(f), _p(t))
        self._advance(dt)
        return it
