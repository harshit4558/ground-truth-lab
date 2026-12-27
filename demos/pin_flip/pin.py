"""Two toy bowling pins: same outside, same weight, a steel slug hidden at a different height. All sizes are our design.

python pin.py   prints the mass properties and tips-over angles, and checks the simulated bounce and free flight"""

import mujoco
import numpy as np

G = 9.81
# height, radius (m); fingers hold the neck
PROFILE = 1e-3 * np.array(
    [[0, 25], [3, 26], [25, 31], [45, 34.2], [65, 35], [85, 32.5], [105, 26], [122, 18.5], [135, 14], [145, 13],
     [155, 14.2], [165, 17], [176, 19], [186, 17.5], [194, 12.5], [198.5, 6], [200, 0.1]]
)  # fmt: skip
HOLD = 0.145
M_SHELL, M_SLUG = 0.100, 0.200
SLUG_R, SLUG_H = 0.014, 0.0413  # steel, 7.87 g/cm3
ROLL = 0.0005  # rolling resistance (m), assumed; without it a pin circles on its rim for ever
COM = dict(A=0.060, B=0.090)  # balance point above the base


def shell():
    """Mass centre height and inertia (transverse, axial) of a thin even shell of mass M_SHELL, about its own centre."""
    z = np.linspace(0, PROFILE[-1, 0], 4000)
    r = np.interp(z, PROFILE[:, 0], PROFILE[:, 1])
    ds = np.hypot(np.gradient(z), np.gradient(r)) * r
    base = np.linspace(0, PROFILE[0, 1], 400)  # bottom disc
    w = np.r_[ds, base * np.gradient(base)]
    z, r = np.r_[z, 0 * base], np.r_[r, base]
    w = w / w.sum() * M_SHELL
    c = w @ z / M_SHELL
    return c, w @ (r**2 / 2 + (z - c) ** 2), w @ r**2


def props(com):
    """Mass, balance point, inertia (transverse, axial) about it, and the slug's height, for a wished balance point."""
    cs, It, Ia = shell()
    M = M_SHELL + M_SLUG
    zs = (M * com - M_SHELL * cs) / M_SLUG
    t = It + M_SHELL * (cs - com) ** 2 + M_SLUG * ((3 * SLUG_R**2 + SLUG_H**2) / 12 + (zs - com) ** 2)
    return dict(m=M, com=com, It=t, Ia=Ia + M_SLUG * SLUG_R**2 / 2, slug=zs)


RIM_R, RIM_N = (
    0.0005,
    48,
)  # the edge of the base as small balls: exact contact with any table (disc on disc is not, when nearly flat)


def rim():
    a = 2 * np.pi * np.arange(RIM_N) / RIM_N
    return (PROFILE[0, 1] - RIM_R) * np.stack([np.cos(a), np.sin(a)], 1)


def body_xml(p, name="pin"):
    """Free body with its origin at the centre of the base."""
    g = [f'<geom type="sphere" size="{RIM_R}" pos="{x:.6f} {y:.6f} {RIM_R}" class="pin"/>' for x, y in rim()]
    g += ['<geom type="ellipsoid" size="0.035 0.035 0.061" pos="0 0 0.0645" class="pin"/>']
    g += ['<geom type="capsule" size="0.013" fromto="0 0 0.11 0 0 0.165" class="pin"/>']
    g += ['<geom type="ellipsoid" size="0.019 0.019 0.024" pos="0 0 0.176" class="pin"/>']
    return (
        f'<body name="{name}"><freejoint/><inertial pos="0 0 {p["com"]}" mass="{p["m"]}" '
        f'diaginertia="{p["It"]} {p["It"]} {p["Ia"]}"/>{"".join(g)}</body>'
    )


def damp(e):
    """MuJoCo damping ratio for a bounce with restitution e (ideal spring and damper)."""
    k = np.log(max(e, 1e-3))
    return -k / np.hypot(np.pi, k)


def model(p, e=0.2, mu=0.5, dt=2.5e-4, tc=0.004, disc=None):
    """Pin above an endless table at z = 0, or above a round one of 10 cm radius at `disc` (x, y) with a floor 0.83 m below."""
    surf = f'friction="{mu} 0.003 {ROLL}" solref="{tc} {damp(e)}" solimp="0.95 0.99 0.0005" condim="6"'
    ground = f'<geom name="table" type="plane" size="2 2 .1" {surf}/>'
    if disc is not None:
        ground = (
            f'<geom name="table" type="cylinder" size="0.10 0.01" pos="{disc[0]} {disc[1]} -0.01" {surf}/>'
            f'<geom name="floor" type="plane" size="3 3 .1" pos="0 0 -0.83" {surf}/>'
        )
    return mujoco.MjModel.from_xml_string(
        f"""<mujoco><option timestep="{dt}" integrator="implicitfast" cone="elliptic" impratio="10"><flag multiccd="enable"/></option>
        <default><default class="pin"><geom friction="{mu} 0.003 {ROLL}" condim="6" solref="{tc} {damp(e)}" solimp="0.95 0.99 0.0005"/>
        </default></default><worldbody>{ground}{body_xml(p)}</worldbody></mujoco>"""
    )


def drop(m, d, tilt, spin, vz, vx, com, T=1.5):
    """Touchdown in the x-z plane: tilt and spin (about +y) positive towards +x, falling at vz, drifting at vx (mass centre)."""
    mujoco.mj_resetData(m, d)
    s, c = np.sin(tilt), np.cos(tilt)
    d.qpos[:] = [0, 0, PROFILE[0, 1] * abs(s) + 1e-4, np.cos(tilt / 2), 0, np.sin(tilt / 2), 0]
    # velocity of the body origin (base centre) from that of the mass centre
    d.qvel[:] = [vx - spin * com * c, 0, -vz + spin * com * s, 0, spin, 0]
    n = int(T / m.opt.timestep)
    for k in range(n):
        mujoco.mj_step(m, d)
        if k % 40 == 0:
            up = 1 - 2 * (d.qpos[4] ** 2 + d.qpos[5] ** 2)
            if up < 0.6:
                return False, d.qpos[0]
    return bool(up > 0.9995 and np.abs(d.qvel[3:]).max() < 0.3), d.qpos[0]


if __name__ == "__main__":
    for k, c in COM.items():
        p = props(c)
        print(
            k,
            {a: float(f"{b:.4g}") for a, b in p.items()},
            f"tips over at {np.degrees(np.arctan(PROFILE[0, 1] / c)):.1f} deg",
        )
    for e in (0.0, 0.2, 0.4):
        m = model(props(0.06), e=e)
        d = mujoco.MjData(m)
        d.qpos[2], d.qvel[2] = 1e-4, -1.5
        v = []
        for _ in range(400):
            mujoco.mj_step(m, d)
            v.append(d.qvel[2])
        print(f"bounce asked {e}, simulated {max(v) / 1.5:.2f}")
    m = model(props(0.06))
    d = mujoco.MjData(m)
    d.qpos[2], d.qvel[2], d.qvel[4], d.qvel[5] = 3, 3, 8, 1
    H = lambda: (mujoco.mj_forward(m, d), mujoco.mj_subtreeVel(m, d), d.subtree_angmom[1].copy())[2]  # noqa: E731
    h0 = H()
    for _ in range(3200):
        mujoco.mj_step(m, d)
    print(
        "free flight 0.8 s: angular momentum kept",
        f"{100 * np.linalg.norm(H()) / np.linalg.norm(h0):.2f}%, direction change {np.degrees(np.arccos(min(1, H() @ h0 / np.linalg.norm(H()) / np.linalg.norm(h0)))):.3f} deg",
    )
