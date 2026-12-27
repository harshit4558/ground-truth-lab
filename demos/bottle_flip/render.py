"""Render an exported throw. Blender -b -P render.py -- SCENE.pkl OUT_DIR WIDTH SAMPLES FIRST:LAST[:STEP] [AZ EL DIST]
Only draws what the simulation produced: arm pose, bottle pose and the water's surface are taken from the file."""

import math
import os
import pickle
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

A = sys.argv[sys.argv.index("--") + 1 :]
D = pickle.load(open(A[0], "rb"))
OUT, W, SPP = A[1], int(A[2]), int(A[3])
rng = [int(x) for x in A[4].split(":")]
AZ, EL, DIST = (float(x) for x in A[5:8]) if len(A) > 7 else (60, 8, 2.6)
F = D["frames"]
HERE = Path(__file__).parent
bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene


def mat(name, color, rough=0.4, metal=0.0, trans=0.0, ior=1.45, coat=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    for k, v in (
        ("Base Color", (*color[:3], 1)),
        ("Roughness", rough),
        ("Metallic", metal),
        ("Transmission Weight", trans),
        ("IOR", ior),
        ("Coat Weight", coat),
    ):
        b.inputs[k].default_value = v
    return m


def obj(name, v, f, m, smooth=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, p)) for p in v], [], [tuple(map(int, q)) for q in f])
    me.materials.append(m)
    if smooth:
        me.shade_smooth()
    o = bpy.data.objects.new(name, me)
    S.collection.objects.link(o)
    return o


def put(o, p, R):
    o.matrix_world = Matrix([[*map(float, R[i]), float(p[i])] for i in range(3)] + [[0, 0, 0, 1]])


def lathe(pts, n=96):
    v, f = [], []
    for r, z in pts:
        v += [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n), z) for k in range(n)]
    for i in range(len(pts) - 1):
        f += [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k) for k in range(n)]
    return v, f


WHITE, BLACK = mat("shell", (0.82, 0.83, 0.85), 0.32, coat=0.3), mat("dark", (0.035, 0.037, 0.042), 0.42)
PLASTIC = mat("bottle", (0.98, 0.99, 1.0), 0.03, trans=1.0, ior=1.12)  # low index: stands in for a wall of 0.5 mm
WATER = mat("water", (0.30, 0.66, 0.95), 0.0, trans=1.0, ior=1.33)
CAP, FLOOR = mat("cap", (0.02, 0.16, 0.62), 0.35), mat("floor", (0.23, 0.24, 0.26), 0.55)
TOP, LEG = mat("table", (0.42, 0.25, 0.13), 0.35, coat=0.4), mat("leg", (0.05, 0.05, 0.06), 0.35, 0.6)

links = []
for g in D["geoms"]:
    m = WHITE if min(g["rgba"][:3]) > 0.6 else BLACK if max(g["rgba"][:3]) < 0.4 else mat("c", g["rgba"], 0.4)
    o = obj("link", g["v"], g["f"], m)
    o.data.set_sharp_from_angle(angle=math.radians(35))
    links.append((g["i"], o))


def load(path, m):
    v, f = [], []
    for ln in open(path):
        q = ln.split()
        if q and q[0] == "v":
            v.append([float(x) for x in q[1:4]])
        elif q and q[0] == "f":
            f.append([int(x.split("/")[0]) - 1 for x in q[1:]])
    o = obj(Path(path).stem, v, f, m)
    o.data.set_sharp_from_angle(angle=math.radians(35))
    return o


H = HERE / "models/franka_hand"
hand = [load(H / f"hand_{i}.obj", WHITE if i in (0, 3, 4) else BLACK) for i in range(5)]
fingers = [[load(H / f"finger_{i}.obj", WHITE if i == 0 else BLACK) for i in range(2)] for _ in range(2)]

# bottle, in its own axes (origin: the shell's mass centre)
zc, prof = D["zc"], D["profile"]
fine = [prof[0]]
for a, b in zip(prof[:-1], prof[1:]):
    fine += [a + (b - a) * t for t in np.linspace(0, 1, 7)[1:]]
r = np.array(fine)
r[:, 1] = np.convolve(np.pad(r[:, 1], 2, mode="edge"), np.ones(5) / 5, "valid") + 0.0006
r[:3, 1] = [0.0285, 0.0312, 0.0321]
outer = [(0.0001, r[0, 0] - 0.0005)] + [(q[1], q[0] - 0.0005) for q in r]
bottle = obj("bottle", *lathe([(a, z - zc) for a, z in outer]), PLASTIC)
c0 = prof[-1, 0]
cap = obj(
    "cap",
    *lathe(
        [
            (0.0001, c0 + 0.012 - zc),
            (0.0135, c0 + 0.012 - zc),
            (0.0145, c0 + 0.010 - zc),
            (0.0145, c0 - 0.004 - zc),
            (0.0125, c0 - 0.004 - zc),
        ]
    ),
    CAP,
)

land, table = F[-1]["pos"], D["table"]
base_z = min((g["v"] @ F[0]["geoms"][g["i"]][1].T + F[0]["geoms"][g["i"]][0])[:, 2].min() for g in D["geoms"])
floor = min(base_z, 0.0) - 0.35
put(
    obj("top", *lathe([(0.0001, 0), (0.118, 0), (0.12, -0.002), (0.12, -0.02), (0.0001, -0.02)]), TOP),
    (land[0], land[1], table),
    np.eye(3),
)
leg = np.array(D.get("leg", (0.0, 0.0)))  # where the leg stands, from the middle of the top
put(
    obj(
        "leg",
        *lathe([(0.016, -0.02), (0.016, floor - table + 0.012), (0.10, floor - table + 0.012), (0.10, floor - table)]),
        LEG,
    ),
    (land[0] + leg[0], land[1] + leg[1], table),
    np.eye(3),
)
if leg.any():  # bracket from the leg to the top
    ln = np.linalg.norm(leg)
    u, k = leg / ln, (-0.06, ln + 0.016)
    side = np.array([-u[1], u[0]])
    v = [(*(a * u + b * side), z) for a in k for b in (-0.015, 0.015) for z in (-0.05, -0.02)]
    q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    put(obj("bracket", v, q, LEG, smooth=False), (land[0], land[1], table), np.eye(3))
put(obj("plinth", *lathe([(0.0001, base_z), (0.17, base_z), (0.17, floor)], 4 * 24), LEG), (0, 0, 0), np.eye(3))
n = 60
sweep = (
    [(-3.5, 0)]
    + [(2.0 + 1.2 * math.sin(t), 1.2 - 1.2 * math.cos(t)) for t in np.linspace(0, math.pi / 2, 16)]
    + [(3.2, 5)]
)
az = math.radians(AZ)
back = np.array(
    [[-math.cos(az), -math.sin(az), 0], [-math.sin(az), math.cos(az), 0], [0, 0, 1.0]]
).T  # x: away from the camera
v = [(x, y, z) for x, z in sweep for y in (-7, 7)]
bg = obj("floor", v, [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(len(sweep) - 1)], FLOOR)
mid = np.array([land[0] * 0.5, land[1] * 0.5, 0])
put(bg, mid + [0, 0, floor], back.T)

top = max(f["pos"][2] for f in F) + 0.13
aim = Vector((*mid[:2], (top + 0.02) / 2 + 0.06 - float(os.environ.get("LOWER", 0))))
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
S.collection.objects.link(cam)
el = math.radians(EL)
cam.location = aim + DIST * Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)))
cam.rotation_euler = (aim - cam.location).to_track_quat("-Z", "Y").to_euler()
cam.data.lens = 50
S.camera = cam
cam_dir = (cam.location - aim).normalized()


def light(d_az, z, dist, size, power, color=(1, 1, 1)):
    q = bpy.data.lights.new("l", "AREA")
    q.size, q.energy, q.color = size, power, color
    o = bpy.data.objects.new("l", q)
    a = az + math.radians(d_az)
    o.location = aim + Vector((dist * math.cos(a), dist * math.sin(a), z))
    o.rotation_euler = (aim - o.location).to_track_quat("-Z", "Y").to_euler()
    S.collection.objects.link(o)


light(50, 1.8, 2.4, 1.4, 90, (1, 0.96, 0.9))
light(-65, 0.9, 2.4, 1.6, 40, (0.85, 0.92, 1))
light(165, 1.6, 1.9, 1.0, 110, (0.9, 0.95, 1))
w = bpy.data.worlds.new("w")
S.world = w
w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.55, 0.62, 0.72, 1)
w.node_tree.nodes["Background"].inputs[1].default_value = 0.35

S.render.engine = "CYCLES"
p = bpy.context.preferences.addons["cycles"].preferences
p.compute_device_type = "METAL"
p.get_devices()
for d in p.devices:
    d.use = d.type == "METAL"
S.cycles.device = "GPU"
S.cycles.samples, S.cycles.use_denoising, S.cycles.max_bounces, S.cycles.transmission_bounces = SPP, True, 14, 12
S.cycles.caustics_reflective = S.cycles.caustics_refractive = False
S.render.use_persistent_data = True
S.render.resolution_x, S.render.resolution_y = W, int(os.environ.get("HEIGHT", W * 5 // 4))
S.view_settings.view_transform = "AgX"
S.render.image_settings.file_format = "PNG"
os.makedirs(OUT, exist_ok=True)

release = next((f["t"] for f in F if not f["held"]), 1e9)
Q = math.sqrt(0.5)
MOUNT = np.array([[Q, Q, 0], [-Q, Q, 0], [0, 0, 1.0]])  # hand on the flange: -45 degrees
water = None
for i in range(*rng):
    out = f"{OUT}/{i:04d}.png"
    if i >= len(F) or os.path.exists(out):
        continue
    f = F[i]
    for k, o in links:
        put(o, *f["geoms"][k])
    p7, R7 = f["hand"]
    RH = R7 @ MOUNT
    pH = p7 + R7[:, 2] * 0.107
    for o in hand:
        put(o, pH, RH)
    gap = 0.0135 + min(1, max(0, (f["t"] - release) / 0.05)) * 0.0265  # drawn opening; the simulation lets go at once
    gap = f.get("gap", gap)
    for s, pair in zip((1, -1), fingers):
        R = RH @ np.diag([s, s, 1.0])
        for o in pair:
            put(o, pH + RH @ np.array([0, s * gap, 0.0584]), R)
    put(bottle, f["pos"], f["R"])
    put(cap, f["pos"], f["R"])
    if water:
        me = water.data
        bpy.data.objects.remove(water)
        bpy.data.meshes.remove(me)
    water = obj("water", f["v"], f["f"], WATER)
    put(water, f["pos"], f["R"])
    if os.environ.get("TRACK"):  # close-up: the camera follows the bottle
        c = Vector([float(x) for x in f["pos"]])
        cam.location = c + float(os.environ["TRACK"]) * (cam_dir)
        cam.rotation_euler = (c - cam.location).to_track_quat("-Z", "Y").to_euler()
    S.render.filepath = out
    bpy.ops.render.render(write_still=True)
    print("frame", i, flush=True)
