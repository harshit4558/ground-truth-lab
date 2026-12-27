"""Render the pin story. Blender -b -P render.py -- STORY.pkl OUT_DIR WIDTH SAMPLES FIRST:LAST[:STEP] [AZ EL DIST]
Only draws what the simulation produced. Env: HEIGHT, TEX (paint), TRACK (close-up distance), XRAY=1 (both pins, see-through)."""

import json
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


FLOOR = mat("floor", (0.30, 0.31, 0.33), 0.55)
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


H = HERE.parent / "bottle_flip/models/franka_hand"
hand = [load(H / f"hand_{i}.obj", WHITE if i in (0, 3, 4) else BLACK) for i in range(5)]
fingers = [[load(H / f"finger_{i}.obj", WHITE if i == 0 else BLACK) for i in range(2)] for _ in range(2)]

# pin, in its own axes (origin: centre of the base), paint wrapped around it
P0 = np.array(D["profile"])
z = np.linspace(0, P0[-1, 0], 160)
k = np.interp(z, P0[:, 0], P0[:, 1])
for _ in range(3):
    k[1:-1] = (k[:-2] + 2 * k[1:-1] + k[2:]) / 4
prof = [(0.0001, 0.0), (0.023, 0.0)] + [(float(max(q, 1e-4)), float(h)) for q, h in zip(k, z)]


def paint():
    m = bpy.data.materials.new("paint")
    m.use_nodes = True
    t, p = m.node_tree, m.node_tree.nodes["Principled BSDF"]
    im = t.nodes.new("ShaderNodeTexImage")
    im.image = bpy.data.images.load(os.environ["TEX"])
    t.links.new(im.outputs["Color"], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value, p.inputs["Coat Weight"].default_value = 0.28, 0.8
    p.inputs["Coat Roughness"].default_value = 0.06
    return m


def make_pin(m):
    n = 128
    v, f = lathe(prof, n)
    o = obj("pin", v, f, m)
    uv = o.data.uv_layers.new(name="uv")
    for poly in o.data.polygons:
        ks = [o.data.loops[q].vertex_index % n for q in poly.loop_indices]
        wrap = max(ks) - min(ks) > n / 2
        for q in poly.loop_indices:
            w = o.data.loops[q].vertex_index
            c = w % n
            uv.data[q].uv = ((c + (n if wrap and c < n / 2 else 0)) / n, v[w][2] / 0.2)
    return o


XRAY = bool(os.environ.get("XRAY"))
PAINT = paint()
pin = make_pin(PAINT)
tgt, stand, table = D["target"], D["stand"], D["table"]
base_z = min((g["v"] @ F[0]["geoms"][g["i"]][1].T + F[0]["geoms"][g["i"]][0])[:, 2].min() for g in D["geoms"])
floor = min(base_z, 0.0) - 0.35
RINGW, RINGR = mat("ring white", (0.75, 0.74, 0.70), 0.7), mat("ring red", (0.45, 0.005, 0.01), 0.8)
for xy, mark, table in ((tgt, True, D["table"]), (stand, False, D.get("stand_table", D["table"]))):
    R0 = 0.10
    put(
        obj("top", *lathe([(0.0001, -0.001), (R0 - 0.002, -0.001), (R0, -0.003), (R0, -0.02), (0.0001, -0.02)]), TOP),
        (*xy, table),
        np.eye(3),
    )
    if mark:  # rings on the target
        for r0, r1, m in ((0.0001, 0.028, RINGR), (0.028, 0.052, RINGW), (0.052, 0.074, RINGR), (0.074, 0.092, RINGW)):
            put(obj("ring", *lathe([(r0, 0), (r1, 0)]), m, False), (*xy, table - 0.0003), np.eye(3))
    put(
        obj(
            "leg",
            *lathe(
                [(0.014, -0.02), (0.014, floor - table + 0.012), (0.085, floor - table + 0.012), (0.085, floor - table)]
            ),
            LEG,
        ),
        (*xy, table),
        np.eye(3),
    )
table = D["table"]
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
mid = (
    np.array([*(float(q) for q in os.environ.get("MID", "0.24,0.10").split(",")), 0])
    if not XRAY
    else np.array([*tgt, 0])
)
put(bg, mid + [0, 0, floor], back.T)

aim = Vector((*mid[:2], float(os.environ.get("AIMZ", 0.52)))) if not XRAY else Vector((*tgt, table + 0.10))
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

if not os.environ.get("TRACK"):
    json.dump(
        dict(
            loc=list(cam.location),
            rot=[list(q) for q in cam.rotation_euler.to_matrix()],
            lens=cam.data.lens / cam.data.sensor_width,
        ),
        open(OUT.rstrip("/") + "_cam.json", "w"),
    )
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

if XRAY:  # two pictures of the pins side by side: painted, then see-through with the steel weight inside
    for o in list(S.collection.objects):
        if o.type == "MESH" and o not in (bg, pin):
            o.hide_render = True
    bg.location.z += table - floor - 0.0015
    right = np.array([-math.sin(az), math.cos(az), 0])
    glass = mat("glass", (0.93, 0.96, 1.0), 0.12, trans=1.0, ior=1.06)
    steel = mat("steel", (0.55, 0.57, 0.6), 0.25, 1.0)
    face = math.radians(AZ - 60)  # turn a badge (centred at 60 degrees) to the camera
    Rz = np.array([[math.cos(face), -math.sin(face), 0], [math.sin(face), math.cos(face), 0], [0, 0, 1.0]])
    pin.hide_render = True
    for k, sd in (("A", -1), ("B", 1)):
        p = np.array([*tgt, table]) + right * sd * 0.075
        r, h = D["slug_size"]
        put(
            obj("slug", *lathe([(0.0001, -h / 2), (r, -h / 2), (r, h / 2), (0.0001, h / 2)]), steel, False),
            p + [0, 0, D["slug"][k]],
            np.eye(3),
        )
        for m in (PAINT, glass):
            o = make_pin(m)
            put(o, p, Rz)
            o["see"] = m is glass
    os.makedirs(OUT, exist_ok=True)
    for name, see in (("painted", False), ("xray", True)):
        for o in S.collection.objects:
            if "see" in o:
                o.hide_render = bool(o["see"]) != see
        S.render.filepath = f"{OUT}/{name}.png"
        bpy.ops.render.render(write_still=True)
    sys.exit()
Q = math.sqrt(0.5)
MOUNT = np.array([[Q, Q, 0], [-Q, Q, 0], [0, 0, 1.0]])  # hand on the flange: -45 degrees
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
    gap = f["gap"]
    for s, pair in zip((1, -1), fingers):
        R = RH @ np.diag([s, s, 1.0])
        for o in pair:
            put(o, pH + RH @ np.array([0, s * gap, 0.0584]), R)
    put(pin, f["pos"], f["R"])
    if os.environ.get("TRACK"):  # close-up: the camera follows the bottle
        c = Vector([float(x) for x in f["pos"] + f["R"][:, 2] * 0.10])
        cam.location = c + float(os.environ["TRACK"]) * (cam_dir)
        cam.rotation_euler = (c - cam.location).to_track_quat("-Z", "Y").to_euler()
    S.render.filepath = out
    bpy.ops.render.render(write_still=True)
    print("frame", i, flush=True)
