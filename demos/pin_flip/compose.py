"""Lab-style video from the rendered frames. python compose.py STORY.pkl MAIN CLOSE XRAY CAM.json OUT.mp4 [STILL_PREFIX I J ...]

Success rates on the last card: 200 throws each with random errors the planner never saw (see README)."""

import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, X, FPS = 1920, 1080, 1240, 30
GRIP = 0.2104  # m, from the last link to the middle of the fingertips (as in plan_throw.py)
BG, INK, DIM, GRID = (17, 20, 24), (240, 243, 246), (150, 159, 170), (46, 52, 60)
BLUE, ORANGE, GREEN, RED = (84, 172, 240), (240, 160, 80), (98, 208, 140), (236, 92, 84)
RATES = dict(right=("54%", "61%"), wrong=("0%", "0.5%"))
NAMES = {"look": "looks at it", "reach": "reaches and grasps", "lift": "lifts", "hold": "holds still", "tilt": "tilts", "hold tilted": "holds it tilted",
         "tilt the other way": "tilts the other way", "back": "tilts back", "shake": "shakes", "move": "moves to the start of the throw"}  # fmt: skip


def font(size, bold=False):
    return ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", size, index=1 if bold else 0)


class Film:
    def __init__(self, story, main, close, xray, cam):
        self.D = pickle.load(open(story, "rb"))
        self.main, self.close, self.xray = Path(main), Path(close), Path(xray)
        c = json.load(open(cam))
        self.loc, self.rot, self.lens = np.array(c["loc"]), np.array(c["rot"]), c["lens"]
        self.F = self.D["frames"]
        self.D["info"]["-"] = self.D["info"]["B"]  # pin B before it is felt: drawn as unknown
        self.at = {}
        for i, f in enumerate(self.F):
            self.at.setdefault(f["part"], []).append(i)
        self.cache = {}

    def pic(self, folder, i, size, box=None):
        k = (folder, i)
        if k not in self.cache:
            if len(self.cache) > 4:
                self.cache.clear()
            self.cache[k] = Image.open(folder / f"{i:04d}.png").convert("RGB").resize(size, Image.LANCZOS, box=box)
        return self.cache[k].copy()

    def px(self, p):
        q = (np.asarray(p) - self.loc) @ self.rot
        return np.stack([X / 2 + X * self.lens * q[:, 0] / -q[:, 2], H / 2 - X * self.lens * q[:, 1] / -q[:, 2]], 1)

    # side panel
    def panel(self, d, who, now):
        I = self.D["info"][who]  # noqa: E741
        n = int(np.searchsorted(I["t"], now))
        x0, x1, y0, y1 = X + 80, W - 36, 512, 640
        d.text((X + 32, 468), "Simulated torque at the grip (N·m)", font=font(22, True), fill=INK)
        tq = np.linalg.norm(I["wrench"][:, 3:], axis=1)
        k = 10
        m = len(tq) // k
        t, tq = I["t"][: m * k].reshape(m, k).mean(1), tq[: m * k].reshape(m, k).mean(1)
        for v in (0, 0.1, 0.2):
            y = y1 - v / 0.25 * (y1 - y0)
            d.line([(x0, y), (x1, y)], fill=GRID)
            d.text((x0 - 10, y), f"{v:g}", font=font(17), fill=DIM, anchor="rm")
        q = [
            (x0 + a / I["t"][-1] * (x1 - x0), y1 - min(b, 0.25) / 0.25 * (y1 - y0))
            for a, b in zip(t, tq, strict=True)
            if a <= now
        ]
        if len(q) > 1:
            d.line(q, fill=ORANGE, width=3, joint="curve")
        d.text((X + 32, 672), "Where the robot feels the balance point", font=font(22, True), fill=INK)
        P, s, cx, base = self.D["profile"], 1.42, X + 150, 1002
        side = [(cx + 1e3 * r * s, base - 1e3 * h * s) for h, r in P]
        d.polygon(side + [(2 * cx - a, b) for a, b in side[::-1]], fill=(34, 40, 48), outline=DIM)
        mu, sd = (I["est"][min(n, len(I["est"])) - 1][:2] * 1e3) if n > 0 else (0, 1e3)
        known = sd < 15
        if known:
            z = np.linspace(0, 200, 401)
            p = np.exp(-0.5 * ((z - mu) / max(sd, 0.8)) ** 2)
            L = X + 262
            d.polygon(
                [(L, base), *[(L + 110 * v, base - a * s) for a, v in zip(z, p, strict=True)], (L, base - 200 * s)],
                fill=(38, 78, 110),
            )
            d.line([(L, base), (L, base - 200 * s)], fill=GRID, width=2)
            y = base - mu * s
            d.line([(cx - 60, y), (L + 112, y)], fill=BLUE, width=2)
            d.ellipse([cx - 9, y - 9, cx + 9, y + 9], fill=BLUE, outline=INK, width=2)
            d.text((X + 400, 800), f"{mu / 10:.1f} cm", font=font(50, True), fill=BLUE)
            d.text((X + 400, 862), "above the base", font=font(22), fill=INK)
            d.text((X + 400, 892), f"95% range ±{max(1.96 * sd / 10, 0.05):.1f} cm", font=font(20), fill=DIM)
        else:
            d.text((X + 400, 812), "unknown", font=font(40, True), fill=DIM)

    def base(self, i, who, now, title, sub, speed):
        im = Image.new("RGB", (W, H), BG)
        im.paste(self.pic(self.main, i, (X, H)), (0, 0))
        im.paste(self.pic(self.close, i, (W - X, 440), (0, 21, 480, 339)), (X, 0))
        d = ImageDraw.Draw(im, "RGBA")
        d.line([(X, 0), (X, H)], fill=BG, width=4)
        d.text((36, 28), title, font=font(42, True), fill=INK)
        d.text((36, 84), sub, font=font(27), fill=INK)
        d.text((X - 30, 40), speed, font=font(24, True), fill=INK, anchor="ra")
        d.rectangle([0, H - 76, X - 3, H], fill=(*BG, 170))
        d.text(
            (36, H - 62),
            "Physics simulation. Franka FR3 arm, idealised gripper and force sensor. Throws are planned offline in a",
            font=font(19),
            fill=INK,
        )
        d.text(
            (36, H - 36),
            "physics simulator, not by a learned world model. Shown without random errors; success rates at the end.",
            font=font(19),
            fill=INK,
        )
        d.text((X + 18, 404), "Close-up", font=font(22, True), fill=INK)
        self.panel(d, who, now)
        d.text((W - 30, 1040), "Ground Truth Lab", font=font(22, True), fill=INK, anchor="ra")
        return im, d

    def ghosts(self, d, who, u):
        G = self.D["info"][f"ghosts {who}"]
        order = G[1:] + G[:1]
        for j, g in enumerate(order):
            s = np.clip((u - 0.13 * j) / 0.35, 0, 1)
            if s <= 0:
                continue
            q = self.px(g["path"])
            q = q[: max(2, int(s * len(q)))]
            c = GREEN if g["stands"] else RED
            fade = 1 if not g["chosen"] else 1
            d.line(
                [tuple(a) for a in q],
                fill=(*(INK if g["chosen"] else c), 255 if g["chosen"] else int(135 * fade)),
                width=7 if g["chosen"] else 3,
                joint="curve",
            )
            if s >= 1:
                a, b = q[-1]
                r = 9 if g["chosen"] else 5
                d.ellipse([a - r, b - r, a + r, b + r], fill=(*c, 255))
        for k, c, t in ((0, GREEN, "would land"), (190, RED, "would miss or fall"), (450, INK, "chosen")):
            d.line([(36 + k, 146), (72 + k, 146)], fill=c, width=6)
            d.text((82 + k, 146), t, font=font(22), fill=INK, anchor="lm")

    def gap_line(self, d, i, u):
        """At the release: where the hand lets go, and the horizontal distance from there to the target's centre."""
        p, R = self.F[i]["hand"]
        g = p + R[:, 2] * GRIP
        z = self.D["table"]
        c = np.r_[self.D["target"], z]
        a, b, t = self.px(np.array([g, [g[0], g[1], z], c]))
        s = float(np.clip(u / 0.5, 0, 1))
        for k in np.arange(0, 1, 0.1):  # dashed: straight down from the fingers to the height of the table
            d.line([tuple(a + (b - a) * k), tuple(a + (b - a) * (k + 0.055))], fill=INK, width=3)
        e = b + (t - b) * s
        d.line([tuple(b), tuple(e)], fill=INK, width=5)
        for q in (b, e):
            d.line([(q[0], q[1] - 13), (q[0], q[1] + 13)], fill=INK, width=5)
        d.ellipse([a[0] - 9, a[1] - 9, a[0] + 9, a[1] + 9], fill=ORANGE, outline=INK, width=2)
        d.text((a[0] + 150, a[1]), "Lets go here", font=font(34, True), fill=INK, anchor="lm")
        if s >= 1:
            d.text(
                ((b[0] + t[0]) / 2 + 20, b[1] + 44),
                f"{100 * np.hypot(*(g - c)[:2]):.0f} cm",
                font=font(36, True),
                fill=INK,
                anchor="mm",
            )

    # timeline: list of drawing jobs
    def timeline(self):
        T, a = [], self.at
        J = lambda *x, **k: T.append((x, k))  # noqa: E731

        def feel(part, who, step, speed):
            for i in a[part][::step]:
                f = self.F[i]
                J("feel", i, who, f["feel"], f"Pin {who}: what is inside?", f"The robot {NAMES[f['phase']]}", speed)

        def think(part, who, step):
            i = a[part][::step][-1]
            for k in range(84):
                J("ghost", i, who, k / FPS)

        def throw(part, who, title, sub, end):
            ii = a[part][:152]
            info = self.D["info"][part]
            for i in ii[::2]:
                J("feel", i, who, 99, title, sub, "real speed")
            for _ in range(8):
                J("feel", ii[-2], who, 99, title, sub, "real speed")
            k = max(j for j, i in enumerate(ii) if self.F[i]["held"])  # last frame before the hand opens
            for i in ii[: k + 1]:
                J("feel", i, who, 99, title, sub, "replay, 0.5x")
            for n in range(54):
                J("release", ii[k], who, title, "The hand opens and the pin is free", n / FPS)
            for i in ii[k + 1 :]:
                down = self.F[i]["t"] >= info["release"] + info["hit"]
                text = end if down else "The pin flies on its own while the arm moves out of its way"
                J("feel", i, who, 99, title, text, "replay, 0.5x")
            for _ in range(22):
                J("feel", ii[-1], who, 99, title, end, "replay, 0.5x")

        feel("feel A", "A", 2, "real speed")
        think("feel A", "A", 2)
        throw(
            "throw A",
            "A",
            "Pin A, thrown for how it feels",
            "Planned for this pin. The target is 1 m from the arm",
            "It lands standing",
        )
        i0 = a["wrong B"][0]
        for _ in range(50):
            J("feel", i0, "-", 0, "Pin B: same look, same weight", "Now the robot repeats pin A's throw exactly", "")
        throw(
            "wrong B",
            "-",
            "Pin B, with pin A's throw",
            "Same look, same weight, same throw",
            "It bounces off and falls",
        )
        feel("feel B", "B", 4, "2x speed")
        think("feel B", "B", 4)
        throw("throw B", "B", "Pin B, thrown for how it feels", "Same target, new throw", "It lands standing")
        for k in range(270):
            J("xray", k / FPS)
        return T

    def draw(self, job):
        (kind, *x), _ = job
        if kind == "feel":
            i, who, now, title, sub, speed = x
            return self.base(i, who, 0 if who == "-" else now, title, sub, speed)[0]
        if kind == "release":
            i, who, title, sub, u = x
            im, d = self.base(i, who, 0 if who == "-" else 99, title, sub, "paused")
            self.gap_line(d, i, u)
            return im
        if kind == "ghost":
            i, who, u = x
            im, d = self.base(
                i,
                who,
                99,
                f"Pin {who}: which throw?",
                "Some of the final adjustments tried in its simulator",
                "paused",
            )
            self.ghosts(d, who, u)
            return im
        u = x[0]
        a, b = (
            Image.open(self.xray / f"{n}.png").convert("RGB").resize((X, H), Image.LANCZOS) for n in ("painted", "xray")
        )
        s = float(np.clip((u - 1.4) / 0.8, 0, 1))
        im = Image.new("RGB", (W, H), BG)
        im.paste(Image.blend(a, b, s), (0, 0))
        d = ImageDraw.Draw(im, "RGBA")
        d.text((36, 28), "Same outside, different inside", font=font(46, True), fill=INK)
        com, est = self.D["com"], self.D["info"]
        for k, cx in (("A", 0.36), ("B", 0.64)):
            d.text((X * cx, 850), f"Pin {k}", font=font(34, True), fill=BG, anchor="mm")
            if s >= 1:
                d.text((X * cx, 893), f"balance point {100 * com[k]:.1f} cm", font=font(24), fill=BG, anchor="mm")
                d.text(
                    (X * cx, 926), f"felt as {100 * est[k]['est'][-1][0]:.1f} cm", font=font(24), fill=BG, anchor="mm"
                )
        d.text((36, H - 40), "Physics simulation. Both pins weigh 300 g.", font=font(19), fill=BG)
        d.line([(X, 0), (X, H)], fill=BG, width=4)
        v = X + 48
        if u > 2.4:
            d.text((v, 70), "How often it lands standing", font=font(32, True), fill=INK)
            d.text(
                (v, 116),
                "In simulation: 200 throws each, small random\nerrors, assumed bounce and friction",
                font=font(22),
                fill=DIM,
            )
            d.text((v + 330, 206), "Pin A", font=font(26, True), fill=INK, anchor="ma")
            d.text((v + 500, 206), "Pin B", font=font(26, True), fill=INK, anchor="ma")
            for y, name, key, c in (
                (262, "Throw for this pin", "right", GREEN),
                (340, "Other pin's throw", "wrong", RED),
            ):
                d.text((v, y + 10), name, font=font(25), fill=INK)
                for q, dx in zip(RATES[key], (330, 500), strict=True):
                    d.text((v + dx, y), q, font=font(46, True), fill=c, anchor="ma")
        if u > 4.6:
            d.text(
                (v, 470),
                "Objects have\nhidden physics.\nA robot could feel it,\nthen act on it.",
                font=font(46, True),
                fill=INK,
                spacing=14,
            )
            d.text(
                (v, 750),
                "Next: replace the simulator with a\nlearned world model. Not built yet.\n\nStill fragile: letting go 5 ms too\nearly makes almost every throw fail.",
                font=font(28),
                fill=DIM,
                spacing=10,
            )
        d.text((W - 30, 1040), "Ground Truth Lab", font=font(22, True), fill=INK, anchor="ra")
        return im


def main(story, m, c, x, cam, out, prefix=None, *idx):
    film = Film(story, m, c, x, cam)
    T = film.timeline()
    print(len(T), "video frames,", round(len(T) / FPS, 1), "s", flush=True)
    if prefix:
        for i in idx:
            film.draw(T[int(i)]).save(f"{prefix}_{i}.png")
        return
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "-",
    ]
    cmd += ["-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for j in T:
        p.stdin.write(film.draw(j).tobytes())
    p.stdin.close()
    sys.exit(p.wait())


if __name__ == "__main__":
    main(*sys.argv[1:])
