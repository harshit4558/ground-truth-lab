"""Lab-style video: main view, close-up, live wrist readings and the water estimate.

python compose.py STORY.pkl FEEL_DIR MAIN_FRAMES CLOSE_FRAMES OUT.mp4 [ONE_FRAME.png INDEX]
The estimate and the readings are those of case 0 in `estimate.py` (one noisy run, water height unknown to the robot)."""

import pickle
import subprocess
import sys
from pathlib import Path

import estimate as E
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, X = 1920, 1080, 1240  # the panel starts at X
BG, INK, DIM, GRID, BLUE, ORANGE = (
    (17, 20, 24),
    (240, 243, 246),
    (150, 159, 170),
    (46, 52, 60),
    (84, 172, 240),
    (240, 160, 80),
)
FPS = 30
STEP = {
    "look": "Unknown bottle", "reach": "Reach and grasp", "lift": "Lift", "hold": "Hold still", "tilt": "Tilt",
    "hold tilted": "Hold tilted", "back": "Tilt back", "shake": "Shake", "listen": "Feel the water settle",
    "to the throw": "Move to the start of the throw", "settle": "Wait for still water", "throw": "Throw", "flight": "Flip and landing",
}  # fmt: skip


def font(size, bold=False):
    return ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", size, index=1 if bold else 0)


class Panel:
    def __init__(self, folder):
        d = np.load(Path(folder) / "true.npz")
        self.truth = float(d["fill"])
        self.t, self.y = E.observe(d, 0.026, np.random.default_rng(1))
        self.p = E.Belief(folder).update(self.y).sum(-1)
        self.m, self.lo, self.hi, _ = E.summary(self.p[:, :, None] * np.ones(len(E.SHELL)) / len(E.SHELL))

    def curve(self, d, box, x, ys, n, lim, colors):
        x0, y0, x1, y1 = box
        for v in np.linspace(*lim, 3):
            yy = y1 - (v - lim[0]) / (lim[1] - lim[0]) * (y1 - y0)
            d.line([(x0, yy), (x1, yy)], fill=GRID, width=1)
            d.text((x0 - 10, yy), f"{v:g}", font=font(17), fill=DIM, anchor="rm")
        for y, c in zip(ys, colors, strict=True):
            pts = [
                (x0 + a / x[-1] * (x1 - x0), y1 - (np.clip(b, *lim) - lim[0]) / (lim[1] - lim[0]) * (y1 - y0))
                for a, b in zip(x[:n], y[:n], strict=True)
            ]
            if len(pts) > 1:
                d.line(pts, fill=c, width=3, joint="curve")

    def draw(self, d, now, reveal):
        """now: seconds since the grasp; reveal: show the true level."""
        n = int(np.clip(np.floor(now / E.WIN + 1e-6), 0, len(self.t)))
        L, R = X + 80, W - 36
        d.text((X + 32, 468), "Wrist force (N)", font=font(22, True), fill=INK)
        self.curve(d, (L, 506, R, 596), self.t, [np.linalg.norm(self.y[:, :3], axis=1)], n, (0, 3), [BLUE])
        d.text((X + 32, 618), "Wrist torque (N·m)", font=font(22, True), fill=INK)
        self.curve(d, (L, 656, R, 746), self.t, [np.linalg.norm(self.y[:, 3:], axis=1)], n, (0, 0.2), [ORANGE])
        d.text((X + 32, 776), "Robot's estimate of the water level", font=font(22, True), fill=INK)
        i = max(n - 1, 0)
        p = self.p[i] / self.p[i].max() * min(1, 0.25 + 0.75 * (n > 10))
        px = lambda f: L + (f - E.FILL[0]) / (E.FILL[-1] - E.FILL[0]) * (R - L)  # noqa: E731
        top, base = 850, 940
        pts = [(px(f), base - v * (base - top)) for f, v in zip(E.FILL, p, strict=True)]
        d.polygon([(L, base), *pts, (R, base)], fill=(38, 78, 110))
        d.line(pts, fill=BLUE, width=3)
        d.line([(L, base), (R, base)], fill=GRID, width=2)
        for f in (10, 25, 40, 55, 70, 85):
            d.text((px(f), base + 8), f"{f}", font=font(17), fill=DIM, anchor="ma")
        known = n > 10
        s = f"{self.m[i]:.0f} mm   (95% range {self.lo[i]:.0f}–{self.hi[i]:.0f} mm)" if known else "unknown"
        d.text((X + 32, 808), s, font=font(24), fill=BLUE if known else DIM)
        if reveal:
            d.line([(px(self.truth), top - 4), (px(self.truth), base)], fill=INK, width=2)
            d.text(
                (X + 32, 972),
                f"White line: true level, {self.truth:.0f} mm (never given to the estimator)",
                font=font(18),
                fill=INK,
            )


def compose(main, close, phase, now, panel, speed, reveal, end=0.0):
    im = Image.new("RGB", (W, H), BG)
    im.paste(main.resize((X, H), Image.LANCZOS), (0, 0))
    im.paste(close.resize((W - X, 440), Image.LANCZOS, box=(0, 21, 480, 339)), (X, 0))
    d = ImageDraw.Draw(im, "RGBA")
    d.line([(X, 0), (X, H)], fill=BG, width=4)
    d.text((36, 30), STEP[phase], font=font(40, True), fill=INK)
    d.text((36, 82), speed, font=font(24), fill=(215, 220, 226))
    d.text(
        (36, 134), "Physics simulation: Franka FR3 arm, grid-based water. Not AI-generated.", font=font(20), fill=INK
    )
    d.text((36, 162), "Throw found beforehand by our search, not by the robot.", font=font(20), fill=INK)
    d.text((36, 190), "One successful landing, chosen from several attempts.", font=font(20), fill=INK)
    d.text((X + 18, 404), "Close-up", font=font(22, True), fill=INK)
    panel.draw(d, now, reveal)
    d.text((X + 32, 1010), "Ground Truth Lab", font=font(24, True), fill=INK)
    d.text((X + 32, 1041), "Learned world model: not built yet", font=font(18), fill=DIM)
    if end > 0:
        a = int(225 * min(1, end))
        d.rectangle([0, 0, X - 2, H], fill=(*BG, a))
        c = (*INK, int(255 * min(1, end)))
        d.text(
            (90, 400),
            "Objects have hidden physics.\nA robot can feel it by touch.",
            font=font(58, True),
            fill=c,
            spacing=16,
        )
        d.text(
            (90, 590),
            "Our goal: a learned world model that uses it\nto plan actions like this one by itself.",
            font=font(34),
            fill=c,
            spacing=12,
        )
    return im


def timeline(D):
    """(frame index, seconds since the grasp, speed label, reveal, end card) for every video frame."""
    F, n, t0 = D["frames"], D["handling"], D["t0"]
    seq = [(i, F[i]["t"] - t0, "real speed", F[i]["phase"] in ("to the throw", "settle"), 0) for i in range(n)]
    last = F[n - 1]["t"] - t0
    k = round(1 / D["spf"] / FPS)
    seq += [(i, last, "real speed", True, 0) for i in range(n, len(F), k)] + [
        (len(F) - 1, last, "real speed", True, 0)
    ] * 15
    r = next(i for i, f in enumerate(F) if not f["held"])
    seq += [(i, last, f"replay, {1 / k:g}x speed", True, 0) for i in range(r - 24, len(F))]
    seq += [(len(F) - 1, last, f"replay, {1 / k:g}x speed", True, min(1, j / 15)) for j in range(120)]
    return seq


def main(story, folder, a, b, out, still=None, index=0):
    D, panel = pickle.load(open(story, "rb")), Panel(folder)
    a, b, F = Path(a), Path(b), D["frames"]
    seq = timeline(D)
    if still:
        i, now, speed, rev, end = seq[int(index)]
        get = lambda q: Image.open(sorted(q.glob("*.png"), key=lambda p: abs(int(p.stem) - i))[0]).convert("RGB")  # noqa: E731
        compose(get(a), get(b), F[i]["phase"], now, panel, speed, rev, end).save(still)
        print(len(seq), "video frames,", round(len(seq) / FPS, 1), "s")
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
    for i, now, speed, rev, end in seq:
        x, y = (Image.open(q / f"{i:04d}.png").convert("RGB") for q in (a, b))
        p.stdin.write(compose(x, y, F[i]["phase"], now, panel, speed, rev, end).tobytes())
    p.stdin.close()
    sys.exit(p.wait())


if __name__ == "__main__":
    main(*sys.argv[1:])
