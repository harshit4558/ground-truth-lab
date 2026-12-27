"""Label the rendered frames and build the clip: real speed, then half speed. python finish.py FRAMES_DIR OUT.mp4 [CLOSEUP_DIR]
With close-up frames the slow part shows those."""

import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

src, out = Path(sys.argv[1]), sys.argv[2]
P = [Image.open(p).convert("RGB") for p in sorted(src.glob("*.png"))]  # 60 simulated frames per second
W, H = P[0].size
font = lambda s, i=0: ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", int(s * W / 720), index=i)  # noqa: E731


def label(im, speed):
    im = im.copy()
    d = ImageDraw.Draw(im)
    k = W / 720
    d.text((28 * k, 26 * k), "Simulated Franka FR3 bottle flip", font=font(25, 1), fill=(245, 247, 250))
    d.text((28 * k, 58 * k), speed, font=font(18), fill=(205, 212, 220))
    d.text(
        (28 * k, 88 * k),
        "Physics simulation with grid-based fluid. Arm within Franka's published limits.",
        font=font(15),
        fill=(215, 220, 226),
    )
    d.text(
        (28 * k, 109 * k),
        "One successful attempt, chosen from several. No learned world model yet.",
        font=font(15),
        fill=(215, 220, 226),
    )
    return im


seq = [(P[0], "real speed")] * 12 + [(p, "real speed") for p in P[::2]] + [(P[-1], "real speed")] * 12
Q = [Image.open(p).convert("RGB") for p in sorted(Path(sys.argv[3]).glob("*.png"))] if len(sys.argv) > 3 else P
seq += [(Q[0], "half speed")] * 12 + [(p, "half speed") for p in Q] + [(Q[-1], "half speed")] * 30
cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-"]
cmd += ["-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out]
p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
for im, s in seq:
    p.stdin.write(label(im, s).tobytes())
p.stdin.close()
sys.exit(p.wait())
