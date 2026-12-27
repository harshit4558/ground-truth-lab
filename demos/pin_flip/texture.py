"""Paint for the pins, wrapped once around: width = angle, height = distance along the axis (0 to 200 mm).

Identical for both pins. python texture.py OUT.png"""

import sys

from PIL import Image, ImageDraw, ImageFont

W, H = 4096, 2048
WHITE, RED, NAVY, GOLD = (246, 243, 236), (206, 32, 38), (22, 34, 66), (240, 178, 50)
Y = lambda mm: H * (1 - mm / 200)  # noqa: E731


def band(d, lo, hi, c):
    d.rectangle([0, Y(hi), W, Y(lo)], fill=c)


def star(d, x, y, r, c, sx=1.0):
    import math

    p = [
        (
            x + sx * (r if k % 2 == 0 else 0.42 * r) * math.sin(math.pi * k / 5),
            y - (r if k % 2 == 0 else 0.42 * r) * math.cos(math.pi * k / 5),
        )
        for k in range(10)
    ]
    d.polygon(p, fill=c)


def main(out):
    im = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(im)
    band(d, 0, 5, NAVY)
    band(d, 7, 9, GOLD)
    for lo, hi in ((117, 123), (127, 133)):  # the two classic neck stripes
        band(d, lo, hi, RED)
    band(d, 28, 31, RED)
    band(d, 88, 91, RED)
    band(d, 31, 88, NAVY)
    # around the belly 1 mm is W / (2 pi 34) px wide and H / 200 px high
    sx = (W / (2 * 3.14159 * 34)) / (H / 200)
    f = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Black.ttf", 330)
    for k in range(3):
        cx = W * (k + 0.5) / 3
        t = Image.new("L", (900, 420), 0)
        ImageDraw.Draw(t).text((450, 200), "?", font=f, fill=255, anchor="mm")
        r = 215
        d.ellipse([cx - r * sx, Y(59.5) - r, cx + r * sx, Y(59.5) + r], fill=WHITE)
        d.ellipse([cx - 0.88 * r * sx, Y(59.5) - 0.88 * r, cx + 0.88 * r * sx, Y(59.5) + 0.88 * r], fill=RED)
        t = t.resize((int(900 * sx), 420))
        im.paste(WHITE, (int(cx - t.width / 2), int(Y(59.5) - 200)), t)
        for dy in (-1, 0, 1):
            star(d, W * k / 3 % W, Y(59.5) + dy * 190, 62, GOLD, sx)
            if k == 0:
                star(d, W, Y(59.5) + dy * 190, 62, GOLD, sx)
    im.save(out)


if __name__ == "__main__":
    main(sys.argv[1])
