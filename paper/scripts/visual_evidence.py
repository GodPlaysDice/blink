"""Diagram camera evidence using unaltered VisDrone JPEGs clipped in the PDF.
Rectangles use official VisDrone annotations in source pixel coordinates.
"""

import csv
from pathlib import Path

from frames import sequence_dir
from reportlab.lib.colors import HexColor as col
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

root = Path(__file__).resolve().parents[1]


def rows(n):
    with (root.parent / "results" / (n + ".csv")).open() as f:
        return list(csv.DictReader(f))


coord = {int(r["frame"]): r for r in rows("locations")}
frames = rows("frames")
evidence = rows("confirmed")
navy = "#142C40"
teal = "#00766C"
orange = "#AC501B"
muted = "#465F71"
faint = "#D5DFE5"
normal = "Helvetica"
bold = "Helvetica-Bold"
for name, file in [("regular", "Arial.ttf"), ("bold", "Arial Bold.ttf")]:
    path = Path("/System/Library/Fonts/Supplemental", file)
    if path.exists():
        fm.registerFont(TTFont(name, str(path)))
        if name == "regular":
            normal = name
        else:
            bold = name


def start(name, h):
    global c, H
    H = h
    c = canvas.Canvas(
        str(root / "figures" / (name + ".pdf")),
        pagesize=(504, H),
        pageCompression=1,
        invariant=1,
        initialFontName=normal,
    )
    c.setAuthor("Bo Kizildag and Alex Sun")
    c.setTitle("Blink | " + name)


def label(x, y, s, sz=8, b=False, clr=navy, align="left"):
    c.setFont(bold if b else normal, sz)
    c.setFillColor(col(clr))
    dict(left=c.drawString, right=c.drawRightString, center=c.drawCentredString)[align](x, H - y, s)


def line(x, y, a, b, clr, lw):
    c.setLineWidth(lw)
    c.setStrokeColor(col(clr))
    c.line(x, H - y, a, H - b)


def window(t, x, y, w, h, cx, cy, sw):
    r = coord[t]
    scale = w / sw
    x0 = max(0, min(2688 - sw, cx - sw / 2))
    y0 = max(0, min(1512 - h / scale, cy - h / (2 * scale)))
    c.saveState()
    clip = c.beginPath()
    clip.rect(x, H - y - h, w, h)
    c.clipPath(clip, stroke=0)
    c.drawImage(
        str(sequence_dir() / f"{t:07}.jpg"),
        x - x0 * scale,
        H - y - (1512 - y0) * scale,
        2688 * scale,
        1512 * scale,
    )
    a, b, u, v = [int(r[key]) for key in ["left", "top", "width", "height"]]
    for colour, lw in [("#142C40", 2.6), ("#FFE577", 1.32)]:
        c.setStrokeColor(col(colour))
        c.setLineWidth(lw)
        c.rect(
            x + (a - x0) * scale,
            H - y - (b + v - y0) * scale,
            u * scale,
            v * scale,
            stroke=1,
            fill=0,
        )
    c.restoreState()


def teaser():
    start("discovery", 195)
    hits = sorted({int(r["first_detector_frame"]) for r in evidence if r["policy"] == "full"})
    assert hits == [54, 102, 168]
    for i, (t, s, cx, cy, w, trigger) in enumerate(
        [
            (54, "Car 63", 259, 457, 542, "Uncertainty"),
            (102, "Car 91", 252, 490, 520, "Refresh cap"),
            (168, "Motorcycle 98", 1426, 1238, 495, "Novelty"),
        ]
    ):
        x = i * 170
        assert (
            next(
                r
                for r in frames
                if r["batch"] == "1"
                and r["variant"] == "Base"
                and r["policy"] == "predictive"
                and int(r["frame_index"]) == t
            )["reason"]
            == ["uncertainty", "max_refresh", "novelty"][i]
        )
        label(x, 8, s, 8.6, True)
        label(x + 164, 8, "Frame " + str(t), 8.3, True, teal, "right")
        window(t, x, 13, 164, 70, cx, cy, w)
        r = next(
            r for r in evidence if r["target_id"] == coord[t]["target_id"] and r["policy"] == "full"
        )
        label(x, 94, "Entry at " + r["first_appearance_frame"], 7.8, False, muted)
        label(x + 164, 94, trigger, 7.9, True, teal, "right")

    def pos(t):
        return 75 + (t - 1) * 364 / 179

    matches = {int(x["frame"]): x for x in rows("matched_skips")}
    calls = [
        int(a["frame_index"])
        for a in frames
        if a["batch"] == "1"
        and a["variant"] == "Base"
        and a["policy"] == "predictive"
        and a["action"] == "1"
    ]
    assert len(calls) == 60 and set(matches) == set(range(1, 181)) - set(calls)
    line(0, 102, 504, 102, faint, 0.60)
    for y, p, color in [(113, "Full", muted), (127, "Predictive", teal)]:
        use = list(range(1, 181)) if p == "Full" else calls
        label(0, y + 2.5, p, 8, True, navy)
        label(503, y + 2.5, str(len(use)) + " calls", 7.9, True, color, "right")
        line(75, y, 439, y, faint, 0.6)
        for t in use:
            line(pos(t), y - 4, pos(t), y + 4, color, 0.92 if p == "Full" else 1.25)
    for t in hits:
        x = pos(t)
        line(x, 107, x, 133, "#FFFFFF", 3.5)
        line(x, 107, x, 133, orange, 2.0)
    for y, key, name in [(145, "Base", "FP32 upload"), (158, "B", "8-bit upload")]:
        label(0, y + 2.6, name, 7.9, True, navy)
        wins = 0
        for t, rec in matches.items():
            n = int(rec[key + "_faster_batches"])
            clr = teal if n == 3 else ("#A8B6C1" if n else "#BC572B")
            line(pos(t), y - 4.5, pos(t), y + 4.5, clr, 1.8)
            wins += int(n == 3)
        label(503, y + 2.6, str(wins) + " faster", 7.8, True, teal if wins else orange, "right")
    for t in [1, 54, 102, 168, 180]:
        label(pos(t), 175, str(t), 7.7, t in hits, orange if t in hits else muted, "center")
    label(0, 175, "Source frame", 7.7, False, muted)
    label(0, 192, "Skip vs. Full", 7.9, True, navy)
    for x, clr, s in [
        (74, teal, "Faster in all 3 batches"),
        (188, "#A8B6C1", "Mixed"),
        (247, "#BC572B", "Slower in all 3 batches"),
        (367, "#FFFFFF", "Detector ran"),
    ]:
        c.setFillColor(col(clr))
        c.setStrokeColor(col(muted if clr == "#FFFFFF" else clr))
        c.setLineWidth(0.5)
        c.rect(x, H - 192, 7, 7, stroke=1, fill=1)
        label(x + 11, 192, s, 7.8, False, navy)
    c.showPage()
    c.save()


def case():
    start("car91", 87)
    for i, (t, lbl) in enumerate(
        [
            (94, "First annotation"),
            (101, "Autocast refresh"),
            (102, "FP32 first match"),
            (173, "Autocast first match"),
        ]
    ):
        x = i * 127.5
        label(x, 8, f"{t}", 8.4, True, teal if t in (102, 173) else navy)
        label(x + 20, 8, lbl, 7.6, False, muted)
        window(t, x, 13, 121.5, 73, 210, 485, 420)
    c.showPage()
    c.save()


if __name__ == "__main__":
    teaser()
    case()
