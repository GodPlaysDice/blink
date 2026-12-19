"""Show the amount of data crossing from the host to the L4. Width encodes bytes."""

import csv
from pathlib import Path

from reportlab.lib.colors import HexColor as col
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

normal = "Helvetica"
bold = "Helvetica-Bold"
for family, file in [("regular", "Arial.ttf"), ("bold", "Arial Bold.ttf")]:
    path = Path("/System/Library/Fonts/Supplemental", file)
    if path.is_file():
        fm.registerFont(TTFont(family, str(path)))
        if family == "regular":
            normal = family
        else:
            bold = family
root = Path(__file__).resolve().parents[1]
with (root.parent / "results" / "frames.csv").open() as fp:
    f = [r for r in csv.DictReader(fp) if r["action"] == "1"]
c = canvas.Canvas(
    str(root / "figures" / "upload.pdf"), pagesize=(504, 66), invariant=1, initialFontName=normal
)
c.setTitle("Blink | Full-resolution upload")
c.setAuthor("Bo Kizildag and Alex Sun")
navy = "#142C40"
teal = "#00766C"
muted = "#435C70"
light = "#D8E2E7"


def label(x, y, s, sz=8, b=False, color=navy):
    c.setFillColor(col(color))
    c.setFont(bold if b else normal, sz)
    c.drawString(x, 66 - y, s)


def bar(x, y, w, h, color):
    c.setFillColor(col(color))
    c.rect(x, 66 - y - h, w, h, fill=1, stroke=0)


def arrow(x, y):
    bar(x, y - 0.43, 16, 0.86, "#7E94A2")
    q = c.beginPath()
    q.moveTo(x + 16, 66 - y + 2.35)
    q.lineTo(x + 20, 66 - y)
    q.lineTo(x + 16, 66 - y - 2.35)
    q.close()
    c.drawPath(q, stroke=0, fill=1)


for x, s in [
    (0, "Setting"),
    (57, "CPU preparation"),
    (209, "Host-to-device payload"),
    (388, "GPU input"),
]:
    label(x, 9, s, 8.3, True)
bar(0, 15, 504, 0.6, light)
for y, v, name, host, device, color in [
    (30, "Base", "Base", "RGB → FP32, divide by 255", "Ready for detector", navy),
    (53, "B", "B", "RGB, keep original bytes", "Cast to FP32, divide by 255", teal),
]:
    values = {int(r["upload_bytes"]) for r in f if r["variant"] == v}
    assert len(values) == 1
    n = values.pop()
    label(0, y + 2.8, name, 8.5, True, color)
    label(57, y + 2.8, host.replace("→", "to"), 8.25)
    arrow(177, y)
    for j in range(4):
        bar(209 + 20 * j, y - 5.6, 18.6, 11.2, color if j < n // (2688 * 1512 * 3) else "#E7EFF2")
    label(296, y + 2.8, f"{n / 2**20:.2f} MiB", 8.25, True, color)
    arrow(355, y)
    label(388, y + 2.8, device, 8.25)
c.showPage()
c.save()
