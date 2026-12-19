"""Regenerate with ReportLab. Input is unannotated VisDrone2019 VID val uav0000137_00458_v, frame 1."""

import math
from pathlib import Path

from frames import sequence_dir
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

here = Path(__file__).resolve().parent
source = sequence_dir() / "0000001.jpg"
sans = "Helvetica"
bold = "Helvetica-Bold"
for font, var in [("regular", "Arial.ttf"), ("bold", "Arial Bold.ttf")]:
    p = Path("/System/Library/Fonts/Supplemental") / var
    if p.is_file():
        fm.registerFont(TTFont(font, str(p)))
        if font == "regular":
            sans = font
        else:
            bold = font
W, H = 510, 151
c = Canvas(
    str(here.parent / "figures" / "pipeline.pdf"),
    pagesize=(W, H),
    initialFontName=sans,
    invariant=True,
    pageCompression=1,
)
c.setTitle("Blink · Per-frame execution and track feedback")
c.setAuthor("Columbia University · Team 43")
N = "#142C40"
T = "#00766C"
B = "#B45829"
M = "#465F71"
L = "#B6C8D2"
P = "#F2F6F9"
WHT = "#FFFFFF"


def txt(x, y, label, size=8.3, col=N, em=False):
    c.setFillColor(HexColor(col))
    c.setFont(bold if em else sans, size)
    c.drawCentredString(x, H - y, label)


def box(x, y, w, h, fill=P, stroke=L, r=3, lw=0.78):
    c.setStrokeColor(HexColor(stroke))
    c.setFillColor(HexColor(fill))
    c.setLineWidth(lw)
    c.roundRect(x, H - y - h, w, h, r, fill=1, stroke=1)


def line(pts, col=N, arrow=True, dash=(), stroke=1.12):
    c.saveState()
    c.setLineJoin(1)
    c.setLineCap(1)
    c.setStrokeColor(HexColor(col))
    c.setFillColor(HexColor(col))
    c.setLineWidth(stroke)
    p = c.beginPath()
    p.moveTo(pts[0][0], H - pts[0][1])
    for x, y in pts[1:]:
        p.lineTo(x, H - y)
    c.setDash(dash)
    c.drawPath(p)
    c.setDash()
    if arrow:
        x, y = pts[-1]
        x0, y0 = pts[-2]
        a = math.atan2(y - y0, x - x0)
        p = c.beginPath()
        p.moveTo(x, H - y)
        for q in (-1, 1):
            p.lineTo(
                x - 4.5 * math.cos(a) + q * 2.15 * math.sin(a),
                H - y + 4.5 * math.sin(a) + q * 2.15 * math.cos(a),
            )
        p.close()
        c.drawPath(p, fill=1, stroke=0)
    c.restoreState()


def dot(x, y, col=N):
    c.setFillColor(HexColor(col))
    c.circle(x, H - y, 1.95, fill=1, stroke=0)


# Decode, unannotated aerial image
c.drawImage(str(source), 1, H - 93.25, 72, 40.5)
txt(37, 45.5, "CPU decode", 9.4, N, True)
txt(37, 104.5, "VisDrone frame", 8.4, M)
# Host path
box(94, 44, 88, 59)
txt(138, 57, "CPU", 7.9, M, True)
txt(138, 70, "Predict boxes", 10.1, N, True)
txt(138, 83.5, "Lucas–Kanade flow", 8.35, N)
txt(138, 94.5, "Velocity fallback", 8.35, N)
box(199, 44, 90, 59)
txt(244, 57, "CPU", 7.9, M, True)
txt(244, 70, "Schedule", 10.1, N, True)
txt(244, 83.5, "Fixed (K = 4) or", 8.35, N)
txt(244, 94.5, "adaptive trigger", 8.35, N)
# Device path and association
box(315, 22, 102, 44, "#EAF6F3", T)
txt(366, 34, "Image upload", 8.6, T, True)
txt(366, 48, "Faster R-CNN", 10.6, N, True)
txt(366, 59, "GPU inference", 8.1, T)
box(315, 81, 102, 26, "#EAF6F3", T)
txt(366, 97.5, "CPU association", 9.5, T, True)
box(445, 51, 64, 56, N, N)
# Symbolic overlapping boxes on an empty canvas, no model outputs
c.setLineWidth(1.1)
c.setStrokeColor(HexColor("#88DED1"))
c.rect(463, H - 78, 18, 12, stroke=1, fill=0)
c.setStrokeColor(HexColor(WHT))
c.rect(474, H - 72, 16, 12, stroke=1, fill=0)
txt(477, 95, "Emit boxes", 9.45, WHT, True)
# Forward paths
line([(73, 73), (93, 73)])
dot(83.5, 73)
line([(83.5, 73), (83.5, 15), (366, 15), (366, 21)])
txt(222, 10, "First frame or Full policy", 8.7, N, True)
line([(182.5, 73), (198, 73)])
line([(289.5, 73), (302, 73), (302, 39), (314, 39)], T)
txt(281, 34, "Refresh", 8.65, T, True)
line([(366, 66.5), (366, 80)], T)
line([(417.5, 94), (444, 94)], T)
line([(417.5, 39), (477, 39), (477, 50)])
txt(451, 33, "Full only", 8.5, N, True)
line([(244, 103.5), (244, 125), (431, 125), (431, 94.8)], B)
dot(431, 94, T)
txt(337, 120, "Skip · reuse predicted boxes", 8.65, B, True)
line([(477, 107.5), (477, 146), (138, 146), (138, 104)], M, True, (3, 2), 0.94)
txt(307.5, 141, "Track state for the next frame · scheduled policies only", 8.4, M)
c.showPage()
c.save()
