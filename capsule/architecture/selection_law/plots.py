"""Two deterministic vector illustrations for the timing note."""
import json
from pathlib import Path
import sys

from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

BASE = Path(__file__).resolve().parent
sys.path.append(str(BASE.parent))
from figures import BLUE, DIM, GRID, INK, RUST, TEAL, arrow, box, label, line


def sheet(name, height):
    c = Canvas(str(BASE/(name+".pdf")), pagesize=(492, height), invariant=1)
    c.setTitle("Capsule-JEPA / "+name)
    c.setAuthor("Physical-JEPA")
    return c


def timing():
    c = sheet("timing", 161)
    for x, t in ((1, "LOCAL PROFILE"), (139, "BEFORE STORAGE"),
                 (287, "PACKET"), (376, "AT OPENING")):
        label(c, x, 148, t, 8.6, DIM, True, "left")
    line(c, (0, 140), (492, 140))
    for j, (desc, mask, out, detail) in enumerate((
        ("C is useful", "101", "3 bits suffice", "Keep A, B and C"),
        ("C or D?", "1010", "4 bits required", "Learn the law now"),
        ("C or D?", "1010", "Still ambiguous", "Law stays hidden"))):
        y = 116-45*j
        for k, (title, bit) in enumerate(zip("ABCD", "1010")):
            x = 1+24*k
            color = BLUE if k < 2 else TEAL if k == 2 and j == 0 else RUST
            box(c, x, y-15, 20, 29, "#EDF2F8" if k < 2 else "#E2F2EE" if color == TEAL else "#F9EDE5")
            label(c, x+10, y+3, title, 8.5, color, True)
            label(c, x+10, y-11, bit, 10.4, INK, True)
        arrow(c, 102, 129, y)
        label(c, 139, y+2, desc, 11, TEAL if j == 0 else RUST, True, "left")
        label(c, 139, y-11, "Fixed for all objects" if j == 0 else "Keep both candidates",
              8.8, DIM, False, "left")
        arrow(c, 239, 265, y)
        for k, bit in enumerate(mask):
            x = 308+19*(k-(len(mask)-1)/2)
            box(c, x-8.5, y-11, 17, 22, TEAL if not j else INK)
            label(c, x, y-3.5, bit, 10.7, "#FFFFFF", True)
        label(c, 376, y+2, out, 11, TEAL if j == 0 else INK if j == 1 else RUST, True, "left")
        label(c, 376, y-11, detail, 8.8, DIM, False, "left")
    c.save()


def outcome():
    a = json.loads((BASE/"audit.json").read_text())
    b = json.loads((BASE/"certificates.json").read_text())
    c = sheet("measurement", 130)
    for offset, layout, title in ((0, "separate", "Separate bodies"), (252, "shared", "Reused bodies")):
        label(c, offset+1, 115, title, 10.6, INK, True, "left")
        line(c, (offset+1, 107), (offset+237, 107))
        for j, setting in enumerate(("0.5", "-0.5")):
            group = b["summary"]["fresh_0.16_"+setting]
            val = a["results"][setting]["errors"][layout]["ridge"]["means"][0]
            y = 83-42*j
            color = RUST if j == 0 else TEAL
            label(c, offset+25, y-3, "+0.5" if not j else "-0.5", 9.5, color, True, "right")
            x = offset+34
            c.setFillColor(HexColor(color))
            c.rect(x, y-6, val*191, 12, stroke=0, fill=1)
            label(c, x+val*191+6, y-3, f"{val:.3f}", 10, INK, True, "left")
            label(c, x, y-19, f'{group["unique_correct"]}/12 unique interaction codes',
                  8.9, DIM, False, "left")
        label(c, offset+1, 3, "Mean maximum error   /   lower is better", 8.8, DIM, False, "left")
    c.save()


if __name__ == "__main__":
    timing()
    outcome()
