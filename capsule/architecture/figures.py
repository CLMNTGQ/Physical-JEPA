"""Build the two vector figures used in the architecture note with ReportLab."""
import json
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
INK, DIM, GRID = "#152C42", "#4A6073", "#D5DFE6"
BLUE, RUST, TEAL = "#255890", "#AD4727", "#006C66"


def sheet(name, height):
    c = Canvas(str(HERE / (name + ".pdf")), pagesize=(492, height), invariant=1)
    c.setTitle("Capsule-JEPA / " + name)
    c.setAuthor("Physical-JEPA")
    return c


def label(c, x, y, msg, size=9, color=INK, bold=False, align="center"):
    c.setFillColor(HexColor(color))
    c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    fn = {"center": c.drawCentredString, "left": c.drawString, "right": c.drawRightString}
    fn[align](x, y, msg)


def line(c, a, b, color=GRID, width=.7):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.line(*a, *b)


def arrow(c, x1, x2, y):
    line(c, (x1, y), (x2-1, y), DIM, 1)
    line(c, (x2-4, y-2.5), (x2-1, y), DIM, 1)
    line(c, (x2-4, y+2.5), (x2-1, y), DIM, 1)


def box(c, x, y, w, h, fill):
    c.setFillColor(HexColor(fill))
    c.roundRect(x, y, w, h, 3, stroke=0, fill=1)


def opening():
    c = sheet("opening", 154)
    label(c, 2, 143, "01    WRITE ONCE", 8.5, BLUE, True, "left")
    label(c, 212, 143, "02    OPEN WITH A PARTNER", 8.5, TEAL, True, "left")
    line(c, (1, 135), (187, 135))
    line(c, (211, 135), (491, 135))
    c.setDash(2.5, 2)
    line(c, (199, 9), (199, 133), DIM)
    c.setDash()
    for i, (role, bits, hue) in enumerate([("Body", 0xD4C1, BLUE), ("Support", 0x92AC, RUST)]):
        y = 104 - 60*i
        box(c, 1, y-21, 86, 42, "#EFF3F7")
        label(c, 44, y+3, role + " writer", 9.5, hue, True)
        label(c, 44, y-11, "2 reference traces", 8.2, DIM)
        arrow(c, 89, 104, y)
        for k in range(16):
            box(c, 109+9*(k % 8), y+6-9*(k//8), 7.6, 7.6,
                hue if bits >> k & 1 else GRID)
        label(c, 144, y-16, "16 bits", 8.6, hue, True)
        arrow(c, 184, 213, y)
        box(c, 215, y-21, 109, 42, "#E4F2EF")
        label(c, 269.5, y+3, "Bits + bit products", 9.4, TEAL, True)
        label(c, 269.5, y-11, "136 features to 16", 8.4, DIM)
        arrow(c, 326, 350, y)
    box(c, 352, 24, 78, 101, INK)
    for offset, msg in [(10, "Bilinear"), (-2, "interaction"), (-21, "K(command)")]:
        label(c, 391, 74+offset, msg, 9., "#FFFFFF", offset != -21)
    label(c, 391, 3, "Command", 8.8, TEAL, True)
    line(c, (391, 13), (391, 22), TEAL, 1.2)
    for xx in (388.5, 393.5):
        line(c, (xx, 19), (391, 22), TEAL, 1.2)
    arrow(c, 432, 445, 74)
    label(c, 467, 78, "Future", 9.2, INK, True)
    label(c, 467, 65, "embedding", 8.4)
    label(c, 2, 3, "Separate sensors and no future query", 8.2, DIM, False, "left")
    c.save()


def capacity():
    c = sheet("capacity", 120)
    data = json.loads((HERE / "transfer.json").read_text())["summary"]
    for ix, (split, title) in enumerate([("parity", "Balanced parity split"),
                                         ("random", "Random split")]):
        x = 89 + 212*ix
        label(c, x, 111, title, 9.5, INK, True, "left")
        label(c, x+187, 111, str(data[split]["n"]) + " cases", 8.3, DIM, False, "right")
        for tick in range(0, 9, 2):
            dx = x + tick*20
            line(c, (dx, 20), (dx, 98))
            label(c, dx, 6, f"{tick}%", 8, DIM)
        for k, (key, title, color) in enumerate([("raw", "Raw bits", DIM),
                                                ("shared_6", "Projected pairs", TEAL),
                                                ("all_pairs", "All pairs", BLUE)]):
            y = 84 - k*26
            if ix == 0:
                label(c, x-9, y-3, title, 9, color, k == 1, "right")
            value = data[split]["latent"][key]["median"] * 100
            c.setFillColor(HexColor(color))
            c.rect(x, y-5.3, value*20, 10.6, fill=1, stroke=0)
            label(c, x+value*20+5, y-3.1, f"{value:.2f}%", 9., color, True, "left")
    c.save()


if __name__ == "__main__":
    opening()
    capacity()
