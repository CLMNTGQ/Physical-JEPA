"""Deterministic vector figures for the compositional writer note."""
import json
from pathlib import Path
import sys

from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

BASE = Path(__file__).resolve().parent
sys.path.append(str(BASE.parent))
from figures import TEAL, INK, RUST, DIM, BLUE, GRID, label, box, line, arrow


def page(name, height):
    c = Canvas(str(BASE/(name+".pdf")), pagesize=(492, height), invariant=1)
    c.setAuthor("Physical-JEPA")
    c.setTitle("Capsule-JEPA / "+name)
    return c


def scheme():
    c = page("compose", 166)
    for x, s in ((0, "FOUR READINGS"), (142, "WRITE ONCE"), (268, "EXPAND LOCALLY"), (407, "PREDICT")):
        label(c, x, 153, s, 9.2, TEAL, True, "left")
    line(c, (0, 144), (492, 144))
    for j, (role, word, code) in enumerate((("Body", "1010", "101"), ("Surface", "0111", "010"))):
        y = 110-65*j
        label(c, 1, y+14, role, 9, INK, True, "left")
        for i, v in enumerate(word):
            x = 1+23*i
            box(c, x, y-15, 20, 22, "#E4EDF7" if i < 2 else "#FAEAE1")
            label(c, x+10, y-7, v, 11, BLUE if i < 2 else RUST, True)
        label(c, 1, y-28, "C and D differ" if not j else "C and D agree", 8.6, RUST, False, "left")
        arrow(c, 99, 132, y-4)
        for i, v in enumerate(code):
            x = 144+i*23
            box(c, x, y-15, 20, 22, BLUE if i < 2 else TEAL)
            label(c, x+10, y-7, v, 11, "#FFFFFF", True)
        label(c, 144, y-28, "A, B, disagreement", 8.6, DIM, False, "left")
        arrow(c, 217, 255, y-4)
        for i in range(7):
            x = 265+i*15
            box(c, x, y-15, 12, 22, "#E4EDF7" if i < 3 else "#D9F0EA")
            label(c, x+6, y-7, str(i+1), 8.4, BLUE if i < 3 else TEAL, True)
        label(c, 265, y-28, "3 signs + 4 products", 8.6, DIM, False, "left")
        arrow(c, 377, 398, y-4)
    box(c, 404, 27, 87, 93, INK)
    for y, t in ((91, "Interaction"), (76, "vector"), (48, "+ command")):
        label(c, 447, y, t, 10 if y > 55 else 9, "#FFFFFF" if y > 55 else "#AAE0D5", y > 55)
    c.save()


def cost():
    data = json.loads((BASE/"expansion.json").read_text())
    c = page("width", 155)
    label(c, 1, 142, "Relative error against the same nonlinear target", 10.1, INK, True, "left")
    label(c, 490, 142, "Median over 160 cases", 9.2, DIM, False, "right")
    for start, k in zip((1, 2, 3, 4, 5, 6, 7), data["median"]):
        x = 8+(start-1)*69
        label(c, x+29, 17, str(start), 9.2, TEAL if start >= 3 else DIM, True)
        y = 25+115*k
        c.setFillColor(HexColor(TEAL if start >= 3 else BLUE))
        c.rect(x+9, 25, 40, max(1, y-25), fill=1, stroke=0)
        label(c, x+29, y+6, ("%.2f%%" % (100*k)) if start < 7 else "Exact", 9.5, INK, True)
    line(c, (3, 25), (489, 25))
    label(c, 246, 2, "Number of local features at opening    /    3 stored bits per object at every width",
          8.9, DIM, False)
    c.save()


if __name__ == "__main__":
    scheme()
    cost()
