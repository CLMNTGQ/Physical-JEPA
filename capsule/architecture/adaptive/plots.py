"""Vector illustrations for the new sections of Capsule-JEPA.tex."""
import json
from pathlib import Path
import sys

from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figures import INK, RUST, DIM, TEAL, BLUE, arrow, box, label


def page(name, h):
    c = Canvas(str(HERE / (name + ".pdf")), pagesize=(492, h), invariant=1)
    c.setTitle("Capsule-JEPA / " + name)
    c.setAuthor("Physical-JEPA")
    return c


def selector():
    c = page("selector", 118)
    for x, msg in ((87, "SIX INPUT SIGNS"), (254, "SHARED SUPPORT RULE"), (414, "FIVE PACKET BITS")):
        label(c, x, 107, msg, 8.3, DIM, True)
    for i, prefix in enumerate(("0010", "1010")):
        y = 81 - 42*i
        digit = "0" if i == 0 else "1"
        for x, seq in [(10, prefix+"10"), (351, prefix+digit)]:
            for j, char in enumerate(seq):
                kept = j < 4 or x == 351 or j == 5-i
                hue = BLUE if j < 4 else (TEAL if kept else "#E1E9EF")
                box(c, x + 26*j, y-12, 22, 24, hue)
                label(c, x+26*j+11, y-4, char, 11., "#FFFFFF" if kept else DIM, True)
        arrow(c, 169, 189, y)
        box(c, 193, y-13, 123, 26, "#E4F2EF")
        label(c, 254, y-3.5, f"Keep sign {6-i}", 10, TEAL, True)
        arrow(c, 320, 345, y)
    label(c, 10, 4, "Four prefix bits", 8.6, BLUE, True, "left")
    label(c, 117, 4, "Retained bit", 8.6, TEAL, True, "left")
    label(c, 216, 4, "No flag travels with the message", 8.6, DIM, False, "left")
    c.save()


def cells():
    c = page("cells", 121)
    primary = json.loads((HERE / "results.json").read_text())["rows"]
    blocked = json.loads((HERE / "stress.json").read_text())["blocked"]
    for ix, (rows, control, title) in enumerate([(primary, "global_rms", "New radius and speed"),
                                               (blocked, "global", "New pairs and speed")]):
        x0 = (45, 217)[ix]
        cols = 3 if ix == 0 else 6
        label(c, x0 + 43*cols/2, 112, title, 9.5, INK, True)
        for k in range(cols):
            q = (.24, .42, .60)[k//(ix+1)]
            orient = (" A", " B")[k%2] if ix else ""
            label(c, x0+43*k+20.5, 96, f"{q:.2f}"+orient, 8.5, DIM)
        for n, row in enumerate(rows):
            i, j = divmod(n, cols)
            y = 72 - 23*i
            if j == 0:
                label(c, x0-6, y+6, str(float(row["radius"])), 9, DIM, True, "right")
            data = row["scores"]["completion"]
            change = 100*(1-data["independent"]["signed"]/data[control]["signed"])
            if change >= 0:
                color = TEAL if change >= 12 else "#DCF0EB"
            else:
                color = RUST if change <= -12 else "#F9E6DE"
            box(c, x0+43*j, y, 41, 20, color)
            label(c, x0+43*j+20.5, y+6.6, f"{change:+.1f}", 9.,
                  "#FFFFFF" if abs(change) >= 12 else INK, True)
    label(c, 3, 5, "Rows show radius. Columns show speed (m/s). A and B exchange the two held sets of pairs.", 8.8, DIM, False, "left")
    c.save()


if __name__ == "__main__":
    selector()
    cells()
