"""Rebuild the diagnostic figures in the architecture note from checked-in scores."""
import json
from pathlib import Path
import sys

from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).parent
sys.path.append(str(HERE.parent))
from figures import BLUE, DIM, GRID, INK, RUST, TEAL, box, label, line


def figure(title, height):
    c = Canvas(str(HERE/(title+".pdf")), pagesize=(492, height), invariant=1)
    c.setTitle("Capsule-JEPA / "+title)
    c.setAuthor("Physical-JEPA")
    return c


def anchors():
    d = json.loads((HERE/"results.json").read_text())["totals"]
    c = figure("anchors", 144)
    label(c, 3, 131, "ADDITIONAL PAIRS", 8.6, INK, True, "left")
    label(c, 120, 131, "RANK", 8.6, INK, True)
    label(c, 152, 131, "SUPPORT SIGN DECIDED", 8.6, BLUE, True, "left")
    label(c, 335, 131, "INTERACTION SIGN DECIDED", 8.6, TEAL, True, "left")
    line(c, (0, 125), (491, 125))
    for j, (name, arm, rank) in enumerate([("None", "none", 0), ("9 on one support", "repeat", 1),
                                            ("3 independent", "three", 3), ("6 independent", "six", 6),
                                            ("9 independent", "nine", 9)]):
        y = 110-24*j
        label(c, 3, y-3, name, 9.2, RUST if arm == "repeat" else INK, False, "left")
        label(c, 120, y-3, str(rank), 9.4, INK, True)
        for key, x, color in [("signed", 152, BLUE), ("double", 335, TEAL)]:
            v = d[arm][key]["coverage"]
            box(c, x, y-5, 113, 10, "#eaf0f3")
            box(c, x, y-5, v*113, 10, color)
            label(c, x+153, y-3, f"{100*v:.1f}%", 9.1, color, True, "right")
    c.save()


def intervals():
    d = json.loads((HERE/"frozen.json").read_text())
    c = figure("joint", 158)
    label(c, 4, 146, "INTERACTION SIGN DECIDED   /   FIVE FURTHER FITS", 8.7, INK, True, "left")
    for x, name, color in [(284, "Separate intervals", DIM), (390, "Shared signs", TEAL)]:
        box(c, x, 146, 8, 6, color)
        label(c, x+12, 145, name, 8.9, color, True, "left")
    for v in range(40, 101, 10):
        y = 23+1.74*(v-40)
        line(c, (38, y), (484, y), GRID, .55)
        label(c, 32, y-3, str(v)+"%", 8.5, DIM, False, "right")
    for j, record in enumerate(d["fits"][1:]):
        x = 81+90*j
        results = record["pooled"]["double"]
        low, high = (100*results[arm]["coverage"] for arm in ("separate", "shared"))
        y, z = (23+1.74*(a-40) for a in (low, high))
        line(c, (x, y), (x, z), "#97bebc", 2.8)
        box(c, x-4.1, y-4.1, 8.2, 8.2, DIM)
        box(c, x-4.1, z-4.1, 8.2, 8.2, TEAL)
        label(c, x+9, z-3, f"{high:.1f}", 9.1, TEAL, True, "left")
        label(c, x+9, y-3, f"{low:.1f}", 9.1, DIM, True, "left")
        label(c, x, 6, str(record["seed"]), 9.5, INK, True)
    c.save()


def collision():
    data = json.loads((HERE/"collisions.json").read_text())["transfer"]["switch"]
    c = figure("ceiling", 103)
    colors = [TEAL, "#b4c6cf", RUST]
    for x, name, color in zip((3, 146, 355), ("Sign determined", "Ambiguous across codes",
                                                  "Code collision"), colors):
        box(c, x, 90, 10, 7, color)
        label(c, x+14, 89.5, name, 9.1, DIM, True, "left")
    for j, (k, name) in enumerate([("signed", "Support change"), ("double", "Interaction")]):
        row = data[k]
        y = 66-j*38
        label(c, 3, y-4, name, 9.2, INK, True, "left")
        x = 99
        for key, col in zip(("decided", "other_abstentions", "collisions"), colors):
            v = row[key]/row["n"]
            line(c, (x, y), (x+v*389, y), col, 11)
            x += v*389
        values = [100*row[a]/row["n"] for a in ("decided", "other_abstentions", "collisions")]
        label(c, 99, y-17, f"{values[0]:.2f}% determined", 8.8, TEAL, True, "left")
        label(c, 252, y-17, f"{values[1]:.2f}% ambiguous", 8.8, DIM, True, "left")
        label(c, 488, y-17, f"{values[2]:.2f}% collide", 8.8, RUST, True, "right")
    c.save()


if __name__ == "__main__":
    anchors()
    intervals()
    collision()
