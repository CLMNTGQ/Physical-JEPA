"""Vector figures for the theory and transfer sections."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figures import BLUE, DIM, GRID, INK, RUST, TEAL, arrow, box, label, line


def page(name, h):
    c = Canvas(str(HERE / (name+".pdf")), pagesize=(492, h), invariant=1)
    c.setTitle("Capsule-JEPA / "+name)
    c.setAuthor("Physical-JEPA")
    return c


def example():
    result = json.loads((HERE/"capacity.json").read_text())["example"]
    c = page("switch", 137)
    label(c, 4, 121, "ONE STORED SIGN CHANGES MEANING", 9, BLUE, True, "left")
    label(c, 257, 121, "SQUARED ERROR  /  LOWER IS BETTER", 9, TEAL, True, "left")
    line(c, (243, 4), (243, 131))
    for j, (sign, kept, omitted) in enumerate([("-", "b", "a"), ("+", "a", "b")]):
        y = 93-36*j
        box(c, 4, y-12, 49, 24, BLUE)
        label(c, 28, y-3.3, f"t = {sign}1", 10, "#FFFFFF", True)
        arrow(c, 59, 79, y)
        box(c, 85, y-12, 68, 24, TEAL)
        label(c, 119, y-3.3, "z = "+kept, 10, "#FFFFFF", True)
        label(c, 165, y-3, "omit "+omitted, 10, DIM, False, "left")
    label(c, 4, 23, "Packet   ( t, u, z )", 10, INK, True, "left")
    label(c, 4, 8, "The reader needs the product   t × u × z.", 9.6, TEAL, False, "left")
    for j, (title, value, color) in enumerate([
            ("Best fixed omission", min(result["fixed"]), DIM),
            ("Switch + quadratic", result["quadratic"], RUST),
            ("Switch + one triple", result["lifted"], TEAL)]):
        y = 96-36*j
        label(c, 257, y+2, title, 9.5, INK, False, "left")
        box(c, 257, y-13, value*2.7, 9.5, color)
        label(c, 263+value*2.7, y-11, str(int(value)), 9.5, color, True, "left")
    c.save()


def margin_plot():
    x = json.loads((HERE/"margins.json").read_text())["primary"]
    c = page("margins", 146)
    label(c, 3, 134, "SUPPORT   /   LOSS OF KEEPING SIGN FIVE MINUS SIGN SIX", 8.6, DIM, True, "left")
    for name, pos, color in [("Calibration", 326, BLUE), ("Held pairs", 411, TEAL)]:
        box(c, pos, 134, 9, 6, color)
        label(c, pos+13, 133, name, 9, INK, True, "left")
    line(c, (48, 80), (487, 80), INK, .8)
    for v in [-.02, -.01, 0, .01, .02]:
        y = 80+v*2450
        if v:
            line(c, (48, y), (487, y), GRID, .38)
        label(c, 41, y-2, f"{v:.2f}", 8.4, DIM, False, "right")
    for i in range(16):
        for j, (name, color) in enumerate([("calibration", BLUE), ("pooled", TEAL)]):
            v = x[name]["conditional"]["support"]["margins"][i]
            xx = 52+27.1*i+9*j
            line(c, (xx+4, 80), (xx+4, 80+2450*v), RUST if i == 9 and j else color, 7.)
        label(c, 60.5+27.1*i, 18, str(i), 8.5, RUST if i == 9 else DIM, i == 9)
    line(c, (265, 13), (265, 131), GRID)
    label(c, 155, 3, "First sign negative   /   keep six", 9, INK, True)
    label(c, 372, 3, "First sign positive   /   keep five", 9, INK, True)
    c.save()


def transfer():
    rows = list(csv.DictReader((HERE / "transfer.csv").read_text().splitlines()))
    c = page("transfer", 151)
    label(c, 4, 137, "SIGNED RMSE REDUCTION (%)", 9, DIM, True, "left")
    for j, (mode, title) in enumerate([("refit", "Recalibrate on this fit"), ("unchanged", "Copy pilot rules")]):
        origin = 170+215*j
        label(c, origin, 119, title, 10, INK, True)
        line(c, (origin, 11), (origin, 109), DIM)
        for i in range(5):
            seed = 1802+i
            rr = [r for r in rows if r["mode"] == mode and r["model"]=="interventions" and
                  r["reader"] == "completion" and int(r["seed"]) == seed]
            norm = lambda k: np.linalg.norm([float(r[k+"_signed"]) for r in rr])
            v = 100*(1-norm("one")/norm("fixed"))
            x = origin+6.6*v
            y = 98-19*i
            if j == 0:
                label(c, 5, y-3, str(seed), 9, INK, True, "left")
            hue = TEAL if v >= .001 else (RUST if v < -.001 else DIM)
            if abs(v) > .001:
                line(c, (origin, y), (x, y), hue, 10)
            label(c, x+(6 if v >= 0 else -6), y-3, f"{v:+.1f}" if v else "0.0",
                  9., hue, True, "left" if v >= 0 else "right")
    label(c, 482, 137, "Positive values favor the conditional bit.", 9, DIM, False, "right")
    c.save()


def spectrum():
    c = page("spectrum", 145)
    table = np.array(json.loads((HERE/"residual.json").read_text())["pooled"]["by_degree"])
    x = 100*table/table.sum()
    label(c, 3, 129, "MISSING ENERGY BY ORDER (%)", 9, INK, True, "left")
    label(c, 3, 104, "Rows    Body order", 9.5, DIM, False, "left")
    label(c, 3, 90, "Columns    Support order", 9.5, DIM, False, "left")
    label(c, 3, 59, "Row 0 is support alone.", 9, INK, False, "left")
    label(c, 3, 44, "Rows 1–5 require both roles.", 9, INK, False, "left")
    label(c, 3, 13, "Blank cells are below 0.05%.", 9, DIM, False, "left")
    for j in range(1, 6):
        label(c, 203+63*(j-1), 129, str(j), 9, DIM, True)
    for i in range(6):
        y = 106-20*i
        label(c, 159, y+5, str(i), 9, DIM, True)
        for j in range(1, 6):
            pos = 173+63*(j-1)
            v=x[i, j]
            fill = (TEAL if v >= 10 else "#B8DED9" if v >= 4 else
                    "#E1F1EF" if v >= .05 else "#F2F5F7")
            box(c, pos, y, 60, 17.5, fill)
            if v >= .05:
                label(c, pos+30, y+5, f"{v:.1f}", 9, "#FFFFFF" if v >= 10 else INK, True)
    c.save()


if __name__ == "__main__":
    example()
    margin_plot()
    transfer()

    spectrum()
