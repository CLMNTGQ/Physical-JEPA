"""Figures for the two fixed-budget comparisons. Run after budget.py and parity_stress.py."""
import json

from plots import BLUE, DIM, GRID, HERE, INK, RUST, TEAL, box, label, line, page


def comparison():
    d = json.loads((HERE/"budget.json").read_text())["transfer"]
    c = page("allocation", 132)
    label(c, 4, 119, "SIGNED RMSE REDUCTION RELATIVE TO QUADRATIC FEATURES", 8.8, DIM, True, "left")
    for x, name, color in [(330, "Select 99", TEAL), (409, "Exchange", RUST)]:
        box(c, x, 119, 8, 6, color)
        label(c, x+12, 118, name, 9, color, True, "left")
    ypos = lambda v: 65+1.18*v
    for v in (30, 15, 0, -15, -30):
        y = ypos(v)
        line(c, (33, y), (487, y), DIM if v == 0 else GRID, .6)
        label(c, 28, y-3, f"{v}%", 8.4, DIM, False, "right")
    for i in range(5):
        x = 81+i*90
        label(c, x, 2, f"Fit {1802+i}", 9, INK, True)
        for key, cx, color in (("select_99", x-15, TEAL), ("exchange", x+15, RUST)):
            value = 100*d[key]["held_signed"]["by_seed"][i]
            y = ypos(value)
            line(c, (cx, ypos(0)), (cx, y), color, 18)
            label(c, cx, y+(3 if value > 0 else -9), f"{value:.1f}", 8.5, color, True)
    c.save()


def sensitivity():
    r = json.loads((HERE/"robustness.json").read_text())["summary"]
    main = json.loads((HERE/"budget.json").read_text())["transfer"]["select_99"]
    c = page("sensitivity", 137)
    label(c, 4, 123, "SIGNED RMSE REDUCTION (%)    /    SIGN OMITTED FROM THE SPLIT", 8.7, DIM, True, "left")
    label(c, 478, 123, "Same parity used for fitting", 8.7, BLUE, True, "right")
    y = lambda v: 54+2.42*v
    for v in (-10, 0, 5, 10, 20):
        line(c, (29, y(v)), (487, y(v)), DIM if v == 0 else GRID, .7)
        label(c, 24, y(v)-3, str(v), 8.4, DIM, False, "right")
    for i in range(11):
        x = 49+41.4*i
        item = main if i == 0 else r["omit_"+str(i)+"_same"]
        value = 100*(item["held_signed"]["reduction"] if i == 0 else item["signed"]["pooled_reduction"])
        col = RUST if value < 0 else (TEAL if value >= 5 else BLUE)
        line(c, (x, y(0)), (x, y(value)), col, 17.)
        label(c, x, y(value)+(3 if value > 0 else -9), f"{value:.1f}", 9, col, True)
        label(c, x, 13, "None" if i == 0 else str((i-1)%5+1), 8.7, INK, True)
    for x in (70, 277):
        line(c, (x, 6), (x, 112), GRID)
    label(c, 174, 2, "Body", 8.7, DIM, True)
    label(c, 382, 2, "Support", 8.7, DIM, True)
    c.save()


if __name__ == "__main__":
    comparison()
    sensitivity()
