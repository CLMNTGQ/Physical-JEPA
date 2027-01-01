"""Vector architecture and forecast-path figures for the research note."""
import json
from pathlib import Path
import sys
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))
from figures import BLUE, DIM, GRID, INK, RUST, TEAL, arrow, box, label, line


def start(name, h):
    c = Canvas(str(HERE/(name+".pdf")), pagesize=(492, h), invariant=1)
    c.setTitle("Capsule-JEPA / "+name)
    c.setAuthor("Physical-JEPA")
    return c


def scheme():
    c = start("messages", 151)
    for x, name in [(0, "1    OBSERVE SEPARATELY"), (163, "2    WRITE ONCE"), (292, "3    COMBINE LATER")]:
        label(c, x, 139, name, 8.5, TEAL, True, "left")
    for j, (role, partner, pattern) in enumerate((
          ("Load", "Reference ground", "101"), ("Ground", "Reference load", "010"))):
        y = 81-j*57
        box(c, 0, y, 120, 42, "#EDF2F8")
        label(c, 10, y+25, role, 10.3, BLUE, True, "left")
        label(c, 10, y+10, partner, 8.8, DIM, False, "left")
        arrow(c, 124, 152, y+21)
        for k, bit in enumerate(pattern):
            x = 162+25*k
            box(c, x, y+10, 20, 22, TEAL if bit == "1" else "#DDEDEB")
            label(c, x+10, y+17.5, bit, 10.5, "#FFFFFF" if bit == "1" else TEAL, True)
        arrow(c, 241, 277, y+21)
    box(c, 283, 25, 82, 98, INK)
    label(c,324,82,"Shared",10,"#FFFFFF",True)
    label(c,324,68,"predictor",10,"#FFFFFF",True)
    label(c,324,45,"+ command",9,"#BCE9E1")
    arrow(c,370,392,74)
    box(c,397,49,94,50,"#E1F1EF")
    label(c,444,78,"Predicted",9.8,TEAL,True)
    label(c,444,64,"future",9.8,TEAL,True)
    label(c,0,3,"Example bit patterns only",8.4,DIM,False,"left")
    label(c,490,3,"No target-pair observation at inference",8.4,DIM,False,"right")
    c.save()


def trace():
    m = json.loads((HERE/"scores.json").read_text())["interpolation"]
    c = start("path", 147)
    label(c,0,135,"MEAN OF THE FOUR PRIMARY ERRORS",8.5,INK,True,"left")
    label(c,491,135,str(m["count"])+" open intervals",8.5,TEAL,True,"right")
    x = lambda t: 33+447*t
    y = lambda v: 25+112*(v-4.18)
    for h in (4.2, 4.4, 4.6, 4.8, 5.0):
        label(c,26,y(h)-3,f"{h:.1f}",8.2,DIM,False,"right")
        line(c,(x(0),y(h)),(x(1),y(h)))
    for f, name in ((0,"0   Local"),(.25,"0.25"),(.50,"0.50"),(.75,"0.75"),(1,"Learned   1")):
        label(c,x(f),9,name,8.4,DIM,False,"left" if f==0 else "right" if f==1 else "center")
    last = None
    for cell in m["cells"]:
        l, r = cell["window"]
        v = cell["error"]
        if last is not None:
            line(c,(x(l),y(last)),(x(l),y(v)),BLUE,1.0)
        line(c,(x(l),y(v)),(x(r),y(v)),BLUE,1.1)
        last = v
    lo, hi = m["best"]["window"]
    t = (lo+hi)/2
    v = m["best"]["error"]
    c.setFillColor(HexColor(RUST))
    c.circle(x(t),y(v),3.1,fill=1,stroke=0)
    label(c,260,135,"Best after scoring   %.3f"%v,8.5,RUST,True,"left")
    c.save()


if __name__ == "__main__":
    scheme()
    trace()
