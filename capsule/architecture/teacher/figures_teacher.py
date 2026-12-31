"""Vector plots generated directly from the three-bit and five-bit audits."""
import json
from pathlib import Path
import sys

from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))
from figures import BLUE, DIM, GRID, INK, RUST, TEAL, box, label, line


def sheet(name, h):
    c = Canvas(str(HERE/(name+".pdf")), pagesize=(492, h), invariant=1)
    c.setTitle("Capsule-JEPA / "+name)
    c.setAuthor("Physical-JEPA")
    return c


def attribution():
    c = sheet("attribution", 147)
    a = json.loads((HERE/"attribution.json").read_text())["summary"]
    label(c, 0, 133, "MEAN MAXIMUM INTERACTION ERROR", 8.6, INK, True, "left")
    for x, name, color in [(264,"Lower bound",TEAL),(346,"Reader swap",BLUE),(426,"Learned",RUST)]:
        c.setFillColor(HexColor(color))
        c.circle(x+4, 136, 3.2, fill=1, stroke=0)
        label(c,x+12,133,name,8.2,color,True,"left")
    for j in range(8):
        x = 119+j*51
        line(c,(x,18),(x,120))
        label(c,x,5,str(j),8.5,DIM)
    for i, b in enumerate(("3","5","16")):
        for j, layout in enumerate(("disjoint", "shared")):
            r = a[b][layout]["project_ema_margin"]
            y = 113-36*i-j*15
            label(c,0,y-3,b+" bits" if not j else "",9,INK,True,"left")
            label(c,43,y-3,"Disjoint" if not j else "Shared bodies",8.6,DIM,False,"left")
            xx = [119+51*v for v in (r["lower"], r["swap"]["worst"], r["worst"])]
            line(c,(xx[0],y),(xx[-1],y),DIM,1)
            for x, col in zip(xx, (TEAL, BLUE, RUST)):
                c.setFillColor(HexColor(col))
                c.circle(x,y,3.8,stroke=0,fill=1)
    c.save()


def radii():
    c = sheet("radii", 152)
    rows = json.loads((HERE/"radius.json").read_text())["rows"]
    label(c,0,138,"DISTANCE TO THE FIRST TIE",8.7,INK,True,"left")
    for x, msg, col in [(210,"Fitted partition",BLUE),(339,"New assignments",RUST)]:
        box(c,x,138,7,7,col)
        label(c,x+12,138,msg,8.5,col,True,"left")
    for k in (0,5,10,15,20,25):
        y = 30+3.88*k
        line(c,(30,y),(484,y))
        label(c,25,y-3,str(k)+"%",8.2,DIM,False,"right")
    for i, r in enumerate(rows):
        x = 49+38*i
        for offset, col, field in ((-6,BLUE,"calibration"),(6,RUST,"new_with_fixed_centers")):
            c.setFillColor(HexColor(col))
            c.rect(x+offset-5,30,10,388*r[field],stroke=0,fill=1)
        label(c,x,18,"Body" if not i%2 else "Support",8.1,DIM)
        if i%2 == 0:
            label(c,x+19,3,"Seed "+str(r["seed"]),8.1,INK,True)
            if i:
                line(c,(x-19,4),(x-19,127))
    c.save()


if __name__ == "__main__":
    attribution()
    radii()
