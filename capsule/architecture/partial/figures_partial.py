"""Vector diagrams for the paper. Values come from the archived audits."""
import json
from pathlib import Path
import sys

from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))
from figures import BLUE, DIM, GRID, INK, RUST, TEAL, arrow, box, label, line


def sheet(name, h):
    c = Canvas(str(HERE/(name+".pdf")), pagesize=(492, h), invariant=1)
    c.setTitle("Capsule-JEPA / "+name)
    c.setAuthor("Physical-JEPA")
    return c


def capsule(c, x, y, color, bits):
    c.setFillColor(HexColor("#ffffff"))
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(1)
    c.roundRect(x, y, 65, 20, 10, fill=1, stroke=1)
    for i, t in enumerate(bits):
        box(c, x+8+12*i, y+6, 8, 8, color if t else GRID)
    line(c, (x+32.5,y), (x+32.5,y+20), color, 1)


def late():
    c = sheet("late", 130)
    for x, msg, col in [(3, "01   SEAL", BLUE), (164, "02   PREDICT", TEAL),
                        (336, "03   ASK LATER", RUST)]:
        label(c,x,115,msg,9,col,True,"left")
    line(c,(1,108),(491,108))
    for x in (148,316):
        c.setDash(2.5, 2)
        line(c,(x,2),(x,103))
        c.setDash()
    for y, msg, color, bits in [(75,"Body",BLUE,(1,0,1,1)),(35,"Support",TEAL,(0,1,0,1))]:
        label(c,3,y-3,msg,9.5,INK,True,"left")
        capsule(c,58,y-10,color,bits)
        arrow(c,127,162,y)
    box(c,166,19,57,71,INK)
    label(c,194,61,"Shared",9,"#ffffff",True)
    label(c,194,48,"reader",9,"#ffffff",True)
    label(c,194,3,"Command",8.5,DIM,True)
    line(c,(194,12),(194,19),TEAL)
    arrow(c,225,249,55)
    for i,v in enumerate((16,-9,10,-16,12,-7)):
        box(c,269+min(v,0),78-10*i,abs(v),7,TEAL if v>0 else BLUE)
    line(c,(269,25),(269,87),DIM)
    label(c,272,10,"One vector",9,INK,True)
    for y, text in [(86,"Effect at 200 ms"),(55,"Other time horizons"),(24,"A new linear readout")]:
        line(c,(292,55),(301,55))
        line(c,(301,55),(301,y))
        arrow(c,301,329,y)
        box(c,332,y-11,157,22,"#eff4f7")
        label(c,410,y-3,text,9.5,INK,True)
    c.save()


def designs():
    r = json.loads((HERE/"design.json").read_text())
    c = sheet("designs",154)
    for x, name, a, desc in [(0,"Two full rows",range(10),"One invisible direction"),
                              (170,"Square and corner",r["best"][1],"Worst gain %.2f"%r["best"][0]),
                              (340,"Another valid set",r["worst"][1],"Worst gain %.2f"%r["worst"][0])]:
        color = RUST if x != 170 else TEAL
        label(c,x+76,140,name,10,INK,True)
        for k in range(16):
            i, j = divmod(k,4)
            box(c,x+22+28*j,104-28*i,25,25,color if k in a else "#e4ecef")
        label(c,x+76,3,desc,9.2,color,True)
    c.save()


def results():
    d = json.loads((HERE/"crossing_results.json").read_text())
    c = sheet("shift",134)
    label(c,0,121,"MEAN OF THE LARGEST HELD INTERACTION ERRORS",8.8,INK,True,"left")
    for x,col,name in [(295,RUST,"Two full rows"),(391,TEAL,"Square + corner")]:
        box(c,x,120,7,7,col)
        label(c,x+11,120,name,8.5,DIM,True,"left")
    for j,(k,txt) in enumerate([("interventions","Predictive embedding"),("fixed","Fixed teacher"),
                                ("direct_both","Direct trajectory"),("pilot","Quantized pilot")]):
        y=99-26*j
        label(c,0,y-3,txt,9,INK,True,"left")
        s=d["by_family"][k]["outcomes"]
        for name,offset,col in [("deficient",1,RUST),("chosen",-9,TEAL)]:
            v=s[name]["center"]["middle"]["mean_max"]
            box(c,111,y+offset,260*v,8,col)
            label(c,116+260*v,y+offset+1,f"{v:.3f}",8.3,col,True,"left")
    line(c,(111,12),(111,111),DIM,.6)
    c.save()


if __name__ == "__main__":
    late()
    designs()
    results()
