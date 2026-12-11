import json
import os

import FreeCAD as App
import Part
import TechDraw

OUT = os.environ["STEP6_OUT"]
PROF = os.environ.get("STEP6_PROFILE", "")
logp = os.path.join(OUT, "cad.log")


def L(*a):
    with open(logp, "a", encoding="utf-8") as f:
        f.write(" ".join(str(x) for x in a) + "\n")


L("FreeCAD", App.Version())

doc = App.newDocument("cad")
body = doc.addObject("Part::Feature", "Body")

if PROF and os.path.exists(PROF):
    data = json.load(open(PROF, encoding="utf-8"))
    rings = data["rings"]
    pts = [App.Vector(float(r), float(z), 0) for (r, z) in rings]
    if pts[0].x != 0 or pts[0].y != 0 or pts[-1].isEqual(App.Vector(0, 0, 0), 1e-9) is False:
        pts.append(App.Vector(0, 0, 0))
    wr = Part.makePolygon(pts)
    face = Part.Face(wr)
    L("face valid", face.isValid())
    solid = face.revolve(App.Vector(0, 0, 0), App.Vector(0, 1, 0), 360)
    bb = solid.BoundBox
    L("solid valid", solid.isValid(), "vol", round(solid.Volume, 4),
      "faces", len(solid.Faces), "bbox",
      [round(bb.XMin, 3), round(bb.YMin, 3), round(bb.ZMin, 3),
       round(bb.XMax, 3), round(bb.YMax, 3), round(bb.ZMax, 3)])
    body.Shape = solid
    doc.recompute()
    step = os.path.join(OUT, "flange_stepped.step")
    Part.export([solid], step)
    L("STEP exported", step)
    name = "flange_stepped"
else:
    L("NO PROFILE — CAD step skipped (needs canonical profile out/mesh/<stem>.json)")
    App.Console.PrintMessage("NO PROFILE\n")
    raise SystemExit(0)

page = doc.addObject("TechDraw::DrawPage", "Page")
tpl = doc.addObject("TechDraw::DrawSVGTemplate", "Template")
tpl.Template = App.getResourceDir() + "Mod/TechDraw/Templates/ISO/A4_Landscape_ISO5457_advanced.svg"
page.Template = tpl
doc.recompute()

pg = doc.addObject("TechDraw::DrawProjGroup", "ProjectionGroup")
page.addView(pg)
pg.Source = [body]
pg.ProjectionType = "First angle"
for t in ("Front",):
    pg.addProjection(t)
pg.Anchor.Direction = App.Vector(0, 0, 1)
pg.Anchor.recompute()
doc.recompute()

end = doc.addObject("TechDraw::DrawViewPart", "End")
page.addView(end)
end.Source = [body]
end.Direction = App.Vector(0, 1, 0)
for p in ("HardHidden", "IsoHidden", "SeamHidden", "SmoothHidden"):
    if p in end.PropertiesList:
        setattr(end, p, True)
doc.recompute()

iso = doc.addObject("TechDraw::DrawViewPart", "Iso")
page.addView(iso)
iso.Source = [body]
iso.Direction = App.Vector(1.0, -1.0, 1.0)
for p in ("HardHidden", "IsoHidden", "SeamHidden", "SmoothHidden"):
    if p in iso.PropertiesList:
        setattr(iso, p, True)
doc.recompute()

sec = doc.addObject("TechDraw::DrawViewPart", "Section")
page.addView(sec)
sec.Source = [body]
sec.Direction = App.Vector(0, 0, 1)
for p in ("HardHidden", "IsoHidden", "SeamHidden", "SmoothHidden"):
    if p in sec.PropertiesList:
        setattr(sec, p, True)
doc.recompute()

items = {}
for o in doc.Objects:
    if o.TypeId == "TechDraw::DrawProjGroupItem":
        items.setdefault(o.Type, o)
iso = None
for o in doc.Objects:
    if o.TypeId == "TechDraw::DrawViewPart" and o.Name == "Iso":
        iso = o
items["End"] = end
items["Isometric"] = iso
items["Section"] = sec

import re

def _svg_bbox(svg):
    xs, ys = [], []
    for m in re.finditer(r"[MLQ]\s*([-\d.eE]+)[,\s]+([-\d.eE]+)", svg):
        xs.append(float(m.group(1)))
        ys.append(float(m.group(2)))
    for m in re.finditer(r"circle\s+cx\s*=\s*[\"']([-\d.eE]+)[\"']\s+cy\s*=\s*[\"']([-\d.eE]+)[\"']\s+r\s*=\s*[\"']([-\d.eE]+)[\"']", svg):
        cx, cy, r = float(m.group(1)), float(m.group(2)), float(m.group(3))
        xs += [cx - r, cx + r]
        ys += [cy - r, cy + r]
    return (min(xs), min(ys), max(xs), max(ys)) if xs else (0, 0, 0, 0)

SVG = {}
for proj in ("Front", "End", "Section", "Isometric"):
    s = TechDraw.viewPartAsSvg(items[proj])
    p = os.path.join(OUT, "view_" + proj + ".svg")
    with open(p, "w", encoding="utf-8") as f:
        f.write(s)
    SVG[proj] = s
    L("SVG view", proj, len(s))

bbox = {k: _svg_bbox(svk) for k, svk in SVG.items()}
wf, hf = (bbox["Front"][2] - bbox["Front"][0]), (bbox["Front"][3] - bbox["Front"][1])
ws, hs = (bbox["Section"][2] - bbox["Section"][0]), (bbox["Section"][3] - bbox["Section"][1])
we, he = (bbox["End"][2] - bbox["End"][0]), (bbox["End"][3] - bbox["End"][1])
wi, hi = (bbox["Isometric"][2] - bbox["Isometric"][0]), (bbox["Isometric"][3] - bbox["Isometric"][1])
L("model bbox", {k: [round(bbox[k][0], 3), round(bbox[k][1], 3), round(bbox[k][2], 3), round(bbox[k][3], 3)] for k in bbox})

LX, TX, RX, BX = 25.0, 192.0, 270.0, 28.0
gap = 14.0
s = min((RX - LX - 2 * gap) / (wf + ws), (TX - BX - gap) / (hf + he))
if s <= 0:
    s = 8.0
s_iso = s * 0.5
sf = ss = se = s
L("chosen scale", round(s, 3), "iso", round(s_iso, 3))

c1 = LX + gap + wf * sf / 2.0
c2 = LX + 2 * gap + wf * sf + ws * ss / 2.0
c3 = RX - gap - wi * s_iso / 2.0
cfy = TX - hf * sf / 2.0
cey = cfy - hf * sf / 2.0 - gap - he * se / 2.0
ciy = BX + gap + hi * s_iso / 2.0
L("centers", round(c1, 1), round(cfy, 1), round(c2, 1), round(c1, 1), round(cey, 1), round(c3, 1), round(ciy, 1))

POS = {"Front": App.Vector(c1, cfy, 0), "End": App.Vector(c1, cey, 0),
       "Section": App.Vector(c2, cfy, 0), "Isometric": App.Vector(c3, ciy, 0)}
SCALE = {"Front": sf, "End": se, "Section": ss, "Isometric": s_iso}

for t, it in items.items():
    try:
        it.Scale = SCALE[t]
        it.X = POS[t].x
        it.Y = POS[t].y
        for p in ("HardHidden", "IsoHidden", "SeamHidden", "SmoothHidden"):
            if p in it.PropertiesList:
                setattr(it, p, True)
    except Exception as e:
        L("item set fail", t, e)
doc.recompute()

try:
    doc.saveAs(os.path.join(OUT, name + ".FCStd"))
    L("FCStd saved")
except Exception as e:
    L("saveAs fail", e)

dxf = os.path.join(OUT, "views_cad.dxf")
try:
    TechDraw.writeDXFPage(page, dxf)
    L("DXF page exported", dxf)
except Exception as e:
    import traceback
    L("DXF fail", traceback.format_exc())

for t, svgp in [("viewPartAsSvg", None)]:
    try:
        for proj in ("Front", "End", "Section", "Isometric"):
            it = items[proj]
            s = TechDraw.viewPartAsSvg(it)
            p = os.path.join(OUT, "view_" + proj + ".svg")
            with open(p, "w", encoding="utf-8") as f:
                f.write(s)
            L("SVG view", p, len(s))
    except Exception as e:
        L("SVG fail", e)

LAYOUT = {
    "page_mm": [297, 210],
    "projection": "first_angle",
    "views": {
        "Front": {"x": POS["Front"].x, "y": POS["Front"].y, "scale": SCALE["Front"],
                  "model_bbox": list(bbox["Front"]), "svg": "view_Front.svg", "title": "FRONT"},
        "End": {"x": POS["End"].x, "y": POS["End"].y, "scale": SCALE["End"],
                "model_bbox": list(bbox["End"]), "svg": "view_End.svg", "title": "END"},
        "Section": {"x": POS["Section"].x, "y": POS["Section"].y, "scale": SCALE["Section"],
                    "model_bbox": list(bbox["Section"]), "svg": "view_Section.svg",
                    "title": "A-A", "solid_hidden": True, "rings": [[float(r), float(z)] for (r, z) in rings]},
        "Isometric": {"x": POS["Isometric"].x, "y": POS["Isometric"].y, "scale": SCALE["Isometric"],
                      "model_bbox": list(bbox["Isometric"]), "svg": "view_Isometric.svg", "title": "ISOMETRIC"},
    },
}
with open(os.path.join(OUT, "layout.json"), "w", encoding="utf-8") as f:
    json.dump(LAYOUT, f, indent=2)
L("layout.json written")

L("DONE")
App.Console.PrintMessage("STEP6 DONE\n")