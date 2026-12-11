import time

t0 = time.time()
import FreeCAD as App
import Mesh
import Part
import Draft
import importDXF
print("imports", round(time.time() - t0, 1))

t0 = time.time()
mesh = Mesh.Mesh("E:/poc/out/mesh/chair.obj")
print("load mesh", round(time.time() - t0, 1), "faces", len(mesh.Facets))

t0 = time.time()
shape = Part.Shape()
shape.makeShapeFromMesh(mesh.Topology, 0.1)
print("makeShapeFromMesh", round(time.time() - t0, 1))

doc = App.newDocument("t")
t0 = time.time()
part = doc.addObject("Part::Feature", "Part")
part.Shape = shape
doc.recompute()
print("add part", round(time.time() - t0, 1))

t0 = time.time()
v = Draft.make_shape2dview(part, projectionVector=App.Vector(0, 1, 0))
print("make_shape2dview returned", round(time.time() - t0, 1))
print("edges", len(v.Shape.Edges))
App.closeDocument("t")