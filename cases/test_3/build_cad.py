"""Build the synthetic bracket CAD and portable planner case with FreeCAD/Open CASCADE.

Run with a Python interpreter that can import FreeCAD (FreeCAD is not a UI runtime dependency).
"""

from __future__ import annotations

import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

if Path("/usr/lib/freecad/lib").is_dir():
    sys.path.append("/usr/lib/freecad/lib")
import FreeCAD as App
import Part

CASE = Path(__file__).resolve().parent
MODEL = CASE / "model"
CAD = CASE / "cad"
WIDTH = 180.0
LEG = 140.0
THICKNESS = 4.0
BEND_INNER_RADIUS = 6.0
HOLE_RADIUS = 4.25
HEAD_RADIUS = 8.0
SHAFT_RADIUS = 4.0
SCREW_LENGTH = 25.0
SOCKET_AF = 5.0
SEAT_RELIEF = 0.05
SITES = [(-60.0, 105.0), (60.0, 105.0), (0.0, 55.0)]


def v(y, z):
    return App.Vector(-WIDTH / 2, y, z)


def make_bracket():
    c = BEND_INNER_RADIUS + THICKNESS
    edges = [
        Part.makeLine(v(LEG, 0), v(c, 0)),
        Part.Arc(
            v(c, 0), v(c - c / math.sqrt(2), c - c / math.sqrt(2)), v(0, c)
        ).toShape(),
        Part.makeLine(v(0, c), v(0, LEG)),
        Part.makeLine(v(0, LEG), v(THICKNESS, LEG)),
        Part.makeLine(v(THICKNESS, LEG), v(THICKNESS, c)),
        Part.Arc(
            v(THICKNESS, c),
            v(
                c - BEND_INNER_RADIUS / math.sqrt(2),
                c - BEND_INNER_RADIUS / math.sqrt(2),
            ),
            v(c, THICKNESS),
        ).toShape(),
        Part.makeLine(v(c, THICKNESS), v(LEG, THICKNESS)),
        Part.makeLine(v(LEG, THICKNESS), v(LEG, 0)),
    ]
    shape = Part.Face(Part.Wire(edges)).extrude(App.Vector(WIDTH, 0, 0))
    for face in ["horizontal", "vertical"]:
        for x, s in SITES:
            bore = Part.makeCylinder(HOLE_RADIUS, THICKNESS + 2, App.Vector(x, s, -1))
            sink = Part.makeCone(
                HOLE_RADIUS, HOLE_RADIUS + THICKNESS, THICKNESS, App.Vector(x, s, 0)
            )
            if face == "vertical":
                bore.rotate(App.Vector(0, 0, 0), App.Vector(1, 0, 0), -90)
                sink.rotate(App.Vector(0, 0, 0), App.Vector(1, 0, 0), -90)
                # Rotating (x,s,z) gives (x,z,-s): translate Z back to the desired site.
                bore.translate(App.Vector(0, 0, 2 * s))
                sink.translate(App.Vector(0, 0, 2 * s))
            shape = shape.cut(bore.fuse(sink))
    return shape.removeSplitter()


def make_screw():
    # 90-degree countersunk M8-like envelope with a real 5 mm hex socket.
    head_z = -0.25 + SEAT_RELIEF
    tip_z = head_z + 4 - SCREW_LENGTH
    tip = Part.makeCone(3.2, SHAFT_RADIUS, 0.8, App.Vector(0, 0, tip_z))
    shaft = Part.makeCylinder(
        SHAFT_RADIUS, head_z - (tip_z + 0.8), App.Vector(0, 0, tip_z + 0.8)
    )
    head = Part.makeCone(SHAFT_RADIUS, HEAD_RADIUS, 4, App.Vector(0, 0, head_z))
    shape = tip.fuse(shaft).fuse(head)
    radius = SOCKET_AF / math.sqrt(3)
    points = [
        App.Vector(
            radius * math.cos(i * math.pi / 3),
            radius * math.sin(i * math.pi / 3),
            head_z + 2,
        )
        for i in range(6)
    ]
    socket = Part.Face(Part.makePolygon(points + [points[0]])).extrude(
        App.Vector(0, 0, 3)
    )
    return shape.cut(socket).removeSplitter()


def export_obj(shape, path):
    vertices, triangles = shape.tessellate(0.08)
    with path.open("w") as stream:
        stream.write("# test_3: coordinates in millimetres\n")
        for p in vertices:
            stream.write(f"v {p.x:.9f} {p.y:.9f} {p.z:.9f}\n")
        for a, b, c in triangles:
            stream.write(f"f {a + 1} {b + 1} {c + 1}\n")


def main():
    CAD.mkdir(parents=True, exist_ok=True)
    mesh_dir = MODEL / "test_3"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    bracket = make_bracket()
    parts = {"bracket": bracket}
    contacts = {}
    sites = {}
    for face in ["horizontal", "vertical"]:
        for i, (x, s) in enumerate(SITES, 1):
            name = f"screw_{face}_{i}"
            shape = make_screw()
            if face == "vertical":
                shape.rotate(App.Vector(0, 0, 0), App.Vector(1, 0, 0), -90)
                shape.translate(App.Vector(x, 0, s))
            else:
                shape.translate(App.Vector(x, s, 0))
            parts[name] = shape
            axis = [0, 0, 1] if face == "horizontal" else [0, 1, 0]
            sites[name] = {
                "face": face,
                "hole_centre_mm": [x, s, 0] if face == "horizontal" else [x, 0, s],
                "removal_axis": axis,
            }
            points = []
            normals = []
            for k in range(32):
                a = 2 * math.pi * k / 32
                cx, cy = math.cos(a), math.sin(a)
                # Inward screw-seat normals: the core reverses restrictions for part_name1.
                p = [6 * cx, 6 * cy, 1.8]
                n = [-cx / math.sqrt(2), -cy / math.sqrt(2), 1 / math.sqrt(2)]
                if face == "vertical":
                    p = [p[0], p[2], -p[1]]
                    n = [n[0], n[2], -n[1]]
                    p = [p[0] + x, p[1], p[2] + s]
                else:
                    p = [p[0] + x, p[1] + s, p[2]]
                points.append(p)
                normals.append(n)
            prefix = f"{name}_bracket"
            contacts[prefix + "_points.npy"] = points
            contacts[prefix + "_normals.npy"] = normals
            contacts[prefix + "_distances.npy"] = [SEAT_RELIEF / math.sqrt(2)] * 32
    root = ET.Element("assembly", name="test_3")
    verification = {}
    for name, shape in parts.items():
        assert shape.isValid() and len(shape.Solids) == 1, name
        path = CAD / (name + ".step")
        shape.exportStep(str(path))
        read = Part.Shape()
        read.read(str(path))
        assert read.isValid() and len(read.Solids) == 1
        export_obj(shape, mesh_dir / (name + ".obj"))
        ET.SubElement(
            root,
            "part",
            name=name,
            mesh_path=f"test_3/{name}.obj",
            density="8000.0",
            material="Generic",
        )
        b = read.BoundBox
        verification[name] = {
            "solid_count": len(read.Solids),
            "bounds_mm": [b.XMin, b.YMin, b.ZMin, b.XMax, b.YMax, b.ZMax],
            "volume_mm3": read.Volume,
        }
    for name in sites:
        prefix = f"{name}_bracket"
        ET.SubElement(
            root,
            "connection",
            type="geometric",
            part_name1=name,
            part_name2="bracket",
            **{
                kind + "_filename": f"test_3_data/{prefix}_{kind}.npy"
                for kind in ["points", "normals", "distances"]
            },
        )
        ET.SubElement(
            root,
            "connection",
            type="screw",
            part_name1=name,
            part_name2="bracket",
            screw_head="H5",
        )
    tree = ET.ElementTree(root)
    ET.indent(tree, space="\t")
    tree.write(MODEL / "test_3.xml", encoding="utf-8")
    (MODEL / "product_setup.json").write_text(
        json.dumps({"base_parts": ["bracket"], "target_parts": list(sites)}, indent=2)
        + "\n"
    )
    (CASE / "contacts.json").write_text(
        json.dumps(contacts, separators=(",", ":")) + "\n"
    )
    assembly = bracket.copy()
    for name, shape in parts.items():
        if name != "bracket":
            assembly = assembly.fuse(shape)
    assert assembly.isValid() and len(assembly.Solids) == 7
    assembly.exportStep(str(CAD / "angle_bracket_assembly.step"))
    for name, shape in parts.items():
        if name != "bracket":
            # CAD-seat relief avoids overlapping volumes while preserving a near-seated fit.
            overlap = bracket.common(shape).Volume
            assert overlap < 1e-6, name
    dimensions = {
        "units": "mm",
        "bracket_width": WIDTH,
        "leg_length": LEG,
        "plate_thickness": THICKNESS,
        "inner_bend_radius": BEND_INNER_RADIUS,
        "bore_diameter": 2 * HOLE_RADIUS,
        "countersink_diameter": 2 * (HOLE_RADIUS + THICKNESS),
        "countersink_angle_degrees": 90,
        "screw_nominal_diameter": 8,
        "smooth_shaft_diameter": 2 * SHAFT_RADIUS,
        "screw_length": SCREW_LENGTH,
        "head_diameter": 2 * HEAD_RADIUS,
        "hex_socket_across_flats": SOCKET_AF,
        "head_type": "H5",
        "mesh_linear_deflection_mm": 0.08,
        "mesh_bounds_tolerance_mm": 0.01,
        "seat_axial_relief": SEAT_RELIEF,
        "sites": sites,
        "step_readback": verification,
        "contact_model": "Analytic conical seats, 32 inward unit normals per screw; distances are normal seat gaps. Threads are represented by explicit Screw_Connection semantics.",
    }
    (CASE / "dimensions.json").write_text(json.dumps(dimensions, indent=2) + "\n")
    print("Created", len(parts), "CAD solids and six explicit H5 screw connections")


if __name__ == "__main__":
    main()
