"""Build an asymmetric bracket assembly that defeats centre-ray-only screening.

Requires the FreeCAD Python modules only when regenerating CAD.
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


def box(x, y, z, dx, dy, dz):
    return Part.makeBox(dx, dy, dz, App.Vector(x, y, z))


def bracket():
    def v(y, z):
        return App.Vector(-90, y, z)

    c = 10.0
    r = 6.0
    edges = [
        Part.makeLine(v(140, 0), v(c, 0)),
        Part.Arc(
            v(c, 0), v(c - c / math.sqrt(2), c - c / math.sqrt(2)), v(0, c)
        ).toShape(),
        Part.makeLine(v(0, c), v(0, 140)),
        Part.makeLine(v(0, 140), v(4, 140)),
        Part.makeLine(v(4, 140), v(4, c)),
        Part.Arc(
            v(4, c), v(c - r / math.sqrt(2), c - r / math.sqrt(2)), v(c, 4)
        ).toShape(),
        Part.makeLine(v(c, 4), v(140, 4)),
        Part.makeLine(v(140, 4), v(140, 0)),
    ]
    result = Part.Face(Part.Wire(edges)).extrude(App.Vector(180, 0, 0))
    result = result.cut(box(-70.25, 89.75, -1, 20.5, 20.5, 6))
    result = result.cut(box(49.75, -1, 89.75, 20.5, 6, 20.5))
    return result.removeSplitter()


def main():
    CAD.mkdir(parents=True, exist_ok=True)
    meshes = MODEL / "test_4"
    meshes.mkdir(parents=True, exist_ok=True)
    # Long arms overlap in X, but their vertex centroids are displaced in X.
    a = (
        box(-10, -10, -15, 20, 20, 40)
        .fuse(box(0, -20, 15, 100, 40, 10))
        .fuse(box(-12, -12, 4.05, 24, 24, 5))
        .removeSplitter()
    )
    a.translate(App.Vector(-60, 100, 0))
    b = (
        box(-10, -10, -15, 20, 20, 40)
        .fuse(box(-100, -20, 15, 100, 40, 10))
        .fuse(box(-12, -12, 4.05, 24, 24, 5))
        .fuse(box(-100, -8, 25, 20, 16, 10))
        .removeSplitter()
    )
    b.rotate(App.Vector(0, 0, 0), App.Vector(1, 0, 0), -90)
    b.translate(App.Vector(60, 0, 100))
    parts = {
        "bracket": bracket(),
        "mounting_foot": box(-90, 0, -6, 30, 30, 6),
        "arm_up": a,
        "arm_out": b,
    }
    root = ET.Element("assembly", name="test_4")
    contacts = {}
    bounds = {}
    for name, shape in parts.items():
        assert shape.isValid() and len(shape.Solids) == 1
        path = CAD / (name + ".step")
        shape.exportStep(str(path))
        read = Part.Shape()
        read.read(str(path))
        assert read.isValid() and len(read.Solids) == 1
        vertices, triangles = shape.tessellate(0.08)
        with (meshes / (name + ".obj")).open("w") as stream:
            stream.write("# test_4: millimetres\n")
            for p in vertices:
                stream.write(f"v {p.x:.9f} {p.y:.9f} {p.z:.9f}\n")
            for i, j, k in triangles:
                stream.write(f"f {i + 1} {j + 1} {k + 1}\n")
        ET.SubElement(
            root,
            "part",
            name=name,
            mesh_path=f"test_4/{name}.obj",
            density="8000.0",
            material="Generic",
        )
        bb = read.BoundBox
        bounds[name] = [bb.XMin, bb.YMin, bb.ZMin, bb.XMax, bb.YMax, bb.ZMax]
    # Analytic square guide walls and collar seats, with their real clearances.
    for name, cx, vertical in [("arm_up", -60, False), ("arm_out", 60, True)]:
        points = [
            [10, 0, 2],
            [-10, 0, 2],
            [0, 10, 2],
            [0, -10, 2],
            [11, 11, 4.05],
            [-11, 11, 4.05],
            [-11, -11, 4.05],
            [11, -11, 4.05],
        ]
        normals = [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0]] + [[0, 0, 1]] * 4
        if vertical:
            points = [[p[0] + cx, p[2], 100 - p[1]] for p in points]
            normals = [[n[0], n[2], -n[1]] for n in normals]
        else:
            points = [[p[0] + cx, p[1] + 100, p[2]] for p in points]
        prefix = name + "_bracket"
        contacts[prefix + "_points.npy"] = points
        contacts[prefix + "_normals.npy"] = normals
        contacts[prefix + "_distances.npy"] = [0.25] * 4 + [0.05] * 4
        ET.SubElement(
            root,
            "connection",
            type="geometric",
            part_name1=name,
            part_name2="bracket",
            **{
                k + "_filename": f"test_4_data/{prefix}_{k}.npy"
                for k in ["points", "normals", "distances"]
            },
        )
    ET.SubElement(
        root,
        "connection",
        type="fixed",
        part_name1="bracket",
        part_name2="mounting_foot",
    )
    tree = ET.ElementTree(root)
    ET.indent(tree, space="\t")
    tree.write(MODEL / "test_4.xml", encoding="utf-8")
    (MODEL / "product_setup.json").write_text(
        json.dumps(
            {
                "base_parts": ["bracket", "mounting_foot"],
                "target_parts": ["arm_up", "arm_out"],
            },
            indent=2,
        )
        + "\n"
    )
    (CASE / "contacts.json").write_text(
        json.dumps(contacts, separators=(",", ":")) + "\n"
    )
    assembly = parts["bracket"].fuse(parts["mounting_foot"]).fuse(a).fuse(b)
    assert assembly.isValid() and len(assembly.Solids) == 3
    assert a.common(b).Volume < 1e-8
    assert (
        parts["bracket"].common(a).Volume < 1e-8
        and parts["bracket"].common(b).Volume < 1e-8
    )
    assembly.exportStep(str(CAD / "asymmetric_bracket_assembly.step"))
    dimensions = {
        "units": "mm",
        "bracket_width": 180,
        "leg_length": 140,
        "plate_thickness": 4,
        "mounting_foot_size": [30, 30, 6],
        "inside_bend_radius": 6,
        "guide_openings": [20.5, 20.5],
        "post_cross_section": [20, 20],
        "collar_seat_gap": 0.05,
        "expected_axes": {"arm_up": [0, 0, 1], "arm_out": [0, 1, 0]},
        "step_bounds_mm": bounds,
        "mesh_deflection_mm": 0.08,
        "contact_model": "Analytic square guide walls and collar seats; no screw connections.",
        "intent": "Default 50 mm proximity screen and 1 mm centre-ray screen pass; synchronized moving meshes collide.",
    }
    (CASE / "dimensions.json").write_text(json.dumps(dimensions, indent=2) + "\n")
    for path in CAD.glob("*.step"):
        path.write_text(
            "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
        )
    print("Created four part solids; mounting foot is fixed to bracket")


if __name__ == "__main__":
    main()
