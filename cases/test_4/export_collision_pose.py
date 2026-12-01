"""Export each asymmetric part at the collision sample recorded by verify.py.

Requires FreeCAD; the UI and verification script do not require FreeCAD.
"""

import json

from build_cad import CAD, CASE, App, Part

report = json.loads((CASE / "verification.json").read_text())
assert report["parallel_diagnostics"]["reason"] == "moving_parts_collision"
for name, delta in report["collision_translations_mm"].items():
    shape = Part.Shape()
    shape.read(str(CAD / (name + ".step")))
    shape.translate(App.Vector(*delta))
    target = CAD / (name + "_collision.step")
    shape.exportStep(str(target))
    target.write_text(
        "\n".join(line.rstrip() for line in target.read_text().splitlines()) + "\n"
    )
print("Exported collision poses at t =", report["parallel_diagnostics"]["time"])
