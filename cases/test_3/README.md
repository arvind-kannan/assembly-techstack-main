# test_3 angle bracket with explicit screw connections

A synthetic CAD assembly inspired by the supplied photograph: one bent L-bracket and **six seated countersunk screws**, three on each leg. The photograph supplies no dimensions; the dimensions below are deliberate test parameters, not measurements of the pictured product.

## Run the UI

From the repository root:

```sh
uv sync
uv run python cases/test_3/run_ui.py
```

Open **http://localhost:8765**. The launcher loads the bracket and selects the existing `cases/transformer_cell_sim.json`, in which both simulated robots support **H5**. Enable **Parallel**, choose **2 robots** and a **50 mm minimum gap**, then click **Rebuild graph**. Use `--port 8766` if another explorer is running.

The bracket is the fixed base; all six screws are removal targets. Every screw has both an explicit **screw connection** to the bracket (`screw_head="H5"`) and a geometric conical-seat connection. These are unscrewing actions, not generic gripping/removal actions. Three screws on one face fit into two timed stages with two robots when the parallel checks accept the group. Opposing-face extraction rays can cross, so the complete six-screw batch need not collapse into one edge.

The existing removal-plan adapter resolves the PCA axis sign from the geometric free direction, so the vertical screws extract towards their exposed heads. It reflects only straight, opposing three-point screw paths and keeps their lengths and timings.

## CAD and dimensions

The `cad/` directory contains the complete **`angle_bracket_assembly.step`** and seven individual STEP solids, all in **millimetres** and in the same assembled coordinates as the planner meshes.

| Feature | Dimension |
| --- | --- |
| Bracket width | 180 mm |
| Each leg length | 140 mm |
| Plate thickness | 4 mm |
| Inside bend radius | 6 mm |
| Through bores | Diameter 8.5 mm |
| Countersinks | Diameter 16.5 mm, 90 degrees |
| Screw envelope | M8 nominal diameter, 25 mm overall length |
| Screw head | Diameter 16 mm, 5 mm hex socket, H5 tool |
| Hole centres on each face | x = -60 and +60 mm at 105 mm from the bend; x = 0 at 55 mm |

Hex sockets deliberately match the available H5 tool rather than the photograph's cross recess. Screw shafts are smooth collision proxies; the threaded fastening relation is represented explicitly by the screw connections. No supporting wall, board or backing plate is modeled: this is a sequencing benchmark, not a fully specified fastened joint for manufacturing. A **0.05 mm axial seat relief** prevents tessellation overlap. Contact points and normals come analytically from the conical seats, with their normal separation recorded in the contact distances.

`dimensions.json` records dimensions, hole placements, expected extraction axes and STEP readback bounds and volumes. The CAD build checks that each STEP reopens as one valid solid, the assembly contains seven solids, and screws have no overlapping volume with the bracket.

## Preparation and regeneration

The launcher writes the local NumPy contact cache from `contacts.json`; no Git LFS assets or FreeCAD installation are needed to run the UI. To prepare the product for other entry points:

```sh
uv run python cases/test_3/run_ui.py --prepare-only
```

To regenerate CAD, OBJ meshes, analytic contacts and the product XML, run **`build_cad.py` with a Python interpreter that can import FreeCAD and Part**. For the Debian FreeCAD installation used to create the files:

```sh
/usr/bin/python3 cases/test_3/build_cad.py
```

`build_cad.py` is the dimensional CAD source. It uses FreeCAD/Open CASCADE to build the bracket, bores, countersinks, screw heads and hex sockets as analytic solids. The UI uses their tessellated OBJ copies; their bounding dimensions are checked against STEP within 0.01 mm. This benchmark does not simulate helical thread motion or certify a physical robot trajectory.
