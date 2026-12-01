# test_4 asymmetric arms on an angle bracket

This case demonstrates why centre rays alone cannot certify parallel removals. An L-bracket holds two asymmetric parts with overlapping lateral arms: **arm_up** pulls in +Z from the horizontal leg, while **arm_out** pulls in +Y from the vertical leg. Their offset vertex centroids produce nonintersecting rays, but their overhangs collide during simultaneous removal. Each part can be removed separately while the other stays in place.

![Initial pose and collision sample](cad/preview.svg)

## Run the UI

From the repository root:

```sh
uv sync
uv run python cases/test_4/run_ui.py
```

Open **http://localhost:8765**. Enable **Parallel**, choose **2 robots** and keep **Minimum gap 50 mm**, then click **Rebuild graph**. The launcher selects the existing simulation cell with grippers on both robots. The bracket and a small mounting foot are fixed bases; the two arms are the targets. An explicit fixed connection between the foot and bracket keeps the fixture grounded after either arm is removed. These are geometric gripping/removal actions, with no screw connections.

The reachable graph should allow the two sequential orders and reject the direct simultaneous removal. Choose the UI's **rejected parallel attempts** view to inspect the `moving_parts_collision` rejection.

## Verified result

The checked-in `verification.json` was produced with real planner actions and the unchanged default `ParallelGeometrySettings`:

| Check | Result |
| --- | --- |
| Initial minimum mesh separation | **77.78 mm**, above the **50 mm** proximity threshold |
| Minimum distance between finite centre rays | **83.43 mm**, above the **1 mm** ray clearance |
| arm_up pulled alone | Accepted by full sampled mesh screening |
| arm_out pulled alone | Accepted by full sampled mesh screening |
| Both pulled simultaneously | Rejected: **moving_parts_collision** |
| First detected collision sample | Approximately **4.40 s** into the common-start stage |

Time refers to the current straight-clearance-pull model, which uses each action's estimated duration, rather than a physical robot trajectory. The exact operations, settings, first collision time and translations are recorded in the report. Centre rays use the same vertex-mean definition as the production checker; they are not volume-centroid rays. The dashed preview lines illustrate those centreline directions.

Reproduce the check without starting a browser:

```sh
uv run python cases/test_4/verify.py
```

The verifier asserts both successful single-part removals, the proximity and ray passes, and the final moving-mesh rejection through `check_parallel_geometry` and `_try_parallel_actions`. No geometry check is mocked or disabled, and no collision threshold is relaxed.

## CAD files and dimensions

`cad/asymmetric_bracket_assembly.step` contains the initial assembly. Individual initial STEP files are `bracket.step`, `mounting_foot.step`, `arm_up.step` and `arm_out.step`. The combined STEP joins the touching bracket and fixed foot into one ground body; the two moving parts remain separate solids. All use **millimetres**, as do their OBJ planner meshes.

`arm_up_collision.step` and `arm_out_collision.step` place the two moving solids at the first collision sample from the report. Import them alongside `bracket.step` and `mounting_foot.step` to inspect that pose; the overlap is intentional in these two snapshot files. The initial assembly has no overlapping CAD volume.

The mounting foot is **30 × 30 × 6 mm**. The bracket is **180 mm wide**, with **140 mm legs**, **4 mm plate thickness** and a **6 mm inner bend radius**. Its two square guide openings are **20.5 mm** across, for **20 mm** posts. The asymmetric arms extend **100 mm** laterally and are **40 mm** wide. A **0.05 mm** collar-seat gap avoids initial tessellation overlap. The outward-moving part has an additional end boss. Analytic guide-wall and collar-seat relations describe their removal constraints. Dimensions and initial STEP bounds are recorded in `dimensions.json`.

To regenerate CAD, use a Python interpreter with FreeCAD and Part available:

```sh
/usr/bin/python3 cases/test_4/build_cad.py
uv run python cases/test_4/verify.py
/usr/bin/python3 cases/test_4/export_collision_pose.py
```

FreeCAD is only needed to regenerate CAD, not to open the UI or reproduce the collision check. The launcher materializes contact arrays from the bundled JSON; no Git LFS asset download is needed for this case.
