# test_5

Nine supplied OBJ parts (`0.obj`–`8.obj`), with **part 3** (the enclosing housing and largest enclosed mesh volume) fixed as the base. All other parts are removal targets.

From the repository root:

```sh
uv sync
uv run python cases/test_5/run_ui.py
```

Open **http://127.0.0.1:8765**, enable **Parallel**, choose the robot count, and click **Generate graph**. Use `--port 8766` if another explorer is running. The launcher prepares the contact cache and selects the existing two-robot simulation cell with grippers and screwdrivers. The standard assembly-by-reversal and optional shortest-path tool/wrist screening controls are available as well; feasible full teardown or reassembly is not assumed.

For command-line extraction:

```sh
uv run python cases/test_5/run_ui.py --prepare-only
uv run python examples/extract_disassembly_graph.py --product cases/test_5/model --parallel --robots 2 --output examples/runs/test_5
```

## Screw identification

All nine meshes were visually inspected. **No screws were confidently identified.** Part 2 resembles a shaft or pin, without a recognizable helical thread or driver recess. The other meshes resemble a cam, caps, a housing, a spring, a ring and latch-like components. These are visual descriptions, not recovered CAD feature labels.

The model therefore records geometric contacts, without inventing `Screw_Connection` objects or a screw-head/tool type. Screw collapsing has no screw group to collapse in this case. If the physical mechanism identifies a numbered part as a screw, its driver head and the parts it fastens must be supplied before assigning screw semantics. The UI's **Connections** editor supports adding those explicit connections.

## Geometry and contact limitations

`source/` preserves all nine original uploads byte for byte. Prepared meshes in `model/test_5/` retain their triangulation and are uniformly scaled by **10**, with no independent centring or rearrangement. The assembly bounds span approximately **61.591 × 100 × 61.509 mm**. This is a synthetic test scale, matching the earlier imported cases; OBJ does not encode units, so these are not verified manufactured dimensions.

Contacts were detected through the existing core importer, with a 0.5 mm tolerance and −0.99 opposing-normal threshold. Temporary contact-detection meshes were refined to 3 mm edges; parts 1 and 7 were additionally checked with 1 mm edges in both pair orders. Stored meshes keep their original triangulation. Six geometric contact pairs were found: 0–2, 1–2, 3–4, 3–6, 3–8 and 5–8.

**Part 7 has no detected geometric contact.** Its supplied position is preserved and collision checks remain enabled; no fastening relationship is invented. The spring is a rigid mesh in this planner. Deformation, rotational unlocking and unrecorded real fastening features are not modelled. An incomplete teardown is a valid outcome for this geometric test product.

`contacts.json` stores precomputed arrays as text; the launcher materializes the ignored NumPy cache. `import_manifest.json` records source checksums, scale, contact settings, inspected screw candidates and warnings. No Git LFS download is needed for these OBJ part meshes; tool/wrist screening separately requires the existing hardware meshes via `git lfs pull`.

## Observed planner result

The full-teardown check with two robots and the default 50 mm gap generated **32 states, 72 transitions and 60 rejected parallel attempts**. The terminal state retains **3, 5 and 8**, so no state removes all eight targets under this straight-removal model. This does not establish that the real mechanism cannot be disassembled; rotations, deformation and unknown fasteners are outside this imported model.

For a smaller smoke run, set targets to **6 and 7** and mark the other parts as bases before rebuilding. This changes the planning problem; restore base **3** and all other parts as targets for the full case.
