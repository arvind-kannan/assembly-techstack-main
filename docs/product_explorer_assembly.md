# Assembly by disassembly in the Product explorer

Load the complete reference model as usual, then choose **Assembly by reversal** above the graph. The reference model is retained; start and goal selections describe which of its parts are present in each state.

1. Open **Assembly states**. Check **At start** for parts already assembled, and **At goal** for parts required in the completed subassembly. Fixed base parts remain checked in both columns. Every starting part must also be in the goal.
2. Set the nominal assembly timing allowances. Parallel removal screening, robot count and compatible screw batches remain available.
3. Click **Generate graph** or **Rebuild graph**. Disassembly starts from the selected goal subassembly and removes its additional parts until the selected start is reached. The reversible edges are then reversed in the Sequence graph context.
4. The viewport starts at the selected assembly start. **Next steps** add parts; **Shortest path** minimizes the sum of nominal assembly stage times. Back, Restart, state inspection and analysis exports work in this direction.

A partial goal need not include every reference-model part. Parts outside the goal are excluded from that planning problem; the loaded product model and its stored base/target setup are unchanged. Invalid endpoints or an unreachable start produce an error rather than a route to a different state. Equal start and goal states give a zero-step plan.

## Assembly processes and robots

A reversed gripping/removal step is an **inserting** step with the existing **gripping**, **inserting** and **releasing** process phases. In the UI these read **Grip → place → release**. A reversed unscrewing step uses **screwing_in**; fetching its screw belongs to that operation, as in the existing assembly planner. Milling is destructive and has no inverse edge.

Each atomic assembly action requires a robot with the selected tool and all its assembly process capabilities. Simultaneous operations require distinct compatible robots. Robots can be reused in later timed stages. A compatible screw batch reverses its timed stage order, preserving the configured robot limit.

This mode is symbolic process reversal. It does not rerun assembly motion planning, solve supply poses, or check assembly collisions, gravity or insertion forces. The UI and graph mark assembly feasibility as **not checked**. A source disassembly stage's successful collision check is not an assembly feasibility certificate. Cell simulation and the existing assembly plan functions remain the route to executable operations.

## How action times are calculated

Times are nominal seconds. Three layers are distinct:

- **Planner path time:** approach and withdrawal lengths divided by their feed rates. With lengths in millimetres and feed rates in millimetres per minute, the typical straight-pull formula is `60 × (approach_length / approach_feed + withdrawal_length / leaving_feed)`. Withdrawal length is bounded by the configured minimum and a factor times the fitted part height. The legacy geometric planner reads these settings from `crc_disassembly_sequence_generator/cell_settings.json`.
- **Disassembly graph action time:** the capability's estimated operation duration. When a geometric plan is available, this includes path time, operation cost and assembly-to-drop-off travel. Screwing also adds a nominal search duration of 5–10 seconds sampled from the graph's seeded generator. The environment counts tool changes and travel to the action start separately; the graph weights do not include those prefixes.
- **Assembly graph action time:** use the recorded path duration, then add the assembly allowances below. The source removal estimate is retained for auditing, but removal search and disposal time are not carried into the new assembly estimate. Older graphs without a recorded path duration explicitly fall back to their removal action estimate.

| Assembly step | Nominal time |
| --- | --- |
| Screw in | reversed path time + screw-in allowance (default **5 s**) |
| Grip, place and release | reversed path time + supply/grip allowance (**10 s**) + place approach allowance (**3 s**) + place feed allowance (**5 s**) |
| Simultaneous stage | maximum duration of its operations |
| Timed batch | sum of its stage durations |

For example, a 9-second removal path gives a 27-second nominal grip/place/release assembly step under the defaults. The operation phases split that into 10 seconds for supply/gripping, 17 seconds for inserting, and a 0-second release placeholder. These are configurable initial estimates, not measured cycle times. Screw-in allowances are not derived from thread pitch, spindle speed or torque. No new supply-to-product trajectory is generated or timed in this reversal view.

The existing graph completion/export helper uses the same inverse-action construction as this mode. Parallel and macro edges retain their operation and stage structure; raw disassembly actions and geometry certificates are kept only as source metadata. Analysis exports contain the assembly graph and its fastest route; source disassembly rejection data is separately named `source_disassembly_rejected_parallel_graph.json`.

## Quick examples

Start the geometric example:

```sh
uv run python cases/test_4/run_ui.py
```

Select **Assembly by reversal**, leave the bracket and mounting foot in the start, and include both arms in the goal. The graph provides sequential assembly routes inherited from the source graph; no new parallel assembly feasibility is claimed.

For a screw example, run `cases/test_3/run_ui.py`. Leave the bracket and the three vertical screws in the start, select all parts at the goal, and enable two-robot parallel analysis. The three horizontal screws appear as two state transitions: one screw, then two screws simultaneously (the reverse of the certified removal stages). Use a cell whose robots support H5 and screwing in; the example launcher already selects one.

The explorer expands collapsed screw batches into one edge per certified stage in both modes. Each edge operates on at most the configured number of robots; intermediate product states are visible and selectable. This does not search additional screw permutations. Edge durations are stage durations; the total path time is unchanged.

In assembly mode, **Rejected parallel attempts** shows failures recorded during source disassembly generation, explicitly labelled as such. They are rejected removal combinations, not failed assembly tests or valid assembly edges. Attempts screened out before `try_parallel_actions` is called are not part of this log.

## Lazy tool and wrist mesh screening

In **Assembly by reversal**, leave **Check shortest path: tool + wrist meshes** enabled and rebuild. The browser enables this option by default; API callers opt in with `check_tool_wrist: true` on `POST /api/generate`.

The explorer first builds the disassembly-derived candidate graph. It then finds the minimum nominal-time assembly sequence with Dijkstra and checks only its edges. A colliding edge is removed from this candidate graph and added to **Rejected parallel attempts**, tagged **Assembly tool/wrist** (including single-operation failures). Dijkstra runs again. Passed edge results are reused within this generation, keyed by the exact source state, result state and multiedge. Screening stops when every edge of the shortest sequence passes, no route remains, or required geometry is unavailable. Rebuilding clears that cache. The source disassembly graph and its separate diagnostics are unchanged.

Only the final screened sequence is offered under **Next steps** while this option is enabled. Other graph edges remain visible and explicitly marked `hardware_check: not_checked` in the analysis export. Status reports the number of tested/rejected edges and `passed`, `no_path`, or `unavailable`. No shortest-path export is emitted for `no_path` or `unavailable`; prior shortest-path exports in the same folder are removed. Rejections are also exported as `assembly_tool_wrist_rejections.json`, with the source disassembly failures in their existing separate file.

The nominal screen uses the existing screwdriver/gripper mesh URDFs and Comau wrist links 4–6, wrist adapter and coupling. Mesh scale and mounting transforms come from the URDFs. The screwdriver mesh profile currently covers H3/H4/H5/H6, PH1/PH2 and PZ1/PZ2; the gripper profile is `default_gripper`. Other tools report unavailable rather than substituting geometry. Use `git lfs pull` to materialize the meshes. No additional mesh binaries are duplicated in the code.

For this initial approximation:

- The seated TCP is the manipulated part's vertex mean. The TCP-to-tool-root vector is aligned to the outward removal direction with a deterministic fixed roll; wrist joints are held at their nominal zero posture. The gripper finger joint coordinates are fixed at −0.015 m. This is not a screw-head or grasp-pose solution. Programmatic operations can supply a `hardware_tcp_pose` 4×4 transform in product millimetres to override the nominal seated TCP pose.
- Tool and wrist translate rigidly along that axis. Insertion runs from a clearance offset to the seated pose; withdrawal runs back out. Parts move with their tools during insertion, then stay seated during withdrawal. Concurrent operations start together, using their nominal action times; completed hardware waits at its endpoint until the stage ends.
- At each sample, FCL checks hardware against every product part present in the resulting state, with inserted parts at their current offsets, and checks hardware from different operations against one another. Intentional tool contact with its own manipulated part is exempt. Wrist contact with that part is not exempt; no other product contacts are ignored. Internal contacts among one robot's tool/wrist components are excluded.
- Relative motion between samples is bounded by 2 mm. This is sampled triangle-mesh screening, not continuous collision detection; finer features can be missed. Exceeding the 10,000-sample budget reports unavailable, never a pass. Missing geometry or direction likewise produces no screened route.

A passed screen means only that this nominal straight-motion model passed these samples. It does not check the remaining robot arm, IK/reachability, changing wrist posture, inter-step transits, grip feasibility, fixtures absent from the product, or insertion forces. Full assembly feasibility remains `not_checked`; executable robot motion still goes through the existing plan functions and cell simulation.
