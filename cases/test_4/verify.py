"""Verify test_4 against real planner actions and unchanged default geometry thresholds."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict

import fcl
import numpy as np
from run_ui import CASE, ROOT, prepare_contacts

for path in (ROOT, ROOT / "src", ROOT / "crc_diss_assembly_dataclasses" / "src"):
    sys.path.insert(0, str(path))
from diss_assembly_dataclasses.part import FCLTriMesh

from disassembly_pomdp.parallel_geometry import (
    ParallelGeometrySettings,
    _ray_distance,
    check_parallel_geometry,
)
from product_explorer.product_folder import load_product_folder
from product_explorer.session import _agent_for, _read_cell_file


def verify():
    model = prepare_contacts()
    _, assembly, base, targets = load_product_folder(model)
    agent = _agent_for(
        assembly,
        {"base_parts": base, "target_parts": targets},
        _read_cell_file(ROOT / "cases/transformer_cell_sim.json"),
    )
    with agent._deterministic():
        steps = agent.available_steps(agent.base_assembly)
    assert len(steps) == 2, [
        (a.get("target_part"), a.get("direction")) for _, a in steps
    ]
    attrs = [a for _, a in steps]
    settings = ParallelGeometrySettings()
    vertices = {n: np.asarray(p.mesh.vertices) for n, p in assembly.parts.items()}
    objects = {
        n: FCLTriMesh(
            v, np.asarray(assembly.parts[n].mesh.triangles, dtype=np.int32)
        ).make_object()
        for n, v in vertices.items()
    }
    distance = float(
        fcl.distance(
            objects["arm_up"],
            objects["arm_out"],
            fcl.DistanceRequest(),
            fcl.DistanceResult(),
        )
    )
    diagonal = float(
        np.linalg.norm(np.ptp(np.concatenate(list(vertices.values())), axis=0))
    )
    paths = {
        a["target_part"]: np.array(a["direction"])
        / np.linalg.norm(a["direction"])
        * (
            diagonal
            + np.linalg.norm(np.ptp(vertices[a["target_part"]], axis=0))
            + settings.step_size
        )
        for a in attrs
    }
    ray_distance = _ray_distance(
        vertices["arm_up"].mean(0),
        paths["arm_up"],
        vertices["arm_out"].mean(0),
        paths["arm_out"],
    )
    singles = {
        a["target_part"]: check_parallel_geometry(assembly, [a], settings)
        for a in attrs
    }
    accepted, diagnostics = check_parallel_geometry(assembly, attrs, settings)
    report = {
        "settings": asdict(settings),
        "initial_surface_gap_mm": distance,
        "centre_ray_gap_mm": ray_distance,
        "operations": attrs,
        "independent_removals": {
            n: {"accepted": ok, "diagnostics": d} for n, (ok, d) in singles.items()
        },
        "parallel_accepted": accepted,
        "parallel_diagnostics": diagnostics,
    }
    if "time" in diagnostics:
        report["collision_translations_mm"] = {
            a["target_part"]: (
                paths[a["target_part"]] * (diagnostics["time"] / a["action_time"])
            ).tolist()
            for a in attrs
        }
    assert distance > settings.min_separation, report
    assert ray_distance > settings.ray_clearance, report
    assert all(ok for ok, _ in singles.values()), report
    assert not accepted and diagnostics["reason"] == "moving_parts_collision", report
    assert agent._try_parallel_actions(assembly, steps) is None
    assert agent.last_parallel_check["reason"] == "moving_parts_collision"
    (CASE / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    verify()
