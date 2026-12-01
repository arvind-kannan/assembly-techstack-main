"""Centre rays miss while real asymmetric meshes collide during parallel removal."""

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from product_explorer.server import create_app

ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / "cases" / "test_4"
CELL = ROOT / "cases" / "transformer_cell_sim.json"


@pytest.mark.geom
@pytest.mark.integration
def test_asymmetric_parts_pass_rays_but_fail_moving_mesh_check(tmp_path):
    subprocess.run(
        [sys.executable, str(CASE / "verify.py")],
        check=True,
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    proof = json.loads((CASE / "verification.json").read_text())
    assert proof["settings"]["min_separation"] == 50
    assert proof["settings"]["ray_clearance"] == 1
    assert proof["initial_surface_gap_mm"] > 50
    assert proof["centre_ray_gap_mm"] > 1
    assert all(v["accepted"] for v in proof["independent_removals"].values())
    assert proof["parallel_diagnostics"]["reason"] == "moving_parts_collision"
    assert proof["parallel_diagnostics"]["time"] > 0
    assert not proof["parallel_accepted"]

    case = tmp_path / "test_4"
    shutil.copytree(
        CASE, case, ignore=shutil.ignore_patterns("test_4_data", "__pycache__")
    )
    subprocess.run(
        [sys.executable, str(case / "run_ui.py"), "--prepare-only"],
        check=True,
        capture_output=True,
        text=True,
    )
    client = TestClient(create_app())
    response = client.post("/api/load", json={"folder": str(case / "model")})
    assert response.status_code == 200, response.text
    assert set(response.json()["product"]["parts"]) == {
        "bracket",
        "mounting_foot",
        "arm_up",
        "arm_out",
    }
    assert sorted(c["type"] for c in response.json()["connections"]) == [
        "fixed",
        "geometric",
        "geometric",
    ]
    assert client.post("/api/cell", json={"path": str(CELL)}).status_code == 200
    response = client.post(
        "/api/generate",
        json={
            "parallel": True,
            "n_robots": 2,
            "min_separation": 50,
            "extraction_depth": "full_teardown",
        },
    )
    assert response.status_code == 202, response.text
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        view = client.get("/api/state").json()
        if not view["job"]["running"]:
            break
        time.sleep(0.05)
    assert not view["job"]["running"]
    assert view["job"]["error"] is None
    graph = view["graph"]
    assert len(graph["nodes"]) == 4
    assert any(
        n["is_goal"] and n["parts_present"] == ["bracket", "mounting_foot"]
        for n in graph["nodes"].values()
    )
    assert not any(e.get("parallel") for e in graph["edges"].values())
    rejected = client.app.state.session._graph.agent.rejected_parallel_graph
    assert any(
        e["reason"] == "moving_parts_collision" for _, _, e in rejected.edges(data=True)
    )
