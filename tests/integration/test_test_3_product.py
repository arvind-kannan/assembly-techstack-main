"""The CAD bracket has explicit fasteners and real unscrewing steps on both faces."""

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from diss_assembly_dataclasses.connection import Screw_Connection
from fastapi.testclient import TestClient

from product_explorer.product_folder import load_product_folder
from product_explorer.server import create_app
from product_explorer.session import _agent_for, _read_cell_file

ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / "cases" / "test_3"
CELL = ROOT / "cases" / "transformer_cell_sim.json"


@pytest.mark.geom
@pytest.mark.integration
def test_bracket_cad_loads_and_unscrews_all_six_targets(tmp_path):
    case = tmp_path / "test_3"
    shutil.copytree(
        CASE, case, ignore=shutil.ignore_patterns("test_3_data", "__pycache__")
    )
    subprocess.run(
        [sys.executable, str(case / "run_ui.py"), "--prepare-only"],
        check=True,
        capture_output=True,
        text=True,
    )
    dimensions = json.loads((case / "dimensions.json").read_text())
    _, assembly, base, targets = load_product_folder(case / "model")
    screws = [c for c in assembly.connections if isinstance(c, Screw_Connection)]
    assert len(assembly.parts) == 7 and base == ["bracket"] and len(screws) == 6
    assert {c.part_name1 for c in screws} == set(targets)
    assert all(c.part_name2 == "bracket" and c.screw_head == "H5" for c in screws)
    for name, p in assembly.parts.items():
        vertices = np.asarray(p.mesh.vertices)
        expected = dimensions["step_readback"][name]["bounds_mm"]
        np.testing.assert_allclose(
            np.r_[vertices.min(0), vertices.max(0)], expected, atol=0.01
        )

    agent = _agent_for(
        assembly, {"base_parts": base, "target_parts": targets}, _read_cell_file(CELL)
    )
    with agent._deterministic():
        steps = agent.available_steps(agent.base_assembly)
    assert len(steps) == 6
    for _, edge in steps:
        assert edge["capability"] == "ScrewingCapability"
        np.testing.assert_allclose(
            edge["direction"],
            dimensions["sites"][edge["target_part"]]["removal_axis"],
            atol=1e-6,
        )

    client = TestClient(create_app())
    assert (
        client.post("/api/load", json={"folder": str(case / "model")}).status_code
        == 200
    )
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
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        view = client.get("/api/state").json()
        if not view["job"]["running"]:
            break
        time.sleep(0.05)
    assert not view["job"]["running"], "full bracket graph timed out"
    assert view["job"]["error"] is None
    graph = view["graph"]
    assert any(
        n["is_goal"] and n["parts_present"] == ["bracket"]
        for n in graph["nodes"].values()
    )
    assert any(e.get("parallel") for e in graph["edges"].values())
    assert any(
        e.get("screw_macro") and e.get("n_stages") == 2 for e in graph["edges"].values()
    )
