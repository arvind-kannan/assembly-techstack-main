"""The nine-part upload opens portably and supports a bounded parallel graph check."""

import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from product_explorer.server import create_app

CASE = Path(__file__).resolve().parents[2] / "cases" / "test_5"


@pytest.mark.geom
@pytest.mark.integration
def test_test_5_ui_loads_all_parts_and_generates_small_parallel_graph(tmp_path):
    case = tmp_path / "test_5"
    shutil.copytree(
        CASE, case, ignore=shutil.ignore_patterns("test_5_data", "__pycache__")
    )
    subprocess.run(
        [sys.executable, str(case / "run_ui.py"), "--prepare-only"],
        check=True,
        capture_output=True,
        text=True,
    )
    manifest = json.loads((case / "import_manifest.json").read_text())
    assert len(manifest["original_sha256"]) == 9
    for name, digest in manifest["original_sha256"].items():
        assert (
            hashlib.sha256((case / "source" / name).read_bytes()).hexdigest() == digest
        )

    for name in manifest["original_sha256"]:

        def vertices(path):
            return np.array(
                [
                    list(map(float, line.split()[1:4]))
                    for line in path.read_text().splitlines()
                    if line.startswith("v ")
                ]
            )

        source = vertices(case / "source" / name)
        prepared = vertices(case / "model" / "test_5" / name)
        np.testing.assert_allclose(
            prepared.min(axis=0), source.min(axis=0) * 10, atol=1e-7
        )
        np.testing.assert_allclose(
            prepared.max(axis=0), source.max(axis=0) * 10, atol=1e-7
        )

    client = TestClient(create_app())
    response = client.post("/api/load", json={"folder": str(case / "model")})
    assert response.status_code == 200, response.text
    view = response.json()
    names = {str(i) for i in range(9)}
    assert set(view["product"]["parts"]) == names
    assert view["setup"]["base_parts"] == ["3"]
    assert set(view["setup"]["target_parts"]) == names - {"3"}
    assert len(view["connections"]) == len(manifest["contact_pairs"])
    assert all(c["type"] == "geometric" for c in view["connections"])
    assert manifest["screw_identification"]["identified_screws"] == []
    assert client.get("/api/meshes").status_code == 200

    # Bound the smoke check to two targets; the checked-in setup still has 8.
    response = client.post(
        "/api/setup",
        json={"base_parts": sorted(names - {"6", "7"}), "target_parts": ["6", "7"]},
    )
    assert response.status_code == 200, response.text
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
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        view = client.get("/api/state").json()
        if not view["job"]["running"]:
            break
        time.sleep(0.05)
    assert not view["job"]["running"], "bounded graph check timed out"
    assert view["job"]["error"] is None
    graph = view["graph"]
    assert len(graph["nodes"]) <= 4
    # The supplied rigid geometry need not allow both targets to leave while
    # all other parts are fixed. Check a real transition, not an invented goal.
    assert any(len(n["parts_present"]) < 9 for n in graph["nodes"].values())
    assert graph["edges"]
    assert graph["n_robots"] == 2
