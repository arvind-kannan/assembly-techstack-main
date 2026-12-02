"""Assembly endpoints, process reversal and exploration through the explorer HTTP API."""

import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from product_explorer.server import create_app

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def assembly_client(tmp_path):
    case = tmp_path / "test_4"
    shutil.copytree(
        ROOT / "cases/test_4",
        case,
        ignore=shutil.ignore_patterns("test_4_data", "__pycache__"),
    )
    subprocess.run(
        [sys.executable, str(case / "run_ui.py"), "--prepare-only"],
        check=True,
        capture_output=True,
    )
    c = TestClient(create_app())
    assert c.post("/api/load", json={"folder": str(case / "model")}).status_code == 200
    assert (
        c.post(
            "/api/cell", json={"path": str(ROOT / "cases/transformer_cell_sim.json")}
        ).status_code
        == 200
    )
    return c


def generate(c, **options):
    r = c.post("/api/generate", json={"mode": "assembly", **options})
    assert r.status_code == 202, r.text
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        v = c.get("/api/state").json()
        if not v["job"]["running"]:
            break
        time.sleep(0.02)
    assert not v["job"]["running"]
    assert v["job"]["error"] is None, v["job"]["error"]
    return v


@pytest.mark.geom
def test_reversal_starts_with_selected_parts_and_adds_parts_via_assembly_processes(
    assembly_client,
):
    c = assembly_client
    start = ["bracket", "mounting_foot"]
    end = [*start, "arm_up", "arm_out"]
    v = generate(c, assembly_start_parts=start, assembly_end_parts=end, parallel=True)
    g = v["graph"]
    assert g["mode"] == "assembly" and set(v["parts_present"]) == set(start)
    assert g["assembly_feasibility"] == "not_checked" and g["shortest"]["error"] is None
    assert len(g["nodes"]) == 4
    assert all(
        e["process"] == "inserting" and e["inverse"] for e in g["edges"].values()
    )
    assert not any(e["parallel"] for e in g["edges"].values())
    for _ in range(2):
        e = v["next_steps"][0]
        ops = g["edges"][e]["assembly_operations"]
        assert [p["process"] for p in ops] == ["gripping", "inserting", "releasing"]
        v = c.post("/api/step", json={"edge": e}).json()
    assert set(v["parts_present"]) == set(end) and not v["next_steps"]
    assert set(c.post("/api/back").json()["parts_present"]) != set(end)
    assert set(c.post("/api/restart").json()["parts_present"]) == set(start)
    assert c.get("/api/rejection", params={"part": "arm_up"}).json()["available"]


@pytest.mark.geom
def test_partial_goal_omits_other_reference_parts_without_editing_the_loaded_model(
    assembly_client,
):
    c = assembly_client
    start = ["bracket", "mounting_foot"]
    end = [*start, "arm_up"]
    v = generate(c, assembly_start_parts=start, assembly_end_parts=end)
    assert len(v["product"]["parts"]) == 4 and len(v["graph"]["nodes"]) == 2
    assert all(
        "arm_out" not in n["parts_present"] for n in v["graph"]["nodes"].values()
    )
    v = c.post("/api/step", json={"edge": v["next_steps"][0]}).json()
    assert set(v["parts_present"]) == set(end)


@pytest.mark.geom
@pytest.mark.parametrize(
    "extra",
    [
        {"assembly_start_parts": ["bracket"]},
        {"assembly_end_parts": ["unknown"]},
        {
            "assembly_start_parts": ["bracket", "mounting_foot", "arm_out"],
            "assembly_end_parts": ["bracket", "mounting_foot"],
        },
        {"assembly_timing": {"screw_in_time": -1}},
    ],
)
def test_invalid_assembly_requests_leave_the_reference_model_intact(
    assembly_client, extra
):
    c = assembly_client
    r = c.post("/api/generate", json={"mode": "assembly", **extra})
    assert r.status_code == 400, r.text
    assert len(c.get("/api/state").json()["product"]["parts"]) == 4


@pytest.mark.geom
def test_assembly_screw_batch_uses_screwing_in_and_two_robot_stages(tmp_path):
    case = tmp_path / "test_3"
    shutil.copytree(
        ROOT / "cases/test_3",
        case,
        ignore=shutil.ignore_patterns("test_3_data", "__pycache__"),
    )
    subprocess.run(
        [sys.executable, str(case / "run_ui.py"), "--prepare-only"],
        check=True,
        capture_output=True,
    )
    c = TestClient(create_app())
    assert c.post("/api/load", json={"folder": str(case / "model")}).status_code == 200
    assert (
        c.post(
            "/api/cell", json={"path": str(ROOT / "cases/transformer_cell_sim.json")}
        ).status_code
        == 200
    )
    end = c.get("/api/state").json()["product"]["parts"]
    start = [n for n in end if not n.startswith("screw_horizontal")]
    v = generate(c, assembly_start_parts=start, assembly_end_parts=end, parallel=True)
    assert len(v["next_steps"]) == 1
    e = v["graph"]["edges"][v["next_steps"][0]]
    assert e["target_part"] == "screw_horizontal_3"
    assert e["process"] == "screwing_in"
    assert e["assembly_robot"]
    v = c.post("/api/step", json={"edge": v["next_steps"][0]}).json()
    assert len(set(end) - set(v["parts_present"])) == 2
    e = v["graph"]["edges"][v["next_steps"][0]]
    assert len(e["operations"]) == 2
    assert all(o["process"] == "screwing_in" for o in e["operations"])
    assert len({o["assembly_robot"] for o in e["operations"]}) == 2
    assert e["action_time"] == max(o["action_time"] for o in e["operations"])
    assert set(
        c.post("/api/step", json={"edge": v["next_steps"][0]}).json()["parts_present"]
    ) == set(end)


@pytest.mark.geom
@pytest.mark.parametrize("outcome", ["retry", "no_path", "unavailable"])
def test_lazy_hardware_validation_api_and_rejections(
    assembly_client, monkeypatch, tmp_path, outcome
):
    from motion_planning.tool_wrist_screen import GeometryUnavailable

    calls = []

    class Screen:
        def __init__(self, assembly):
            pass

        def __call__(self, source, target, attrs):
            calls.append((source, target))
            if outcome == "unavailable":
                raise GeometryUnavailable("test missing wrist mesh")
            if outcome == "no_path" or len(calls) == 1:
                return False, {
                    "reason": "tool_wrist_part_collision",
                    "body": "wrist:link6",
                    "obstacle": "bracket",
                }
            return True, {"reason": None}

    monkeypatch.setattr("product_explorer.session.LinearHardwareScreen", Screen)
    c = assembly_client
    v = generate(c, parallel=True, check_tool_wrist=True)
    report = v["graph"]["hardware_validation"]
    assert report["status"] == ("passed" if outcome == "retry" else outcome)
    if outcome == "unavailable":
        assert not calls[1:]
        assert not v["graph"]["shortest"]["edges"]
        assert not v["next_steps"]
    else:
        attempts = [
            a
            for a in v["graph"]["rejected_attempts"]
            if a["scope"] == "assembly_tool_wrist"
        ]
        assert attempts and attempts[0]["details"]["body"] == "wrist:link6"
        out = tmp_path / "analysis"
        response = c.post("/api/export-analysis", json={"out_dir": str(out)})
        assert response.status_code == 200, response.text
        assert (out / "assembly_tool_wrist_rejections.json").is_file()
        assert (out / "shortest_path.json").exists() == (outcome == "retry")
    if outcome == "retry":
        assert len(calls) == 3
        assert report["paths_tested"] == 2
        for _ in range(2):
            edge_id = v["next_steps"][0]
            assert v["graph"]["edges"][edge_id]["hardware_check"] == "passed"
            v = c.post("/api/step", json={"edge": edge_id}).json()
        assert set(v["parts_present"]) == set(v["product"]["parts"])
    else:
        assert not v["next_steps"]
