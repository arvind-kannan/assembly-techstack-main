"""Real triangle-mesh collision tests with small deterministic hardware meshes."""

from types import SimpleNamespace

import numpy as np
import open3d as o3d
import pytest

from motion_planning.tool_wrist_screen import (
    GeometryUnavailable,
    LinearHardwareScreen,
    MeshBody,
    NominalHardware,
    _bodies,
    _urdf,
)


def box(center, size=2):
    mesh = o3d.geometry.TriangleMesh.create_box(size, size, size)
    mesh.translate(np.asarray(center) - size / 2)
    return mesh


def assembly(obstacle=(10, 0, 6)):
    return SimpleNamespace(
        parts={
            "base": SimpleNamespace(mesh=box(obstacle)),
            "part": SimpleNamespace(mesh=box((0, 0, 0))),
        }
    )


def provider(operation):
    bodies = []
    for kind, center in [("tool", (0, 0, 0)), ("wrist", (0, 0, 10))]:
        m = box(center)
        bodies.append(
            MeshBody(kind, kind, np.asarray(m.vertices), np.asarray(m.triangles))
        )
    return bodies, np.array([0.0, 0.0, 1.0])


def action():
    return {"target_part": "part", "direction": [0, 0, -1], "action_time": 5}


def test_tool_hits_obstacle_along_path_even_with_clear_endpoints():
    screen = LinearHardwareScreen(assembly((0, 0, 6)), provider, step_size=0.5)
    ok, detail = screen(("base",), ("base", "part"), action())
    assert not ok and detail["reason"] == "tool_wrist_part_collision"
    assert detail["obstacle"] == "base"
    assert detail["phase"] == "insertion"


def test_clear_path_allows_own_tool_contact_and_does_not_mutate_product():
    model = assembly()
    before = np.asarray(model.parts["part"].mesh.vertices).copy()
    screen = LinearHardwareScreen(model, provider)
    ok, detail = screen(("base",), ("base", "part"), action())
    assert ok and detail["samples"] > 2
    np.testing.assert_array_equal(before, np.asarray(model.parts["part"].mesh.vertices))
    # Cached FCL objects are reset before another edge check.
    assert screen(("base",), ("base", "part"), action())[0]


def test_wrist_contact_with_own_target_is_not_exempt():
    def wrist_at_target(operation):
        m = box((0, 0, 0), 3)
        return [
            MeshBody("wrist", "wrist", np.asarray(m.vertices), np.asarray(m.triangles))
        ], np.array([0.0, 0.0, 1.0])

    # Offset one surface through the target (triangle meshes detect surface contact).
    model = assembly()
    model.parts["part"].mesh.translate((0.8, 0, 0))
    screen = LinearHardwareScreen(model, wrist_at_target)
    op = action() | {"hardware_tcp_pose": np.eye(4).tolist()}
    assert not screen(("base",), ("base", "part"), op)[0]


def test_simultaneous_tools_collide_and_single_tools_pass():
    model = assembly((20, 0, 0))
    model.parts["other"] = SimpleNamespace(mesh=box((1, 0, 0)))

    def wrist_only(op):
        bodies, axis = provider(op)
        return [b for b in bodies if b.kind == "wrist"], axis

    screen = LinearHardwareScreen(model, wrist_only)
    attrs = {"operations": [action(), action() | {"target_part": "other"}]}
    ok, detail = screen(("base",), ("base", "part", "other"), attrs)
    assert not ok and detail["reason"] == "tool_wrist_pair_collision"


@pytest.mark.parametrize(
    "patch",
    [
        {"direction": [0, 0, 0]},
        {"direction": None},
        {"action_time": 0},
        {"hardware_tcp_pose": [[1]]},
    ],
)
def test_bad_operation_geometry_is_unavailable(patch):
    screen = LinearHardwareScreen(assembly(), provider)
    with pytest.raises(GeometryUnavailable):
        screen(("base",), ("base", "part"), action() | patch)


def test_sampling_limit_and_unknown_tool_are_unavailable():
    screen = LinearHardwareScreen(assembly(), provider, max_samples=2)
    with pytest.raises(GeometryUnavailable, match="sample limit"):
        screen(("base",), ("base", "part"), action())
    with pytest.raises(GeometryUnavailable, match="profile"):
        NominalHardware()({"tool": "unknown"})


def test_urdf_scale_origin_joint_and_tcp_transform(tmp_path):
    mesh = box((0, 0, 0))
    o3d.io.write_triangle_mesh(str(tmp_path / "body.ply"), mesh)
    path = tmp_path / "tool.urdf"
    path.write_text(
        """<robot name="test"><link name="base"/><link name="body"><collision><origin xyz="0 0 .002"/><geometry><mesh filename="body.ply" scale=".001 .001 .001"/></geometry></collision></link><link name="tcp"/><joint name="j" type="prismatic"><parent link="base"/><child link="body"/><origin xyz="0 0 .01"/><axis xyz="0 0 1"/><limit lower="0" upper=".03"/></joint><joint name="t" type="fixed"><parent link="body"/><child link="tcp"/><origin xyz="0 0 .02"/></joint></robot>"""
    )
    tree, poses = _urdf(path, {"j": 0.01})
    bodies = _bodies(path, tree, poses, np.linalg.inv(poses["tcp"]), "tool")
    np.testing.assert_allclose(bodies[0].vertices.mean(axis=0), [0, 0, -18])
    np.testing.assert_allclose(np.ptp(bodies[0].vertices, axis=0), [2, 2, 2])
    with pytest.raises(GeometryUnavailable, match="limits"):
        _urdf(path, {"j": 0.04})
    (tmp_path / "body.ply").write_text("version https://git-lfs.github.com/spec/v1\n")
    with pytest.raises(GeometryUnavailable, match="lfs"):
        _bodies(path, tree, poses, np.eye(4), "tool")


def test_nominal_provider_combines_urdf_tool_and_wrist_and_caches(monkeypatch):
    seen = []

    def load(path, tree, poses, reference, kind, links=None):
        seen.append((path.name, kind, links))
        m = box((0, 0, 10))
        return [MeshBody(kind, kind, np.asarray(m.vertices), np.asarray(m.triangles))]

    monkeypatch.setattr("motion_planning.tool_wrist_screen._bodies", load)
    nominal = NominalHardware()
    bodies, axis = nominal({"tool": "H5"})
    assert {b.kind for b in bodies} == {"tool", "wrist"}
    assert np.isclose(np.linalg.norm(axis), 1)
    assert nominal({"tool": "H5"})[0] is bodies
    assert len(seen) == 2
    nominal({"tool": "default_gripper"})
    assert seen[-1][2] >= {"link4", "link5", "link6"}
    assert len(seen) == 4
