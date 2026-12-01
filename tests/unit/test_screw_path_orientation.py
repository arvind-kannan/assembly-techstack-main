"""Screw extraction must face the free side, independent of PCA eigenvector sign."""

from types import SimpleNamespace

import numpy as np
import pytest

from motion_planning.removal_planning import _orient_screw_path


def fixture(axis, free=None):
    axis = np.asarray(axis, dtype=float)
    centre = np.array([4.0, 7.0, 9.0])
    vertices = np.array([centre - 10 * axis, centre + 10 * axis])
    part = SimpleNamespace(mesh=SimpleNamespace(vertices=vertices))
    assembly = SimpleNamespace(
        get_part_by_name=lambda _: part,
        get_part_dof=lambda _: [axis] if free is None else free,
    )
    path = centre + np.outer([110, 10, 35], -axis)
    operation = SimpleNamespace(
        data={"direction": -axis, "path": path, "path_duration": 7.0}
    )
    return assembly, operation, centre, axis


@pytest.mark.parametrize("axis", [[0, 1, 0], [1, 0, 0], [0, 0, -1]])
def test_opposing_straight_screw_path_is_reflected_toward_the_head(axis):
    assembly, operation, centre, axis = fixture(axis)
    original = operation.data["path"].copy()
    _orient_screw_path(assembly, "screw", operation)
    np.testing.assert_allclose(operation.data["direction"], axis)
    np.testing.assert_allclose(
        operation.data["path"], centre + np.outer([110, 10, 35], axis)
    )
    np.testing.assert_allclose(
        np.linalg.norm(np.diff(original, axis=0), axis=1),
        np.linalg.norm(np.diff(operation.data["path"], axis=0), axis=1),
    )
    assert operation.data["path_duration"] == 7.0
    np.testing.assert_array_equal(
        assembly.get_part_by_name("screw").mesh.vertices,
        [centre - 10 * axis, centre + 10 * axis],
    )


@pytest.mark.parametrize("free", [[], [[0, 1, 0], [0, -1, 0]], [[0, -1, 0]]])
def test_absent_ambiguous_or_already_aligned_free_direction_keeps_the_path(free):
    assembly, operation, _, _ = fixture([0, 1, 0], free)
    original = operation.data["path"].copy()
    _orient_screw_path(assembly, "screw", operation)
    np.testing.assert_array_equal(operation.data["path"], original)


def test_non_collinear_path_is_not_rewritten():
    assembly, operation, _, _ = fixture([0, 1, 0])
    operation.data["path"][1, 0] += 3
    original = operation.data["path"].copy()
    _orient_screw_path(assembly, "screw", operation)
    np.testing.assert_array_equal(operation.data["path"], original)


@pytest.mark.parametrize("vertices", [[], [[float("nan"), 0, 0]]])
def test_unusable_screw_mesh_does_not_change_the_path(vertices):
    assembly, operation, _, _ = fixture([0, 1, 0])
    assembly.get_part_by_name("screw").mesh.vertices = vertices
    original = operation.data["path"].copy()
    _orient_screw_path(assembly, "screw", operation)
    np.testing.assert_array_equal(operation.data["path"], original)
