"""Shortest-path validation rejects exact edges and reuses accepted prefixes."""

import networkx as nx

from disassembly_pomdp.lazy_hardware_validation import validate_shortest_assembly
from motion_planning.tool_wrist_screen import GeometryUnavailable


def candidates():
    g = nx.MultiDiGraph(mode="assembly")
    root, middle, goal = ("base",), ("base", "a"), ("base", "a", "b")
    g.add_node(root, depth=0)
    g.add_node(middle, depth=1)
    g.add_node(goal, depth=2, is_goal=True)
    g.add_edge(root, middle, key="prefix", target_part="a", action_time=1)
    g.add_edge(middle, goal, key="bad", target_part="b", action_time=1)
    g.add_edge(middle, goal, key="good", target_part="b", action_time=3)
    return g, root, middle, goal


def test_retries_exact_multiedge_and_caches_shared_prefix():
    g, root, middle, goal = candidates()
    calls = []

    def check(u, v, attrs):
        calls.append((u, v, attrs["action_time"]))
        return attrs["action_time"] != 1 or u == root, {
            "reason": "tool_wrist_part_collision"
        }

    result = validate_shortest_assembly(g, check)
    report = result.graph["hardware_validation"]
    assert report["status"] == "passed"
    assert report["paths_tested"] == 2 and report["edges_tested"] == 3
    assert report["total_time"] == 4
    assert len(calls) == 3
    assert not result.has_edge(middle, goal, "bad")
    assert result.has_edge(middle, goal, "good")
    assert g.has_edge(middle, goal, "bad")
    rejected = result.graph["hardware_rejections"]
    assert rejected[0]["edge_key"] == "bad"
    assert rejected[0]["scope"] == "assembly_tool_wrist"


def test_exhaustion_retains_diagnostics_and_goal():
    g, root, middle, goal = candidates()
    result = validate_shortest_assembly(
        g, lambda *args: (False, {"reason": "collision"})
    )
    assert result.graph["hardware_validation"]["status"] == "no_path"
    assert len(result.graph["hardware_rejections"]) == 1
    assert goal in result
    assert result.has_edge(middle, goal, "good")  # off-path suffix was never checked


def test_missing_geometry_is_unavailable_not_a_rejected_edge():
    g, *_ = candidates()

    def check(*args):
        raise GeometryUnavailable("run git lfs pull")

    result = validate_shortest_assembly(g, check)
    assert result.graph["hardware_validation"]["status"] == "unavailable"
    assert "lfs" in result.graph["hardware_validation"]["error"]
    assert result.graph["hardware_rejections"] == []
    assert result.number_of_edges() == g.number_of_edges()


def test_only_shortest_path_is_checked_and_zero_edge_goal_passes():
    g, root, middle, goal = candidates()
    calls = []
    result = validate_shortest_assembly(
        g, lambda u, v, a: (calls.append(a["action_time"]) is None, {})
    )
    assert calls == [1, 1]
    assert result[middle][goal]["good"]["hardware_check"] == "not_checked"
    g = nx.MultiDiGraph()
    g.add_node(root, depth=0, is_goal=True)
    assert (
        validate_shortest_assembly(g, lambda *args: 1).graph["hardware_validation"][
            "status"
        ]
        == "passed"
    )
