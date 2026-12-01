"""Assembly reversal preserves process semantics, stage order, costs and robot eligibility."""

import copy

import networkx as nx
import pytest
from diss_assembly_dataclasses.process import Process
from diss_assembly_dataclasses.resource import Robot

from disassembly_pomdp.graph_reversal import (
    AssemblyConstants,
    assembly_by_reversal,
    inverse_action,
)


def robot(name="r1", tool="gripper", processes=None):
    return Robot(
        name,
        1,
        tools=(tool,),
        capabilities=tuple(
            processes
            or (
                Process.GRIPPING,
                Process.INSERTING,
                Process.RELEASING,
                Process.SCREWING_IN,
            )
        ),
    )


def action(
    name="part", process="gripping_and_removing", tool="gripper", time=25, path=6
):
    return {
        "process": process,
        "target_part": name,
        "tool": tool,
        "action_time": time,
        "path_duration": path,
        "direction": [0, 0, 1],
    }


def graph(attrs=None):
    g = nx.MultiDiGraph()
    g.add_node(("base", "part"), depth=0)
    g.add_node(("base",), depth=1, is_goal=True)
    g.add_edge(("base", "part"), ("base",), **(attrs or action()))
    return g


def test_placing_uses_assembly_processes_and_path_time_not_disposal_time():
    source = action()
    saved = copy.deepcopy(source)
    a = inverse_action(source)
    assert a["process"] == "inserting" and a["direction"] == [0, 0, -1]
    assert [p["process"] for p in a["assembly_operations"]] == [
        "gripping",
        "inserting",
        "releasing",
    ]
    assert a["action_time"] == 6 + 10 + 3 + 5
    assert sum(p["action_time"] for p in a["assembly_operations"]) == a["action_time"]
    assert (
        a["source_action_time"] == 25 and a["timing_basis"] == "reversed_path_duration"
    )
    assert source == saved


def test_screws_are_driven_in_with_matching_tool_and_no_gripper_step():
    a = inverse_action(action(process="unscrewing", tool="H5"))
    assert a["process"] == "screwing_in" and a["tool"] == "H5"
    assert a["action_time"] == 11
    assert [p["process"] for p in a["assembly_operations"]] == ["screwing_in"]


def test_old_graphs_use_an_explicit_action_estimate_fallback():
    source = action()
    source.pop("path_duration")
    a = inverse_action(source)
    assert a["action_time"] == 43 and a["timing_basis"] == "removal_action_estimate"


def test_parallel_batch_reverses_stage_order_and_uses_max_then_sum():
    a, b, c = [
        action(n, "unscrewing", "H5", time=t, path=t)
        for n, t in [("A", 2), ("B", 4), ("C", 7)]
    ]
    source = {
        "parallel": True,
        "screw_macro": True,
        "n_stages": 2,
        "target_parts": ["A", "B", "C"],
        "action_time": 11,
        "stages": [
            {
                "parallel": True,
                "operations": [a, b],
                "action_time": 4,
                "target_parts": ["A", "B"],
            },
            c,
        ],
    }
    result = inverse_action(source)
    assert result["stages"][0]["target_part"] == "C"
    assert [o["target_part"] for o in result["stages"][1]["operations"]] == ["A", "B"]
    assert result["action_time"] == 12 + max(7, 9)


def test_exact_endpoints_and_robot_processes_are_preserved():
    source = graph()
    result = assembly_by_reversal(source, ["base"], ["base", "part"], [robot()])
    assert (
        result.nodes[("base",)]["depth"] == 0
        and result.nodes[("base", "part")]["is_goal"]
    )
    a = next(iter(result.edges(data=True)))[2]
    assert a["assembly_robot"] == "r1"
    assert all(p["robot"] == "r1" for p in a["assembly_operations"])
    assert all(a["inverse"] for _, _, a in result.edges(data=True))
    assert all(not a.get("inverse") for _, _, a in source.edges(data=True))


def test_missing_assembly_capabilities_and_destructive_steps_have_no_reverse_route():
    with pytest.raises(ValueError, match="No assembly route"):
        assembly_by_reversal(
            graph(),
            ["base"],
            ["base", "part"],
            [robot(processes=[Process.GRIPPING_AND_REMOVING])],
        )
    with pytest.raises(ValueError, match="No assembly route"):
        assembly_by_reversal(
            graph(action(process="milling")), ["base"], ["base", "part"], [robot()]
        )


def test_parallel_stage_needs_distinct_compatible_robots():
    g = nx.MultiDiGraph()
    end = ("A", "B", "base")
    start = ("base",)
    g.add_edge(
        end,
        start,
        parallel=True,
        target_parts=["A", "B"],
        action_time=6,
        operations=[action("A"), action("B")],
    )
    with pytest.raises(ValueError):
        assembly_by_reversal(g, start, end, [robot()])
    r = assembly_by_reversal(g, start, end, [robot("r1"), robot("r2")])
    a = next(iter(r.edges(data=True)))[2]
    assert len({o["assembly_robot"] for o in a["operations"]}) == 2


@pytest.mark.parametrize(
    "constants",
    [
        AssemblyConstants(screw_in_time=-1),
        AssemblyConstants(insert_feed_time=float("nan")),
    ],
)
def test_bad_timing_allowances_are_refused(constants):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        assembly_by_reversal(graph(), ["base"], ["base", "part"], [robot()], constants)


def test_identity_state_has_zero_steps():
    g = nx.MultiDiGraph()
    g.add_node(("base",), depth=0)
    r = assembly_by_reversal(g, ["base"], ["base"], [robot()])
    assert r.number_of_edges() == 0 and r.nodes[("base",)]["is_goal"]


def test_jumping_to_a_goal_uses_the_same_minimum_time_route_as_the_view():
    from types import SimpleNamespace

    from product_explorer.session import _path_to

    g = nx.MultiDiGraph()
    g.add_edge("a", "c", key=0, action_time=20)
    g.add_edge("a", "b", key=0, action_time=1)
    g.add_edge("b", "c", key=0, action_time=9)
    g.add_edge("b", "c", key=1, action_time=1)
    state = SimpleNamespace(
        graph=g,
        root="s0",
        nodes={"s0": "a", "s1": "b", "s2": "c"},
        edges={
            "slow": ("a", "c", 0),
            "first": ("a", "b", 0),
            "wrong": ("b", "c", 0),
            "last": ("b", "c", 1),
        },
    )
    assert _path_to(state, "s2") == ["first", "last"]


def test_assembly_analysis_export_keeps_source_rejections_separate_and_labels_assembly(
    tmp_path,
):
    from types import SimpleNamespace

    import matplotlib.pyplot as plt

    from disassembly_pomdp.shortest_path import plot_shortest_path
    from product_explorer.graph_analysis import export_analysis

    source = graph()
    source.graph["parallel"] = True
    result = assembly_by_reversal(source, ["base"], ["base", "part"], [robot()])
    report = SimpleNamespace(rejected_parallel_graph=nx.MultiDiGraph())
    export_analysis(result, report, tmp_path)
    assert (tmp_path / "source_disassembly_rejected_parallel_graph.json").is_file()
    assert (tmp_path / "shortest_path.json").is_file()
    figure = plot_shortest_path(result)
    texts = " ".join(t.get_text() for a in figure.axes for t in a.texts)
    assert "Grip/place part" in texts and "Remove part" not in texts
    assert "assembly" in figure.axes[0].get_title()
    plt.close(figure)
    from disassembly_pomdp.graph_extraction import plot_parallel_graph

    figure = plot_parallel_graph(result)
    texts = " ".join(t.get_text() for a in figure.axes for t in a.texts)
    assert "Remove part" not in texts
    assert "assembly motion not checked" in figure.axes[0].get_title()
    plt.close(figure)


def test_assembly_diagnostics_keep_source_disassembly_rejections():
    from types import SimpleNamespace

    from product_explorer.graph_analysis import analysis_view

    g = graph()
    g.graph["mode"] = "assembly"
    diagnostic = nx.MultiDiGraph()
    state = ("base", "part")
    diagnostic.add_node(state, parts_present=list(state))
    diagnostic.add_edge(
        state, "failed", target_parts=["part"], reason="moving_parts_collision"
    )
    view = analysis_view(
        g,
        SimpleNamespace(rejected_parallel_graph=diagnostic),
        {state: "s1"},
        {"e1": next(iter(g.edges(keys=True)))},
    )
    assert view["rejection_scope"] == "source_disassembly"
    assert view["rejected_attempts"][0]["reason"] == "moving_parts_collision"
    assert view["rejected_attempts"][0]["source"] == "s1"


def test_stage_expansion_preserves_cost_and_robot_limit_without_new_branches():
    from disassembly_pomdp.graph_reversal import expand_screw_stages

    g = nx.MultiDiGraph(n_robots=2)
    start, end = ("A", "B", "C", "base"), ("base",)
    g.add_node(start, depth=0)
    g.add_node(end, depth=1, is_goal=True)
    first = {"operations": [action("A"), action("B")], "action_time": 25}
    last = action("C")
    g.add_edge(start, end, stages=[first, last], action_time=50)
    expanded = expand_screw_stages(g)
    assert len(expanded) == 3 and expanded.number_of_edges() == 2
    assert expanded.nodes[("C", "base")]["depth"] == 1
    assert expanded.nodes[end]["depth"] == 2
    assert expanded.nodes[end]["is_goal"]
    assert sum(d["action_time"] for *_, d in expanded.edges(data=True)) == 50
    assert g.number_of_edges() == 1
    g.graph["n_robots"] = 1
    with pytest.raises(ValueError, match="robot count"):
        expand_screw_stages(g)
    g.graph["n_robots"] = 2
    g.edges[start, end, 0]["stages"] = [last, last]
    with pytest.raises(ValueError, match="final state"):
        expand_screw_stages(g)
