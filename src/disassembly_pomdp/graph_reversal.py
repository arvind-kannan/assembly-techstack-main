"""Completing the sequence graph by reversal (ADR-0005): every removing step gets an inverse inserting
step, every unscrewing step an inverse screwing-in step, milling steps stay one-way.

Reversal does not check assembly feasibility (press fits, gravity, gripping at the supply); the cell
simulation reports such problems as infeasible operations.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass

import networkx as nx
from diss_assembly_dataclasses.process import Process

_INVERSE_PROCESS = {
    Process.GRIPPING: Process.INSERTING,
    Process.REMOVING: Process.INSERTING,
    Process.GRIPPING_AND_REMOVING: Process.INSERTING,
    Process.UNSCREWING: Process.SCREWING_IN,
}


@dataclass(frozen=True)
class AssemblyConstants:
    """Times added to the reversed path duration of an inverse step, in seconds.

    Placeholders until they are measured on the cell (#90); the defaults are guesses.
    """

    screw_in_time: float = 5.0
    supply_travel_time: float = 10.0
    insert_approach_time: float = 3.0
    insert_feed_time: float = 5.0


def complete_by_reversal(
    graph: nx.MultiDiGraph, constants: AssemblyConstants = AssemblyConstants()
) -> nx.MultiDiGraph:
    """A copy of `graph` with an inverse step (marked `inverse`) added for every reversible step."""
    complete = copy.deepcopy(graph)
    for u, v, attrs in graph.edges(data=True):
        inverse = inverse_action(attrs, constants)
        if inverse is not None:
            complete.add_edge(v, u, **inverse)
    return complete


def inverse_action(
    attrs: dict, constants: AssemblyConstants = AssemblyConstants()
) -> dict | None:
    """Reverse an atomic action, simultaneous stage, or ordered screw batch.

    This is symbolic process reversal, not a new assembly feasibility test.
    Atomic inserting actions carry grip/place/release phases using the existing
    Process values. Batch stages reverse order; operations within a stage remain simultaneous.
    """
    if attrs.get("inverse"):
        return None
    if attrs.get("stages"):
        stages = [inverse_action(s, constants) for s in reversed(attrs["stages"])]
        if any(s is None for s in stages):
            return None
        result = copy.deepcopy(attrs)
        result.update(
            stages=stages,
            operations=[o for s in stages for o in s.get("operations", [s])],
            action_time=sum(s["action_time"] for s in stages),
        )
    elif attrs.get("operations"):
        operations = [inverse_action(o, constants) for o in attrs["operations"]]
        if any(o is None for o in operations):
            return None
        result = copy.deepcopy(attrs)
        result.update(
            operations=operations, action_time=max(o["action_time"] for o in operations)
        )
    else:
        process = _INVERSE_PROCESS.get(attrs.get("process"))
        if process is None:
            return None
        result = copy.deepcopy(attrs)
        path_time = attrs.get("path_duration")
        base = float(attrs["action_time"] if path_time is None else path_time)
        if not math.isfinite(base) or base < 0:
            raise ValueError("Assembly reversal needs finite nonnegative action times")
        target, tool = attrs["target_part"], attrs.get("tool")
        if process is Process.SCREWING_IN:
            duration = base + constants.screw_in_time
            phases = [
                {
                    "process": process.value,
                    "target_part": target,
                    "tool": tool,
                    "action_time": duration,
                }
            ]
        else:
            result["supply_time"] = constants.supply_travel_time
            duration = (
                base
                + constants.supply_travel_time
                + constants.insert_approach_time
                + constants.insert_feed_time
            )
            phases = [
                {
                    "process": Process.GRIPPING.value,
                    "target_part": target,
                    "tool": tool,
                    "action_time": constants.supply_travel_time,
                },
                {
                    "process": Process.INSERTING.value,
                    "target_part": target,
                    "tool": tool,
                    "action_time": base
                    + constants.insert_approach_time
                    + constants.insert_feed_time,
                },
                {
                    "process": Process.RELEASING.value,
                    "target_part": target,
                    "tool": tool,
                    "action_time": 0.0,
                },
            ]
        result.update(
            process=process.value,
            capability="ScrewingIn"
            if process is Process.SCREWING_IN
            else "GrippingAndPlacing",
            action_time=duration,
            assembly_operations=phases,
            timing_basis="reversed_path_duration"
            if path_time is not None
            else "removal_action_estimate",
        )
        if attrs.get("direction") is not None:
            result["direction"] = [-float(x) for x in attrs["direction"]]
    result.update(
        inverse=True,
        source_action_time=float(attrs["action_time"]),
        assembly_feasibility="not_checked",
    )
    for key in (
        "geometry_check",
        "feasibility",
        "unlocked_parts",
        "batch_stop_reason",
        "certified_screw_parts",
        "cap_idx",
        "raw_action",
        "alternatives",
    ):
        if key in result:
            result["source_" + key] = result.pop(key)
    if result.get("operations"):
        result["target_parts"] = [o["target_part"] for o in result["operations"]]
    targets = result.get("target_parts", [result.get("target_part")])
    result["label"] = "Assemble " + " + ".join(str(t) for t in targets if t is not None)
    return result


def _assign_assembly_robots(attrs, robots):
    """Require one compatible robot per simultaneous operation, reused across timed stages."""
    if attrs.get("stages"):
        return all(_assign_assembly_robots(stage, robots) for stage in attrs["stages"])
    operations = attrs.get("operations", [attrs])
    matching = nx.Graph()
    for i, operation in enumerate(operations):
        needed = {Process(p["process"]) for p in operation["assembly_operations"]}
        eligible = [
            r
            for r in robots
            if operation.get("tool") in r.tools and needed <= set(r.capabilities)
        ]
        if not eligible:
            return False
        for robot in eligible:
            matching.add_edge(("op", i), ("robot", robot.id))
    left = [("op", i) for i in range(len(operations))]
    match = nx.algorithms.bipartite.maximum_matching(matching, top_nodes=left)
    if any(n not in match for n in left):
        return False
    for i, operation in enumerate(operations):
        operation["assembly_robot"] = match[("op", i)][1]
        for phase in operation["assembly_operations"]:
            phase["robot"] = operation["assembly_robot"]
    return True


def assembly_by_reversal(graph, start, goal, robots, constants=AssemblyConstants()):
    """Assembly-only graph between exact states, using reversible disassembly edges (ADR-0005)."""
    for value in asdict(constants).values():
        if not math.isfinite(value) or value < 0:
            raise ValueError(
                "Assembly timing allowances must be finite and nonnegative"
            )
    start, goal = tuple(sorted(start)), tuple(sorted(goal))
    if not set(start) <= set(goal):
        raise ValueError(
            "The starting assembly state must be a subset of the ending state"
        )
    reversed_graph = nx.MultiDiGraph(**copy.deepcopy(graph.graph))
    reversed_graph.add_nodes_from(
        (n, copy.deepcopy(d)) for n, d in graph.nodes(data=True)
    )
    unsupported = 0
    for u, v, attrs in graph.edges(data=True):
        inverse = inverse_action(attrs, constants)
        if inverse is None or not _assign_assembly_robots(inverse, robots):
            unsupported += 1
            continue
        reversed_graph.add_edge(v, u, **inverse)
    if (
        start not in reversed_graph
        or goal not in reversed_graph
        or not nx.has_path(reversed_graph, start, goal)
    ):
        raise ValueError(
            "No assembly route joins the selected states using reversible processes and the cell's assembly capabilities"
        )
    keep = (nx.descendants(reversed_graph, start) | {start}) & (
        nx.ancestors(reversed_graph, goal) | {goal}
    )
    result = reversed_graph.subgraph(keep).copy()
    for n, depth in nx.single_source_shortest_path_length(result, start).items():
        result.nodes[n].update(
            depth=depth,
            is_goal=n == goal,
            parts_present=list(n),
            parts_removed=sorted(set(goal) - set(n)),
            parts_added=sorted(set(n) - set(start)),
        )
    result.graph.update(
        mode="assembly",
        assembly_start_parts=list(start),
        assembly_end_parts=list(goal),
        assembly_feasibility="not_checked",
        assembly_constants=asdict(constants),
        unsupported_inverse_steps=unsupported,
    )
    return result


def expand_screw_stages(graph):
    """Expose certified macro stages without searching additional screw permutations.

    This is a disassembly graph transformation; reversal then naturally reverses
    the stage chain. Existing product states are shared rather than duplicated.
    """
    result = copy.deepcopy(graph)
    roots = [n for n, d in graph.nodes(data=True) if d.get("depth") == 0]
    for u, v, key, attrs in list(graph.edges(keys=True, data=True)):
        if not attrs.get("stages"):
            continue
        if len(attrs["stages"]) == 1:
            continue
        result.remove_edge(u, v, key)
        current = u
        for index, stage in enumerate(attrs["stages"]):
            stage = copy.deepcopy(stage)
            operations = stage.get("operations", [stage])
            targets = {o["target_part"] for o in operations}
            if len(operations) > graph.graph.get("n_robots", attrs.get("n_robots", 1)):
                raise ValueError("A screw stage exceeds the available robot count")
            successor = tuple(sorted(set(current) - targets))
            if successor not in result:
                result.add_node(successor, parts_present=list(successor), is_goal=False)
            stage.update(batch_stage=index + 1, batch_stages=len(attrs["stages"]))
            if index == len(attrs["stages"]) - 1:
                for name in ("unlocked_parts", "batch_stop_reason"):
                    if name in attrs:
                        stage[name] = copy.deepcopy(attrs[name])
            # Different macros can share a certified prefix or suffix.
            if not any(
                d == stage
                for d in result.get_edge_data(current, successor, default={}).values()
            ):
                result.add_edge(current, successor, **stage)
            current = successor
        if current != v:
            raise ValueError("Screw stages do not reproduce the macro's final state")
    if roots:
        for n, depth in nx.single_source_shortest_path_length(result, roots[0]).items():
            result.nodes[n]["depth"] = depth
    return result
