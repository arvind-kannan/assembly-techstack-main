"""Validate only the cheapest candidate assembly path, then search again on failure."""

import copy

import networkx as nx

from disassembly_pomdp.shortest_path import shortest_path_graph
from motion_planning.tool_wrist_screen import GeometryUnavailable


def validate_shortest_assembly(graph, checker, progress=None):
    """Return a filtered copy with rejected edges retained as diagnostics.

    Positive results are cached on exact state/edge identities. Failed edges
    leave the candidate graph, never the source disassembly graph. Unavailable
    geometry halts screening without treating unchecked edges as collisions.
    """
    result = copy.deepcopy(graph)
    report = {
        "status": "searching",
        "paths_tested": 0,
        "edges_tested": 0,
        "accepted_edges": 0,
        "rejected_edges": 0,
        "model": "nominal_fixed_wrist_linear",
        "step_size_mm": 2.0,
    }
    result.graph["hardware_validation"] = report
    result.graph["hardware_rejections"] = []
    for *_, attrs in result.edges(data=True):
        attrs["hardware_check"] = "not_checked"
    while True:
        try:
            path = shortest_path_graph(result)
        except nx.NetworkXNoPath:
            report["status"] = "no_path"
            return result
        report["paths_tested"] += 1
        if progress:
            progress(dict(report))
        failed = False
        for source, target, key in path.edges(keys=True):
            attrs = result[source][target][key]
            if attrs["hardware_check"] == "passed":
                continue
            report["edges_tested"] += 1
            try:
                accepted, details = checker(source, target, attrs)
            except GeometryUnavailable as error:
                report.update(status="unavailable", error=str(error))
                return result
            if accepted:
                attrs.update(hardware_check="passed", hardware_diagnostics=details)
                report["accepted_edges"] += 1
            else:
                targets = attrs.get("target_parts") or [attrs["target_part"]]
                result.graph["hardware_rejections"].append(
                    {
                        "parts_present": list(source),
                        "result_parts": list(target),
                        "edge_key": key,
                        "target_parts": targets,
                        "reason": details["reason"],
                        "details": details,
                        "scope": "assembly_tool_wrist",
                        "action": copy.deepcopy(attrs),
                    }
                )
                result.remove_edge(source, target, key)
                report["rejected_edges"] += 1
                failed = True
                break
        if not failed:
            for u, v, k in path.edges(keys=True):
                result[u][v][k]["hardware_selected"] = True
            report["status"] = "passed"
            report["total_time"] = path.graph["total_action_time"]
            return result
