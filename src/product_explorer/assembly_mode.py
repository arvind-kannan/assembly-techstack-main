"""Assembly endpoint selection for the explorer; reversal itself belongs to Sequence graph."""

import copy


def disassembly_seed(assembly, base_parts, start_parts, end_parts):
    start, end = set(start_parts), set(end_parts)
    names = set(assembly.parts)
    unknown = (start | end) - names
    if unknown:
        raise ValueError(f"Unknown assembly parts: {', '.join(sorted(unknown))}")
    if not end:
        raise ValueError("The ending assembly state must contain at least one part")
    if not start <= end:
        raise ValueError("Every starting part must also be present in the ending state")
    if not set(base_parts) <= start:
        raise ValueError(
            "All fixed base parts must be present in the starting assembly state"
        )
    seed = copy.deepcopy(assembly)
    for name in names - end:
        seed.remove_part(seed.parts[name])
    return seed, {"base_parts": sorted(start), "target_parts": sorted(end - start)}
