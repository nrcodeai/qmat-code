"""Multi-objective Pareto dominance ranker with CMOS contamination filter."""
from dataclasses import dataclass
from typing import Iterable, List, Sequence

CMOS_FEOL_BANNED = frozenset({"Au", "Ag", "Pt", "Na", "K", "Cu", "Li"})


@dataclass(frozen=True)
class Candidate:
    material_id: str
    elements: Sequence[str]
    objectives_to_minimize: Sequence[float]
    epistemic_tag: str = "COMP"


def is_cmos_allowed(elements: Iterable[str]) -> bool:
    return not any(el in CMOS_FEOL_BANNED for el in elements)


def pareto_non_dominated(candidates: Sequence[Candidate], enforce_cmos: bool = True) -> List[Candidate]:
    """O(M * N^2) non-dominated Pareto subset minimizing all objectives."""
    pool = [c for c in candidates if (not enforce_cmos or is_cmos_allowed(c.elements))]
    front: List[Candidate] = []
    for i, a in enumerate(pool):
        dominated = False
        for j, b in enumerate(pool):
            if i == j:
                continue
            if all(bv <= av for bv, av in zip(b.objectives_to_minimize, a.objectives_to_minimize)) and any(
                bv < av for bv, av in zip(b.objectives_to_minimize, a.objectives_to_minimize)
            ):
                dominated = True
                break
        if not dominated:
            front.append(a)
    return front
