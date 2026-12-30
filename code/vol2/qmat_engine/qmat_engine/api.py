"""Typed FastAPI service layer for the Q-MAT Discovery Engine MVP."""
from typing import List, Sequence
from fastapi import FastAPI
from pydantic import BaseModel, Field

from .hashing import compute_dft_cache_key
from .ranker import Candidate, pareto_non_dominated

app = FastAPI(title="Q-MAT Discovery Engine MVP", version="0.1.0")


class CandidateIn(BaseModel):
    material_id: str
    elements: List[str]
    objectives_to_minimize: List[float]
    epistemic_tag: str = Field(default="COMP")


class RankRequest(BaseModel):
    candidates: List[CandidateIn]
    enforce_cmos: bool = True


class JobSubmitRequest(BaseModel):
    structure_canonical: dict
    input_deck_text: str
    pseudopotential_sha256: str


@app.get("/health")
def health():
    return {"status": "ok", "version": "0.1.0", "mode": "local_mvp"}


@app.post("/rank")
def rank_candidates(req: RankRequest):
    objs = [
        Candidate(c.material_id, c.elements, c.objectives_to_minimize, c.epistemic_tag)
        for c in req.candidates
    ]
    front = pareto_non_dominated(objs, enforce_cmos=req.enforce_cmos)
    return {
        "input_count": len(req.candidates),
        "pareto_count": len(front),
        "pareto_front": [
            {
                "material_id": c.material_id,
                "elements": list(c.elements),
                "objectives": list(c.objectives_to_minimize),
                "epistemic_tag": c.epistemic_tag,
            }
            for c in front
        ],
    }


@app.post("/submit-job")
def submit_job(req: JobSubmitRequest):
    key = compute_dft_cache_key(
        req.structure_canonical, req.input_deck_text, req.pseudopotential_sha256
    )
    return {"cache_key_sha256": key, "status": "queued_or_cached_mvp", "tag": "COMP"}
