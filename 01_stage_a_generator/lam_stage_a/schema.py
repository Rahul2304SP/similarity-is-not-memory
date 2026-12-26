"""Data model for Stage A episodes.

Every object here serialises to plain JSON with a fixed, explicit field order
in to_dict, and reloads with from_dict. The file hash of episodes.jsonl is
computed from json.dumps(obj, sort_keys=True, separators=(",", ":"),
ensure_ascii=False), so sort_keys makes the actual key order in the dict
irrelevant to the hash. The fixed order below exists so that a human reading
to_dict output, or a diff of two episodes, sees fields in a stable, sensible
order.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Item:
    item_id: str
    position: int
    role: str
    text: str
    payload: dict

    def to_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "position": self.position,
            "role": self.role,
            "text": self.text,
            "payload": self.payload,
        }

    @staticmethod
    def from_dict(d: dict) -> "Item":
        return Item(
            item_id=d["item_id"],
            position=d["position"],
            role=d["role"],
            text=d["text"],
            payload=d["payload"],
        )


@dataclass
class Query:
    query_id: str
    dependency_type: str
    text: str
    payload: dict
    answer: list
    required_item_ids: list
    harmful_item_ids: list
    distractor_item_ids: list

    def to_dict(self) -> dict:
        return {
            "query_id": self.query_id,
            "dependency_type": self.dependency_type,
            "text": self.text,
            "payload": self.payload,
            "answer": self.answer,
            "required_item_ids": self.required_item_ids,
            "harmful_item_ids": self.harmful_item_ids,
            "distractor_item_ids": self.distractor_item_ids,
        }

    @staticmethod
    def from_dict(d: dict) -> "Query":
        return Query(
            query_id=d["query_id"],
            dependency_type=d["dependency_type"],
            text=d["text"],
            payload=d["payload"],
            answer=list(d["answer"]),
            required_item_ids=list(d["required_item_ids"]),
            harmful_item_ids=list(d["harmful_item_ids"]),
            distractor_item_ids=list(d["distractor_item_ids"]),
        )


@dataclass
class Episode:
    episode_id: str
    horizon: int
    density: int
    seed: int
    dependency_type: str
    items: list = field(default_factory=list)
    query: Query = None
    generator_version: str = ""
    # v1.2 amendment: filler_mix is a cell factor alongside horizon and
    # density, stored on the episode.
    filler_mix: str = ""
    # Not in the section 2 field table. Added because section 7 requires the
    # achieved overlap means to be recorded on the episode itself. As of the
    # v1.1 amendment these are reported covariates, not validity gates, so
    # they are always populated when the relevant item set is non empty
    # (overlap_distractor_mean is None only when the episode has no
    # distractors). overlap_filler_mean added by the v1.1 amendment.
    overlap_required_mean: float = None
    overlap_distractor_mean: float = None
    overlap_filler_mean: float = None
    # v1.2 amendment: the target and achieved counts of each filler and
    # noise kind, including any pool size overflow reallocation. Not a
    # validity gate, provenance for stats. See BUILD_REPORT.md, "v1.2
    # amendment", change 3.
    fill_plan: dict = None

    def to_dict(self) -> dict:
        return {
            "episode_id": self.episode_id,
            "horizon": self.horizon,
            "density": self.density,
            "seed": self.seed,
            "dependency_type": self.dependency_type,
            "filler_mix": self.filler_mix,
            "items": [it.to_dict() for it in self.items],
            "query": self.query.to_dict(),
            "generator_version": self.generator_version,
            "overlap_required_mean": self.overlap_required_mean,
            "overlap_distractor_mean": self.overlap_distractor_mean,
            "overlap_filler_mean": self.overlap_filler_mean,
            "fill_plan": self.fill_plan,
        }

    @staticmethod
    def from_dict(d: dict) -> "Episode":
        return Episode(
            episode_id=d["episode_id"],
            horizon=d["horizon"],
            density=d["density"],
            seed=d["seed"],
            dependency_type=d["dependency_type"],
            filler_mix=d.get("filler_mix", ""),
            items=[Item.from_dict(it) for it in d["items"]],
            query=Query.from_dict(d["query"]),
            generator_version=d["generator_version"],
            overlap_required_mean=d.get("overlap_required_mean"),
            overlap_distractor_mean=d.get("overlap_distractor_mean"),
            fill_plan=d.get("fill_plan"),
            overlap_filler_mean=d.get("overlap_filler_mean"),
        )
