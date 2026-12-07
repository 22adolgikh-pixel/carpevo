"""Multi-expert triage, regional routing, and consensus engine for CARPETS.WIKI Studio.

Kept separate from `cps/rugs.py` per AGENTS.md codebase rules.
Ensures invited domain experts ONLY receive genuinely disputed or scientifically
valuable items (attribution conflicts, cross-regional DNA mutations, unnamed motif
clusters, plus a deterministic 2% blind audit of >=98% auto-accepted items).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

AUTO_ACCEPT_THRESHOLD = 0.98
BLIND_AUDIT_RATE = 0.02  # 2% deterministic audit of auto-accepted items
MIN_NOVEL_CLUSTER_SIZE = 8

ROUTINE_TECHNICAL_KINDS = frozenset(
    {"corners", "edge", "mesh", "simple_repeats", "frame_crop"}
)

EXPERT_CARD_TYPES = frozenset(
    {
        "disputed_attribution",
        "dna_mutation_candidate",
        "novel_motif_cluster",
        "blind_audit",
    }
)

DNA_VERDICTS = frozenset(
    {
        "evolution_lineage",      # Родственный мотив (эволюция / трансформация)
        "direct_borrowing",       # Прямое заимствование (торговля / миграция мастеров)
        "convergent_geometry",    # Случайное конвергентное сходство простой геометрии
        "unsure",                 # Не знаю / недостаточно данных
    }
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def hash_invite_token(raw_token: str) -> str:
    """Hash an expert invite token with SHA-256 so raw tokens are never stored on disk."""
    return hashlib.sha256(raw_token.strip().encode("utf-8")).hexdigest()


def is_blind_audit_sample(item_id: str, rate: float = BLIND_AUDIT_RATE) -> bool:
    """Deterministic hash-based sampling for blind quality audit of auto-accepted items."""
    if rate <= 0.0:
        return False
    digest = hashlib.sha1(f"audit:{item_id}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") / float(0xFFFFFFFF)
    return bucket < rate


@dataclass
class ExpertProfile:
    expert_id: str
    display_name: str
    regions: List[str]  # e.g. ["caucasus", "persia"] or ["all"]
    token_sha256: str = ""
    affiliation: str = ""
    weight: float = 1.0
    active: bool = True

    def matches_regions(self, item_regions: Sequence[str]) -> bool:
        if not self.active:
            return False
        if "all" in self.regions or not item_regions:
            return True
        my_set = {r.strip().lower() for r in self.regions}
        return any(r.strip().lower() in my_set for r in item_regions if r)


@dataclass
class TriageDecision:
    item_id: str
    route: str  # "auto_accept" | "expert_queue" | "operator_technical" | "vlm_batch_recheck"
    card_type: str  # one of EXPERT_CARD_TYPES or "none"
    controversy_score: float  # 0.0 .. 1.0 (higher = shown first to experts)
    target_regions: List[str]
    reason: str


def compute_controversy_score(
    top1_prob: float,
    top2_prob: float = 0.0,
    cross_region: bool = False,
    cluster_size: int = 0,
) -> float:
    """Rank how worthy an item is of a human expert's 5-second attention."""
    p1 = max(0.0, min(1.0, float(top1_prob)))
    p2 = max(0.0, min(p1, float(top2_prob)))
    margin = p1 - p2  # smaller margin between top-2 schools => higher controversy
    uncertainty = 1.0 - margin
    bonus = 0.15 if cross_region else 0.0
    if cluster_size >= MIN_NOVEL_CLUSTER_SIZE:
        bonus += min(0.20, 0.01 * cluster_size)
    return round(max(0.0, min(1.0, 0.75 * uncertainty + bonus)), 4)


def triage_item(
    *,
    item_id: str,
    task_kind: str,
    confidence: float,
    regions: Sequence[str],
    second_best_confidence: float = 0.0,
    cluster_size: int = 0,
    vlm_arbitrated: bool = True,
    audit_rate: float = BLIND_AUDIT_RATE,
) -> TriageDecision:
    """Decide whether an item is auto-accepted, routed to VLM Batch, or shown to domain experts."""
    clean_regions = [r.strip().lower() for r in regions if r and r.strip()] or ["caucasus"]

    # 1. Never bother invited art-history experts with technical geometry chores
    if task_kind in ROUTINE_TECHNICAL_KINDS:
        if confidence >= AUTO_ACCEPT_THRESHOLD:
            return TriageDecision(
                item_id=item_id,
                route="auto_accept",
                card_type="none",
                controversy_score=0.0,
                target_regions=clean_regions,
                reason=f"Technical task '{task_kind}' auto-accepted at confidence={confidence:.3f}",
            )
        return TriageDecision(
            item_id=item_id,
            route="operator_technical",
            card_type="none",
            controversy_score=round(1.0 - confidence, 4),
            target_regions=clean_regions,
            reason=f"Technical task '{task_kind}' kept in operator queue (excluded from expert feed)",
        )

    # 2. Novel unnamed motif cluster discovered across multiple real rugs
    if task_kind == "novel_motif_cluster":
        if cluster_size < MIN_NOVEL_CLUSTER_SIZE:
            return TriageDecision(
                item_id=item_id,
                route="operator_technical",
                card_type="none",
                controversy_score=0.1,
                target_regions=clean_regions,
                reason=f"Cluster size {cluster_size} < {MIN_NOVEL_CLUSTER_SIZE}; waiting for more examples",
            )
        score = compute_controversy_score(0.5, 0.4, cross_region=len(clean_regions) > 1, cluster_size=cluster_size)
        return TriageDecision(
            item_id=item_id,
            route="expert_queue",
            card_type="novel_motif_cluster",
            controversy_score=score,
            target_regions=clean_regions,
            reason=f"Unnamed motif cluster ({cluster_size} examples) ready for canonical naming",
        )

    # 3. Cross-regional Carpet DNA mutation candidate
    if task_kind == "dna_mutation_candidate":
        if not vlm_arbitrated and confidence < 0.85:
            return TriageDecision(
                item_id=item_id,
                route="vlm_batch_recheck",
                card_type="dna_mutation_candidate",
                controversy_score=0.5,
                target_regions=clean_regions,
                reason="Send candidate motif pair to Gemini Batch filter before expert review",
            )
        score = compute_controversy_score(confidence, second_best_confidence, cross_region=True)
        return TriageDecision(
            item_id=item_id,
            route="expert_queue",
            card_type="dna_mutation_candidate",
            controversy_score=score,
            target_regions=clean_regions,
            reason="Cross-regional motif lineage candidate for expert verification",
        )

    # 4. High-confidence attribution (>= 98%) -> Auto-accept + 2% deterministic blind audit
    if confidence >= AUTO_ACCEPT_THRESHOLD and (confidence - second_best_confidence) >= 0.25:
        if is_blind_audit_sample(item_id, rate=audit_rate):
            return TriageDecision(
                item_id=item_id,
                route="expert_queue",
                card_type="blind_audit",
                controversy_score=0.25,
                target_regions=clean_regions,
                reason=f"Blind quality audit ({int(audit_rate * 100)}%) of >=98% auto-accepted item",
            )
        return TriageDecision(
            item_id=item_id,
            route="auto_accept",
            card_type="none",
            controversy_score=0.0,
            target_regions=clean_regions,
            reason=f"Auto-accepted at confidence={confidence:.3f} (>= {AUTO_ACCEPT_THRESHOLD})",
        )

    # 5. Gray zone: escalate to cheap Gemini Batch first if only local/free model ran so far
    if not vlm_arbitrated and 0.45 <= confidence < AUTO_ACCEPT_THRESHOLD:
        return TriageDecision(
            item_id=item_id,
            route="vlm_batch_recheck",
            card_type="disputed_attribution",
            controversy_score=compute_controversy_score(confidence, second_best_confidence),
            target_regions=clean_regions,
            reason="Gray-zone confidence; queued for overnight Gemini Batch arbitration before human expert",
        )

    # 6. Genuinely disputed attribution after VLM arbitration -> route to regional experts
    score = compute_controversy_score(
        confidence,
        second_best_confidence,
        cross_region=len(clean_regions) > 1,
    )
    return TriageDecision(
        item_id=item_id,
        route="expert_queue",
        card_type="disputed_attribution",
        controversy_score=score,
        target_regions=clean_regions,
        reason=f"Disputed attribution (p1={confidence:.2f}, p2={second_best_confidence:.2f})",
    )


class ExpertRegistryStore:
    """File-backed store for expert profiles, queued cards, and non-destructive vote logs."""

    def __init__(self, store_path: Path) -> None:
        self.store_path = Path(store_path)
        self.experts: Dict[str, ExpertProfile] = {}
        self.cards: Dict[str, Dict[str, Any]] = {}
        self.votes: Dict[str, List[Dict[str, Any]]] = {}
        if self.store_path.exists():
            self.load()

    def load(self) -> None:
        raw = json.loads(self.store_path.read_text(encoding="utf-8"))
        self.experts = {
            eid: ExpertProfile(**edata) for eid, edata in (raw.get("experts") or {}).items()
        }
        self.cards = dict(raw.get("cards") or {})
        self.votes = {k: list(v) for k, v in (raw.get("votes") or {}).items()}

    def save(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "updated_at": _utc_now(),
            "experts": {eid: asdict(exp) for eid, exp in self.experts.items()},
            "cards": self.cards,
            "votes": self.votes,
        }
        tmp = self.store_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.store_path)

    def register_expert(
        self,
        *,
        expert_id: str,
        display_name: str,
        regions: Sequence[str],
        raw_token: str = "",
        affiliation: str = "",
        weight: float = 1.0,
    ) -> ExpertProfile:
        prof = ExpertProfile(
            expert_id=expert_id,
            display_name=display_name,
            regions=[r.strip().lower() for r in regions if r.strip()],
            token_sha256=hash_invite_token(raw_token) if raw_token else "",
            affiliation=affiliation,
            weight=weight,
        )
        self.experts[expert_id] = prof
        return prof

    def authenticate_token(self, raw_token: str) -> Optional[ExpertProfile]:
        if not raw_token:
            return None
        target = hash_invite_token(raw_token)
        for prof in self.experts.values():
            if prof.active and prof.token_sha256 and prof.token_sha256 == target:
                return prof
        return None

    def enqueue_card(self, decision: TriageDecision, payload: Dict[str, Any]) -> None:
        if decision.route != "expert_queue":
            return
        self.cards[decision.item_id] = {
            "item_id": decision.item_id,
            "card_type": decision.card_type,
            "controversy_score": decision.controversy_score,
            "target_regions": decision.target_regions,
            "reason": decision.reason,
            "payload": payload,
            "status": "pending",
            "created_at": _utc_now(),
        }

    def get_feed_for_expert(self, expert_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        prof = self.experts.get(expert_id)
        if prof is None or not prof.active:
            return []

        feed: List[Dict[str, Any]] = []
        for item_id, card in self.cards.items():
            if card.get("status") == "consensus_confirmed":
                continue
            if not prof.matches_regions(card.get("target_regions") or []):
                continue
            already_voted = any(
                v.get("expert_id") == expert_id for v in self.votes.get(item_id, [])
            )
            if already_voted:
                continue
            feed.append(card)

        feed.sort(key=lambda c: float(c.get("controversy_score", 0.0)), reverse=True)
        return feed[:limit]

    def record_vote(
        self,
        *,
        item_id: str,
        expert_id: str,
        choice: str,
        note: str = "",
    ) -> Dict[str, Any]:
        prof = self.experts.get(expert_id)
        if prof is None or not prof.active:
            raise ValueError(f"Unknown or inactive expert_id: {expert_id}")

        choice_clean = choice.strip()
        if not choice_clean:
            raise ValueError("Vote choice cannot be empty")

        existing = [
            v for v in self.votes.get(item_id, []) if v.get("expert_id") != expert_id
        ]
        existing.append(
            {
                "expert_id": expert_id,
                "display_name": prof.display_name,
                "choice": choice_clean,
                "weight": prof.weight,
                "note": note.strip(),
                "voted_at": _utc_now(),
            }
        )
        self.votes[item_id] = existing
        summary = compute_consensus(existing)
        if item_id in self.cards:
            self.cards[item_id]["status"] = summary["status"]
            self.cards[item_id]["consensus"] = summary
        return summary


def compute_consensus(votes: Sequence[Dict[str, Any]], min_votes: int = 2) -> Dict[str, Any]:
    """Aggregate independent expert votes without overwriting minority scholarly opinions."""
    meaningful = [v for v in votes if v.get("choice") not in ("", "unsure", "не знаю")]
    if not meaningful:
        return {"status": "pending", "winner": "", "agreement": 0.0, "total_votes": len(votes)}

    totals: Dict[str, float] = {}
    total_w = 0.0
    for v in meaningful:
        ch = str(v["choice"])
        w = float(v.get("weight", 1.0))
        totals[ch] = totals.get(ch, 0.0) + w
        total_w += w

    ranked: List[Tuple[str, float]] = sorted(totals.items(), key=lambda kv: kv[1], reverse=True)
    winner, win_w = ranked[0]
    agreement = round(win_w / total_w, 4) if total_w > 0 else 0.0

    if len(meaningful) < min_votes:
        status = "single_expert"
    elif agreement >= 0.80:
        status = "consensus_confirmed"
    else:
        status = "scientific_dispute"

    return {
        "status": status,
        "winner": winner if status != "scientific_dispute" else "",
        "leading_choice": winner,
        "agreement": agreement,
        "vote_breakdown": totals,
        "total_votes": len(votes),
    }
