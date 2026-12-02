"""Unit tests for Eurasian region packs, multi-expert triage, and Carpet DNA mutation graph.

Run directly: python3 cps/tests/test_dna_and_triage.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cps.dna_graph import MotifNode, build_cross_regional_dna_edges, trace_motif_lineage
from cps.expert_triage import ExpertRegistryStore, triage_item
from cps.tools.crawler.curator import normalize_school
from cps.tools.crawler.harvester import REGION_PACKS, build_region_queries
from cps.tools.crawler.run_daily import parse_args as parse_daily_args


def test_eurasian_regions_and_cli() -> None:
    all_pack = build_region_queries(["all"])
    assert len(REGION_PACKS) == 6
    assert any("Safavid carpets" == cat for _, cat in all_pack["wikimedia"])
    assert any("Khotan carpet" == q for _, q in all_pack["vam"])
    assert any("Ningxia" == q for _, q in all_pack["auction"])

    assert normalize_school("Isfahan", "") == ("isfahan", "persian")
    assert normalize_school("Ушак", "") == ("ushak", "anatolian")
    assert normalize_school("Хотан", "") == ("khotan", "khotan")
    assert normalize_school("Karabakh", "") == ("karabakh", "karabakh")

    args = parse_daily_args(["--provider", "openrouter", "--regions", "persia,china", "--limit", "15"])
    assert args.provider == "openrouter"
    assert args.regions == "persia,china"
    assert args.limit == 15


def test_expert_triage_and_consensus() -> None:
    # 1. Technical chores never enter expert queue
    d_tech = triage_item(
        item_id="rug_001",
        task_kind="corners",
        confidence=0.62,
        regions=["caucasus"],
    )
    assert d_tech.route == "operator_technical"

    # 2. >=98% confidence auto-accepts (when audit_rate=0)
    d_auto = triage_item(
        item_id="rug_002",
        task_kind="attribution",
        confidence=0.99,
        second_best_confidence=0.01,
        regions=["persia"],
        audit_rate=0.0,
    )
    assert d_auto.route == "auto_accept"

    # 3. Gray-zone before VLM arbitration goes to overnight Gemini Batch first
    d_batch = triage_item(
        item_id="rug_003",
        task_kind="attribution",
        confidence=0.72,
        second_best_confidence=0.25,
        regions=["anatolia"],
        vlm_arbitrated=False,
    )
    assert d_batch.route == "vlm_batch_recheck"

    # 4. Disputed borderland rug routes to matching regional experts & tracks consensus/disputes
    d_disp = triage_item(
        item_id="rug_004",
        task_kind="attribution",
        confidence=0.54,
        second_best_confidence=0.43,
        regions=["caucasus", "persia"],
        vlm_arbitrated=True,
    )
    assert d_disp.route == "expert_queue"
    assert d_disp.card_type == "disputed_attribution"

    with tempfile.TemporaryDirectory() as tmp:
        store = ExpertRegistryStore(Path(tmp) / "experts.json")
        store.register_expert(
            expert_id="exp_ir",
            display_name="Dr. Tabrizi",
            regions=["persia"],
            raw_token="secret-ir-token",
        )
        store.register_expert(
            expert_id="exp_az",
            display_name="Dr. Aliyev",
            regions=["caucasus"],
            raw_token="secret-az-token",
        )
        store.register_expert(
            expert_id="exp_cn",
            display_name="Dr. Wang",
            regions=["china"],
            raw_token="secret-cn-token",
        )

        assert store.authenticate_token("secret-ir-token") is not None
        assert store.authenticate_token("wrong-token") is None

        store.enqueue_card(d_disp, {"title": "Northwest Border Dragon Rug"})
        assert len(store.get_feed_for_expert("exp_ir")) == 1
        assert len(store.get_feed_for_expert("exp_az")) == 1
        assert len(store.get_feed_for_expert("exp_cn")) == 0  # China expert not spammed!

        # Disagreeing votes -> scientific_dispute (both preserved!)
        s1 = store.record_vote(item_id="rug_004", expert_id="exp_ir", choice="kurdish", note="Weft structure")
        assert s1["status"] == "single_expert"
        s2 = store.record_vote(item_id="rug_004", expert_id="exp_az", choice="karabakh", note="Sunburst border")
        assert s2["status"] == "scientific_dispute"
        assert len(store.votes["rug_004"]) == 2

        # Agreeing vote update -> consensus_confirmed
        s3 = store.record_vote(item_id="rug_004", expert_id="exp_ir", choice="karabakh", note="Agreed after macro check")
        assert s3["status"] == "consensus_confirmed"
        assert s3["winner"] == "karabakh"
        store.save()

        reloaded = ExpertRegistryStore(Path(tmp) / "experts.json")
        assert reloaded.cards["rug_004"]["status"] == "consensus_confirmed"
        assert len(reloaded.get_feed_for_expert("exp_az")) == 0


def test_carpet_dna_mutation_graph() -> None:
    # Simulate motif evolution chain: 17th c. Ningxia cloud-band -> 18th c. Khotan -> 18th c. Safavid/Isfahan -> 19th c. Karabakh geometric hook
    nodes = [
        MotifNode(
            node_id="cn_17_cloud",
            rug_id="ningxia_01",
            school="ningxia",
            century=17,
            zone="field",
            motif_name="ruyi_cloud",
            embedding=[0.92, 0.30, 0.10, 0.05],
            shape={"circ": 0.62, "diag": -0.20, "sym": 0.65, "sym4": 0.22, "reg": 34},
        ),
        MotifNode(
            node_id="kh_18_cloud",
            rug_id="khotan_04",
            school="khotan",
            century=18,
            zone="border",
            motif_name="cloud_border",
            embedding=[0.90, 0.34, 0.14, 0.06],
            shape={"circ": 0.50, "diag": -0.10, "sym": 0.68, "sym4": 0.30, "reg": 26},
        ),
        MotifNode(
            node_id="ir_18_medallion",
            rug_id="isfahan_09",
            school="isfahan",
            century=18,
            zone="field",
            motif_name="cloud_collar",
            embedding=[0.86, 0.42, 0.18, 0.08],
            shape={"circ": 0.58, "diag": -0.18, "sym": 0.75, "sym4": 0.48, "reg": 36},
        ),
        MotifNode(
            node_id="az_19_stepped",
            rug_id="karabakh_12",
            school="karabakh",
            century=19,
            zone="field",
            motif_name="chelebi_arm",
            embedding=[0.81, 0.46, 0.22, 0.10],
            shape={"circ": 0.22, "diag": 0.12, "sym": 0.78, "sym4": 0.55, "reg": 18},
        ),
    ]

    edges = build_cross_regional_dna_edges(nodes, min_cosine_sim=0.80, top_k_per_node=4)
    assert len(edges) >= 4
    mut_types = {e.mutation_type for e in edges}
    assert "field_border_migration" in mut_types
    assert "geometrization" in mut_types

    # Check chronological direction on Safavid (18th c.) -> Karabakh (19th c.) geometrization
    ir_az = [
        e for e in edges if {e.source_id, e.target_id} == {"ir_18_medallion", "az_19_stepped"}
    ][0]
    assert ir_az.source_id == "ir_18_medallion"
    assert ir_az.target_id == "az_19_stepped"
    assert ir_az.century_delta == 1
    assert ir_az.mutation_type == "geometrization"

    lineage = trace_motif_lineage(edges, "cn_17_cloud", max_hops=3)
    reached = {row["target_id"] for row in lineage} | {row["source_id"] for row in lineage}
    assert "az_19_stepped" in reached


if __name__ == "__main__":
    test_eurasian_regions_and_cli()
    test_expert_triage_and_consensus()
    test_carpet_dna_mutation_graph()
    print("test_dna_and_triage: OK")
