import json
from hashlib import sha256

import pytest

from research.paper import analyze, native_bundle
from synth_mqm import pairwise_token_base as base
from synth_mqm.pairwise_negatives import fingerprint

POLICY = {"bin_width": 512, "comparison_budget": 8, "seed": 19,
          "perturbations": list(native_bundle.PERTURBATIONS)}


def test_native_bundle_plan_respects_side_order_and_rotates_lanes():
    records = [
        ("cx", "en-fr", False, "n1", (3100, 1600)),
        ("cx", "en-fr", True, "b1", (3200, 1700)),
        ("cx", "en-fr", False, "n2", (3150, 1600)),
        ("cx", "en-fr", True, "b2", (3300, 1700)),
        ("cx", "fr-en", False, "n3", (3100, 1600)),
        ("cx", "fr-en", True, "b3", (3200, 1700)),
        ("cx", "fr-en", True, "reversed-lengths", (1700, 3200)),
        ("other", "en-fr", False, "other-resource", (3100, 1600)),
    ]
    plan = native_bundle.plan(records, POLICY)
    assert plan == native_bundle.plan(reversed(records), POLICY)
    assert plan["candidate_matches"] == 3
    assert plan["planned_comparisons"] == 8
    assert {row["pair"] for row in plan["selected"]} == {"en-fr", "fr-en"}
    pairs = plan["selected"] + plan["reserve"]
    assert {row["bundle_id"] for row in pairs} == {"b1", "b2", "b3"}
    assert len({row["native_id"] for row in pairs}) == 3
    assert next(row["candidate_matches"] for row in plan["coverage"] if row["source"] == "other") == 0
    with pytest.raises(ValueError, match="unbalanced"):
        native_bundle.plan(records, POLICY | {"comparison_budget": 7})


def test_analysis_exports_verified_plan_and_shortfall(tmp_path):
    folder = tmp_path / "base"
    folder.mkdir()
    records = [
        {"id": key, "source": "cx", "pair": "en-fr", "origin": origin,
         "tier": "long", "length": {"sides": [3000, 1600]}}
        for key, origin in (("a", "segment"), ("b", base.BUNDLE))
    ]
    data = "".join(json.dumps(r) + "\n" for r in records).encode()
    (folder / base.ROWS).write_bytes(data)
    pin = {"rows": 2, "bytes": len(data), "sha256": sha256(data).hexdigest()}
    manifest = json.dumps({"output": pin, "holdout": {"final_selected_overlaps": 0}}).encode()
    (folder / base.MANIFEST).write_bytes(manifest)
    digest = sha256(manifest).hexdigest()
    (tmp_path / "verified.json").write_text(json.dumps(
        {"action": "verify", "manifest_sha256": digest, "output": pin}
    ), encoding="utf-8")
    out = analyze.run({"sections": ["native_bundle"], "formats": ["json", "csv"], "shortcut_split": "test",
                       "run_dir": str(tmp_path), "base": "base", "base_sha256": digest,
                       "verification": "verified.json", "out": "analysis", "native_bundle": POLICY})
    plan = json.loads((out / "native-bundle-plan.json").read_text(encoding="utf-8"))
    binding = json.loads((out / "inputs.json").read_text(encoding="utf-8"))
    assert (plan["selected_matches"], plan["shortfall_matches"], plan["planned_comparisons"]) == (1, 1, 4)
    assert binding["native_bundle_plan_sha256"] == fingerprint(plan)
    assert "perturbation_eligibility_unverified" in plan["status"]
