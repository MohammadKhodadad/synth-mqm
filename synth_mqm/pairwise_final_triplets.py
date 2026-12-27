"""Build unscored rule triplets and verify their strict release eligibility."""

import json
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from uuid import uuid4

from .pairwise_final_bundles import ORIGIN, check_bundle_edit
from .pairwise_final_pool import FAMILIES
from .pairwise_mqm import _write_json
from .pairwise_negatives import DIGEST, INTERNAL, Jsonl, StageError, _check_edits, encode, fingerprint


def _rights(pair):
    detail = pair["provenance"].get("source_detail", {})
    if pair["source_kind"] == "global_voices":
        credits = [detail.get(f"{side}_publication", {}) for side in ("source", "target")]
        proof = detail.get("rights_evidence_sha256")
        if (detail.get("license") == "CC-BY-3.0" and isinstance(proof, str) and DIGEST.fullmatch(proof)
                and all(item.get("canonical_url") and item.get("authors") for item in credits)):
            return "verified_cc_by_3_0"
    if pair["source_kind"] == "wikimedia_cx":
        credits = [detail.get(side, {}) for side in ("original_source", "published_target")]
        if all(item.get("license") == "CC-BY-SA-4.0" and item.get("history_url")
               and isinstance(item.get("evidence_sha256"), str) and DIGEST.fullmatch(item["evidence_sha256"])
               for item in credits):
            return "verified_cc_by_sa_4_0"
    return "unverified_for_export"


def _rows(pool_path):
    with pool_path.open("rb") as src:
        for line in src:
            group = json.loads(line)
            target = group["positive_side"]
            status = _rights(group)
            for negative in group["negatives"]:
                if negative["method"] not in FAMILIES:
                    continue
                if not negative.get("rule_evidence"):
                    raise StageError("synthetic rule candidate lacks replayable rule evidence")
                if group.get("origin") == ORIGIN:
                    check_bundle_edit(group, negative)
                else:
                    _check_edits(target["text"], negative)
                annotation = {"status": "unscored", "reason": "rule_evidence_only_not_machine_annotated"}
                yield {k: group[k] for k in ("pair_id", "pair", "tier", "split", "work_fingerprint",
                                             "source_kind", "provenance", "comparison_orientation")} | {
                    "triplet_id": fingerprint(["pairwise-final-rule-triplet-v1", group["pair_id"], negative["negative_id"]]),
                    "source": group["source_side"],
                    "positive": target | {"candidate_id": fingerprint(["pairwise-final-v1", group["pair_id"],
                                                                         "unchanged_target"]),
                                          "annotation": annotation},
                    "negative": negative | {"candidate_id": negative["negative_id"], "annotation": annotation},
                    "label_status": "unscored_rule_evidence_not_preference_gold",
                    "rights_status": status, "preference": None,
                }


def build_synthetic(out, pool_path, pool_ref, offline_sha, existing=None):
    """Check exact content on verify, or atomically build a private unscored triplet artifact."""
    part = out / f".synthetic-{uuid4().hex}.part"
    rights, by_source = Counter(), Counter()
    covered = set()
    digest, size, count = sha256(), 0, 0
    try:
        with ExitStack() as stack:
            writer = None if existing else Jsonl(stack, part)
            for row in _rows(pool_path):
                rights[row["rights_status"]] += 1
                by_source[row["source_kind"]] += 1
                covered.add(row["pair_id"])
                if writer:
                    writer.write(row)
                else:
                    payload = (encode(row) + "\n").encode("utf-8")
                    digest.update(payload)
                    size += len(payload)
                    count += 1
            if writer:
                artifact = writer.publish(out, "synthetic-triplets")
            else:
                sha = digest.hexdigest()
                artifact = {"file": f"synthetic-triplets-{sha}.jsonl", "sha256": sha, "bytes": size, "rows": count}
        receipt = {"stage": "pairwise-final-synthetic-v1", "release_status": INTERNAL, "offline_plan_sha256": offline_sha,
                   "pool": pool_ref, "artifact": artifact, "rights_status_counts": dict(rights),
                   "pairs_with_rule_triplets": len(covered), "pairs_without_rule_triplets": pool_ref["rows"] - len(covered),
                   "triplets_by_source": dict(by_source), "preference_labeled_rows": 0}
        if existing is not None:
            if receipt != existing:
                raise StageError("private rule triplets differ from the approved Base and rule edits")
        else:
            _write_json(out, "synthetic-manifest.json", receipt)
        return receipt
    finally:
        part.unlink(missing_ok=True)
