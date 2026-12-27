import json
import sys
from hashlib import sha256
from types import SimpleNamespace

import pytest
from test_pairwise_wikimedia import AGGREGATE, _inputs, _proof, _run, _section

from synth_mqm import pairwise_token_lengths as lengths
from synth_mqm import pairwise_wikimedia as cx
from synth_mqm import pairwise_wikimedia_token_candidates as token
from synth_mqm.pairwise_final_base import normalize
from synth_mqm.pairwise_negatives import StageError


def _count(text):
    return 2 + len(text.split())


def _words(label, count):
    return " ".join([label] * count)


def _holdout(root, sides=None, work_keys=None):
    path = root / "held.jsonl"
    rows = [{"scope": scope, "work_keys": [str(i) * 64]} for i, scope in enumerate(token.SCOPES)]
    if sides is not None:
        rows[0]["sides"] = sides
    if work_keys is not None:
        rows[0]["work_keys"] += work_keys
    payload = "".join(json.dumps(row) + "\n" for row in rows).encode()
    path.write_bytes(payload)
    return {"file": path, "sha256": sha256(payload).hexdigest(), "required_scopes": token.SCOPES}


def _read(out, result):
    info = result["candidate_rows"]
    assert info["file"].startswith("PRIVATE-CANDIDATE-ONLY-")
    payload = (out / info["file"]).read_bytes()
    assert sha256(payload).hexdigest() == info["sha256"]
    return [json.loads(line) for line in payload.splitlines()]


def _cli_args(root, inputs, held, out):
    inventory, pins, evidence, evidence_sha = inputs
    index = root / "index.html"
    index.write_bytes("\n".join(
        f'<a href="{name}">{name}</a> 25-Dec-2026 15:37 {size}' for name, size in inventory.sizes.items()
    ).encode())
    review = root / "review.json"
    payload = json.dumps({"release": inventory.release, "index_sha256": inventory.sha256,
                          "dumps": {pin.name: pin.sha256 for _, pin in pins},
                          "evidence_sha256": evidence_sha}).encode()
    review.write_bytes(payload)
    args = {"out": out, "dump-dir": root, "index-file": index, "evidence-file": evidence, "inventory-pins-file": review,
            "inventory-pins-sha256": sha256(payload).hexdigest(), "holdout-file": held["file"],
            "holdout-sha256": held["sha256"], "tokenizer-snapshot": root / lengths.TOKENIZER_REVISION,
            "tokenizer-revision": lengths.TOKENIZER_REVISION, "tokenizer-sha256": "a" * 64, "tokenizers-version": "stub"}
    return [value for name, arg in args.items() for value in ("--" + name, str(arg))]


def test_private_cli_keeps_revision_match_without_proof_but_production_refuses(tmp_path, monkeypatch, capsys):
    lane = ("ja", "zh")
    good = _section(1, "0", "花は白かった", "花朵是白色的", lane=lane)
    raw_mt = _section(1, "1", "空は青かった", "天空是蓝色的", "天空是蓝色的", lane)
    bad_revision = _section(2, "0", "空は白かった", "天空是白色的", lane=lane)
    proof = _proof(1, ["花は白かった", "空は青かった"], ["花朵是白色的", "天空是蓝色的"], lane)
    invalid = _proof(2, ["空は白かった"], ["天空是白色的"], lane)
    invalid["target"]["revision_id"] = "4321"
    for evidence in (proof, invalid):
        evidence["section_corroboration"] = []
    inputs = _inputs(tmp_path, {AGGREGATE: [good, raw_mt, bad_revision]}, [proof, invalid])
    production, rejected = _run(tmp_path, inputs)
    assert not production
    assert rejected["counts"]["section_independent_human_corroboration_unverified"] == 1
    private = tmp_path / "private"
    out = private / "token-discovery"
    monkeypatch.setattr(token, "load_tokenizer", lambda *_: (_count, {"implementation": "stub"}))
    args = _cli_args(tmp_path, inputs, _holdout(tmp_path), out)
    token.main(args)
    receipt_bytes = (out / token.RECEIPT_FILE).read_bytes()
    receipt = json.loads(receipt_bytes)
    assert json.loads(capsys.readouterr().out)["receipt_sha256"] == sha256(receipt_bytes).hexdigest()
    row, = _read(out, receipt)
    assert row["direction"] == "ja-zh"
    assert [side["role"] for side in row["sides"]] == ["original_source", "published_target"]
    assert row["sections_missing_human_corroboration"] == 1
    detail = row["revision_provenance"]["source_detail"]
    assert detail["published_target"]["revision_id"] == "401"
    assert row["revision_provenance"]["constituents"][0]["human_corroboration"] is None
    assert receipt["shortages"]["short"] == 999
    counts = receipt["discovery_scan"]["lanes"]["ja-zh"]
    assert counts["section_raw_mt_identity"] == counts["translation_revision_unverified"] == 1
    assert receipt["candidate_only"] and not receipt["production_eligible"]
    assert row["candidate_only"] and not row["production_eligible"]
    assert set(row).isdisjoint({"id", "pair", "tier", "split", "alignment_evidence"})
    with pytest.raises(KeyError, match="pair"):
        normalize(row)
    with pytest.raises(SystemExit) as exc:
        token.main(args)
    assert exc.value.code == 1


def test_exact_token_edges_and_splitting_only_at_aligned_boundaries():
    receipt = cx.Receipts()
    lane = ("de", "fr")
    for n, expected in [(512, "short"), (513, "medium"), (2048, "medium"), (2049, "long"), (8192, "long"), (8193, None)]:
        counts = token._counts(("Quelle", _words("cible", n - 2)), _count)
        assert token.tier(max(counts)) == expected

    sizes = (4095, 4095, 1, 8191, 2)
    run = [((i, i), str(i), "", i, (_words("Quelle", size), _words("cible", i + 1)))
           for i, size in enumerate(sizes)]
    texts = token._native_texts(run)
    chunks = list(token._chunks(run, texts, token._counts(texts, _count), _count, receipt, lane))
    assert [[int(section[1]) for section in chunk] for chunk, _, _ in chunks] == [[0, 1], [2], [4]]
    assert [max(counts) for _, _, counts in chunks] == [8192, 5, 7]
    assert receipt.counts["aligned_section_over_8192"] == 1


def _native(key, lengths, *, lane="de-fr", split="train", span=None, missing=0):
    langs = lane.split("-")
    texts = tuple(_words(f"{lang}-{key}", n - 2) for lang, n in zip(langs, lengths, strict=True))
    left, right = [{"language": lang, "page_id": span or key, "revision_id": span or key} for lang in langs]
    provenance = {"source_detail": {"original_source": left, "published_target": right},
                  "constituents": [{"spans": [[0, 1], [0, 1]]}]}
    return token._candidate(key, lane, split, token._sides(langs, texts), lengths, "native", missing, provenance)


@pytest.mark.parametrize("cap", [2, 3])
def test_prefers_genuine_then_long_bundle_before_medium_without_span_or_member_reuse(cap):
    genuine = _native("genuine", (2600, 1200), span="same")
    bigger_unproven = _native("unproven", (6000, 3000), span="same", missing=1)
    covered_short = _native("already-covered", (512, 400), span="same")
    reserve = _native("reserve", (50, 52))
    src_heavy = [_native(f"src-{i}", (512, 100)) for i in range(5)]
    tgt_heavy = [_native(f"tgt-{i}", (100, 512)) for i in range(5)]
    leftovers = [_native(f"mid-{i}", (460, 460)) for i in range(2)]
    other = [_native("other-lane", (512, 512), lane="fr-de"), _native("other-split", (512, 512), split="test")]
    native, merged = token._select([bigger_unproven, genuine, covered_short, reserve, *src_heavy, *tgt_heavy,
                                   *leftovers, *other], _count, cx.Receipts(),
                                  {"short": 1, "medium": 1, "long": 3}, cap)
    assert [row["candidate_id"] for row in native] == ["genuine", "reserve"]
    assert [row["token_tier"] for row in merged] == ["long", "long", "medium"][:cap]
    assert {row["direction"] for row in merged} == {"de-fr"}
    assert {row["proposed_split"] for row in merged} == {"train"}
    ids = [m["candidate_id"] for row in merged for m in row["revision_provenance"]["members"]]
    used = src_heavy + tgt_heavy + (leftovers if cap == 3 else [])
    assert len(ids) == len(set(ids)) and set(ids) == {row["candidate_id"] for row in used}
    for row in merged:
        for i, side in enumerate(row["sides"]):
            expected = {member["candidate_id"]: member["sides"][i]["text"]
                        for member in src_heavy + tgt_heavy + leftovers}
            for member in row["revision_provenance"]["members"]:
                start, end = member["output_char_spans"][i]
                assert side["text"][start:end] == expected[member["candidate_id"]]
            assert _count(side["text"]) == row["token_length"]["sides"][i]


@pytest.mark.parametrize("marker_free", [False, True])
def test_joined_holdout_is_quarantined_and_does_not_become_production_evidence(tmp_path, marker_free):
    def count(text):
        return _count(text) + 4 * text.count(token.BOUNDARY.strip())

    rows, proofs = [], []
    for i in range(1, 8):
        src, tgt = _words(f"quelle{i}", 510), _words(f"cible{i}", 410)
        lane = ("de", "fr")
        rows.append(_section(i, "0", src, tgt, lane=lane))
        row = _proof(i, [src], [tgt], lane)
        for role in ("source", "target"):
            article = row[role]
            article["page_id"] += str(i)
            article["title"] += str(i)
            row["publication"][f"{role}Title"] = article["title"]
            row["publication"][f"{role}URL"] += str(i)
        proofs.append(row)
    inventory, dumps, evidence, digest = _inputs(tmp_path, {AGGREGATE: rows}, proofs)
    out = tmp_path / "calibration"
    cx.private_workspace(out, create=True)
    args = (inventory, dumps, evidence, digest)
    options = {"targets": {"short": 0, "medium": 0, "long": 1}, "cap": 1}
    baseline, _ = token._build(out, *args, _holdout(tmp_path), count, {}, "unused", **options)
    bundle, = _read(out, baseline)
    assert bundle["token_length"]["sides"] == [2057, 1657]

    holdout_sides = bundle["sides"][::-1]
    if marker_free:
        holdout_sides = [side | {"text": side["text"].replace(token.BOUNDARY, " \n ")} for side in holdout_sides]
    held = _holdout(tmp_path, holdout_sides)
    run = tmp_path / "joined-holdout"
    cx.private_workspace(run, create=True)
    result, _ = token._build(run, *args, held, count, {}, "unused", **options)
    assert _read(run, result) == []
    assert result["discovery_scan"]["counts"]["selected_holdout_overlap_after_join"] == 1

    member = bundle["revision_provenance"]["members"][0]
    work = member["revision_provenance"]["source_detail"]["work_keys"][:1]
    held = _holdout(tmp_path, work_keys=work)
    run = tmp_path / "work-holdout"
    cx.private_workspace(run, create=True)
    result, _ = token._build(run, *args, held, count, {}, "unused", **options)
    assert result["discovery_scan"]["counts"]["native_work_or_content_holdout_overlap"] == 1


def test_exact_shared_section_is_not_reused_across_page_pair_revisions(tmp_path):
    passages = [("Erster Block", "Premier bloc"), ("Alter Nachbar", "Ancien voisin"),
                ("Neuer Nachbar", "Nouveau voisin")]
    rows, evidence = [], []
    for tid, neighbor_index in [(1, 1), (2, 2)]:
        blocks = [passages[0], passages[neighbor_index]]
        rows.extend(_section(tid, str(i), a, b) for i, (a, b) in enumerate(blocks))
        left, right = map(list, zip(*blocks, strict=True))
        proof = _proof(tid, left, right)
        if tid == 2:
            for role in ("source", "target"):
                proof[role]["revision_id"] += "9"
                proof["publication"][f"{role}RevisionId"] = proof[role]["revision_id"]
        proof["section_corroboration"] = []
        evidence.append(proof)
    inputs = _inputs(tmp_path, {AGGREGATE: rows}, evidence)
    out = tmp_path / "revision"
    cx.private_workspace(out, create=True)
    result, _ = token._build(out, *inputs, _holdout(tmp_path), _count, {}, "unused")
    row, = _read(out, result)
    assert len(row["revision_provenance"]["constituents"]) == 2
    assert result["discovery_scan"]["counts"]["native_discovered_short"] == 2
    assert result["discovery_scan"]["counts"]["native_overlap_or_duplicate"] == 1


def test_loader_uses_one_pinned_file_and_disables_tokenizer_length_controls(tmp_path, monkeypatch):
    snapshot = tmp_path / lengths.TOKENIZER_REVISION
    snapshot.mkdir()
    data = b'{"local":"test"}'
    (snapshot / "tokenizer.json").write_bytes(data)
    calls = []

    class Stub:
        @classmethod
        def from_str(cls, payload):
            assert payload == data.decode()
            return cls()

        def no_truncation(self):
            calls.append("no_truncation")

        def no_padding(self):
            calls.append("no_padding")

        def encode(self, text, *, add_special_tokens):
            assert add_special_tokens
            assert calls == ["no_truncation", "no_padding"]
            return SimpleNamespace(tokens=["<s>", "</s>"], ids=list(range(_count(text))))

    monkeypatch.setattr(lengths, "version", lambda _: "test-version")
    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=Stub))
    digest = sha256(data).hexdigest()
    monkeypatch.setattr(lengths, "TOKENIZER_SHA256", digest)
    count, metadata = lengths.load_tokenizer(snapshot, lengths.TOKENIZER_REVISION, digest, "test-version")
    assert count(_words("oversized", 8192)) == 8194
    assert metadata["artifacts"] == {"tokenizer.json": {"sha256": digest, "bytes": len(data)}}
    with pytest.raises(ValueError, match="pinned XLM-R revision"):
        lengths.load_tokenizer(snapshot, "main", digest, "test-version")
    with pytest.raises(ValueError, match="SHA-256"):
        lengths.load_tokenizer(snapshot, lengths.TOKENIZER_REVISION, "0" * 64, "test-version")
    with pytest.raises(ValueError, match="package version"):
        lengths.load_tokenizer(snapshot, lengths.TOKENIZER_REVISION, digest, "wrong-version")
    (snapshot / "tokenizer.json").write_bytes(b"tampered bytes")
    with pytest.raises(StageError, match="SHA-256"):
        lengths.load_tokenizer(snapshot, lengths.TOKENIZER_REVISION, digest, "test-version")
