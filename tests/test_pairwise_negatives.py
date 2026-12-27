import hashlib
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from synth_mqm import pairwise_negatives as stage
from synth_mqm import pairwise_rtt

TEXT = (
    "The regional authority shall publish each decision within a period of fourteen working days. "
    "The responsible committee shall record each decision in the official register for later inspection. "
    "This regulation shall enter into force following its publication in the official journal. "
    "The competent national service shall retain all applications for seven years after receipt."
)
QUERY = "Exact fixed comparison query — preserve its trailing space. "
CONFIG = Path(__file__).resolve().parents[1] / "configs" / "pairwise" / "pairwise-v1.json"


def _row(lang, work, *, source="multi_eurlex", **changes):
    row = {
        "source": source, "pair": f"en-{lang}", "tier": "long", "split": "train",
        "origin": "full_document", "merged": False, "alignment_evidence": stage.EVIDENCE,
        # Deliberately reverse the input sides: language config, not array order, chooses orientation.
        "sides": [{"language": lang, "role": "official_version", "text": TEXT},
                  {"language": "en", "role": "official_version", "text": f"{work} ({source}) {QUERY}"}],
        "provenance": {"raw_location": {"member": "train.jsonl"}, "work_fingerprint": stage.fingerprint(work)},
    } | changes
    row["id"] = stage.fingerprint(([source, row["pair"]],
                                   sorted((side["language"], side["text"]) for side in row["sides"])))
    return row


def _base(tmp_path, rows, **options):
    base = tmp_path / "base"
    base.mkdir(exist_ok=True)
    manifest_path = base / "manifest.json"
    payload = "".join(stage.encode(row) + "\n" for row in rows).encode()
    digest = hashlib.sha256(payload).hexdigest()
    rows_path = base / f"pairs-{digest}.jsonl"
    rows_path.write_bytes(payload)
    output = {"bytes": len(payload), "sha256": digest, "rows": len(rows), "file": rows_path.name}
    manifest_path.write_bytes(stage.encode({
        "stage": "clean_merge", "schema_version": 2, "release_status": stage.INTERNAL, "output": output,
    }).encode())
    config = json.loads(CONFIG.read_bytes())
    policy = config["pairwise_negatives"]
    policy["base"] = {"manifest_sha256": pairwise_rtt.file_digest(manifest_path), "rows_sha256": digest,
                      "bytes": len(payload), "rows": len(rows)}
    policy["pilot"].update({"target_per_lane": 1} | options)
    config_path = tmp_path / "config.json"
    config_path.write_text(stage.encode(config), encoding="utf-8")
    return config_path, manifest_path, rows_path


class ToyRtt:
    identity = {"provider": "test-only", "version": "1"}

    def __init__(self, error=None, *, echo=False):
        self.calls = []
        self.error = error
        self.echo = echo

    def status(self, lang):
        return "ready"

    def translate(self, source, target, text):
        self.calls.append((source, target))
        if self.error is not None:
            raise self.error
        if target == "en":
            return "Pivot phrase: " + text
        original = text.removeprefix("Pivot phrase: ")
        return original if self.echo else original.replace(" shall ", " must ")


def _read_artifact(out, manifest, key):
    artifact = manifest["artifacts"][key]
    path = out / artifact["file"]
    assert pairwise_rtt.file_digest(path) == artifact["sha256"]
    assert path.stat().st_size == artifact["bytes"]
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    assert len(rows) == artifact["rows"]
    return rows


def test_balanced_whole_act_selection_fixed_sides_and_preference_gate(tmp_path, capsys):
    rows = [_row(lang, work) for lang in stage.LANGUAGES for work in ("shared", lang)]
    rows += [_row("de", "web", source="dochplt"), _row("es", "anthology", origin="topical_bundle"),
             _row("fr", "test", split="test"), _row("pt", "fragment", origin="excerpt"),
             _row("pt", "unscreened", alignment_evidence="unknown")]
    config, base, _ = _base(tmp_path, rows)
    backend = ToyRtt()
    out = tmp_path / "output"
    manifest = stage.build(config, base, out, backend=backend)
    assert manifest["status"] == "complete"
    assert manifest["selection"]["selected_by_lane"] == dict.fromkeys(stage.LANGUAGES, 1)
    assert manifest["selection"]["excluded"] == {"excluded_source": 1, "not_native_full_act": 2,
                                                  "excluded_split": 1, "missing_legal_structure_evidence": 1}
    assert manifest["counts"]["negatives"] == 12
    assert manifest["paid_calls"] == 0
    grouped = _read_artifact(out, manifest, "grouped")
    triplets = _read_artifact(out, manifest, "triplets")
    assert len({row["work_fingerprint"] for row in grouped}) == 4
    fixed_by_id = {row["id"]: row for row in rows}
    grouped_by_id = {row["pair_id"]: row for row in grouped}
    for row in grouped:
        fixed = fixed_by_id[row["pair_id"]]
        assert (row["source_side"], row["positive_side"], row["split"]) == (*reversed(fixed["sides"]), fixed["split"])
        assert row["orientation"] == "english_comparison_query_not_original_direction"
        assert len({variant["text"] for variant in row["negatives"]}) == 3
        for variant in row["negatives"]:
            stage._check_edits(TEXT, variant)
            if variant["method"] == "argos_rtt":
                assert variant["label_status"] == "pending_audit"
                assert not variant["preference_eligible"]
                assert len(variant["edits"]) == 2
                assert all(" must " in edit["replacement"] for edit in variant["edits"])
            else:
                evidence = variant["rule_evidence"]
                assert evidence["operation"] == variant["method"]
                if evidence["operation"] == "sentence_delete":
                    assert evidence["removed_text"] in TEXT and evidence["removed_text"] not in variant["text"]
                else:
                    assert variant["text"].count(evidence["span_text"]) == TEXT.count(evidence["span_text"]) + 1
    assert len(triplets) == 8
    for triplet in triplets:
        row = grouped_by_id[triplet["pair_id"]]
        negative = next(neg for neg in row["negatives"] if neg["negative_id"] == triplet["negative_id"])
        assert negative["preference_eligible"]
        assert (triplet["source"], triplet["positive"], triplet["split"]) == (
            row["source_side"], row["positive_side"], row["split"])
        assert triplet["negative"]["text"] == negative["text"]
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [e["event"] for e in events] == ["validating_base", "selection", "rtt_preflight", "progress", "summary"]
    assert QUERY not in stage.encode(events) and TEXT not in stage.encode(events)
    before = (out / "manifest.json").read_bytes()
    no_calls = ToyRtt(AssertionError("resumed RTT must not translate again"))
    assert stage.build(config, base, out, backend=no_calls) == manifest
    assert (out / "manifest.json").read_bytes() == before
    assert not no_calls.calls


def test_interrupted_variant_and_backend_error_retry(tmp_path):
    config, base, _ = _base(tmp_path, [_row("de", "x")])
    out = tmp_path / "output"
    with pytest.raises(KeyboardInterrupt):
        stage.build(config, base, out, backend=ToyRtt(KeyboardInterrupt()))
    assert not (out / "manifest.json").exists()
    with sqlite3.connect(out / "checkpoint.sqlite") as db:
        assert set(db.execute("SELECT slot FROM variants")) == {(method,) for method in stage.RULES}
    failed = stage.build(config, base, out, backend=ToyRtt(RuntimeError("secret input")))
    assert failed["status"] == "incomplete" and failed["counts"]["backend_failed_variants"] == 1
    assert len(_read_artifact(out, failed, "triplets")) == 2
    calls = []

    def report(event, **counts):
        if event == "summary":
            calls.append((counts["checkpoint_reused"], counts["checkpoint_written"]))

    resumed = stage.build(config, base, out, backend=ToyRtt(), reporter=report)
    assert resumed["counts"]["negatives"] == 3
    assert calls == [(2, 1)]


def test_mixed_provider_failure_resumes_to_clean_artifact_hashes(tmp_path):
    class FailAfterOneRoundTrip(ToyRtt):
        def translate(self, source, target, text):
            if len(self.calls) == 2:
                self.calls.append((source, target))
                raise RuntimeError("transient provider failure")
            return super().translate(source, target, text)

    config, base, _ = _base(tmp_path, [_row("de", "x")])
    out = tmp_path / "resumed"
    partial = stage.build(config, base, out, backend=FailAfterOneRoundTrip())
    lane = partial["counts"]["variant_results_by_lane"]["de"]
    assert partial["status"] == "incomplete"
    assert lane["argos_rtt.backend_error"] == lane["argos_rtt.provider_errors"] == 1
    assert lane["argos_rtt.accepted_segments"] == 1
    assert len(_read_artifact(out, partial, "grouped")[0]["negatives"]) == 2

    resumed = stage.build(config, base, out, backend=ToyRtt())
    clean_out = tmp_path / "clean"
    clean = stage.build(config, base, clean_out, backend=ToyRtt())
    assert resumed["counts"]["negatives"] == 3
    assert resumed["artifacts"] == clean["artifacts"]
    assert pairwise_rtt.file_digest(out / "manifest.json") == pairwise_rtt.file_digest(clean_out / "manifest.json")


def test_stale_checkpoint_and_pinned_base_tampering(tmp_path):
    config, base, rows = _base(tmp_path, [_row("fr", "x")])
    out = tmp_path / "output"
    stage.build(config, base, out, backend=ToyRtt())
    old = (out / "manifest.json").read_bytes()
    data = json.loads(config.read_bytes())
    data["pairwise_negatives"]["pilot"]["seed"] += 1
    config.write_text(stage.encode(data), encoding="utf-8")
    with pytest.raises(stage.StageError, match="stale checkpoint"):
        stage.build(config, base, out, backend=ToyRtt())
    assert (out / "manifest.json").read_bytes() == old
    rows.write_bytes(rows.read_bytes()[:-1] + b" ")
    with pytest.raises(stage.StageError, match="SHA-256 mismatch"):
        stage.build(config, base, out, backend=ToyRtt())
    base.write_bytes(base.read_bytes() + b"\n")
    with pytest.raises(stage.StageError, match="Base manifest SHA-256"):
        stage.build(config, base, out, backend=ToyRtt())


def test_rtt_unchanged_rejected_and_missing_cache_incomplete(tmp_path, capsys):
    config, base, _ = _base(tmp_path, [_row("pt", "x")])
    out = tmp_path / "echo"
    echo = stage.build(config, base, out, backend=ToyRtt(echo=True))
    assert echo["counts"]["variant_results_by_lane"]["pt"]["argos_rtt.no_candidate"] == 1
    assert echo["counts"]["variant_shortfall"] == 1
    assert len(_read_artifact(out, echo, "grouped")[0]["negatives"]) == 2
    missing = tmp_path / "missing-cache"
    assert stage.main(["--config", str(config), "--base-manifest", str(base), "--out-dir", str(missing)]) == 2
    manifest = json.loads((missing / "manifest.json").read_bytes())
    assert manifest["status"] == "incomplete"
    assert manifest["counts"]["variant_results_by_lane"]["pt"]["argos_rtt.reason.missing_packages_directory"] == 1
    assert all(isinstance(json.loads(line), dict) for line in capsys.readouterr().out.splitlines())


def test_local_backend_binds_offline_argos_directions_and_asset_identity(tmp_path, monkeypatch):
    from argostranslate import settings

    packages = tmp_path / "packages"
    packages.mkdir()
    for src, dst in (("de", "en"), ("en", "de")):
        pack = packages / f"{src}-{dst}"
        pack.mkdir()
        (pack / "metadata.json").write_text(stage.encode({"from_code": src, "to_code": dst}), encoding="utf-8")
    splitter_paths = {lang: tmp_path / f"{lang}.onnx" for lang in ("de", "en")}
    for lang, path in splitter_paths.items():
        path.write_bytes(lang.encode())
    monkeypatch.setattr(pairwise_rtt, "MINISBD", {lang: pairwise_rtt.file_digest(path)
                                                for lang, path in splitter_paths.items()})
    monkeypatch.setattr(pairwise_rtt, "version", lambda name: "test-version")

    class FakeArgos:
        def __init__(self, *, packages_dir):
            assert packages_dir == packages
            self.toy = ToyRtt()

        def installed_versions(self):
            return {"de->en": "1", "en->de": "2"}

        def prepare(self, directory, languages, *, offline):
            assert (directory, languages, offline) == (packages, {"de", "en"}, True)

        def _installed_package_translations(self):
            return {key: SimpleNamespace(sentencizer=SimpleNamespace(lang=str(splitter_paths[key[:2]])))
                    for key in ("de-en", "en-de")}

        def translate(self, source, target, text):
            return self.toy.translate(source, target, text)

    monkeypatch.setattr(pairwise_rtt, "ArgosTranslator", FakeArgos)
    monkeypatch.setattr(settings, "beam_size", 4)
    monkeypatch.setattr(settings, "batch_size", 32)
    local = pairwise_rtt.LocalRtt(packages, stage.LANGUAGES)
    assert local.status("de") == "ready"
    assert local.status("fr") == "missing_direct_pack"
    assert set(local.identity["lanes"]["de"]["packs"]) == {"de->en", "en->de"}
    config, base, _ = _base(tmp_path, [_row("de", "x")])
    out = tmp_path / "out"
    stage.build(config, base, out, backend=local)
    for key, value in (("beam_size", 5), ("batch_size", 16)):
        with monkeypatch.context() as changed:
            changed.setattr(settings, key, value)
            changed_backend = pairwise_rtt.LocalRtt(packages, stage.LANGUAGES)
            assert changed_backend.status("de") == "ready"
            with pytest.raises(stage.StageError, match="stale checkpoint"):
                stage.build(config, base, out, backend=changed_backend)
    splitter_paths["de"].write_bytes(b"tampered")
    assert pairwise_rtt.LocalRtt(packages, ("de",)).status("de") == "invalid_pack_or_splitter"
