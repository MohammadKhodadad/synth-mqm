import gzip
import json
import tarfile
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pytest
from test_pairwise_wikimedia import AGGREGATE, RELEASE, _section

from research.paper import analyze, mqm_benchmark
from synth_mqm import glass
from synth_mqm import pairwise_token_base as base
from synth_mqm import pairwise_token_base_inputs as inputs
from synth_mqm import pairwise_wikimedia as cx
from synth_mqm.pairwise_negatives import StageError, encode
from synth_mqm.pairwise_token_base_inputs import SCOPES, SOURCES, config_settings

CX_TEXTS = ("Seltener deutscher Ausschnitt", "Extrait français de Wikipédia")


def _count(text):
    return 2 + len(text.split())


def _words(term, n):
    return " ".join([term] * n)


def _json(path, value):
    payload = (encode(value) + "\n").encode()
    path.write_bytes(payload)
    return sha256(payload).hexdigest()


def _jsonl(path, rows):
    payload = "".join(encode(row) + "\n" for row in rows).encode()
    path.write_bytes(payload)
    return sha256(payload).hexdigest()


def _dump_inputs(root, rows):
    dump = gzip.compress(encode(rows).encode(), mtime=0)
    (root / AGGREGATE).write_bytes(dump)
    html = f'<a href="{AGGREGATE}">{AGGREGATE}</a> 25-Dec-2026 15:37 {len(dump)}'.encode()
    (root / "index.html").write_bytes(html)
    return {"release": RELEASE, "index_sha256": sha256(html).hexdigest(),
            "dumps": {AGGREGATE: sha256(dump).hexdigest()}}


@pytest.fixture
def extra_holdout_text(request):
    return getattr(request, "param", {})


@pytest.fixture
def literary(request):
    return getattr(request, "param", "An accepted literary line")


@pytest.fixture
def supplied(tmp_path, monkeypatch, request, extra_holdout_text, literary):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    monkeypatch.setattr(base, "tokenizer_input", lambda _: (_count, {"implementation": "deterministic-fixture"}))
    workspace = tmp_path / "p"
    cx.private_workspace(workspace, create=True)
    raw_root = tmp_path / "r"
    sources = {}
    raw_paths = {}

    def raw(kind, relative, *, rows=None, langs=None, members=None, jsonl=False):
        repo, revision = f"f/{kind}", "a" * 40
        path = raw_root / "raw" / repo / revision / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if members:
            with tarfile.open(path, "w:gz") as tar:
                for name, values in members.items():
                    payload = "".join(json.dumps(value) + "\n" for value in values).encode()
                    member = tarfile.TarInfo(name)
                    member.size = len(payload)
                    tar.addfile(member, BytesIO(payload))
        elif jsonl:
            _jsonl(path, rows)
        else:
            pq.write_table(pa.Table.from_pylist(rows), path)
        payload = path.read_bytes()
        source = sources.setdefault(kind, {"kind": kind, "repo": repo, "revision": revision, "files": []})
        source["files"].append([relative, len(payload), sha256(payload).hexdigest()])
        if langs:
            source["languages"] = langs
        raw_paths[kind, relative] = path

    def act(key, label):
        return {"celex_id": key, "text": {"en": f"Article 1\nRegulation governs {label}",
                                         "fr": f"Article 1\nDisposition française {label}"}}

    dev = act("held", "original")
    dev["text"].update(extra_holdout_text)
    raw("multi_eurlex", "data/legal.tar.gz", langs=["en", "fr"],
        members={"train.jsonl": [act("retained", "alpha"), act("held", "different")],
                 "dev.jsonl": [dev], "test.jsonl": [act("test", "protected")]})
    raw("par3", "data/train-00000-of-00001.parquet", langs=["fr", "en"],
        rows=[{"book": "book", "para_id": 3, "source_lang": "fr", "target_lang": "en",
               "source": "Une phrase du livre", "human_translations": [literary, _words("oversized", 8191)]}])
    raw("dochplt", "en-ja/train-00000-of-00001.parquet",
        rows=[{"src_doc_id": "left", "tgt_doc_id": "right", "lang_pair": "en-ja",
               "src_doc": {"ids": ["x"], "sentences": ["A contemporary bilingual web page"]},
               "tgt_doc": {"ids": ["y"], "sentences": ["当代日本語のページ"]}, "alignment": [{"src": ["x"], "tgt": ["y"]}]}])
    wmt_pair = {"en": "A protected WMT excerpt", "fr": "Un extrait WMT protégé"}
    opus_pair = {"en": "OPUS protected translation", "fr": "Traduction OPUS protégée"}
    boundaries = [512, 513, 2048, 2049, 8192, 8193]
    raw("un_pc", "en-fr/train-00000-of-00001.parquet", rows=[
        {"translation": {"en": f"United Nations {n}", "fr": _words(f"français{n}", n - 2)}} for n in boundaries
    ] + [{"translation": wmt_pair}])
    raw("un_pc", "en-pt/train-00000-of-00001.parquet", rows=[{"translation": {"en": "", "pt": ""}}])
    raw("scielo", "en-es/train-00000-of-00001.parquet", rows=[
        {"translation": {"en": _words(f"article{i}", 510), "es": _words(f"artículo{i}", 400)}}
        for i in range(getattr(request, "param", 5))
    ] + [{"translation": {"en": "Independent scholarly excerpt", "es": "Extracto académico independiente"}}])
    raw("opus100", "en-fr/train-00000-of-00001.parquet", rows=[
        {"translation": opus_pair}, {"translation": {"en": "A legitimate training excerpt", "fr": "Un exemple légitime"}}
    ])
    raw("opus100", "en-fr/test-00000-of-00001.parquet", rows=[{"translation": opus_pair}])
    raw("wmt24pp", "en-fr_FR.jsonl", jsonl=True, rows=[{
        "source": wmt_pair["en"], "target": wmt_pair["fr"], "lp": "en-fr_FR",
        "domain": "news", "document_id": "article", "is_bad_source": False,
    }])
    raw_config = tmp_path / "i.json"
    raw_sha = _json(raw_config, {"stage": "acquire", "sources": list(sources.values())})

    wiki_root = tmp_path / "w"
    wiki_root.mkdir()
    wiki_pin = _dump_inputs(wiki_root, [_section(1, "0", *CX_TEXTS)])
    capture = wiki_root / "capture-checksums.json"
    hold = tmp_path / "h.jsonl"
    reviewed_rows = [{"scope": scope, "work_keys": [str(i) * 64]} for i, scope in enumerate(sorted(SCOPES))]
    hold_sha = _jsonl(hold, reviewed_rows)
    config = {
        "schema": base.CONTRACT, "out": str(workspace / "a"),
        "raw": {"root": str(raw_root), "inventory_file": str(raw_config), "inventory_sha256": raw_sha,
                "scan": {"rows_per_file": 20, "parquet_row_groups": 8, "parquet_batch_size": 8,
                         "par3_human_versions_per_row": 3, "json_line_bytes": 8388608}},
        "wikimedia": {"dump_dir": str(wiki_root), "index_file": str(wiki_root / "index.html"),
                      "capture_file": str(capture), "capture_sha256": _json(capture, wiki_pin)},
        "holdout": {"file": str(hold), "sha256": hold_sha},
        "tokenizer": {"snapshot": "stub", "revision": "stub", "sha256": "stub", "package_version": "stub"},
        "selection": {"targets": {"short": 1, "medium": 2, "long": 2},
                      "max_bundles_per_source": {"medium": 2, "long": 2}, "surplus_shorts_per_source": 20},
    }
    return config, tmp_path / "c.json", reviewed_rows, wiki_pin, raw_paths


def _build(supplied):
    config, config_path, *_ = supplied
    _json(config_path, config)
    digest, output = base._run(config_path, "build")
    directory = Path(config["out"])
    manifest = json.loads((directory / base.MANIFEST).read_bytes())
    rows = [row for row, _ in base._read_rows(directory / base.ROWS)]
    assert sha256((directory / base.MANIFEST).read_bytes()).hexdigest() == digest
    assert sha256((directory / base.ROWS).read_bytes()).hexdigest() == output["sha256"]
    return digest, manifest, rows


def test_v2_checkpoint_resumes_and_replays_without_reusing_partial_output(supplied, monkeypatch):
    config, path, *_ = supplied
    config["selection"]["packing_targets"] = {"medium": [768], "long": [2560]}
    _json(path, config)
    out = Path(config["out"])
    original = base.original_rows

    def interrupt(file, *args, **kwargs):
        yield next(original(file, *args, **kwargs))
        raise RuntimeError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(base, "original_rows", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            base._run(path, "build")
    assert (out / ".build.sqlite").exists() and not (out / base.MANIFEST).exists()
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(StageError, match="checkpoint inputs"):
        base._run(path, "build", resume=True)
    _json(path, config)
    with monkeypatch.context() as patch:
        patch.setattr(base, "wikipedia_sections", lambda *_a, **_k: pytest.fail("CX was already ingested"))
        digest, pin = base._run(path, "build", resume=True)
    assert not (out / ".build.sqlite").exists()
    assert base._run(path, "verify", digest) == (digest, pin)
    assert not (out / ".verify.sqlite").exists()
    with pytest.raises(StageError, match="completed Base"):
        base._run(path, "build", resume=True)


def test_verified_index_reselects_without_reingestion_and_replays(supplied, monkeypatch):
    config, path, *_ = supplied
    expanded, _ = config_settings(Path("configs/pairwise/pairwise-token-base-v2.json"))
    config["selection"] = expanded["selection"]
    digest, _, _ = _build(supplied)
    base._run(path, "verify", digest, keep_index=True)
    index = Path(config["out"]) / "selection.sqlite"
    config["out"] = str(index.parent.parent / "reselected")
    config["selection"]["targets"]["short"] = 1
    _json(path, config)
    with monkeypatch.context() as patch:
        patch.setattr(base, "original_rows", lambda *_a, **_k: pytest.fail("already indexed"))
        digest, output = base._run(path, "build", reuse_index=index)
    assert base._run(path, "verify", digest) == (digest, output)
    assert sha256(index.read_bytes()).hexdigest() == index.with_suffix(".sha256").read_text().strip()
    config["out"] += "-changed"
    config["raw"]["scan"]["rows_per_file"] += 1
    _json(path, config)
    with pytest.raises(StageError, match="incompatible"):
        base._run(path, "build", reuse_index=index)


@pytest.mark.parametrize("version", ["v1", "v2"])
@pytest.mark.parametrize("literary", [
    "The committee carefully reviewed the latest annual report on regional employment in 2024. "
    "Several members raised concerns about the proposed changes to the public transport system. "
    "They agreed to revisit the matter at their next scheduled meeting in September."
], indirect=True, ids=["prose"])
def test_glass_consumes_only_verified_base_and_reports_unfilled_quotas(supplied, version, literary, monkeypatch):
    config, path, *_ = supplied
    config["selection"]["packing_targets"] = {"medium": [768], "long": [2560]}
    digest, manifest, rows = _build(supplied)
    out = Path(config["out"])
    settings = glass.read_config(Path(f"configs/pairwise/glass-{version}.json"))
    settings["base"].update(manifest=str(out / base.MANIFEST), manifest_sha256=digest)
    settings["rtt_perturbation"]["enabled"] = False
    cfg, receipt = out / "glass.json", out / "receipt.json"
    _json(cfg, settings)
    _json(receipt, {"action": "build", "manifest_sha256": digest, "output": manifest["output"]})
    with pytest.raises(StageError, match="replay verification"):
        glass.run(cfg, path, receipt, out / "groups")
    _, verified = base._run(path, "verify", digest)
    _json(receipt, {"action": "verify", "manifest_sha256": digest, "output": verified})
    export = glass.run(cfg, path, receipt, out / "groups")
    report = json.loads((out / "groups" / "manifest.json").read_bytes())
    assert report["mqm_plan"] is None and report["mqm_blocked"] is None
    assert not (out / "groups" / "mqm-plan.json").exists()
    assert report["pool"]["rows"] == len(rows)
    assert sum(report["shortfalls"].values()) == settings["sampling"]["target_pairs"] - len(rows)
    assert sum(report["outcomes"].values()) == len(rows) * 4
    if version == "v2":
        payload = (out / "groups" / "triplets.jsonl").read_bytes()
        assert sha256(payload).hexdigest() == report["triplets"]["sha256"]
        triplets = [json.loads(line) for line in payload.splitlines()]
        assert len(triplets) == report["triplets"]["rows"] > 0
        originals = {r["id"]: r["sides"] for r in rows}
        for item in triplets:
            left, right = originals[item["pair_id"]]
            assert item["source_text"] == left["text"]
            assert item["candidate_text"] != item["original_text"] == right["text"]
            assert not item["preference_eligible"] and item["status"] == "provisional"

        options = json.loads(Path("research/paper/analysis.json").read_bytes())
        options["mqm_benchmark"].update(mode="prepare", approved_plan_sha256=None)
        options.update(sections=["corpus", "perturbations", "shortcuts", "wmt24pp", "mqm"],
                       run_dir=str(out), base=".", base_config=str(path), verification=receipt.name,
                       generation="groups", base_sha256=digest, shortcut_split=triplets[0]["split"])
        with pytest.raises(FileNotFoundError):
            analyze.run(options)
        _json(out / options["receipt"], export)
        calls = []

        def prepare_mqm(config, *, approval):
            calls.append((config["mqm_benchmark"]["mode"], approval))
            return {"prepared": "fixture"}

        monkeypatch.setattr(mqm_benchmark, "run", prepare_mqm)
        directory = analyze.run(options)
        assert calls == [("prepare", None)]
        assert json.loads((directory / "inputs.json").read_bytes())["mqm"]["prepared"] == "fixture"
        results = json.loads((directory / "results.json").read_bytes())
        assert sum(r["n"] for r in results["corpus"]) == len(rows)
        assert sum(r["ok"] for r in results["yield"]) == len(triplets)
        assert sum(r["slots"] for r in results["yield"]) == 4 * len(rows)
        assert sum(r["n"] for r in results["shortcuts"]) == 2 * sum(t["split"] == triplets[0]["split"] for t in triplets)
        assert {r["unit"] for r in results["comparison"]} >= {"WMT group", "WMT segment", "GLASS native"}
        assert (directory / "operations.csv").exists() and (directory / "yield.tex").exists()
        assert all(literary not in f.read_text(encoding="utf-8") for f in directory.iterdir())

        def replay_mqm(config, *, approval):
            assert config["mqm_benchmark"]["mode"] == "report" and approval is None
            private = out / config["mqm_benchmark"]["out"]
            private.mkdir()
            _json(private / "results.json", {"complete": True, "plan_sha256": "fixture",
                                             "summary": [{"scored": 3}]})
            (private / "calibration.tex").write_text("fixture table")
            return {"plan_sha256": "fixture"}

        monkeypatch.setattr(mqm_benchmark, "run", replay_mqm)
        replay = analyze.run(options | {"out": "replay", "mqm_benchmark": options["mqm_benchmark"] | {"mode": "report"}})
        assert json.loads((replay / "results.json").read_bytes())["mqm"] == [{"scored": 3}]
        assert (replay / "mqm.csv").read_text().splitlines() == ["scored", "3"]
        assert (replay / "calibration.tex").read_text() == "fixture table"

        def blocked_mqm(config, *, approval):
            raise mqm_benchmark.RedactionError("unresolved contact")

        monkeypatch.setattr(mqm_benchmark, "run", blocked_mqm)
        live = options["mqm_benchmark"] | {"mode": "live", "approved_plan_sha256": "fixture"}
        with pytest.raises(mqm_benchmark.RedactionError, match="Offline results saved"):
            analyze.run(options | {"out": "partial", "mqm_benchmark": live}, approval="fixture")
        partial = out / "partial"
        assert json.loads((partial / "inputs.json").read_bytes())["mqm"]["status"] == "blocked"
        assert json.loads((partial / "results.json").read_bytes()) == results
        assert not (partial / "calibration.tex").exists()
        monkeypatch.setattr(mqm_benchmark, "run", prepare_mqm)
        with (out / "groups" / "triplets.jsonl").open("ab") as f:
            f.write(b"{}\n")
        with pytest.raises(ValueError, match="artifact mismatch"):
            analyze.run(options | {"out": "tampered"})
        assert not (out / "tampered").exists()
        assert len(calls) == 1


def test_wmt_comparison_keeps_locales_and_recounts_filtered_groups(supplied):
    config, path, *_, raw_paths = supplied
    _json(path, config)
    wmt = raw_paths["wmt24pp", "en-fr_FR.jsonl"]
    segment = {"lp": "en-fr_FR", "domain": "news", "document_id": "d", "is_bad_source": False,
               "source": _words("source", 1100), "target": _words("postedit", 1050), "original_target": "short"}
    digest = _jsonl(wmt, [segment, segment, segment | {"is_bad_source": True}, segment | {"domain": "canary"}])
    manifest = {"tokenizer": {"implementation": "deterministic-fixture"}, "config_sha256": config_settings(path)[1],
                "raw_inputs": [{"source": "wmt24pp", "holdout": True, "sha256": digest,
                                "repo": "f/wmt24pp", "revision": "a" * 40, "path": wmt.name}]}
    rows, dropped = analyze.wmt_comparison(path, manifest, {("en-fr", "native"): [(512, 3000)]})
    segments, documents, native = rows
    assert segments["n"] == 2 and segments["either_gt2048"] == 0
    assert documents["n"] == documents["both_gt2048"] == 1 and documents["median"] == 2202
    assert native["either_gt2048"] == 1 and native["both_gt2048"] == 0
    assert dropped == [{"pair": "en-fr_FR", "bad_source": 1, "canary": 1}]


def test_analysis_checks_round_trip_replay_and_surface_cues():
    edit = {"method": "rtt_multi_hop", "text": "Changed text", "edits": [{"start": 0, "end": 3, "replacement": "Changed"}]}
    assert analyze.edits(edit, "Old text") == ["sentence_replacement"]
    with pytest.raises(ValueError, match="splice mismatch"):
        analyze.edits(edit, "Old variant")
    assert analyze.cues("abcdefgh" * 3, 5, 10)["repetition"] > analyze.cues("abcdefghijklmnop", 5, 10)["repetition"]


def test_glass_split_preserves_transitive_work_and_shared_passages():
    config = glass.read_config(Path("configs/pairwise/glass-v1.json"))
    rows = []
    for i in range(40):
        sides = inputs.sides_for(("de", "fr"), inputs.CX_ROLES, ("shared " * 12 if i in (1, 2) else f"left {i}", f"right {i}"))
        rows.append(base._record(cx.SOURCE, sides, "segment", inputs.CX_ALIGNMENT,
                                 {"work_fingerprint": base.fingerprint(max(1, i))}, False, (20, 12)))
    chosen = glass.select(rows, config)
    assert len({chosen[r["id"]] for r in rows[:3]}) == 1
    assert {split for _, split in chosen.values()} == {"train", "validation", "test"}
    assert chosen == glass.select(reversed(rows), config)


@pytest.mark.parametrize("extra_holdout_text", [{"de": "x" * (8 * 1024 * 1024)}], indirect=True)
def test_large_legal_holdout_protects_matching_training_act(supplied, extra_holdout_text):
    _, manifest, _ = _build(supplied)
    assert manifest["source_eligibility"]["multi_eurlex"]["holdout_short"] >= 1


def test_oversized_legal_holdout_fails_closed(supplied, monkeypatch):
    monkeypatch.setattr(inputs, "MULTI_EURLEX_HOLDOUT_LINE_BYTES", 32)
    with pytest.raises(StageError, match="oversized MultiEURLEX holdout row: dev.jsonl:1"):
        _build(supplied)


def test_new_seven_source_base_replays_from_pins_and_counts_exact_boundaries(supplied, capsys):
    config, config_path, _, _, raw_paths = supplied
    digest, manifest, rows = _build(supplied)
    assert set(manifest["training_sources"]) == {row["source"] for row in rows} == set(SOURCES)
    assert {row["split"] for row in rows} == {"train"}
    assert manifest["status"] == "built_not_independently_approved"
    assert manifest["holdout"]["pinned_raw_rows_by_scope"] == {
        "multi_eurlex_dev_test": 2, "opus100_test": 1, "wmt24pp_all": 1,
    }
    assert manifest["holdout"]["final_selected_overlaps"] == 0
    assert manifest["source_eligibility"]["un_pc"]["over_8192_excluded"] == 1
    assert manifest["source_eligibility"]["un_pc"]["holdout_short"] == 1
    assert manifest["source_eligibility"]["multi_eurlex"]["holdout_short"] >= 1
    assert manifest["source_eligibility"]["opus100"]["holdout_short"] == 1
    un = {row["length"]["count"]: row["tier"] for row in rows if row["source"] == "un_pc"}
    assert un == {512: "short", 513: "medium", 2048: "medium", 2049: "long", 8192: "long"}
    assert all(row["length"]["sides"] == [_count(side["text"]) for side in row["sides"]] for row in rows)
    assert {"fr-en", "de-fr"} == {row["pair"] for row in rows if row["source"] in {"par3", "wikimedia_cx"}}
    bundle, = [row for row in rows if row["origin"] == base.BUNDLE]
    assert bundle["tier"] == "long"
    member_keys = {leaf["id"] for leaf in bundle["provenance"]["members"]}
    assert len(member_keys) == 5 and member_keys.isdisjoint(row["id"] for row in rows)
    assert manifest["wikimedia_scan"]["counts"]["paired_dump_section"] == 1
    lanes = manifest["ordered_pair_yields"]
    assert lanes["un_pc"]["en-pt"] == {
        tier: dict.fromkeys(lanes["un_pc"]["en-fr"][tier], 0) for tier in ("short", "medium", "long")
    }
    assert set(lanes["par3"]) == {"fr-en"}
    assert set(lanes["opus100"]) == {"en-fr"}
    assert len(lanes["wikimedia_cx"]) == 56
    assert lanes["wikimedia_cx"]["de-fr"]["short"]["retained_genuine"] == 1
    assert lanes["wikimedia_cx"]["fr-de"]["short"]["eligible_genuine"] == 0
    assert lanes["un_pc"]["en-fr"]["short"] == {
        "eligible_genuine": 2, "eligible_bundled": 0, "available_genuine": 1,
        "retained_genuine": 1, "retained_bundled": 0,
        "available_genuine_not_retained": 0, "eligible_bundled_not_retained": 0,
    }
    assert lanes["scielo"]["en-es"]["short"]["available_genuine_not_retained"] == 5
    assert lanes["scielo"]["en-es"]["long"]["eligible_bundled"] == lanes["scielo"]["en-es"]["long"]["retained_bundled"] == 1
    assert manifest["source_eligibility"]["scielo"]["shortage_long"] == 1
    base.main(["verify", "--config", str(config_path), "--manifest-sha256", digest])
    assert json.loads(capsys.readouterr().out)["output"] == manifest["output"]
    assert not list(Path(config["raw"]["root"]).glob("*.json*"))  # no old manifest or rows were supplied
    path = raw_paths["opus100", "en-fr/test-00000-of-00001.parquet"]
    path.write_bytes(path.read_bytes() + b"tampered fixture bytes")
    with pytest.raises(StageError, match="pinned original raw input invalid"):
        base._run(config_path, "verify", digest)


@pytest.mark.parametrize(("supplied", "medium_count"), [(12, 2), (8, 1)], indirect=["supplied"])
def test_seven_source_bundle_caps_are_separate_but_surplus_is_shared(supplied, medium_count):
    config, path, *_ = supplied
    settings = config["selection"]
    settings["targets"]["medium"] = 3
    settings["max_bundles_per_source"] = {"medium": 2, "long": 1}
    digest, manifest, rows = _build(supplied)
    bundles = [row for row in rows if row["origin"] == base.BUNDLE]
    assert all(row["source"] == "scielo" for row in bundles)
    assert sorted(row["tier"] for row in bundles) == ["long", *(["medium"] * medium_count)]
    members = [leaf["id"] for bundle in bundles for leaf in bundle["provenance"]["members"]]
    assert len(members) == len(set(members)) == 5 + 2 * medium_count
    assert set(members).isdisjoint(row["id"] for row in rows)
    assert manifest["policies"]["selection"] == settings
    assert base._run(path, "verify", digest)[1] == manifest["output"]


@pytest.mark.parametrize("caps", [{"long": 1}, {"medium": True, "long": 1},
                                  {"medium": 1, "long": 2001}, {"medium": 1, "long": -1}])
def test_config_requires_both_bounded_bundle_caps(supplied, caps):
    config, path, *_ = supplied
    config["selection"]["max_bundles_per_source"] = caps
    _json(path, config)
    with pytest.raises(StageError, match="bundle limits"):
        config_settings(path)


@pytest.mark.parametrize(("expanded", "floor", "error"), [
    (False, 1, "selection"),
    (True, True, "bundle floor"),
    (True, 3, "bundle floor"),
])
def test_config_validates_optional_long_bundle_floor(supplied, expanded, floor, error):
    config, path, *_ = supplied
    if expanded:
        config["selection"]["packing_targets"] = {"medium": [768], "long": [2560]}
    config["selection"]["min_long_bundles_per_source"] = floor
    _json(path, config)
    with pytest.raises(StageError, match=error):
        config_settings(path)


@pytest.mark.parametrize("supplied", [12], indirect=True)
def test_bundle_floor_shortfall_is_reported_after_replay(supplied):
    config, path, *_ = supplied
    config["selection"]["packing_targets"] = {"medium": [768], "long": [2560]}
    config["selection"]["targets"]["long"] = 0
    config["selection"]["min_long_bundles_per_source"] = 2
    digest, manifest, rows = _build(supplied)
    retained = Counter(r["source"] for r in rows if r["tier"] == "long" and r["origin"] == base.BUNDLE)
    assert retained["scielo"] == 1
    for source, receipt in manifest["source_eligibility"].items():
        assert receipt["shortage_long"] == 0
        assert receipt["retained_bundled_long"] == retained[source]
        assert receipt["shortage_long_bundle_floor"] == 2 - retained[source]
    assert base._run(path, "verify", digest)[1] == manifest["output"]


@pytest.mark.parametrize("bad", ["missing_wikimedia_pin", "missing_holdout_pin", "candidate_capture", "missing_shard_pin",
                                 "bad_dump_digest", "candidate_holdout", "missing_scope", "all_wikimedia_held"])
def test_required_dump_and_holdout_pins_do_not_allow_fallback(supplied, bad):
    config, path, held, wiki_pin, _ = supplied
    wiki, hold = config["wikimedia"], config["holdout"]
    if bad == "missing_wikimedia_pin":
        wiki["capture_sha256"] = None
        reason = "Wikimedia dump capture requires"
    elif bad == "missing_holdout_pin":
        hold["sha256"] = None
        reason = "external holdout requires"
    elif bad == "candidate_capture":
        wiki["capture_sha256"] = _json(Path(wiki["capture_file"]), {"candidate_only": True})
        reason = "not candidates"
    elif bad == "missing_shard_pin":
        wiki["capture_sha256"] = _json(Path(wiki["capture_file"]), wiki_pin | {"dumps": {}})
        reason = "cover every inventoried local dump"
    elif bad == "bad_dump_digest":
        wiki["capture_sha256"] = _json(Path(wiki["capture_file"]), wiki_pin | {"dumps": {AGGREGATE: "a" * 64}})
        reason = "Wikimedia CX input size or hash mismatch"
    elif bad == "candidate_holdout":
        held[0]["candidate_only"] = True
        hold["sha256"] = _jsonl(Path(hold["file"]), held)
        reason = "candidate artifacts are not holdout evidence"
    elif bad == "missing_scope":
        hold["sha256"] = _jsonl(Path(hold["file"]), held[1:])
        reason = "required-scope coverage differs"
    else:
        held[0]["sides"] = [{"language": lang, "text": text} for lang, text in zip(("de", "fr"), CX_TEXTS, strict=True)]
        hold["sha256"] = _jsonl(Path(hold["file"]), held)
        reason = "zero Wikimedia dump rows retained"
    _json(path, config)
    with pytest.raises((StageError, ValueError), match=reason):
        base._run(path, "build")
    assert not (Path(config["out"]) / base.MANIFEST).exists()


def test_cx_dump_groups_alignment_filters_and_unverified_provenance(supplied):
    config, path, held, _, _ = supplied
    config["selection"]["targets"]["short"] = 2
    wiki = config["wikimedia"]
    sections = [
        _section(1, "mwZ", *CX_TEXTS),
        _section(2, "mwLang", "日本語の直接翻訳", "中文直接翻译", lane=("ja", "zh")),
        _section(1, "mwA", " ".join(["Eigenständig"] * 512), " ".join(["Autonome"] * 512), mt="Différent"),
        _section(1, "raw", "Deutscher Artikel", "Entrée française", mt="ENTRÉE française !"),
        _section(1, "copy", "Copied text", "copied text."),
        _section(1, "unpaired", "Einseitig", ""),
        _section(1, "malformed", "Guter Ausgang", "Bonne traduction") | {"mt": {"content": []}},
        _section(1, "dup", "Eins", "Un"),
        _section(1, "dup", "Zwei", "Deux"),
    ]
    capture = _dump_inputs(Path(wiki["dump_dir"]), sections)
    wiki["capture_sha256"] = _json(Path(wiki["capture_file"]), capture)
    _, manifest, rows = _build(supplied)
    cx_rows = [row for row in rows if row["source"] == cx.SOURCE]
    assert {(row["pair"], row["tier"]) for row in cx_rows} == {("de-fr", "short"), ("de-fr", "medium"), ("ja-zh", "short")}
    for row in cx_rows:
        provenance = row["provenance"]
        detail = provenance["source_detail"]
        assert provenance["path"] == AGGREGATE and detail["dump_sha256"] == capture["dumps"][AGGREGATE]
        assert detail["target_editing_origin"] == "unknown"
        assert not {"license", "revision_id", "human_corroboration"} & detail.keys()
        assert row["sides"][1]["role"] == "cx_user_target" and row["merged"] is False
        source, = provenance["raw_location"]
        assert provenance["constituents"][0]["key"] == sections[source - 1]["id"].split("/")[1]
        if row["pair"] == "ja-zh":
            assert source == 2 and provenance["constituents"][0]["mt_status"] == "raw_mt_not_recorded"
    counts = manifest["wikimedia_scan"]["counts"]
    assert {key: counts[key] for key in ("section_duplicate_id", "section_raw_mt_identity", "section_source_copy",
                                         "section_unpaired", "section_mt_unverifiable")} == {
        "section_duplicate_id": 2, "section_raw_mt_identity": 1, "section_source_copy": 1, "section_unpaired": 1,
        "section_mt_unverifiable": 1,
    }
    # A protected section quarantines its compatible sibling from the same translation, not another direction.
    hold = config["holdout"]
    held[0]["sides"] = [{"language": lang, "text": text} for lang, text in zip(("de", "fr"), CX_TEXTS, strict=True)]
    hold["sha256"] = _jsonl(Path(hold["file"]), held)
    config["out"] = str(Path(config["out"]).with_name("b"))
    _, _, filtered = _build(supplied)
    assert [row["pair"] for row in filtered if row["source"] == cx.SOURCE] == ["ja-zh"]


def test_marker_free_bundle_is_held_and_forged_lineage_is_rejected(supplied):
    config, path, held, _, _ = supplied
    _, manifest, rows = _build(supplied)
    bundle, = [row for row in rows if row["origin"] == base.BUNDLE]
    out = Path(config["out"])
    separator = bundle["provenance"]["separator"]
    held[0]["sides"] = [side | {"text": side["text"].replace(separator, " \n ")} for side in bundle["sides"]]
    bundle["provenance"]["members"][0]["output_char_spans"][0][0] += 1
    rows_path = out / base.ROWS
    manifest["output"]["sha256"] = _jsonl(rows_path, rows)
    manifest["output"]["bytes"] = rows_path.stat().st_size
    forged = _json(out / base.MANIFEST, manifest)
    with pytest.raises(StageError, match="member span or explicit boundary"):
        base._run(path, "verify", forged)
    config["out"] = str(out.with_name("b"))
    config["holdout"]["sha256"] = _jsonl(Path(config["holdout"]["file"]), held)
    digest, limited, rows = _build(supplied)
    assert not any(row["origin"] == base.BUNDLE for row in rows)
    assert limited["source_eligibility"]["scielo"]["selected_quarantined_after_join"] == 1
    yields = limited["ordered_pair_yields"]["scielo"]["en-es"]["long"]
    assert (yields["eligible_bundled"], yields["retained_bundled"], yields["eligible_bundled_not_retained"]) == (1, 0, 1)
    assert base._run(path, "verify", digest)[1] == limited["output"]


def test_verify_rejects_re_pinned_boolean_in_numeric_manifest_field(supplied):
    config, path, *_ = supplied
    digest, manifest, _ = _build(supplied)
    assert type(manifest["holdout"]["final_selected_overlaps"]) is int
    manifest["holdout"]["final_selected_overlaps"] = False
    forged = _json(Path(config["out"]) / base.MANIFEST, manifest)
    assert forged != digest
    with pytest.raises(StageError, match="replay from pinned evidence differs"):
        base._run(path, "verify", forged)
