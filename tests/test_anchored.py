"""Anchor-based multi-language pipeline tests (no network; replay backend for LLM tiers)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from synth_mqm import anchored, cli
from synth_mqm.llm_perturb import select_op_sentences
from synth_mqm.pipeline import IMPROVE_PROMPT_VERSION, PERTURB_PROMPT_VERSION

EN_TEXT = (
    "The treaty was signed in 1984 by Oxford scholars and local officials. "
    "The Danube committee later published a long report about the river valley, but it did not mention the old bridge."
)
CS_TEXT = (
    "Smlouva byla podepsána v roce 1984 na konferenci Oxford a místní úředníci ji podpořili. "
    "Výbor Danube později vydal dlouhou zprávu o údolí řeky, ale nezmínil se o starém mostě."
)
DE_TEXT = (
    "Der Vertrag wurde 1984 auf der Konferenz Oxford unterzeichnet und die örtlichen Beamten unterstützten ihn. "
    "Das Komitee Danube veröffentlichte später einen langen Bericht über das Flusstal, aber es erwähnte die alte Brücke nicht."
)


def _make_doc(doc_id: str, lang: str, target: str, mt: str):
    return {
        "doc_id": doc_id, "source_lang": "en", "target_lang": lang,
        "source_text": EN_TEXT, "target_text": target, "mt_text": mt,
        "meta": {
            "translationId": doc_id, "sourceTitle": "Test Article", "targetTitle": f"Test Article ({lang})",
            "sourceURL": "https://en.wikipedia.org/wiki/Test_Article",
            "targetURL": f"https://{lang}.wikipedia.org/wiki/Test_Article",
            "publishedDate": "20200101000000", "sourceRevisionId": "100", "targetRevisionId": "200",
        },
        "sections": [{"seq": 0, "section_id": "s0", "source": EN_TEXT, "mt": mt, "mt_engine": "TestMT", "target": target}],
        "stats": {
            "n_records": 1, "n_nonempty_sections": 1, "n_source_sections": 1, "n_target_sections": 1, "n_mt_sections": 1,
            "source_words": len(EN_TEXT.split()), "target_words": len(target.split()), "mt_words": len(mt.split()),
            "source_chars": len(EN_TEXT), "target_chars": len(target),
            "mt_coverage_sections": 1.0, "mt_coverage_words": 1.0, "target_source_length_ratio": 1.0,
            "pe_edit_rate_mt_to_target": 0.2, "source_sentences_approx": 2, "target_sentences_approx": 2,
            "mt_engines": {"TestMT": 1},
        },
    }


def _write_toy_data(tmp_path: Path):
    data_dir = tmp_path / "data"
    (data_dir / "processed").mkdir(parents=True)
    cs_target = CS_TEXT.replace("ji podpořili", "ji nepodpořili", 1)  # differs from raw MT slightly
    cs_mt = CS_TEXT
    de_target = DE_TEXT
    de_mt = DE_TEXT
    for lang, target, mt, doc_id in (("cs", cs_target, cs_mt, "c1"), ("de", de_target, de_mt, "d1")):
        doc = _make_doc(doc_id, lang, target, mt)
        with (data_dir / "processed" / f"cx_en2{lang}_docs.jsonl").open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(doc, ensure_ascii=False) + "\n")
    return data_dir


def _write_fixture(tmp_path: Path, data_dir: Path):
    anchor_id = "en:test-article"
    fixture = tmp_path / "replay.jsonl"
    entries = []
    for lang, target in (("cs", CS_TEXT.replace("ji podpořili", "ji nepodpořili", 1)), ("de", DE_TEXT)):
        doc_id = f"{anchor_id}:{lang}"
        rid_imp = f"improve:en2{lang}:{doc_id}:{IMPROVE_PROMPT_VERSION}"
        orig = target[:12]
        improved = orig + " " + target[12:]
        entries.append({"request_id": rid_imp, "response": {"doc_id": doc_id, "improved_text": improved, "edits": [{
            "original": orig, "improved": orig + " ", "category": "fluency/grammar",
            "severity": "minor", "reason": "test minimal edit",
        }]}})
        sentence = select_op_sentences(target, ["negation"], 13, doc_id)["negation"]
        words = sentence.split(" ")
        edited = words[0] + " ne " + " ".join(words[1:])
        rid_pert = f"perturb:en2{lang}:{doc_id}:negation:{PERTURB_PROMPT_VERSION}"
        entries.append({"request_id": rid_pert, "response": {"edited_sentence": edited, "note": "test negation"}})
    fixture.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n", encoding="utf-8")
    return fixture


def _config(tmp_path: Path, data_dir: Path, fixture: Path, **overrides):
    cfg = {
        "name": "anchored-toy", "anchor_lang": "en", "languages": ["cs", "de"], "seed": 13,
        "acquisition": {"source": "wikipedia_cx", "use_processed_docs": True, "use_pilot_docs": False, "fetch_missing": False},
        "anchors": {
            "mode": "titles", "count": 1, "titles": ["Test Article"],
            "topic_overrides": {"Test Article": "Science & technology"},
            "min_target_languages": 2, "min_source_words": 5, "min_target_words": 5, "min_target_sections": 1,
            "max_metadata_lookups": 1,
        },
        "perturbation": {
            "deterministic_ops": "all",
            "anchored_ops": ["num_swap", "ne_swap", "sentence_delete", "sentence_duplicate", "sentence_truncate", "untranslated_insert"],
            "llm_ops": ["negation"], "doc_stress_ops": "all",
        },
        "llm": {"backend": "replay", "model": "replay", "replay_file": str(fixture)},
        "output": {"out_dir": None},
    }
    cfg.update(overrides)
    p = tmp_path / "anchored.json"
    p.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    return p


def test_anchored_config_validation_and_default_config(tmp_path):
    default_cfg = anchored.load_anchored_config(Path(__file__).parent / "fixtures" / "legacy_configs" / "anchored-en.json")
    assert default_cfg["anchor_lang"] == "en"
    assert default_cfg["languages"] == ["cs", "de"]
    assert default_cfg["llm"]["improve_anchor_lang"] is False
    bad = tmp_path / "bad_improve.json"
    bad.write_text(json.dumps({"name": "x", "anchor_lang": "en", "languages": ["cs"], "llm": {"improve_anchor_lang": True}}), encoding="utf-8")
    with pytest.raises(ValueError, match="improve_anchor_lang"):
        anchored.load_anchored_config(bad)
    bad2 = tmp_path / "bad_lang.json"
    bad2.write_text(json.dumps({"name": "x", "anchor_lang": "en", "languages": ["en"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="anchor language"):
        anchored.load_anchored_config(bad2)


def test_truncate_and_number_plan_helpers():
    tr = anchored._truncate_sentence("The Danube committee later published a long report about the river valley, but it did not mention the old bridge.")
    assert tr is not None
    new_sent, removed, k, total = tr
    assert new_sent == "The Danube committee later published a long report about the river valley."
    assert removed.startswith("but ") and 0.45 <= k / total <= 0.9
    rng = __import__("random").Random(1)
    mutated = anchored._mutate_number_token("1984", rng)
    assert mutated is not None and len(mutated) == 4 and mutated != "1984" and mutated.isdigit()
    aligned = anchored._find_aligned_sentence(CS_TEXT, "Danube")
    assert aligned is not None and "Danube" in aligned.text
    assert anchored._find_aligned_sentence(CS_TEXT, "1984") is not None


def test_anchored_build_e2e_replay(tmp_path, monkeypatch):
    # explicit titles with topic_overrides must never trigger Wikipedia metadata lookups
    def _no_lookup(data_dir, title):
        raise AssertionError(f"unexpected metadata lookup for {title!r}")

    monkeypatch.setattr(anchored, "_classify_anchor", _no_lookup)
    data_dir = _write_toy_data(tmp_path)
    fixture = _write_fixture(tmp_path, data_dir)
    cfg_path = _config(tmp_path, data_dir, fixture)
    out = tmp_path / "out"
    rc = cli.main([
        "build-anchored", "--config", str(cfg_path), "--data-dir", str(data_dir), "--out-dir", str(out),
    ])
    assert rc == 0, (out / "failures.jsonl").read_text(encoding="utf-8") if (out / "failures.jsonl").exists() else ""
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset_type"] == "anchored"
    assert manifest["anchor_lang"] == "en" and manifest["languages"] == ["cs", "de"]
    assert manifest["llm"]["backend"] == "replay" and manifest["llm"]["model"] == "replay"
    assert manifest["prompt_versions"] == {"improve": IMPROVE_PROMPT_VERSION, "perturb": PERTURB_PROMPT_VERSION}
    assert len(manifest["anchors"]) == 1
    anchor = manifest["anchors"][0]
    assert anchor["anchor_id"] == "en:test-article" and anchor["topic"] == "Science & technology"
    assert anchor["languages"] == ["cs", "de"]

    rows = [json.loads(line) for line in (out / "candidates.jsonl").open(encoding="utf-8")]
    docs = [json.loads(line) for line in (out / "documents.jsonl").open(encoding="utf-8")]
    plans = [json.loads(line) for line in (out / "plans.jsonl").open(encoding="utf-8")]
    assert len(docs) == 3  # en anchor + cs + de
    assert {d["lang"] for d in docs} == {"en", "cs", "de"}
    # unique record ids
    rids = [r["record_id"] for r in rows]
    assert len(rids) == len(set(rids))

    # English anchor rows: clean, perturbed English, stress — never improved / translated
    en_rows = [r for r in rows if r["lang"] == "en"]
    en_kinds = {r["candidate_kind"] for r in en_rows}
    assert en_kinds <= {"anchor_clean", "anchor_perturbed", "anchor_doc_stress"}
    assert "anchor_clean" in en_kinds and "anchor_perturbed" in en_kinds and "anchor_doc_stress" in en_kinds
    assert not [r for r in rows if r["lang"] == "en" and r["candidate_kind"] in ("agent_improved", "cx_pe", "cx_mt", "llm_perturbed", "perturbed", "doc_stress")]
    # validator must reject an English "perturbed"/"llm_perturbed" style row even if otherwise well-formed
    val_spec_check = _load_validator_module()
    import shutil as _shutil

    bad_dir = tmp_path / "out_bad_en"
    _shutil.copytree(out, bad_dir)
    bad_rows = [json.loads(line) for line in (bad_dir / "candidates.jsonl").open(encoding="utf-8")]
    for r in bad_rows:
        if r["lang"] == "en" and r["candidate_kind"] == "anchor_perturbed":
            r["candidate_kind"] = "perturbed"
            break
    with (bad_dir / "candidates.jsonl").open("w", encoding="utf-8") as fh:
        for r in bad_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    bad_errs = val_spec_check.validate(bad_dir)
    assert any("must not exist for the anchor language" in e for e in bad_errs)
    # validator must detect a tampered plans.jsonl hash
    bad_dir2 = tmp_path / "out_bad_plans"
    _shutil.copytree(out, bad_dir2)
    with (bad_dir2 / "plans.jsonl").open("a", encoding="utf-8") as fh:
        fh.write("\n")
    bad_errs2 = val_spec_check.validate(bad_dir2)
    assert any("manifest sha256 mismatch for plans.jsonl" in e for e in bad_errs2)
    # validator must detect a plan that is not applied on the anchor language (shared-plan contract)
    bad_dir3 = tmp_path / "out_bad_plan_share"
    _shutil.copytree(out, bad_dir3)
    bad_plans = [json.loads(line) for line in (bad_dir3 / "plans.jsonl").open(encoding="utf-8")]
    tampered_pid = None
    for p in bad_plans:
        if p["op"] != "untranslated_insert":
            p["languages"]["en"]["status"] = "fallback_local:tampered"
            tampered_pid = p["plan_id"]
            break
    assert tampered_pid is not None
    with (bad_dir3 / "plans.jsonl").open("w", encoding="utf-8") as fh:
        for p in bad_plans:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    bad_errs3 = val_spec_check.validate(bad_dir3)
    assert any("must be applied on anchor language 'en'" in e for e in bad_errs3)
    clean = next(r for r in en_rows if r["candidate_kind"] == "anchor_clean")
    assert clean["annotations"]["label_status"] == "anchor_reference"
    assert clean["candidate_text"] == EN_TEXT
    # untranslated_insert must not be applied to the English anchor
    assert not [r for r in en_rows if r.get("perturbation") == "untranslated_insert"]

    # Target-language rows: DEFAULT/MT/BETTER/perturbed/LLM-perturbed/doc stress + anchored plans
    for lang in ("cs", "de"):
        lrows = [r for r in rows if r["lang"] == lang]
        kinds = {r["candidate_kind"] for r in lrows}
        assert {"cx_pe", "cx_mt", "agent_improved", "perturbed", "llm_perturbed", "doc_stress"} <= kinds
        better = [r for r in lrows if r["candidate_kind"] == "agent_improved"]
        assert len(better) == 1 and better[0]["provenance"]["improver"] == "replay"
        assert better[0]["anchor_id"] == "en:test-article" and better[0]["topic"] == "Science & technology"
        llm = [r for r in lrows if r["candidate_kind"] == "llm_perturbed"]
        assert len(llm) == 1 and llm[0]["op"] == "negation" and llm[0]["annotations"]["label_status"] == "llm_generated_pending_audit"
        stress = [r for r in lrows if r["candidate_kind"] == "doc_stress"]
        assert 3 <= len(stress) <= 6  # single-doc language sample lacks unrelated/gibberish pools
        anchored_rows = [r for r in lrows if r["candidate_kind"] == "perturbed" and r.get("anchor_scope") == "anchored"]
        assert anchored_rows, "expected anchored plan rows for target language"
        assert all(r.get("plan_id") for r in anchored_rows)
        # anchored rows reference plans; every plan except untranslated_insert (target-only by design)
        # is instantiated on the English anchor as well (shared plan_id across languages)
        en_plan_ids = {r.get("plan_id") for r in en_rows if r.get("plan_id")}
        target_plan_ids = {r["plan_id"] for r in anchored_rows}
        assert target_plan_ids <= {p["plan_id"] for p in plans}
        assert {pid for pid in target_plan_ids if not pid.endswith(":untranslated_insert")} <= en_plan_ids
        assert not [r for r in en_rows if r.get("plan_id", "").endswith(":untranslated_insert")]
        # anchored plan rows: error span matches candidate text slice
        for r in anchored_rows:
            e = r["annotations"]["errors"][0]
            assert r["candidate_text"][e["span_start"]:e["span_end"]] == (e.get("span_text") or "")

    # plans: num_swap / sentence_delete / sentence_duplicate / sentence_truncate / untranslated_insert / ne_swap where alignable
    plan_ops = {p["op"] for p in plans}
    assert {"num_swap", "sentence_delete", "sentence_duplicate", "sentence_truncate", "untranslated_insert"} <= plan_ops
    num_plan = next(p for p in plans if p["op"] == "num_swap")
    assert num_plan["token"] == "1984" and num_plan["new_token"] != "1984" and len(num_plan["new_token"]) == 4
    assert all(isinstance(v, dict) and v.get("status") == "applied" for k, v in num_plan["languages"].items() if k in ("en", "cs", "de"))
    ins_plan = next(p for p in plans if p["op"] == "untranslated_insert")
    assert ins_plan["fragment"] and ins_plan["languages"]["en"]["status"] == "skipped_anchor_lang"

    # reader renders anchored mode with provenance banner & anchor badges
    html = (out / "reader.html").read_text(encoding="utf-8")
    assert "ANCHORED dataset" in html and "anchor: en:test-article" in html and "REPLAY" in html

    # validator accepts the anchored dataset
    assert _load_validator_module().validate(out) == []

    # manifest hashes match files
    import hashlib
    for fname in ("documents.jsonl", "candidates.jsonl", "plans.jsonl"):
        assert manifest["files"][fname]["sha256"] == hashlib.sha256((out / fname).read_bytes()).hexdigest()


def test_anchored_no_llm_and_fetch_missing_error(tmp_path):
    data_dir = _write_toy_data(tmp_path)
    fixture = _write_fixture(tmp_path, data_dir)
    cfg_path = _config(tmp_path, data_dir, fixture)
    out = tmp_path / "out_nollm"
    rc = cli.main(["build-anchored", "--config", str(cfg_path), "--data-dir", str(data_dir), "--out-dir", str(out), "--no-llm"])
    assert rc == 0
    rows = [json.loads(line) for line in (out / "candidates.jsonl").open(encoding="utf-8")]
    kinds = {r["candidate_kind"] for r in rows}
    assert "agent_improved" not in kinds and "llm_perturbed" not in kinds
    assert {"anchor_clean", "anchor_perturbed", "anchor_doc_stress", "cx_pe", "perturbed", "doc_stress"} <= kinds
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"]["no_llm"] is True and manifest["llm"]["backend"] == "none"

    # missing language docs -> helpful error when fetch_missing is off
    cfg2 = _config(tmp_path, data_dir, fixture, languages=["cs", "fr"])
    rc2 = cli.main(["build-anchored", "--config", str(cfg2), "--data-dir", str(data_dir), "--out-dir", str(tmp_path / "out2"), "--no-llm"])
    assert rc2 == 1


def _load_validator_module():
    import importlib.util

    repo = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("validate_dataset", repo / "scripts" / "validate_dataset.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_alignment_rejects_citation_templates_and_token_boundaries():
    # citation/template-like lines are never used for anchored sentence alignment
    text_cit = "↑ Zimbabwe approves Covaxin, first in Africa. The committee met in 1984 and published a report."
    assert anchored._find_aligned_sentence(text_cit, "Zimbabwe") is None
    assert anchored._find_aligned_sentence(text_cit, "1984") is not None
    # word-boundary token matching: "Barents" must not match inside "Barentssee"/"Barentsovu"
    assert anchored._token_count("Die Barentssee ist ein Meer.", "Barents") == 0
    assert anchored._token_count("Die Barentssee liegt an der Barents.", "Barents") == 1
    assert anchored._token_span("Die Barentssee ist ein Meer.", "Barents") is None
    assert anchored._token_span("Die Barentssee liegt an der Barents.", "Barents") == (28, 35)
    # template markers are filtered from plan sentences
    assert anchored._is_prose_like("↑ Zimbabwe approves Covaxin, first in Africa.") is False
    assert anchored._is_prose_like("Fehler bei Vorlage * Parametername unbekannt (Vorlage:Cite book)") is False
    assert anchored._is_prose_like("The committee met in 1984 and published a report about the valley.") is True
    # abbreviation-split fragments are not used as anchored loci
    de_abbr = "Nach dem Brand von 1768 wurde in der St. Petersburger Baukommission ein Plan erstellt."
    assert anchored._find_aligned_sentence(de_abbr, "1768") is None
    assert anchored._ends_with_abbreviation("Nach dem Brand von 1768 wurde in der St.") is True
    assert anchored._ends_with_abbreviation("Alexandra II.") is False
    assert anchored._ends_with_abbreviation("The committee met in 1984.") is False


def test_unique_anchor_ids_for_slug_collisions():
    used: set[str] = set()
    a = anchored._unique_anchor_id("C++", "en", used)
    b = anchored._unique_anchor_id("C", "en", used)
    c = anchored._unique_anchor_id("日本語", "en", used)
    assert len({a, b, c}) == 3 and all(x.startswith("en:") for x in (a, b, c))


def test_output_out_dir_from_config_topics_mode_and_anchor_lang_validation(tmp_path, monkeypatch):
    def _no_lookup(data_dir, title):
        raise AssertionError(f"unexpected metadata lookup for {title!r}")

    monkeypatch.setattr(anchored, "_classify_anchor", _no_lookup)
    data_dir = _write_toy_data(tmp_path)
    fixture = _write_fixture(tmp_path, data_dir)
    cfg_path = _config(tmp_path, data_dir, fixture)
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    # topics mode + override topic matches requested topic, output.out_dir from config is honored
    raw["anchors"].update({"mode": "topics", "topics": ["Science & technology"], "titles": [], "count": 1})
    raw["output"]["out_dir"] = str(tmp_path / "from_config_out")
    cfg_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    rc = cli.main(["build-anchored", "--config", str(cfg_path), "--data-dir", str(data_dir), "--no-llm"])
    assert rc == 0
    out = tmp_path / "from_config_out"
    assert (out / "manifest.json").exists()
    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert m["anchors"][0]["topic"] == "Science & technology"
    assert m["selection"]["metadata_error"] is None
    # funnel stats are real counts, not fabricated totals
    assert m["funnel"]["docs_passing_filters"] <= m["funnel"]["docs_in_pilot"]
    # auto mode also resolves topic_overrides without metadata lookups
    raw_auto = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw_auto["anchors"].update({"mode": "auto", "topics": [], "titles": [], "count": 1})
    raw_auto["output"]["out_dir"] = str(tmp_path / "from_auto_out")
    cfg_path.write_text(json.dumps(raw_auto, ensure_ascii=False), encoding="utf-8")
    rc_auto = cli.main(["build-anchored", "--config", str(cfg_path), "--data-dir", str(data_dir), "--no-llm"])
    assert rc_auto == 0
    m_auto = json.loads((tmp_path / "from_auto_out" / "manifest.json").read_text(encoding="utf-8"))
    assert m_auto["anchors"][0]["topic"] == "Science & technology"
    assert m_auto["selection"]["metadata_error"] is None
    cfg_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    # non-English anchor_lang is rejected
    bad = tmp_path / "bad_anchor_lang.json"
    raw2 = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw2["anchor_lang"] = "de"
    bad.write_text(json.dumps(raw2), encoding="utf-8")
    with pytest.raises(ValueError, match="anchor_lang"):
        anchored.load_anchored_config(bad)


def test_deterministic_ops_subset_builds_only_active_anchored_plans_and_validates(tmp_path):
    data_dir = _write_toy_data(tmp_path)
    fixture = _write_fixture(tmp_path, data_dir)
    cfg_path = _config(tmp_path, data_dir, fixture)
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw["perturbation"]["deterministic_ops"] = ["num_swap"]
    cfg_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "out_subset"
    rc = cli.main(["build-anchored", "--config", str(cfg_path), "--data-dir", str(data_dir), "--out-dir", str(out), "--no-llm"])
    assert rc == 0
    plans = [json.loads(line) for line in (out / "plans.jsonl").open(encoding="utf-8")]
    assert [p["op"] for p in plans] == ["num_swap"]
    rows = [json.loads(line) for line in (out / "candidates.jsonl").open(encoding="utf-8")]
    assert [r for r in rows if r["candidate_kind"] == "anchor_perturbed" and r["perturbation"] != "num_swap"] == []
    assert _load_validator_module().validate(out) == []


def test_fetch_language_docs_from_wikimedia_wiring(tmp_path, monkeypatch):
    calls: dict = {}

    def fake_meta(src, tgt, cache_path=None):
        calls["meta"] = (src, tgt, str(cache_path))
        Path(cache_path).write_text("[]", encoding="utf-8")
        return []

    def fake_dump(src, tgt, out_dir, snapshot=None):
        p = Path(out_dir) / f"cx-corpora.{src}2{tgt}.text.json.gz"
        p.write_bytes(b"x")
        calls["dump"] = snapshot
        return p, "20261211"

    monkeypatch.setattr(anchored.cx, "fetch_published_translations", fake_meta)
    monkeypatch.setattr(anchored.cx, "download_dump", fake_dump)
    monkeypatch.setattr(anchored.cx, "load_dump_records", lambda path, s, t: [{"id": "1"}])
    monkeypatch.setattr(anchored.cx, "reconstruct_docs", lambda records: [_make_doc("x1", "zz", "Target text.", "Target text.")])
    monkeypatch.setattr(anchored.cx, "attach_metadata", lambda docs, meta: None)
    out = anchored.fetch_language_docs("zz", tmp_path / "data", snapshot="20261211", quiet=True)
    assert out.exists() and out.name == "cx_en2zz_docs.jsonl"
    assert calls["meta"][:2] == ("en", "zz") and calls["dump"] == "20261211"
    assert json.loads(out.read_text(encoding="utf-8").splitlines()[0])["doc_id"] == "x1"


def test_find_language_docs_prefers_processed_and_errors_helpfully(tmp_path):
    data_dir = _write_toy_data(tmp_path)
    pilot = data_dir / "pilot" / "en2cs"
    pilot.mkdir(parents=True)
    (pilot / "pilot_docs.jsonl").write_text((data_dir / "processed" / "cx_en2cs_docs.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
    acq = {"use_processed_docs": True, "use_pilot_docs": True, "fetch_missing": False}
    assert anchored.find_language_docs(data_dir, "cs", acq).name == "cx_en2cs_docs.jsonl"
    with pytest.raises(FileNotFoundError, match="acquisition.fetch_missing"):
        anchored.find_language_docs(data_dir, "zz", acq)
