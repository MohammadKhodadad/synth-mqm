"""Offline tests for P1-4 deterministic segmentation/citation/CJK/parenthetical text policy."""

from __future__ import annotations

import copy
import json
import random
import shutil
import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from test_perturbation_strength_tiers import _base_cfg, _load_cfg, _resync  # noqa: E402
from test_triplets import (  # noqa: E402
    TEXTS,
    _build_toy,
    _jsonl,
    _load_validator,
    _write_jsonl,
)

from synth_mqm import triplets  # noqa: E402
from synth_mqm.perturb import (  # noqa: E402
    TEXT_STRICT_POLICY,
    apply_perturbation,
    has_balanced_quotes,
    has_cjk,
    is_junk_sentence,
    is_strict_parenthetical,
    is_strict_prose_sentence,
    op_char_typo,
    op_parenthetical_delete,
    op_unrelated_insert,
    op_word_drop,
    prose_sentences,
    split_sentences,
)

LEGACY_CONFIGS = Path(__file__).parent / "fixtures" / "legacy_configs"
VALID_PROSE = "Researchers from Vienna explained the results during a public lecture."


def _strict_text_patch(*, policy: str | None = "strict_v1"):
    ops = list(triplets.DEFAULT_NEGATIVE_OPS)
    mp: dict = {"enabled": True, "counts": {"1": "all"}, "ops": ops, "seed": 13}
    if policy is not None:
        mp["text_policy"] = policy
    return {
        "multi_perturbation": mp,
        "triplets": {
            "negative_ops": ops, "negatives_per_positive": 2,
            "source_roles": ["human", "better"], "positive_tiers": ["human", "better"],
            "pairs_per_anchor": 4, "multi_negatives_per_positive": 0, "rtt_negatives_per_positive": 0,
        },
    }


def _copy(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


def test_splitter_ordinal_date_abbreviation_and_quote_guards():
    # Audit examples: ordinal/date dots must not split ("Mitte des 18. Jahrhunderts", "im 17.
    # Jahrhundert", "am 26. Mai"), while real sentence-end years/dates still split.
    de = (
        "Die Entwicklung begann Mitte des 18. Jahrhunderts und setzte sich im 17. Jahrhundert fort. "
        "Der Bericht wurde am 26. Mai veröffentlicht. Danach folgten weitere Werke."
    )
    sents = [s.text for s in split_sentences(de)]
    assert len(sents) == 3, sents
    assert sents[0].endswith("im 17. Jahrhundert fort.")
    assert sents[1].endswith("am 26. Mai veröffentlicht.")
    assert sents[2] == "Danach folgten weitere Werke."
    assert not any(x.startswith(("Jahrhunderts", "Mai")) for x in sents)
    # Additional uppercase German ordinal followers/abbreviations must not split.
    de2 = (
        "Am 1. Jänner 1990 und am 26. Okt. 1990 sowie im 18. Jahrh. wurde es erwähnt. "
        "Danach folgte mehr."
    )
    sents2 = [s.text for s in split_sentences(de2)]
    assert len(sents2) == 2, sents2
    assert sents2[0].endswith("wurde es erwähnt.")
    # Real sentence ends after a year still split.
    for text, n in (
        ("Das Buch erschien 1998. Der Autor schrieb danach weitere Werke.", 2),
        ("The project started in 1998. The next phase followed later.", 2),
        ("Thomas W. Simons Jr spoke at the conference. D.Phil. students listened.", 2),
    ):
        assert len(split_sentences(text)) == n, (text, [x.text for x in split_sentences(text)])
    # Quote pairs: ASCII, German „…“, French «…», fullwidth/CJK 「…」; do not split inside an
    # open quote and do not leave an isolated quote fragment.
    for text, n in (
        ("She said, \"This is fine. We can continue.\" Then she left.", 2),
        ("Er sagte: „Das ist gut. Wir gehen weiter.“ Danach ging er.", 2),
        ("Er sagte: ‚Das ist gut. Wir gehen weiter.‘ Danach ging er.", 2),
        ("'This is a fine sentence. We can continue.' Then she left.", 2),
        ("Il a dit : « Ceci est bon. Nous continuons. » Puis il est parti.", 2),
        ("彼は「これはよい。続けよう。」と言った。次へ進む。", 2),
        ("「これはよい。」次へ進む。", 2),
    ):
        parts = split_sentences(text)
        assert len(parts) == n, (text, [x.text for x in parts])
        assert all(has_balanced_quotes(x.text) for x in parts), [x.text for x in parts]
    # Inch/foot marks, possessives, decades and apostrophes are not quote pairs; unbalanced
    # single-quote fragments (including word-final apostrophe before punctuation) fail.
    assert has_balanced_quotes('The 15" screen is large and bright.')
    assert is_strict_prose_sentence('The 15" screen is large and bright.', min_words=4)
    assert has_balanced_quotes("The students' books are on the table.")
    decade = "The '90s were a period of rapid technological change in many countries."
    assert has_balanced_quotes(decade)
    assert is_strict_prose_sentence(decade, min_words=4)
    assert not is_junk_sentence(decade)
    assert len(split_sentences(decade)) == 1
    fragment_single = "This is a long fragment with enough words ending with'"
    assert not has_balanced_quotes(fragment_single)
    assert not is_strict_prose_sentence(fragment_single, min_words=4)
    assert is_junk_sentence(fragment_single)
    trailing_quote = "The committee report ended with'."
    assert not has_balanced_quotes(trailing_quote)
    assert not is_strict_prose_sentence(trailing_quote, min_words=4)
    assert is_junk_sentence(trailing_quote)
    # Orphan/unbalanced quote fragments are not eligible prose/sentence targets.
    for frag in (
        "” orphan closing quote fragment with enough words for a sentence.",
        "“unclosed quoted sentence fragment with enough words to look valid.",
        "「閉じられていない引用の断片は、十分な長さがあっても対象にしない。",
    ):
        assert is_junk_sentence(frag)
        assert not is_strict_prose_sentence(frag, min_words=4)
    doc = (
        "A complete normal prose sentence appears here for the test. "
        "” Orphan quote fragment should never be selected as a full sentence. "
        "Another complete prose sentence appears later for the test."
    )
    eligible = prose_sentences(doc, min_words=4)
    assert len(eligible) == 2
    assert all(has_balanced_quotes(s.text) for s in eligible)
    # Sentence duplicate/delete preserve balanced quotes and never select orphan fragments.
    quoted_doc = (
        "Er sagte: „Das ist gut. Wir gehen weiter.“ Danach ging er in die Stadt. "
        "Die Forscher erklärten die Ergebnisse während eines öffentlichen Vortrags."
    )
    for seed in range(8):
        rng = random.Random(seed)
        res_dup = apply_perturbation(quoted_doc, "sentence_duplicate", rng, {})
        if res_dup is not None:
            assert has_balanced_quotes(res_dup["text"])
            assert is_strict_prose_sentence(res_dup["error"]["span_text"], min_words=4)
            assert "” orphan" not in res_dup["text"]
        res_del = apply_perturbation(quoted_doc, "sentence_delete", random.Random(seed), {})
        if res_del is not None:
            assert has_balanced_quotes(res_del["text"])
            assert is_strict_prose_sentence(res_del["error"]["removed_text"], min_words=4)


def test_junk_citation_title_eligibility_and_unrelated_insert_pool():
    bad_lines = [
        "（原始内容存档于2020-02-19） （中文（简体））.",
        "Wall Around the West: State Power and Immigration Controls in Europe and North America (Rowman and Littlefield, 2000).",
        "Der Holocaust und warum er sich wiederholen kann.",
        "See https://example.org/page for details about this archived document.",
        "doi:10.1000/xyz123 and more words in this citation line for testing.",
        "Retrieved from the original on 12 May 2020 via the Wayback Machine archive.",
        "Smith, John. A Book Title. Cambridge University Press, 1998.",
        "ISBN 978-3-406-68414-2 and a long citation line with several words attached.",
    ]
    for line in bad_lines:
        assert is_junk_sentence(line), line
        assert not is_strict_prose_sentence(line, min_words=4), line
    doc = (
        "Timothy Snyder is a historian who studies European history in the twentieth century.\n"
        "Black Earth. Der Holocaust und warum er sich wiederholen kann. Übersetzung aus dem "
        "Englischen von Ulla Höber. Beck, München 2015, ISBN 978-3-406-68414-2.\n"
        "Wall Around the West: State Power and Immigration Controls in Europe and North America "
        "(Rowman and Littlefield, 2000).\n"
        "（原始内容存档于2020-02-19） （中文（简体））.\n"
        "See https://example.org/page for more details about this archived document.\n"
        "Local historians often visit the archives when they research family records or old maps."
    )
    eligible = [s.text for s in prose_sentences(doc, min_words=8)]
    assert len(eligible) == 2, eligible
    assert eligible[0].startswith("Timothy Snyder is a historian")
    assert eligible[-1].startswith("Local historians often visit")
    # Ordinary prose mentioning editing/access/book/university is not junk; bare citation-like
    # author/title/publisher lines are rejected.
    for ok_line in (
        "The book is based primarily on material by Judt, as edited by Snyder.",
        "The village can be accessed in a few days on foot for the expedition team.",
        "The university opened a new library in 1998 for all local students.",
        "The local press reported the story in detail during the same week.",
        "Researchers from Vienna explained the results during a public lecture.",
        "Hello, Mary. How are you today?",
        "The event happened in Paris, 1998.",
        "The festival was held in the city (organized by local volunteers, 2019).",
    ):
        assert not is_junk_sentence(ok_line), ok_line
        assert is_strict_prose_sentence(ok_line, min_words=4), ok_line
    for bad_bare in (
        "Smith, John. A Book Title.",
        "Rowman and Littlefield, 2000.",
        "Cambridge University Press, 1998.",
    ):
        assert is_junk_sentence(bad_bare), bad_bare
    # Short ordinary prose on an adjacent line is not dropped merely because a citation follows.
    near_doc = (
        "A short ordinary sentence is here.\n"
        "Smith, John. A Book Title. Cambridge University Press, 1998.\n"
        "Another short ordinary sentence is here."
    )
    near_eligible = [s.text for s in prose_sentences(near_doc, min_words=4)]
    assert near_eligible == [
        "A short ordinary sentence is here.", "Another short ordinary sentence is here."
    ], near_eligible
    # unrelated_insert only inserts strict complete prose sentences from the pool.
    target = "Marginal cost changes when production increases in this simple economic model."
    bad_pool = bad_lines + ["（原始内容存档于2020-02-19）", "Der Holocaust und warum er sich wiederholen kann."]
    assert op_unrelated_insert(target, random.Random("s"), {"sentence_pool": bad_pool}) is None
    good = "Marie Curie worked in Paris for many years on important research projects."
    for seed in range(8):
        res = op_unrelated_insert(target, random.Random(seed), {"sentence_pool": bad_pool + [good]})
        assert res is not None
        new_text, err = res
        assert err["perturbation"] == "unrelated_insert"
        assert err["span_text"] == good and err["severity"] == "critical"
        assert good in new_text and new_text[err["span_start"]:err["span_end"]] == good
        assert all(b not in new_text for b in bad_lines)
    # Strict generator pool from _triplet_pools excludes citation/title/subtitle lines.
    anchors = []
    for title, aid in (("Test Article", "en:test-article"), ("Second Article", "en:second-article")):
        docs = {lg: {"doc_id": f"{aid}:{lg}", "text": TEXTS[title][lg], "title": title}
                for lg in ("en", "fr")}
        anchors.append({"anchor_id": aid, "topic": "t", "docs": docs})
    pools = triplets._triplet_pools(anchors, ["en", "fr"], 13)
    for lg, docs in pools.items():
        for did, pool in docs.items():
            for sent in pool["sentence_pool"]:
                assert is_strict_prose_sentence(sent, min_words=4), (lg, did, sent)


def test_cjk_units_word_drop_and_char_typo_skip_phrases_and_preserve_other_ops():
    ja = TEXTS["Test Article"]["ja"] + " ヒトラーとスターリンは第二次世界大戦の時代に生きていた。"
    zh = TEXTS["Test Article"]["zh"] + " 珠穆朗玛峰高度之谜长期以来吸引着许多研究者前来考察。"
    for text in (ja, zh):
        assert has_cjk(text)
        for seed in range(8):
            assert op_word_drop(text, random.Random(seed), {}) is None
            assert op_char_typo(text, random.Random(seed), {}) is None
        # Deletion/typo rows (if any from mixed prose) never remove/alter a CJK phrase.
        for op in ("word_drop", "char_typo"):
            for seed in range(8):
                res = apply_perturbation(text, op, random.Random(seed), {})
                if res is not None:
                    err = res["error"]
                    if op == "word_drop":
                        assert not has_cjk(err["removed_text"])
                        assert err["note"] == "single content word deleted"
                    else:
                        assert not has_cjk(err["original_span_text"])
                        assert not has_cjk(err["span_text"])
                        assert "single-character" in err["note"] and "inside a word" in err["note"]
    # Existing CJK support for num_swap/sentence_delete/punct_delete remains intact.
    zh_main = TEXTS["Test Article"]["zh"]
    for op in ("num_swap", "sentence_delete", "punct_delete"):
        res = apply_perturbation(zh_main, op, random.Random("t"), {})
        assert res is not None, op
        err = res["error"]
        assert res["text"][err["span_start"]:err["span_end"]] == err["span_text"] or op == "punct_delete"


def test_parenthetical_delete_quality_residue_and_cjk_latin_gloss():
    valid_inner = "which uses several large machines in the factory"
    assert is_strict_parenthetical(valid_inner)
    for bad_inner in (
        "1563-1620", "c. 1500", "1998", "18 August 1969", "published by Oxford University Press, 1998",
        "or even the electoral", "see above", "see above for details",
        "see also the table below", "Ming dynasty 1368-1644", "englisch marginal cost",
        "ISBN 978-3-406-68414-2",
    ):
        assert not is_strict_parenthetical(bad_inner), bad_inner
    # Latin-only gloss/name parentheticals are rejected inside CJK prose.
    assert not is_strict_parenthetical("La Divina Commedia", doc_has_cjk=True)
    assert not is_strict_parenthetical("Edward Lisle Strutt", doc_has_cjk=True)
    assert is_strict_parenthetical(valid_inner, doc_has_cjk=False)
    good_text = (
        "The production process (which uses several large machines in the factory) "
        "changed over time and improved output."
    )
    res = op_parenthetical_delete(good_text, random.Random("s"), {})
    assert res is not None
    new_text, err = res
    assert err["removed_text"] == f"({valid_inner})"
    assert err["note"] == "parenthetical phrase omitted"
    assert new_text == "The production process changed over time and improved output."
    assert "  " not in new_text and ",." not in new_text and ",," not in new_text
    # Low-impact/year/date/non-substantive candidates are rejected (returns None when only bad).
    for bad_text in (
        "The study (published by Oxford University Press, 1998) was widely cited in later research.",
        "The measure (1563-1620) covered a long historical period in this region.",
        "The cost (c. 1500) was recorded in old fiscal documents from the city.",
        "The text (or even the electoral) was discussed during a long public lecture.",
        "The change, (which affects many workers in the factory).",
        "The process, (which uses several large machines in the factory), changed over time.",
        "The process (see above for details) was described at length during the lecture.",
    ):
        assert op_parenthetical_delete(bad_text, random.Random("s"), {}) is None, bad_text
    # CJK document with Latin gloss parenthetical: no deletion row.
    zh_text = (
        "這是一段關於文學與詩歌的長段落，其中提到但丁的『神曲』(La Divina Commedia) "
        "以及其他重要的作品與評論。"
    )
    assert op_parenthetical_delete(zh_text, random.Random("s"), {}) is None
    # Local residue window only: early valid parenthetical + later double-space/odd punctuation
    # must still be accepted (previously the whole remainder of the document was scanned).
    early_ok = (
        "The process (increasing returns to scale) changed over time and improved output. "
        "Later text has  double  spaces and ,. odd punctuation for the test."
    )
    early_res = op_parenthetical_delete(early_ok, random.Random("s"), {})
    assert early_res is not None
    assert early_res[0].startswith("The process changed over time")
    assert early_res[1]["removed_text"] == "(increasing returns to scale)"
    # Stray comma after parenthetical deletion is rejected (does not produce "process, changed").
    assert op_parenthetical_delete(
        "The process (which uses several large machines in the factory), changed over time.",
        random.Random("s"), {},
    ) is None
    # Ordinary words press/book inside genuinely substantive parentheticals are accepted.
    for inner in (
        "the local press reported the story in detail",
        "the book describes the economic history",
        "which uses several large machines in the factory",
    ):
        assert is_strict_parenthetical(inner), inner
    # If a valid candidate exists alongside a comma-residue candidate, output is always clean.
    mixed_ctx = (
        "The process (which uses several large machines in the factory) changed over time. "
        "Another change, (which affects many workers in the factory)."
    )
    for seed in range(8):
        res_m = op_parenthetical_delete(mixed_ctx, random.Random(seed), {})
        if res_m is not None:
            out, err_m = res_m
            assert ",." not in out and ",," not in out and "  " not in out
            assert "()" not in out and "(" not in err_m["removed_text"][1:-1]
            assert "process, changed" not in out


@pytest.mark.parametrize("suffix", ["", "\t"])
def test_parenthetical_delete_at_end_of_text(suffix):
    prefix = "The expedition eventually resumed its journey"
    parenthetical = "(had severe mountain storms finally cleared?)"
    result = op_parenthetical_delete(f"{prefix} {parenthetical}{suffix}", random.Random("s"), {})
    assert result is not None
    new_text, error = result
    assert new_text == prefix + suffix
    assert error["removed_text"] == parenthetical


def test_text_policy_config_v3_snapshot_and_validation(tmp_path):
    v3_raw = json.loads((LEGACY_CONFIGS / "triplets-8lang-5docs-v3.json").read_text(encoding="utf-8"))
    v2_raw = json.loads((LEGACY_CONFIGS / "triplets-8lang.json").read_text(encoding="utf-8"))
    v1_raw = json.loads((LEGACY_CONFIGS / "triplets-8lang-5docs-v1.json").read_text(encoding="utf-8"))
    assert v3_raw["multi_perturbation"]["text_policy"] == "strict_v1"
    assert v3_raw["multi_perturbation"]["ne_swap_policy"] == "strict_v1"
    assert "text_policy" not in v2_raw["multi_perturbation"]
    assert "text_policy" not in v1_raw["multi_perturbation"]
    v3 = triplets.load_triplets_config(LEGACY_CONFIGS / "triplets-8lang-5docs-v3.json")
    assert v3["multi_perturbation"]["text_policy"] == "strict_v1"
    raw = copy.deepcopy(_base_cfg())
    raw["multi_perturbation"] = {
        "enabled": True, "count": 4, "min_errors": 2, "max_errors": 3,
        "ops": list(triplets.DEFAULT_NEGATIVE_OPS[:4]), "seed": 13,
        "text_policy": "strict_v1",
    }
    raw["triplets"]["negative_ops"] = list(raw["multi_perturbation"]["ops"])
    cfg = _load_cfg(tmp_path, raw, "text-policy.json")
    assert cfg["multi_perturbation"]["text_policy"] == "strict_v1"
    legacy = _load_cfg(tmp_path, _base_cfg(multi_perturbation={
        "enabled": True, "count": 4, "min_errors": 2, "max_errors": 3,
        "ops": list(raw["multi_perturbation"]["ops"]), "seed": 13,
    }), "legacy-no-text-policy.json")
    assert "text_policy" not in legacy["multi_perturbation"]
    for bad in ("loose", "strict_v2", "", None, 1, True, ["strict_v1"]):
        bad_raw = copy.deepcopy(raw)
        bad_raw["multi_perturbation"]["text_policy"] = bad
        with pytest.raises(ValueError, match="text_policy"):
            _load_cfg(tmp_path, bad_raw, "bad-text-policy.json")


def test_text_policy_toy_generation_markers_manifest_report_reader_and_tamper(tmp_path, monkeypatch):
    validator = _load_validator()
    out = _build_toy(
        tmp_path, monkeypatch, anchors_n=3, no_llm=True, build_dir="out_text_policy",
        patch=_strict_text_patch(),
    )
    assert validator.validate(out) == []
    rows = _jsonl(out / "candidates.jsonl")
    pert = [r for r in rows if r.get("candidate_kind") == "perturbed"]
    assert pert and all((r.get("provenance") or {}).get("text_policy") == TEXT_STRICT_POLICY for r in pert)
    assert all("text_policy" not in (r.get("provenance") or {}) for r in rows if r.get("candidate_kind") != "perturbed")
    op_rows = {}
    for r in pert:
        op_rows.setdefault(r.get("perturbation"), r)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"]["multi_perturbation"]["text_policy"] == TEXT_STRICT_POLICY
    assert manifest["negatives"]["text_policy"] == TEXT_STRICT_POLICY
    assert manifest["negatives"]["multi_perturbation"]["config"]["text_policy"] == TEXT_STRICT_POLICY
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    assert "Strict deterministic text policy" in report and "provenance.text_policy" in report
    reader = (out / "reader.html").read_text(encoding="utf-8")
    assert "Strict deterministic text policy" in reader and "provenance.text_policy" in reader
    # Generated affected-op rows satisfy strict checks by construction.
    for op in ("word_drop", "char_typo"):
        if op in op_rows:
            err = op_rows[op]["annotations"]["errors"][0]
            if op == "word_drop":
                assert not has_cjk(err["removed_text"]) and err["note"] == "single content word deleted"
            else:
                assert not has_cjk(err["original_span_text"]) and not has_cjk(err["span_text"])

    def _mut_row(d: Path, rid: str, mutate) -> None:
        rs = _jsonl(d / "candidates.jsonl")
        for r in rs:
            if r["record_id"] == rid:
                mutate(r)
                break
        _write_jsonl(d / "candidates.jsonl", rs)
        _resync(d)

    def _expect_strict(name: str, op: str, mutate, needle: str):
        row = op_rows[op]
        d = _copy(out, tmp_path / name)
        _mut_row(d, row["record_id"], mutate)
        errs = validator.validate(d)
        assert any(needle in e for e in errs), (name, needle, errs[:15])
        assert not any("sha256" in e.lower() or "hash mismatch" in e.lower() for e in errs)

    # CJK word_drop/char_typo tamper.
    _expect_strict("tamper_text_word_drop_cjk", "word_drop",
                   lambda r: r["annotations"]["errors"][0].update({"removed_text": "ヒトラーとスターリン"}),
                   "strict word_drop removed CJK phrase")
    _expect_strict("tamper_text_word_drop_note", "word_drop",
                   lambda r: r["annotations"]["errors"][0].update({"note": "token omitted"}),
                   "strict word_drop note")
    _expect_strict("tamper_text_char_typo_cjk", "char_typo",
                   lambda r: r["annotations"]["errors"][0].update(
                       {"original_span_text": "ヒトラーとスターリン", "span_text": "ヒトラーとスータリン"}),
                   "strict char_typo targets CJK text")
    _expect_strict("tamper_text_char_typo_note", "char_typo",
                   lambda r: r["annotations"]["errors"][0].update(
                       {"note": "single-character edit inside a word (misspelling)"}),
                   "strict char_typo note")
    # Parenthetical low-impact / CJK Latin gloss / residue.
    _expect_strict("tamper_text_paren_year", "parenthetical_delete",
                   lambda r: r["annotations"]["errors"][0].update({"removed_text": "(1563-1620)"}),
                   "strict parenthetical_delete removed low-impact")
    _expect_strict("tamper_text_paren_gloss_cjk", "parenthetical_delete",
                   lambda r: r["annotations"]["errors"][0].update({"removed_text": "(La Divina Commedia)"}),
                   "strict parenthetical_delete removed low-impact")
    _expect_strict("tamper_text_paren_note", "parenthetical_delete",
                   lambda r: r["annotations"]["errors"][0].update({"note": "brackets omitted"}),
                   "strict parenthetical_delete note")
    # Unrelated insert citation/book-title tamper and sentence ops citation/quote/ordinal fragments.
    title = "Wall Around the West: State Power and Immigration Controls in Europe and North America (Rowman and Littlefield, 2000)."
    _expect_strict("tamper_text_unrelated_citation", "unrelated_insert",
                   lambda r: r["annotations"]["errors"][0].update({"span_text": title}),
                   "strict unrelated_insert inserted span is not a strict complete prose sentence")
    _expect_strict("tamper_text_sentence_delete_citation", "sentence_delete",
                   lambda r: r["annotations"]["errors"][0].update({"removed_text": title}),
                   "strict sentence_delete unit is not a strict complete prose sentence")
    _expect_strict("tamper_text_sentence_duplicate_quote", "sentence_duplicate",
                   lambda r: r["annotations"]["errors"][0].update(
                       {"span_text": "“An unclosed quoted sentence fragment with enough words."}),
                   "strict sentence_duplicate unit is not a strict complete prose sentence")
    _expect_strict("tamper_text_sentence_truncate_citation", "sentence_truncate",
                   lambda r: r["annotations"]["errors"][0].update({"original_span_text": title}),
                   "strict sentence_truncate original_span_text is not a strict complete prose sentence")
    _expect_strict("tamper_text_unrelated_note", "unrelated_insert",
                   lambda r: r["annotations"]["errors"][0].update({"note": "inserted sentence"}),
                   "strict unrelated_insert note")
    # Marker missing/wrong value and config/manifest policy consistency.
    d_missing = _copy(out, tmp_path / "tamper_text_marker_missing")
    row0 = pert[0]
    _mut_row(d_missing, row0["record_id"], lambda r: r["provenance"].pop("text_policy", None))
    errs_missing = validator.validate(d_missing)
    assert any("deterministic row missing provenance.text_policy='strict_v1'" in e for e in errs_missing), errs_missing[:10]
    d_wrong = _copy(out, tmp_path / "tamper_text_marker_wrong")
    _mut_row(d_wrong, row0["record_id"], lambda r: r["provenance"].update({"text_policy": "loose"}))
    errs_wrong = validator.validate(d_wrong)
    assert any("perturbed provenance.text_policy invalid" in e for e in errs_wrong), errs_wrong[:10]
    non_pert = next(r for r in rows if r.get("candidate_kind") != "perturbed")
    d_non = _copy(out, tmp_path / "tamper_text_marker_non_deterministic")
    _mut_row(d_non, non_pert["record_id"],
             lambda r: r.setdefault("provenance", {}).update({"text_policy": "strict_v1"}))
    errs_non = validator.validate(d_non)
    assert any("provenance.text_policy marker is only allowed on deterministic rows" in e for e in errs_non), errs_non[:10]
    d_cfg = _copy(out, tmp_path / "tamper_text_config_policy")
    m_cfg = json.loads((d_cfg / "manifest.json").read_text(encoding="utf-8"))
    m_cfg["config"]["multi_perturbation"]["text_policy"] = "loose"
    (d_cfg / "manifest.json").write_text(json.dumps(m_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    errs_cfg = validator.validate(d_cfg)
    assert any("config.multi_perturbation.text_policy invalid" in e for e in errs_cfg), errs_cfg[:10]
    for tag, mut in (
        ("mismatch", lambda m: m["negatives"].update({"text_policy": "strict_v2"})),
        ("missing", lambda m: m["negatives"].pop("text_policy", None)),
    ):
        d_neg = _copy(out, tmp_path / f"tamper_text_neg_policy_{tag}")
        m_neg = json.loads((d_neg / "manifest.json").read_text(encoding="utf-8"))
        mut(m_neg)
        (d_neg / "manifest.json").write_text(json.dumps(m_neg, ensure_ascii=False, indent=2), encoding="utf-8")
        errs_neg = validator.validate(d_neg)
        assert any("manifest negatives.text_policy != config.multi_perturbation.text_policy" in e for e in errs_neg)

    # Backward compatibility: policy-less config is valid (new rows still carry markers), and
    # stripping markers yields a legacy dataset accepted by the validator.
    legacy_out = _build_toy(
        tmp_path, monkeypatch, anchors_n=3, no_llm=True, build_dir="out_text_legacy",
        patch=_strict_text_patch(policy=None),
    )
    assert validator.validate(legacy_out) == []
    lrows = _jsonl(legacy_out / "candidates.jsonl")
    lpert = [r for r in lrows if r.get("candidate_kind") == "perturbed"]
    assert lpert and all((r.get("provenance") or {}).get("text_policy") == TEXT_STRICT_POLICY for r in lpert)
    lm = json.loads((legacy_out / "manifest.json").read_text(encoding="utf-8"))
    assert "text_policy" not in lm["config"]["multi_perturbation"]
    # Extra negatives.text_policy key when config has no text_policy is rejected.
    d_extra = _copy(legacy_out, tmp_path / "tamper_text_neg_policy_extra")
    m_extra = json.loads((d_extra / "manifest.json").read_text(encoding="utf-8"))
    m_extra["negatives"]["text_policy"] = "strict_v1"
    (d_extra / "manifest.json").write_text(json.dumps(m_extra, ensure_ascii=False, indent=2), encoding="utf-8")
    errs_extra = validator.validate(d_extra)
    assert any(
        "manifest negatives.text_policy present but config.multi_perturbation.text_policy absent" in e
        for e in errs_extra
    ), errs_extra[:10]
    d_legacy = _copy(legacy_out, tmp_path / "legacy_text_stripped")
    lrs = _jsonl(d_legacy / "candidates.jsonl")
    for r in lrs:
        if isinstance(r.get("provenance"), dict):
            r["provenance"].pop("text_policy", None)
    _write_jsonl(d_legacy / "candidates.jsonl", lrs)
    _resync(d_legacy)
    assert validator.validate(d_legacy) == []


def test_text_policy_truncate_composition_multiseed_and_whitespace_regressions(
    tmp_path, monkeypatch,
):
    validator = _load_validator()
    all_ops = list(triplets.DEFAULT_NEGATIVE_OPS)

    def _multi_patch(ops: list[str], seed: int, count: int) -> dict:
        return {
            "multi_perturbation": {
                "enabled": True, "counts": {"1": 0, "2": count}, "ops": ops, "seed": seed,
                "text_policy": "strict_v1",
            },
            "triplets": {
                "negative_ops": ops, "negatives_per_positive": 2,
                "source_roles": ["human", "better"], "positive_tiers": ["human", "better"],
                "pairs_per_anchor": 4, "multi_negatives_per_positive": 1,
                "rtt_negatives_per_positive": 0,
            },
        }

    # P1-A regressions:
    # 1) case_error on a non-first sentence makes a lowercase continuation that the splitter
    #    would merge with the previous sentence (seed 0, en:third-article:...truncate+case_error).
    # 2) sentence_duplicate before sentence_truncate leaves the removed clause alive in the
    #    duplicate copy (seed 1, en:third-article:...duplicate+truncate).
    # 3) sentence_duplicate before parenthetical_delete leaves the parenthetical alive in the
    #    duplicate copy (seed 6, en:third-article:fr:...duplicate+parenthetical_delete).
    # Validate all-default-ops toys across a broader seed range (0..10 plus 13, 42).
    out_seed6 = None
    for seed in sorted(set(range(0, 11)) | {13, 42}):
        out = _build_toy(
            tmp_path, monkeypatch, anchors_n=3, no_llm=True,
            build_dir=f"out_multi_seed_{seed}", patch=_multi_patch(all_ops, seed, 120),
        )
        assert validator.validate(out) == [], seed
        rows = _jsonl(out / "candidates.jsonl")
        multi = [r for r in rows if r.get("complexity") == "multi"]
        assert multi
        if seed == 0:
            row = next(
                r for r in multi
                if r["record_id"] == "en:third-article:en:human:multi_4_sentence_truncate+case_error"
            )
            trunc = next(e for e in row["annotations"]["errors"] if e["perturbation"] == "sentence_truncate")
            case = next(e for e in row["annotations"]["errors"] if e["perturbation"] == "case_error")
            assert 0 < case["span_start"] < trunc["span_start"]
            assert row["candidate_text"][case["span_start"] - 1] == " "
        if seed == 1:
            row = next(
                r for r in multi
                if r["record_id"] == "en:third-article:en:human:multi_5_sentence_duplicate+sentence_truncate"
            )
            dup = next(e for e in row["annotations"]["errors"] if e["perturbation"] == "sentence_duplicate")
            trunc = next(e for e in row["annotations"]["errors"] if e["perturbation"] == "sentence_truncate")
            assert dup["span_text"] in row["candidate_text"]
            assert trunc["removed_text"] in dup["span_text"]
        if seed == 6:
            row = next(
                r for r in multi
                if r["record_id"]
                == "en:third-article:fr:human:multi_3_sentence_duplicate+parenthetical_delete"
            )
            dup = next(e for e in row["annotations"]["errors"] if e["perturbation"] == "sentence_duplicate")
            paren = next(
                e for e in row["annotations"]["errors"] if e["perturbation"] == "parenthetical_delete"
            )
            assert paren["removed_text"] in dup["span_text"]
            assert dup["span_text"] in row["candidate_text"]
            # The deleted parenthetical survives exactly once in the duplicated copy.
            assert row["candidate_text"].count(paren["removed_text"]) == 1
            out_seed6 = out
    assert out_seed6 is not None

    # Hash-resynced metadata tamper on the duplicate+parenthetical row must still reject an
    # unrelated parenthetical deletion declaration.
    d_tamper = _copy(out_seed6, tmp_path / "tamper_seed6_duplicate_parenthetical")
    rs = _jsonl(d_tamper / "candidates.jsonl")
    for r in rs:
        if r["record_id"] == "en:third-article:fr:human:multi_3_sentence_duplicate+parenthetical_delete":
            err = next(
                e for e in r["annotations"]["errors"] if e["perturbation"] == "parenthetical_delete"
            )
            err["removed_text"] = "(which uses several large machines in the factory)"
            break
    _write_jsonl(d_tamper / "candidates.jsonl", rs)
    _resync(d_tamper)
    tamper_errs = validator.validate(d_tamper)
    assert any("strict parenthetical_delete removed_text" in e for e in tamper_errs), tamper_errs[:10]
    assert not any("sha256" in e.lower() or "hash mismatch" in e.lower() for e in tamper_errs)

    # Custom op orders: duplicates can precede deletion/truncate/case ops in any configured order.
    # The given order pins sentence_duplicate before sentence_delete where the original copy is
    # deleted and the surviving duplicate remains (seed 0).
    custom_orders = [
        ["sentence_duplicate", "word_drop", "sentence_delete", "parenthetical_delete", "char_typo"],
        ["char_typo", "parenthetical_delete", "sentence_delete", "word_drop", "sentence_duplicate"],
        ["sentence_duplicate", "sentence_delete", "word_drop", "parenthetical_delete", "char_typo"],
        ["sentence_duplicate", "parenthetical_delete", "sentence_delete", "word_drop", "char_typo"],
        ["sentence_duplicate", "sentence_truncate", "sentence_delete", "case_error", "parenthetical_delete"],
        ["sentence_delete", "sentence_duplicate", "word_drop", "char_typo", "parenthetical_delete"],
        ["sentence_truncate", "case_error", "sentence_duplicate", "sentence_delete", "word_drop"],
        ["word_drop", "sentence_truncate", "sentence_duplicate", "sentence_delete", "parenthetical_delete"],
    ]
    out_custom0 = None
    for order_i, order in enumerate(custom_orders):
        out_o = _build_toy(
            tmp_path, monkeypatch, anchors_n=3, no_llm=True,
            build_dir=f"out_custom_order_{order_i}", patch=_multi_patch(order, 0, 120),
        )
        assert validator.validate(out_o) == [], order
        if order_i == 0:
            out_custom0 = out_o
            rows_o = _jsonl(out_o / "candidates.jsonl")
            row = next(
                r for r in rows_o
                if r.get("record_id")
                == "en:third-article:es:human:multi_6_sentence_duplicate+sentence_delete"
            )
            dup = next(e for e in row["annotations"]["errors"] if e["perturbation"] == "sentence_duplicate")
            dele = next(e for e in row["annotations"]["errors"] if e["perturbation"] == "sentence_delete")
            assert dup["span_text"] == dele["removed_text"]
            assert row["candidate_text"] == " " + row["base_text"]
            assert row["candidate_text"][dup["span_start"]:dup["span_end"]] == dup["span_text"]
    assert out_custom0 is not None

    # Hash-resynced tamper on the duplicate-before-delete row: repointing the duplicate error to a
    # different existing base sentence must still reject.
    d_dup_del_tamper = _copy(out_custom0, tmp_path / "tamper_duplicate_before_delete")
    rs_d = _jsonl(d_dup_del_tamper / "candidates.jsonl")
    for r in rs_d:
        if r["record_id"] == "en:third-article:es:human:multi_6_sentence_duplicate+sentence_delete":
            dup = next(
                e for e in r["annotations"]["errors"] if e["perturbation"] == "sentence_duplicate"
            )
            cand = r["candidate_text"]
            alt = next(
                s.text for s in prose_sentences(str(r["base_text"]), min_words=4)
                if s.text != dup["span_text"] and s.text in cand
            )
            p = cand.find(alt)
            dup["span_start"], dup["span_end"], dup["span_text"] = p, p + len(alt), alt
            break
    _write_jsonl(d_dup_del_tamper / "candidates.jsonl", rs_d)
    _resync(d_dup_del_tamper)
    dd_errs = validator.validate(d_dup_del_tamper)
    assert any("strict sentence_duplicate span_text" in e for e in dd_errs), dd_errs[:10]
    assert not any("sha256" in e.lower() or "hash mismatch" in e.lower() for e in dd_errs)

    # 3) Whitespace-inclusive restoration: truncate + word_drop and truncate +
    #    parenthetical_delete applied after truncate inside the kept prefix must reconstruct the
    #    original spaces (not "adetailed" or "costs(conducted ...)").
    ops5 = ["sentence_truncate", "parenthetical_delete", "word_drop", "char_typo", "case_error"]
    out5 = _build_toy(
        tmp_path, monkeypatch, anchors_n=3, no_llm=True, build_dir="out_ops5_truncate",
        patch=_multi_patch(ops5, 0, 120),
    )
    assert validator.validate(out5) == []
    multi5 = [r for r in _jsonl(out5 / "candidates.jsonl") if r.get("complexity") == "multi"]
    assert len(multi5) >= 100
    trunc_word = []
    for r in multi5:
        if not {"sentence_truncate", "word_drop"} <= set(r.get("perturbation_ops") or []):
            continue
        errs = r["annotations"]["errors"]
        trunc = next(e for e in errs if e["perturbation"] == "sentence_truncate")
        word = next(e for e in errs if e["perturbation"] == "word_drop")
        if (
            word["span_start"] < trunc["span_start"]
            and word["removed_text"] in trunc["original_span_text"]
        ):
            trunc_word.append(r)
    assert trunc_word

    # Parenthetical inside the truncated kept prefix: parenthetical_delete runs after truncate
    # and consumes the leading space; the validator must restore that exact space.
    base_en = TEXTS["Test Article"]["en"]
    custom_en = base_en.replace(
        "In 1998 the Oxford committee published a detailed report about production costs, "
        "but it did not mention the older factory.",
        "In 1998 the Oxford committee published a detailed report about production costs "
        "(conducted by several local researchers), but it did not mention the older factory.",
    )
    assert custom_en != base_en
    custom_root = tmp_path / "custom_paren_root"
    custom_root.mkdir()
    with monkeypatch.context() as m:
        m.setitem(TEXTS["Test Article"], "en", custom_en)
        out_c = _build_toy(
            custom_root, m, anchors_n=1, no_llm=True, build_dir="out_paren_truncate_infix",
            patch=_multi_patch(ops5, 0, 80),
        )
        assert validator.validate(out_c) == []
        rows_c = _jsonl(out_c / "candidates.jsonl")
        hit = None
        for r in rows_c:
            if r.get("complexity") != "multi":
                continue
            if not {"sentence_truncate", "parenthetical_delete"} <= set(r.get("perturbation_ops") or []):
                continue
            errs = r["annotations"]["errors"]
            trunc = next(e for e in errs if e["perturbation"] == "sentence_truncate")
            paren = next(e for e in errs if e["perturbation"] == "parenthetical_delete")
            inner = paren["removed_text"][1:-1]
            if paren["span_start"] < trunc["span_start"] and inner in trunc["original_span_text"]:
                hit = r
                break
        assert hit is not None
        assert "costs." in hit["candidate_text"]


def test_text_policy_multirow_grounding_and_char_typo_boundary_tamper(tmp_path, monkeypatch):
    validator = _load_validator()
    ops = list(triplets.DEFAULT_NEGATIVE_OPS)
    patch = {
        "multi_perturbation": {
            "enabled": True, "counts": {"1": "all", "2": 180}, "ops": ops, "seed": 13,
            "text_policy": "strict_v1",
        },
        "triplets": {
            "negative_ops": ops, "negatives_per_positive": 2,
            "source_roles": ["human", "better"], "positive_tiers": ["human", "better"],
            "pairs_per_anchor": 4, "multi_negatives_per_positive": 1, "rtt_negatives_per_positive": 0,
        },
    }
    out = _build_toy(
        tmp_path, monkeypatch, anchors_n=3, no_llm=True, build_dir="out_multi_strict", patch=patch,
    )
    assert validator.validate(out) == []
    rows = _jsonl(out / "candidates.jsonl")
    multi = [
        r for r in rows
        if r.get("candidate_kind") == "perturbed" and r.get("complexity") == "multi"
    ]
    singles = [
        r for r in rows
        if r.get("candidate_kind") == "perturbed" and r.get("complexity") == "single"
    ]
    assert multi and singles
    # Regression: all 13 default ops (incl. case_error after sentence_truncate) generate rows
    # where the truncated candidate sentence begins lowercase via composed case_error.
    assert any(
        "sentence_truncate" in (r.get("perturbation_ops") or [])
        and "case_error" in (r.get("perturbation_ops") or [])
        for r in multi
    )

    def _row_with(op: str, pred=None) -> dict:
        for r in multi:
            if op in (r.get("perturbation_ops") or []):
                if pred is None or pred(r):
                    return r
        raise AssertionError(f"no multi row for {op}")

    def _err_for(row: dict, op: str) -> dict:
        return next(e for e in row["annotations"]["errors"] if e.get("perturbation") == op)

    def _mut_row(d: Path, rid: str, mutate) -> None:
        rs = _jsonl(d / "candidates.jsonl")
        for r in rs:
            if r["record_id"] == rid:
                mutate(r)
                break
        _write_jsonl(d / "candidates.jsonl", rs)
        _resync(d)

    def _expect_multi_row(name: str, row: dict, mutate, needle: str, extra: str = ""):
        d = _copy(out, tmp_path / name)
        _mut_row(d, row["record_id"], mutate)
        errs = validator.validate(d)
        assert any(needle in e and (not extra or extra in e) for e in errs), (name, needle, errs[:15])
        assert not any("sha256" in e.lower() or "hash mismatch" in e.lower() for e in errs)

    def _expect_multi(name: str, op: str, mutate, needle: str, extra: str = ""):
        _expect_multi_row(name, _row_with(op), mutate, needle, extra)

    # Metadata-only tampering on valid multi rows (candidate unchanged) must fail grounding.
    _expect_multi(
        "tamper_multi_word_drop", "word_drop",
        lambda r: _err_for(r, "word_drop").update({"removed_text": "content"}),
        "strict word_drop removed_text",
    )
    _expect_multi(
        "tamper_multi_parenthetical", "parenthetical_delete",
        lambda r: _err_for(r, "parenthetical_delete").update(
            {"removed_text": "(which affects many workers in the factory)"}),
        "strict parenthetical_delete removed_text",
    )

    def _mut_sentence_delete(r: dict) -> None:
        err = _err_for(r, "sentence_delete")
        base = str(r.get("base_text") or "")
        cand = str(r.get("candidate_text") or "")
        # Pick an unaffected real base sentence (not one modified by another composed op):
        # repointing to a sentence still present unchanged must fail deletion grounding.
        cands = [
            s.text for s in prose_sentences(base, min_words=8)
            if s.text != err.get("removed_text") and base.count(s.text) == cand.count(s.text) > 0
        ]
        assert cands, r["record_id"]
        err["removed_text"] = cands[0]

    _expect_multi(
        "tamper_multi_sentence_delete", "sentence_delete", _mut_sentence_delete,
        "strict sentence_delete text",
    )

    def _mut_sentence_truncate(r: dict) -> None:
        err = _err_for(r, "sentence_truncate")
        orig = str(err.get("original_span_text") or "")
        prefix = " ".join(orig.split()[:3])
        assert prefix and prefix != err.get("removed_text")
        err["removed_text"] = prefix

    _expect_multi(
        "tamper_multi_sentence_truncate", "sentence_truncate", _mut_sentence_truncate,
        "strict sentence_truncate removed_text",
    )

    # Other multi-row strict ops (unrelated_insert / sentence_duplicate) are grounded too.
    _expect_multi(
        "tamper_multi_unrelated_insert", "unrelated_insert",
        lambda r: _err_for(r, "unrelated_insert").update(
            {"span_text": "Another complete unrelated prose sentence appears in this document."}),
        "span text mismatch",
    )

    def _row_has_existing_base_sentence(r: dict, op: str) -> bool:
        err = _err_for(r, op)
        base = str(r.get("base_text") or "")
        cand = str(r.get("candidate_text") or "")
        return any(
            s.text != err.get("span_text")
            and cand[s.start:s.end] == s.text
            and not (s.start == err.get("span_start") and s.end == err.get("span_end"))
            for s in prose_sentences(base, min_words=4)
        )

    def _repoint_to_existing_base_sentence(r: dict, op: str) -> None:
        err = _err_for(r, op)
        base = str(r.get("base_text") or "")
        cand = str(r.get("candidate_text") or "")
        for s in prose_sentences(base, min_words=4):
            if s.text == err.get("span_text"):
                continue
            if cand[s.start:s.end] == s.text and not (
                s.start == err.get("span_start") and s.end == err.get("span_end")
            ):
                err["span_start"], err["span_end"], err["span_text"] = s.start, s.end, s.text
                return
        raise AssertionError(f"no existing base sentence location for {r['record_id']}")

    ui_row = _row_with("unrelated_insert", lambda r: _row_has_existing_base_sentence(r, "unrelated_insert"))
    _expect_multi_row(
        "tamper_multi_unrelated_insert_repoint", ui_row,
        lambda r: _repoint_to_existing_base_sentence(r, "unrelated_insert"),
        "strict unrelated_insert span_text already occurs in base_text",
    )
    dup_row = _row_with("sentence_duplicate", lambda r: _row_has_existing_base_sentence(r, "sentence_duplicate"))
    _expect_multi_row(
        "tamper_multi_sentence_duplicate_repoint", dup_row,
        lambda r: _repoint_to_existing_base_sentence(r, "sentence_duplicate"),
        "strict sentence_duplicate span_text",
    )

    def _mut_duplicate_to_original(r: dict) -> None:
        err = _err_for(r, "sentence_duplicate")
        span = str(err.get("span_text") or "")
        cand = str(r.get("candidate_text") or "")
        first = cand.find(span)
        assert 0 <= first < int(err["span_start"]), r["record_id"]
        err["span_start"], err["span_end"] = first, first + len(span)

    orig_dup_row = None
    for r in multi:
        if "sentence_duplicate" not in (r.get("perturbation_ops") or []):
            continue
        e = _err_for(r, "sentence_duplicate")
        span = str(e.get("span_text") or "")
        if span and 0 <= str(r.get("candidate_text") or "").find(span) < int(e.get("span_start", 0)):
            orig_dup_row = r
            break
    assert orig_dup_row is not None
    _expect_multi_row(
        "tamper_multi_sentence_duplicate_original_occurrence", orig_dup_row,
        _mut_duplicate_to_original,
        "strict sentence_duplicate span_text",
        "points to the original occurrence",
    )

    # Duplicate span boundary-whitespace tampering (including the preceding/following space in the
    # declared span) must reject: duplicate span_text must be a trimmed sentence unit.
    def _dup_space_row(need_leading: bool, need_trailing: bool) -> tuple[dict, dict]:
        for r in multi:
            if "sentence_duplicate" not in (r.get("perturbation_ops") or []):
                continue
            e = _err_for(r, "sentence_duplicate")
            c = str(r.get("candidate_text") or "")
            s, en = int(e.get("span_start", 0)), int(e.get("span_end", 0))
            if (
                (not need_leading or (s > 0 and c[s - 1] == " "))
                and (not need_trailing or (en < len(c) and c[en] == " "))
            ):
                return r, e
        raise AssertionError("no duplicate row for whitespace-boundary tamper")

    ws_lead_row, _ = _dup_space_row(True, False)
    ws_trail_row, _ = _dup_space_row(False, True)

    def _mut_dup_space_lead(r: dict) -> None:
        e = _err_for(r, "sentence_duplicate")
        c = str(r["candidate_text"])
        s, en = int(e["span_start"]), int(e["span_end"])
        e["span_start"] = s - 1
        e["span_text"] = c[s - 1:en]

    def _mut_dup_space_trail(r: dict) -> None:
        e = _err_for(r, "sentence_duplicate")
        c = str(r["candidate_text"])
        s, en = int(e["span_start"]), int(e["span_end"])
        e["span_end"] = en + 1
        e["span_text"] = c[s:en + 1]

    for name, row, mut in (
        ("tamper_multi_sentence_duplicate_space_lead", ws_lead_row, _mut_dup_space_lead),
        ("tamper_multi_sentence_duplicate_space_trail", ws_trail_row, _mut_dup_space_trail),
    ):
        _expect_multi_row(
            name, row, mut,
            "strict sentence_duplicate span_text",
            "surrounding whitespace",
        )

    def _mut_multi_duplicate(r: dict) -> None:
        err = _err_for(r, "sentence_duplicate")
        span = str(err.get("span_text") or "")
        cand_text = str(r.get("candidate_text") or "")
        pos = cand_text.find(span)
        # Change the declared inserted sentence to an existing other sentence from base_text
        # (metadata-only: candidate unchanged).
        other = next(
            (
                s.text for s in prose_sentences(str(r.get("base_text") or ""), min_words=8)
                if s.text != span and s.text not in cand_text[:pos]
            ),
            None,
        )
        assert other is not None, r["record_id"]
        err["span_text"] = other

    _expect_multi(
        "tamper_multi_sentence_duplicate", "sentence_duplicate", _mut_multi_duplicate,
        "span text mismatch",
    )

    def _fabricated_truncate_original(r: dict) -> str | None:
        e = _err_for(r, "sentence_truncate")
        rem = str(e.get("removed_text") or "")
        if not rem:
            return None
        fab = f"The committee published a detailed report about production costs, {rem}"
        if rem not in fab or fab == e.get("original_span_text"):
            return None
        return fab if is_strict_prose_sentence(fab, min_words=14) else None

    trunc_row = _row_with(
        "sentence_truncate", lambda r: _fabricated_truncate_original(r) is not None
    )
    fab_orig = _fabricated_truncate_original(trunc_row)
    assert fab_orig is not None
    _expect_multi_row(
        "tamper_multi_sentence_truncate_original", trunc_row,
        lambda r: _err_for(r, "sentence_truncate").update({"original_span_text": fab_orig}),
        "strict sentence_truncate original_span_text/removed_text not grounded",
    )

    # Appending an arbitrary benign strict suffix to the real kept prefix must not be accepted
    # via normalized kept-prefix containment.
    trunc_err = _err_for(trunc_row, "sentence_truncate")
    real_orig = str(trunc_err.get("original_span_text") or "")
    real_removed = str(trunc_err.get("removed_text") or "")
    assert real_orig.endswith(real_removed)
    prefix = real_orig[: len(real_orig) - len(real_removed)]
    fake_suffix = "and the committee later published several detailed reports about production costs."
    fake_orig = prefix + fake_suffix
    assert is_strict_prose_sentence(fake_orig, min_words=14), fake_orig
    _expect_multi_row(
        "tamper_multi_sentence_truncate_suffix_fabrication", trunc_row,
        lambda r: _err_for(r, "sentence_truncate").update(
            {"original_span_text": fake_orig, "removed_text": fake_suffix}
        ),
        "strict sentence_truncate original_span_text/removed_text not grounded",
    )

    # char_typo strict validator must reject boundary edits (index 0 or last), while the generator
    # only emits interior edits 1..len-2.
    char_row = next(r for r in singles if r.get("perturbation") == "char_typo")
    char_err = char_row["annotations"]["errors"][0]
    orig = char_err["original_span_text"]
    for tag, bad_span in (
        ("delete_first", orig[1:]),
        ("delete_last", orig[:-1]),
        ("swap_first", orig[1] + orig[0] + orig[2:]),
    ):
        d = _copy(out, tmp_path / f"tamper_char_boundary_{tag}")
        def _mut_boundary(r: dict, bad_span: str = bad_span, tag: str = tag) -> None:
            e = r["annotations"]["errors"][0]
            s, en = e["span_start"], e["span_end"]
            cand = str(r["candidate_text"])
            r["candidate_text"] = cand[:s] + bad_span + cand[en:]
            e["span_text"] = bad_span
            e["span_end"] = s + len(bad_span)
            e["note"] = (
                "single-character transposition inside a word (misspelling)"
                if tag == "swap_first"
                else "single-character deletion inside a word (misspelling)"
            )
        _mut_row(d, char_row["record_id"], _mut_boundary)
        errs = validator.validate(d)
        assert any(
            "strict char_typo span is not an interior single-char deletion/transposition" in e
            for e in errs
        ), (tag, errs[:12])

def test_strict_text_policy_long_doc_precise_diff_rejects_word_drop_metadata_tamper():
    """Regression for the P1 autojunk token-diff bypass on long multi-error documents.

    With sequence length >200, popular tokens become junk under SequenceMatcher(autojunk=True);
    changed blocks then balloon and contain unchanged words, so tampering word_drop.removed_text
    to an unchanged word (e.g. "inferior"/"superior") wrongly grounded against the bloated
    base changed segment. The precise chunked/exact token diff must reject those tampers while
    still accepting the valid row. (Old code returns [] for the tampered cases.)
    """
    validator = _load_validator()
    sentences = [
        "En este caso, cuando el coste marginal de la unidad es inferior al coste medio, "
        "el coste medio siguiente tendra un valor inferior al coste medio.",
        "Ocurre lo contrario cuando el coste marginal de la unidad es superior al coste medio "
        "en el mercado y en la fabrica.",
        "La empresa puede producir hasta cierto punto, pero despues de que la produccion del "
        "producto alcance un coste minimo, la produccion posterior solo aumentara el coste total.",
        "El coste marginal de la produccion cambia cuando la fabrica produce una unidad "
        "adicional del bien en el mercado.",
        "El coste medio incluye gastos fijos como edificios y maquinaria, mientras que el coste "
        "marginal los ignora en el mercado.",
        "Los economistas comparan las decisiones de largo plazo con las decisiones de corto "
        "plazo en el mercado y en la fabrica cada ano.",
        "El comite explico el cambio en el coste total y la cantidad producida por la fabrica "
        "en la region el ano pasado.",
        "El informe describe resultados superiores para el proceso de produccion y el coste de "
        "la nueva maquina en la fabrica.",
        "Las bibliotecas publicas conservan libros y periodicos para futuros lectores en muchos "
        "paises y en muchas ciudades.",
        "Los investigadores explicaron los resultados durante una conferencia publica sobre la "
        "fabrica y el mercado en la region.",
    ]
    base = " ".join(sentences * 3)
    edits = []
    i = base.find("producir")
    assert i >= 0
    edits.append((i, i + len("producir"), "producr"))
    i = base.find("adicional")
    assert i >= 0
    edits.append((i, i + len("adicional"), ""))
    i = base.find("largo plazo")
    assert i >= 0
    edits.append((i, i + len("largo plazo"), "plazo largo"))
    i = base.rfind("muchas ciudades")
    assert i >= 0
    edits.append((i, i + len("muchas ciudades"), "ciudades muchas"))
    cand = base
    for s, e, rep in sorted(edits, key=lambda x: x[0], reverse=True):
        cand = cand[:s] + rep + cand[e:]
    assert len(validator._SIM_TOKEN_RE.findall(base)) > 1000
    assert validator._SIM_TOKEN_RE.findall(base) != validator._SIM_TOKEN_RE.findall(cand)

    p = cand.find("producr")
    dp = cand.find("una  unidad") + len("una ")
    q = cand.find("plazo largo")
    r = cand.rfind("ciudades muchas")
    assert p >= 0 and dp >= 0 and q >= 0 and r >= 0
    errors = [
        {"perturbation": "char_typo", "original_span_text": "producir", "span_text": "producr",
         "span_start": p, "span_end": p + len("producr"),
         "note": "single-character deletion inside a word (misspelling)"},
        {"perturbation": "word_drop", "removed_text": "adicional", "span_text": "",
         "span_start": dp, "span_end": dp, "note": "single content word deleted"},
        {"perturbation": "word_swap", "original_span_text": "largo plazo", "span_text": "plazo largo",
         "span_start": q, "span_end": q + len("plazo largo"), "note": "two adjacent words swapped"},
        {"perturbation": "word_swap", "original_span_text": "muchas ciudades", "span_text": "ciudades muchas",
         "span_start": r, "span_end": r + len("ciudades muchas"), "note": "two adjacent words swapped"},
    ]
    ops = ["char_typo", "word_drop", "word_swap"]
    assert validator._check_text_policy_strict("long_multi", base, cand, errors, ops) == []

    for tampered in ("inferior", "superior", "cuando", "coste", "marginal", "medio"):
        tampered_errors = copy.deepcopy(errors)
        next(e for e in tampered_errors if e["perturbation"] == "word_drop")["removed_text"] = tampered
        problems = validator._check_text_policy_strict("long_multi", base, cand, tampered_errors, ops)
        assert any(
            "strict word_drop removed_text" in msg and "not consistent with base_text -> candidate_text change" in msg
            for msg in problems
        ), (tampered, problems)
