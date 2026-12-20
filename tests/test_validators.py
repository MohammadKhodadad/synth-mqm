"""Validator / scoring tests (no network, no API key)."""

from __future__ import annotations

import pytest

from synth_mqm.improve import (
    build_improve_user_prompt,
    build_improved_row,
    is_eligible_better_row,
    validate_improve_payload,
)
from synth_mqm.llm_perturb import (
    LLM_OPS,
    PERTURB_VERIFY_SCHEMA,
    build_llm_perturb_row,
    build_perturb_system_prompt,
    build_perturb_user_prompt,
    build_perturb_verify_system_prompt,
    build_perturb_verify_user_prompt,
    levenshtein_distance,
    levenshtein_ratio,
    select_op_sentences,
    select_sentence_context,
    single_edit_region,
    validate_edited_sentence,
    validate_llm_perturb_payload,
    validate_perturb_verify_payload,
)
from synth_mqm.scoring import error_weight, score_errors


def test_scoring_weights_and_scores():
    assert error_weight("fluency", "punctuation", "minor") == pytest.approx(0.1)
    assert error_weight("fluency", "grammar", "minor") == 1.0
    assert error_weight("accuracy", "mistranslation", "major") == 5.0
    assert error_weight("accuracy", "omission", "critical") == 25.0
    assert error_weight("accuracy", "omission", "neutral") == 0.0
    e1 = {"weight": 5.0}
    e2 = {"weight": 0.1}
    s = score_errors([e1, e2], 100)
    assert s["penalty_total"] == pytest.approx(5.1)
    assert s["error_count"] == 2
    assert s["penalty_per_1k_words"] == pytest.approx(51.0)
    assert s["wmt_mqm_like_score"] == pytest.approx(-5.1)
    assert s["raw_quality_score_0_100"] == pytest.approx(94.9)
    # words=0 is guarded to 1
    assert score_errors([e1], 0)["words"] == 1


def _validate_improve(payload, target, doc_id="d1", **kwargs):
    return validate_improve_payload(payload, target, doc_id, **kwargs)


def test_improve_validator_accepts_and_rejects():
    target = "The cost was 25 in 1990.\n\nThe second paragraph stays here."
    ok_payload = {
        "doc_id": "d1",
        "improved_text": "The cost was 30 in 1990.\n\nThe second paragraph stays here.",
        "edits": [{"original": "25", "improved": "30", "category": "accuracy/mistranslation", "severity": "major", "reason": "source says 30"}],
    }
    ok, problems, info = _validate_improve(ok_payload, target)
    assert ok, problems
    assert info["reconstructs_improved_text"] is True
    assert info["same_paragraph_breaks"] is True
    assert info["n_edits"] == 1
    row = build_improved_row("en2is", {
        "doc_id": "d1", "source_lang": "en", "target_lang": "is", "source_text": "src", "target_text": target,
        "meta": {"sourceTitle": "S", "targetTitle": "T"}, "stats": {},
    }, ok_payload, info, provenance={"provider": "replay", "model": "replay", "request_id": "improve:en2is:d1:improve-v1", "cached": False})
    assert row["candidate_kind"] == "agent_improved"
    assert row["tier"] == "better"
    assert row["annotations"]["label_status"] == "agent_claimed_improvement"
    assert row["validation"]["reconstructs_improved_text"] is True

    # zero-edit payload is rejected under the default no-op BETTER policy
    ok0, probs0, info0 = _validate_improve({"doc_id": "d1", "improved_text": target, "edits": []}, target)
    assert not ok0 and any("no_effective_edits" in p or "no_op_better_rejected" in p for p in probs0)
    assert info0["n_edits"] == 0 and info0["no_op_better"] is True
    assert info0["rejection_reason"] == "no_op_better_rejected"
    # explicit opt-out keeps the legacy acceptance but still flags no_op_better
    ok0b, probs0b, info0b = _validate_improve(
        {"doc_id": "d1", "improved_text": target, "edits": []}, target, exclude_noop_better=False
    )
    assert ok0b, probs0b and info0b["no_op_better"] is True
    zero_row = build_improved_row("en2is", {
        "doc_id": "d1", "source_lang": "en", "target_lang": "is", "source_text": "src", "target_text": target,
        "meta": {"sourceTitle": "S", "targetTitle": "T"}, "stats": {},
    }, {"doc_id": "d1", "improved_text": target, "edits": []}, info0b, provenance={"provider": "replay"})
    assert zero_row["no_op_better"] is True
    # reusable eligibility helper
    assert row["no_op_better"] is False
    assert is_eligible_better_row(row) is True
    assert is_eligible_better_row(zero_row) is False
    for bad_row in (
        {**row, "no_op_better": True},
        {**row, "edits": []},
        {**row, "edits": [{"original": "25", "improved": "25"}]},
        {**row, "candidate_text": row["default_text"]},
        {**row, "validation": {"n_edits": 0}},
        {**row, "candidate_text": target},
    ):
        assert is_eligible_better_row(bad_row) is False, bad_row
    assert is_eligible_better_row(row, human_text=row["candidate_text"] + "x") is True
    assert is_eligible_better_row(row, human_text=row["candidate_text"]) is False
    legacy_row = {"record_id": "a1:fr:better", "candidate_kind": "better", "candidate_text": "BFR", "default_text": "HFR"}
    assert is_eligible_better_row(legacy_row) is True
    assert is_eligible_better_row({**legacy_row, "candidate_text": "HFR"}) is False

    # reconstruction mismatch
    bad = dict(ok_payload, improved_text="Completely different text.")
    ok, problems, _ = _validate_improve(bad, target)
    assert not ok and any("does not reproduce" in p for p in problems)

    # doc_id mismatch
    ok, problems, _ = _validate_improve(dict(ok_payload, doc_id="d2"), target)
    assert not ok and any("doc_id mismatch" in p for p in problems)

    # no-op edit is ignored for effective edits, leaving zero effective edits -> rejected
    noop = {"doc_id": "d1", "edits": [{"original": "25", "improved": "25", "category": "accuracy/mistranslation", "severity": "major", "reason": "x"}]}
    ok, problems, info_noop = _validate_improve(noop, target)
    assert not ok and any("no_effective_edits" in p for p in problems)
    assert info_noop["ignored_noop_edits"] == 1 and info_noop["n_edits"] == 0
    assert info_noop["improved_text"] == target and info_noop["no_op_better"] is True
    # ... but a no-op with invalid metadata is still a validation problem
    bad_noop = {"doc_id": "d1", "edits": [{"original": "25", "improved": "25", "category": "bad/cat", "severity": "major", "reason": "x"}]}
    ok, problems, _ = _validate_improve(bad_noop, target)
    assert not ok and any("category" in p for p in problems)

    # edit-only contract (current live schema): improved_text is reconstructed from edits
    edit_only = {"doc_id": "d1", "edits": [{"original": "25", "improved": "30", "category": "accuracy/mistranslation", "severity": "major", "reason": "source says 30"}]}
    ok, problems, info_e = _validate_improve(edit_only, target)
    assert ok, problems
    assert info_e["improved_text"] == "The cost was 30 in 1990.\n\nThe second paragraph stays here."
    assert info_e["reconstructs_improved_text"] is True and info_e["n_edits"] == 1

    # paragraph structure changed
    changed = {"doc_id": "d1", "improved_text": "The cost was 30 in 1990. The second paragraph stays here.", "edits": [{"original": "25", "improved": "30", "category": "accuracy/mistranslation", "severity": "major", "reason": "source says 30"}]}
    ok, problems, _ = _validate_improve(changed, target)
    assert not ok and any("reproduce" in p or "paragraph" in p for p in problems)

    # bad category / severity
    badcat = {"doc_id": "d1", "improved_text": "The cost was 30 in 1990.\n\nThe second paragraph stays here.", "edits": [{"original": "25", "improved": "30", "category": "not/a-category", "severity": "huge", "reason": "x"}]}
    ok, problems, _ = _validate_improve(badcat, target)
    assert not ok and any("category" in p for p in problems) and any("severity" in p for p in problems)

    # a rewrite attempt (huge replacement edit) fails the similarity + paragraph guards
    rewrite_text = "Completely different wording for the whole document with nothing preserved at all. Another unrelated closing paragraph."
    rewrite = {"doc_id": "d1", "edits": [{"original": target, "improved": rewrite_text, "category": "style/awkward", "severity": "minor", "reason": "x"}]}
    ok, problems, _ = _validate_improve(rewrite, target)
    assert not ok and any("similarity too low" in p for p in problems) and any("paragraph structure" in p for p in problems)

    prompt = build_improve_user_prompt({"doc_id": "d1", "source_text": "src", "target_text": target, "source_lang": "en", "target_lang": "is", "meta": {}})
    assert "=== SOURCE (en) ===" in prompt and "=== TARGET (is) ===" in prompt
    assert "Return JSON" in prompt and "improved_text" not in prompt


def test_edited_sentence_validation_and_regions():
    orig = "Heyrnarfræðingur metur þörfina og veitir ráðleggingar."
    edited = "Sérfræðingur metur þörfina og veitir ráðleggingar."
    ok, problems, info = validate_edited_sentence(orig, edited)
    assert ok, problems
    o_s, o_e, e_s, e_e = single_edit_region(orig, edited)
    # word-boundary expansion: full changed word, not a character-minimal prefix/suffix fragment
    assert edited[e_s:e_e] == "Sérfræðingur"
    assert orig[o_s:o_e] == "Heyrnarfræðingur"

    # pure insertion (negation) keeps the minimal region
    orig2 = "Þeir eru menntaðir í líffærafræði."
    edited2 = "Þeir eru ekki menntaðir í líffærafræði."
    ok, problems, info = validate_edited_sentence(orig2, edited2)
    assert ok, problems
    o_s, o_e, e_s, e_e = single_edit_region(orig2, edited2)
    assert orig2[o_s:o_e] == "" and edited2[e_s:e_e] == "ekki "

    # rejects
    assert not validate_edited_sentence(orig, orig)[0]
    ok, problems, _ = validate_edited_sentence(orig, orig.replace("metur", "metur\nog"))
    assert not ok and any("line break" in p for p in problems)
    ok, problems, _ = validate_edited_sentence(orig, "Something completely unrelated and long enough to have low similarity.")
    assert not ok
    ok, problems, _ = validate_edited_sentence(orig, orig + " <extra_id_0>")
    assert not ok and any("bracket" in p for p in problems)
    ok, problems, _ = validate_edited_sentence(orig, "")
    assert not ok


def test_perturb_payload_and_row():
    # skip payload accepted
    ok, problems, info = validate_llm_perturb_payload("gender_pronoun", "Þeir ráðleggja fjölskyldum um heyrn.", {"skip": True, "reason": "no pronoun"})
    assert ok and info["skip"] is True

    payload = {"edited_sentence": "Þeir ráðleggja fjölskyldum ekki um heyrn.", "note": "negation inserted", "skip": False, "reason": None}
    real_sentence = "Þeir ráðleggja fjölskyldum um heyrn."
    doc_target = "Fyrsta setningin er hér. " + real_sentence + " Þriðja setningin bætist við."
    ok, problems, _ = validate_llm_perturb_payload("negation", real_sentence, payload)
    assert ok, problems
    doc = {
        "doc_id": "d1", "source_lang": "en", "target_lang": "is", "target_text": doc_target,
        "source_text": "s", "meta": {"sourceTitle": "S", "targetTitle": "T"}, "stats": {},
    }
    row, err = build_llm_perturb_row("en2is", doc, "negation", real_sentence, payload,
                                     provenance={"provider": "replay", "model": "replay", "request_id": "x", "cached": False})
    assert err is None and row is not None
    e = row["annotations"]["errors"][0]
    assert row["candidate_kind"] == "llm_perturbed"
    assert row["annotations"]["label_status"] == "llm_generated_pending_audit"
    assert row["candidate_text"][e["span_start"]:e["span_end"]] == e["span_text"]
    assert e["type"] == f"{LLM_OPS['negation']['category']}/{LLM_OPS['negation']['subcategory']}"
    assert e["severity"] == LLM_OPS["negation"]["severity"]
    assert "ekki" in e["span_text"]
    assert row["candidate_text"].count("ekki") == 1
    # row for a sentence not in the doc is rejected
    row_bad, err_bad = build_llm_perturb_row("en2is", doc, "negation", "Ekki til staðar.", payload, provenance={})
    assert row_bad is None and err_bad


def test_sentence_splitter_abbreviations_citations_and_entities():
    from synth_mqm.perturb import extract_entities, split_sentences

    text = (
        "Vísindamenn settu fram þá skýringu að þetta hafi átt sér stað (s.s. vélum og tækjum) til að henta. "
        "Hann lauk D.Phil. prófi hjá Thomas W. Simons Jr árið 1995.[1][2] Hann varð seinna sendiherra. "
        "Þann 25. september 2020 var hann tilnefndur.[2] Næsta setning hefst hér."
    )
    sents = [s.text for s in split_sentences(text)]
    assert len(sents) == 5, sents
    assert sents[0].endswith("til að henta.") and "(s.s. vélum og tækjum)" in sents[0]
    assert sents[1].endswith("árið 1995.[1][2]") and "Thomas W. Simons Jr" in sents[1] and "D.Phil. prófi" in sents[1]
    assert sents[2] == "Hann varð seinna sendiherra."
    assert sents[3].startswith("Þann 25. september 2020") and sents[3].endswith("tilnefndur.[2]")
    assert sents[4] == "Næsta setning hefst hér."
    # "Phil" inside "D.Phil." is not a named entity
    ents = extract_entities("Hann lauk D.Phil. prófi hjá Oxford. Snyder kenndi við Yale.")
    assert "Phil" not in ents and "D.Phil" not in ents
    assert "Oxford" in ents


def test_edit_region_punctuation_and_intra_word_spans():
    # pure punctuation substitution keeps a minimal span (no swallowed preceding word)
    o_s, o_e, e_s, e_e = single_edit_region("foo, bar", "foo; bar")
    assert (o_s, o_e) == (3, 4) and (e_s, e_e) == (3, 4)
    # insertion inside a word expands to the whole changed word
    o_s, o_e, e_s, e_e = single_edit_region("Hann gerist frægur.", "Hann gerðist frægur.")
    assert "Hann gerist frægur."[o_s:o_e] == "gerist" and "Hann gerðist frægur."[e_s:e_e] == "gerðist"
    # word-final insertion ("jafn" -> "jafnt") also expands to the whole word, not a bare letter
    o_s, o_e, e_s, e_e = single_edit_region("Það er jafn gott.", "Það er jafnt gott.")
    assert "Það er jafn gott."[o_s:o_e] == "jafn" and "Það er jafnt gott."[e_s:e_e] == "jafnt"
    # trailing-letter deletion expands to the whole word instead of an empty sub-word span
    o_s, o_e, e_s, e_e = single_edit_region("Fyrsti hluti er hér.", "Fyrst hluti er hér.")
    assert "Fyrsti hluti er hér."[o_s:o_e] == "Fyrsti" and "Fyrst hluti er hér."[e_s:e_e] == "Fyrst"
    # skip without reason is rejected
    ok, problems, _ = validate_llm_perturb_payload("gender_pronoun", "Hann fór.", {"skip": True, "reason": ""})
    assert not ok and any("reason" in p for p in problems)


def test_select_op_sentences_deterministic_and_unique():
    text = "Fyrsta setningin er hér og hún er löng. " * 2 + "Önnur setning kemur síðan og hún er einstök í textanum. Þriðja setningin fylgir líka og hún er nógu löng til að vera með."
    a = select_op_sentences(text, ["negation", "antonym", "tense"], 13, "d1")
    b = select_op_sentences(text, ["negation", "antonym", "tense"], 13, "d1")
    assert a == b
    assert all(v is not None for v in a.values())
    # duplicated sentence is not selected
    assert a["negation"] != "Fyrsta setningin er hér og hún er löng."


def test_metadoceval_levenshtein_and_threshold_boundaries():
    assert levenshtein_distance("kitten", "sitting") == 3
    assert levenshtein_distance("", "abc") == 3
    assert levenshtein_ratio("abc", "abd") == pytest.approx(1 / 3)
    assert levenshtein_ratio("abc", "abc") == 0.0
    assert levenshtein_ratio("", "") == 0.0
    # explicit per-op thresholds
    assert LLM_OPS["negation"]["max_levenshtein_ratio"] == 0.20
    assert LLM_OPS["tense"]["max_levenshtein_ratio"] == 0.30
    assert LLM_OPS["tense_consistency"]["max_levenshtein_ratio"] == 0.30
    assert LLM_OPS["plausible_insert"]["max_levenshtein_ratio"] == 0.35
    assert LLM_OPS["omit_ne"]["max_levenshtein_ratio"] == 0.25
    orig = "The committee published a detailed report about production costs in the old factory."
    # small same-shape replacement is accepted and reports QC metadata/threshold
    payload = {"edited_sentence": orig.replace("committee", "panel"), "note": "x", "skip": False, "reason": None}
    ok, problems, info = validate_llm_perturb_payload("unit_substitution", orig, payload)
    assert ok, problems
    assert info["edit_shape"] == "replacement"
    assert info["max_levenshtein_ratio"] == 0.20
    assert info["levenshtein_ratio"] == pytest.approx(
        round(levenshtein_ratio(orig, payload["edited_sentence"]), 6)
    )
    assert info["levenshtein_ratio"] <= 0.20
    assert info["sentence_words"] == len(orig.split())
    assert info["qc_checks"]["levenshtein_ok"] is True and info["qc_checks"]["shape_ok"] is True
    # a large edit exceeds the 0.20 threshold (even if similarity might be near/over the floor)
    big = orig.replace("committee published a detailed report", "panel issued a very short note")
    ok, problems, _ = validate_llm_perturb_payload(
        "unit_substitution", orig,
        {"edited_sentence": big, "note": "x", "skip": False, "reason": None},
    )
    assert not ok and any("levenshtein ratio too high" in p for p in problems), problems
    # tense allows up to 0.30: same edit has higher threshold metadata
    ok_t, problems_t, info_t = validate_llm_perturb_payload(
        "tense", orig, {"edited_sentence": orig.replace("published", "publishes"), "note": "x", "skip": False, "reason": None},
    )
    assert ok_t, problems_t
    assert info_t["max_levenshtein_ratio"] == 0.30 and info_t["edit_shape"] == "replacement"
    # exact Levenshtein boundary (<= threshold accepted, just above rejected)
    tail80 = (" the committee published a detailed report about costs in old labor")[:64]
    orig20 = "q" * 16 + tail80  # len 80
    ed20 = "z" * 16 + tail80  # 16/80 = 0.20 exactly
    assert len(orig20) == len(ed20) == 80
    ok20, probs20, info20 = validate_llm_perturb_payload(
        "antonym", orig20, {"edited_sentence": ed20, "note": "x", "skip": False, "reason": None})
    assert ok20, probs20
    assert info20["levenshtein_ratio"] == pytest.approx(0.20)
    over20 = "z" * 17 + tail80[1:]  # 17/80 = 0.2125 > 0.20
    assert len(over20) == 80
    ok_over20, probs_over20, _ = validate_llm_perturb_payload(
        "antonym", orig20, {"edited_sentence": over20, "note": "x", "skip": False, "reason": None})
    assert not ok_over20 and any("levenshtein ratio too high" in p for p in probs_over20), probs_over20
    tail100 = (" the committee published a detailed report about costs in old labor and offices")[:70]
    orig30 = "q" * 30 + tail100  # len 100
    ed30 = "z" * 30 + tail100  # 30/100 = 0.30 exactly
    assert len(orig30) == len(ed30) == 100
    ok30, probs30, _ = validate_llm_perturb_payload(
        "tense", orig30, {"edited_sentence": ed30, "note": "x", "skip": False, "reason": None})
    assert ok30, probs30
    over30 = "z" * 31 + tail100[1:]  # 0.31 > 0.30
    assert len(over30) == 100
    ok_over30, probs_over30, _ = validate_llm_perturb_payload(
        "tense", orig30, {"edited_sentence": over30, "note": "x", "skip": False, "reason": None})
    assert not ok_over30 and any("levenshtein ratio too high" in p for p in probs_over30), probs_over30
    # 2-arg validate_edited_sentence remains compatible and still returns QC info
    ok2, problems2, info2 = validate_edited_sentence(orig, orig.replace("committee", "panel"))
    assert ok2, problems2
    assert "levenshtein_ratio" in info2 and "qc_checks" in info2
    assert info2["qc_checks"]["single_hunk"] is True
    assert not validate_edited_sentence(orig, orig)[0]


def test_metadoceval_single_hunk_rejects_disjoint_edits():
    orig = "The committee published a detailed report about production costs in the old factory."
    disjoint = orig.replace("committee", "panel").replace("factory", "plant")
    # small Levenshtein ratio + replacement shape, but two changed hunks separated by alnum text
    ok, problems, _ = validate_llm_perturb_payload(
        "antonym", orig,
        {"edited_sentence": disjoint, "note": "x", "skip": False, "reason": None},
    )
    assert not ok and any("disjoint" in p for p in problems), problems
    ok2, problems2, _ = validate_edited_sentence(orig, disjoint)
    assert not ok2 and any("disjoint" in p for p in problems2), problems2
    # adjacent phrase replacement (difference split across a space) is still one merged edit
    orig2 = "The report was very good and the committee published it."
    edited2 = orig2.replace("very good", "quite bad")
    ok3, problems3, info3 = validate_llm_perturb_payload(
        "mask_infill", orig2,
        {"edited_sentence": edited2, "note": "x", "skip": False, "reason": None},
    )
    assert ok3, problems3
    assert info3["edit_shape"] == "replacement"
    assert info3["qc_checks"]["single_hunk"] is True and info3["qc_checks"]["hunk_count"] == 1


def test_metadoceval_single_hunk_cjk_long_bridge_rejected_but_short_edit_accepted():
    # zh: two distant single-character changes (no punctuation between them) must NOT merge via
    # the bounded word-internal bridge rule, even though the Levenshtein ratio is small.
    zh = "委员会发布了关于生产成本的详细报告并且提到了旧工厂"
    zh_distant = "X" + zh[1:-1] + "Y"
    ok_zh, problems_zh, _ = validate_llm_perturb_payload(
        "terminology_substitution", zh,
        {"edited_sentence": zh_distant, "note": "x", "skip": False, "reason": None},
    )
    assert not ok_zh and any("disjoint" in p for p in problems_zh), problems_zh
    # a local short contiguous phrase edit in zh is still accepted as one hunk
    zh_local = zh.replace("生产成本", "制造费用")
    ok_zh_local, problems_zh_local, info_zh_local = validate_llm_perturb_payload(
        "terminology_substitution", zh,
        {"edited_sentence": zh_local, "note": "x", "skip": False, "reason": None},
    )
    assert ok_zh_local, problems_zh_local
    assert info_zh_local["edit_shape"] == "replacement"
    assert info_zh_local["qc_checks"]["single_hunk"] is True

    # ja: two distant single-character changes separated by a long CJK bridge are rejected
    ja = "委員会は生産コストに関する詳細な報告書を発表し古い工場に言及した"
    ja_distant = "X" + ja[1:-1] + "Y"
    ok_ja, problems_ja, _ = validate_llm_perturb_payload(
        "tense_consistency", ja,
        {"edited_sentence": ja_distant, "note": "x", "skip": False, "reason": None},
    )
    assert not ok_ja and any("disjoint" in p for p in problems_ja), problems_ja
    # a local short phrase replacement in ja is accepted (internal equal fragments are <= 2 chars)
    ja_local = ja.replace("詳細な", "簡単な")
    ok_ja_local, problems_ja_local, info_ja_local = validate_llm_perturb_payload(
        "tense_consistency", ja,
        {"edited_sentence": ja_local, "note": "x", "skip": False, "reason": None},
    )
    assert ok_ja_local, problems_ja_local
    assert info_ja_local["edit_shape"] == "replacement"
    assert info_ja_local["qc_checks"]["single_hunk"] is True
    # legitimate short word-internal Latin split (committee -> panel) still merges
    latin = "The committee published a detailed report about production costs."
    ok_lat, problems_lat, info_lat = validate_llm_perturb_payload(
        "antonym", latin,
        {"edited_sentence": latin.replace("committee", "panel"), "note": "x", "skip": False, "reason": None},
    )
    assert ok_lat, problems_lat
    assert info_lat["qc_checks"]["single_hunk"] is True and info_lat["qc_checks"]["hunk_count"] == 1


def test_metadoceval_op_shape_checks_and_skip():
    base = "The committee published a detailed report about production costs in the old factory."
    # pure insertion ops: 1-5 added words, no replacement
    ok, problems, info = validate_llm_perturb_payload(
        "plausible_insert", base,
        {"edited_sentence": base.replace("published", "published very"), "note": "x", "skip": False, "reason": None},
    )
    assert ok, problems
    assert info["edit_shape"] == "insertion"
    ok, problems, _ = validate_llm_perturb_payload(
        "plausible_insert", base,
        {"edited_sentence": base.replace("published", "published one two three four five six"), "note": "x",
         "skip": False, "reason": None},
    )
    assert not ok and any("may insert 1-5 words" in p for p in problems), problems
    ok, problems, _ = validate_llm_perturb_payload(
        "plausible_insert", base,
        {"edited_sentence": base.replace("report", "summary"), "note": "x", "skip": False, "reason": None},
    )
    assert not ok and any("pure insertion" in p for p in problems), problems
    # pure deletion ops: 1-8 removed words, no replacement/insertion
    ok, problems, info = validate_llm_perturb_payload(
        "omit_subject", base,
        {"edited_sentence": base.replace("The committee ", ""), "note": "x", "skip": False, "reason": None},
    )
    assert ok, problems
    assert info["edit_shape"] == "deletion"
    ok, problems, _ = validate_llm_perturb_payload(
        "omit_ne", base,
        {"edited_sentence": base.replace("committee", "panel"), "note": "x", "skip": False, "reason": None},
    )
    assert not ok and any("pure deletion" in p for p in problems), problems
    many = " ".join(["word"] * 9)
    ok, problems, _ = validate_llm_perturb_payload(
        "omit_conjunction", base,
        {"edited_sentence": base.replace("The committee", many), "note": "x", "skip": False, "reason": None},
    )
    assert not ok and any("may delete 1-8 words" in p or "pure deletion" in p for p in problems), problems
    # replacement ops require both sides non-empty; mask_infill span <=4 words both sides
    ok, problems, _ = validate_llm_perturb_payload(
        "antonym", base,
        {"edited_sentence": base.replace("published", "published widely"), "note": "x", "skip": False, "reason": None},
    )
    assert not ok and any("pure insertion" in p or "replacement" in p for p in problems), problems
    ok, problems, info = validate_llm_perturb_payload(
        "mask_infill", base,
        {"edited_sentence": base.replace("committee", "panel"), "note": "x", "skip": False, "reason": None},
    )
    assert ok and info["edit_shape"] == "replacement", problems
    ok, problems, _ = validate_llm_perturb_payload(
        "mask_infill", base,
        {"edited_sentence": base.replace("The committee published", "one two three four five"), "note": "x",
         "skip": False, "reason": None},
    )
    assert not ok and any("1-4 words" in p for p in problems), problems
    # negation allows insertion/deletion/replacement
    for ed in (base.replace("published", "published not"),
               base.replace("detailed ", ""),
               base.replace("committee", "panel")):
        ok, problems, _ = validate_llm_perturb_payload(
            "negation", base, {"edited_sentence": ed, "note": "x", "skip": False, "reason": None})
        assert ok, problems
    # skip rather than force; no-op and bad skip rejected
    ok, problems, info = validate_llm_perturb_payload(
        "lexical_consistency", base, {"skip": True, "reason": "term does not recur in context"})
    assert ok and info["skip"] is True
    assert not validate_llm_perturb_payload("lexical_consistency", base, {"skip": True, "reason": ""})[0]
    assert not validate_llm_perturb_payload(
        "lexical_consistency", base,
        {"skip": True, "reason": "x", "edited_sentence": base},
    )[0]
    assert not validate_llm_perturb_payload(
        "negation", base, {"edited_sentence": base, "note": "x", "skip": False, "reason": None})[0]


def test_metadoceval_prompts_context_and_verifier():
    sys_prompt = build_perturb_system_prompt("en", "fr")
    assert "professional linguist" in sys_prompt and "French" in sys_prompt
    assert "exactly ONE" in sys_prompt and "JSON" in sys_prompt
    target = "Le comité a publié un rapport détaillé sur les coûts de production."
    user = build_perturb_user_prompt(
        "conjunction_substitution", target, "fr",
        context={"before": ["La réunion a commencé tôt."], "after": ["Les experts ont répondu ensuite."]},
    )
    assert "context only — do not edit" in user
    assert user.index("context only — do not edit") < user.index("Target sentence (French)")
    assert "La réunion a commencé tôt." in user and "Les experts ont répondu ensuite." in user
    assert "skip rather than force an edit" in user
    assert "French" in user and "conjunction_substitution" in user
    plain = build_perturb_user_prompt("lexical_consistency", target, "fr")
    assert "Target-language context" not in plain and "Target sentence (French)" in plain
    # deterministic up-to-2-neighbour context window
    text = "First sentence one here. Second sentence two here. Third sentence target here. Fourth sentence four here. Fifth sentence five here."
    ctx = select_sentence_context(text, "Third sentence target here.")
    assert ctx == {"before": ["First sentence one here.", "Second sentence two here."],
                   "after": ["Fourth sentence four here.", "Fifth sentence five here."]}
    assert select_sentence_context(text, "not a sentence") == {"before": [], "after": []}
    # verifier schema/prompts/validator
    assert set(PERTURB_VERIFY_SCHEMA["properties"]) == {"valid", "reason"}
    vsys = build_perturb_verify_system_prompt("fr")
    assert "independent" in vsys and "French" in vsys and "JSON" in vsys
    assert "language-quality verifier" in vsys and "translation quality" not in vsys
    # English target (src==tgt): treated as a target-language linguist/editor, never en->en post-editor.
    en_sys = build_perturb_system_prompt("en", "en")
    assert "English" in en_sys and "target-language editor" in en_sys
    assert "professional" in en_sys and "linguist" in en_sys
    assert "post-editor" not in en_sys and "->" not in en_sys
    assert "French" in sys_prompt and "translation post-editor" in sys_prompt
    vuser = build_perturb_verify_user_prompt(
        "lexical_consistency", "Original sentence.", "Edited sentence.", "fr",
        context={"before": ["Contexte précédent."]},
    )
    assert "Original sentence." in vuser and "Edited sentence." in vuser
    assert "context only — do not edit" in vuser and "French" in vuser
    assert validate_perturb_verify_payload({"valid": True, "reason": None})[0]
    assert validate_perturb_verify_payload({"valid": False, "reason": "unrelated drift"})[0]
    ok, problems, _ = validate_perturb_verify_payload({"valid": False, "reason": ""})
    assert not ok and any("non-empty reason" in p for p in problems)
    assert not validate_perturb_verify_payload({"valid": "yes", "reason": "x"})[0]
    assert not validate_perturb_verify_payload({"valid": True})[0]
