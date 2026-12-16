"""Validator / scoring tests (no network, no API key)."""

from __future__ import annotations

import pytest

from synth_mqm.improve import build_improve_user_prompt, build_improved_row, validate_improve_payload
from synth_mqm.llm_perturb import (
    LLM_OPS,
    build_llm_perturb_row,
    select_op_sentences,
    single_edit_region,
    validate_edited_sentence,
    validate_llm_perturb_payload,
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


def _validate_improve(payload, target, doc_id="d1"):
    return validate_improve_payload(payload, target, doc_id)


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

    # zero-edit valid payload
    ok0, probs0, info0 = _validate_improve({"doc_id": "d1", "improved_text": target, "edits": []}, target)
    assert ok0, probs0
    assert info0["n_edits"] == 0

    # reconstruction mismatch
    bad = dict(ok_payload, improved_text="Completely different text.")
    ok, problems, _ = _validate_improve(bad, target)
    assert not ok and any("does not reproduce" in p for p in problems)

    # doc_id mismatch
    ok, problems, _ = _validate_improve(dict(ok_payload, doc_id="d2"), target)
    assert not ok and any("doc_id mismatch" in p for p in problems)

    # no-op edit is ignored (harmless "keep unchanged" entry) when its metadata is valid
    noop = {"doc_id": "d1", "edits": [{"original": "25", "improved": "25", "category": "accuracy/mistranslation", "severity": "major", "reason": "x"}]}
    ok, problems, info_noop = _validate_improve(noop, target)
    assert ok, problems
    assert info_noop["ignored_noop_edits"] == 1 and info_noop["n_edits"] == 0
    assert info_noop["improved_text"] == target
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
