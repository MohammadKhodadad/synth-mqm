import json
from collections import Counter
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace

import pytest
from test_pairwise_wikimedia import AGGREGATE, RELEASE, _section

from synth_mqm import pairwise_adapters as adapters
from synth_mqm import pairwise_token_base_inputs as inputs
from synth_mqm import pairwise_wikimedia as cx
from synth_mqm.pairwise_final_cleaning import _assess


def test_segment_identity_is_per_pinned_raw_row_not_language_pair(monkeypatch):
    file = SimpleNamespace(kind="scielo", repo="fixture", path="train", revision="v1", config_name="en-es-pt")
    row = {"translation": {"en": "One\r\n\r\n two", "es": "Uno\n dos", "pt": "Um\n dois"}}
    records = [({"row_group": 0, "row_in_group": i}, row) for i in range(2)]
    monkeypatch.setattr(adapters, "parquet_rows", lambda *args, **kwargs: iter(records))
    legacy = next(inputs.original_rows(file, None, {}, len, {}))
    assert legacy[4]["work_fingerprint"] is None and legacy[1][0]["text"] == "One two"

    def read():
        return list(inputs.original_rows(file, None, {}, len, {}, v2=True))

    rows = read()
    assert len(rows) == 6 and rows == read()
    assert rows[0][1][0]["text"] == "One\n\ntwo"
    keys = [item[4]["work_fingerprint"] for item in rows]
    assert len(set(keys[:3])) == len(set(keys[3:])) == 1 and keys[0] != keys[3]
    assert all(item[4]["source_detail"]["work_scope"] == "raw_row" and not item[5] for item in rows)
    file.revision = "v2"
    assert read()[0][4]["work_fingerprint"] not in keys


def test_legal_merges_restore_each_sides_actual_line_breaks_and_split_at_budget():
    file = SimpleNamespace(kind="multi_eurlex", languages=["en", "fr"])
    texts = {"en": "Article 1\nFirst\n\nArticle 2\nSecond\nArticle 3\nThird\nDone at Brussels",
             "fr": "Article 1\nPremier\nArticle 2\nDeuxième\n\nArticle 3\nTroisième\nFait à Bruxelles"}
    row = {"celex_id": "example", "text": texts}
    merge = partial(inputs._token_merge, lambda text: text.count("Article") * 4000, v2=True)
    full, first, second, third, merged = adapters.legal_units(file, row, Counter(), merge, v2=True)
    assert full.texts == tuple(texts.values())
    assert merged.merged and merged.constituents == first.constituents + second.constituents
    assert merged.texts == tuple(text.split("Article 3")[0].rstrip() for text in texts.values())
    assert all(text in full.texts[i] for i, text in enumerate(third.texts))


def test_page_keeps_internal_breaks_but_not_invented_sentence_paragraphs():
    doc = {"ids": ["a", "b"], "sentences": ["First\nline", "Next sentence"]}
    row = {"src_doc": doc, "tgt_doc": doc, "lang_pair": "en-ja", "src_doc_id": "left", "tgt_doc_id": "right",
           "alignment": [{"src": [key], "tgt": [key]} for key in doc["ids"]]}
    full, first, second = adapters.website_units(SimpleNamespace(config_name="en-ja"), row, Counter(),
                                                 partial(inputs._token_merge, len, v2=True), v2=True)
    assert full.texts[0] == "First\nline Next sentence" == first.texts[0] + " " + second.texts[0]


def test_paragraph_rendering_keeps_both_sides_and_normalizes_unicode():
    row = {"source_lang": "fr", "target_lang": "en", "book": "b", "para_id": 3,
           "source": "Cafe\u0301\r\n  au   lait", "human_translations": ["Coffee\n\nwith milk"]}
    unit, = adapters.paragraph_units(SimpleNamespace(languages=["fr"]), row, {"par3_human_versions_per_row": 1},
                                    Counter(), lambda text, _: len(text), v2=True)
    assert unit.texts == ("Café\nau lait", "Coffee\n\nwith milk")


def test_cx_rendering_only_after_original_checks(monkeypatch):
    pin = cx.DumpPin(RELEASE, AGGREGATE, 1, "a" * 64)
    records = [_section(1, "0", "Eins\n\nZwei", "Un\nDeux"), _section(1, "1", "Eins\nZwei", "Un\nDeux", "Un Deux")]
    group = [("1", str(i), AGGREGATE, i + 1, json.dumps(row)) for i, row in enumerate(records)]
    monkeypatch.setattr(cx, "_scratch", lambda _: nullcontext(":memory:"))
    monkeypatch.setattr(cx, "_stage_dumps", lambda *args: {AGGREGATE: pin})
    monkeypatch.setattr(cx, "_translation_groups", lambda *args: [(("de", "fr"), "1", group)])
    receipt = cx.Receipts()
    item, = inputs.wikipedia_sections((SimpleNamespace(sha256="b" * 64), []), None, receipt, v2=True)
    assert [side["text"] for side in item[1]] == ["Eins\n\nZwei", "Un\nDeux"]
    assert receipt.counts["section_raw_mt_identity"] == 1


@pytest.mark.parametrize("text", [
    "В отчёте о качестве перевода были представлены важные результаты исследования для всех участников. "
    "Авторы также объяснили, что это решение помогает избежать ошибок при работе.",
    "Questo è il primo esempio di un testo scritto per spiegare il progetto. "
    "Il secondo esempio descrive un metodo diverso per mostrare i risultati della ricerca.",
    "这是一段用于测试多语言文档清理的中文说明文字，内容包括研究背景、数据来源、实验设计和具体实施步骤。"
    "为了确保不同语言版本之间的质量，我们需要仔细检查每一个段落，并且保留原始文档中已有的自然换行。",
])
def test_v2_copy_fallback_requires_substantial_identical_cross_language_prose(text):
    def assess(left, right, *, v2=True, languages=("it", "zh")):
        sides = [{"language": lang, "text": value} for lang, value in zip(languages, (left, right), strict=True)]
        return _assess({"origin": "segment", "sides": sides, "provenance": {}}, v2=v2)[0]

    assert assess(text, text, v2=False) == []
    assert assess(text, text.replace(" ", "\n")) == ["copied_cross_language_prose"]
    assert assess(text, text + " extra") == []
    assert assess(text, text, languages=("it", "it-IT")) == []
    assert assess("Roma. Milano.", "Roma. Milano.") == []
