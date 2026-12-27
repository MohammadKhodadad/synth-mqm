import gzip
import io
import json
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from synth_mqm import global_voices as gv
from synth_mqm import pairwise_global_voices as importer
from synth_mqm.pairwise_assemble import encode


def article(lang, name, sentences, *, author="Published Author", translator="Published Translator"):
    host = f"{lang}.globalvoices.org" if lang != "en" else "globalvoices.org"
    text = "".join(f'<s id="{i}">{word} </s>' for i, word in enumerate(sentences, 1))
    return (f"<document><URL>http://{host}/{name}/</URL><TITLE>Not a sentence</TITLE><P>{text}</P>"
            f'<AUTHOR name="{author}"/><TRANSLATOR name="{translator}"/></document>')


def group(pair, left, right, *links):
    first, second = pair.split("-")
    return ({"fromDoc": f"{first}/{left}.xml.gz", "toDoc": f"{second}/{right}.xml.gz", "targType": "s"}, links)


def alignment(groups):
    root = ET.Element("cesAlign")
    for attrs, links in groups:
        node = ET.SubElement(root, "linkGrp", attrs)
        for link in links:
            ET.SubElement(node, "link", {"xtargets": link})
    return gzip.compress(b'<!DOCTYPE cesAlign SYSTEM "unused.dtd">' + ET.tostring(root), mtime=0)


def zip_bytes(lang, docs):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in docs.items():
            archive.writestr(f"GlobalVoices/raw/{lang}/{name}.xml", content)
    return data.getvalue()


@pytest.fixture
def cache_factory(monkeypatch):
    with TemporaryDirectory(dir=Path.cwd()) as temp:
        cache = Path(temp)
        (cache / "raw").mkdir(mode=0o700)
        (cache / "xml").mkdir(mode=0o700)

        def setup(docs, groups):
            digests = {}
            for lang, examples in docs.items():
                data = zip_bytes(lang, examples)
                path = f"raw/{lang}.zip"
                (cache / path).write_bytes(data)
                digests[path] = sha256(data).hexdigest()
                monkeypatch.setitem(gv.RAW_BYTES, lang, len(data))
            for pair, examples in groups.items():
                data = alignment(examples)
                path = f"xml/{pair}.xml.gz"
                (cache / path).write_bytes(data)
                digests[path] = sha256(data).hexdigest()
                monkeypatch.setitem(importer.LINK_BYTES, pair, len(data))
            return cache, digests

        yield setup


def review(row, source_lang="en", rights="cleared_cc_by_3_0"):
    pubs = row["provenance"]["source_detail"]["released_publications_in_opus_order"]
    source = next(pub for pub in pubs if pub["language"] == source_lang)
    target = next(pub for pub in pubs if pub["language"] != source_lang)

    def publication(pub, translators=()):
        return importer.Publication(pub["language"], pub["urls"][0].replace("http:", "https:"),
                                    tuple(pub["authors"]), translators, "2017-05-01")

    return importer.ExcerptReview(
        "https://globalvoices.org/canonical-work/", publication(source), publication(target, tuple(target["translators"])),
        "private evidence item: source-language publication and target's original link",
        "https://private.example.invalid/reviewer-ledger/human-confirmation", rights,
        "private evidence item: both exact excerpts were checked",
    )


def rows(cache, pairs, **kwargs):
    receipt = {}
    return list(importer.iter_candidates(cache, receipt, pairs=pairs, **kwargs)), receipt


@pytest.mark.parametrize(("field", "value"), [
    ("authors", "Writer"),
    ("translators", "Translator"),
    ("authors", ["Writer", 1]),
    ("translators", ["Translator", " \t"]),
    ("authors", {"Writer": True}),
    ("translators", None),
])
def test_publication_rejects_malformed_review_json_credits(field, value):
    fields = {"language": "en", "canonical_url": "https://globalvoices.org/work/",
              "authors": ["Writer"], "translators": ["Translator"]} | {field: value}
    with pytest.raises(ValueError, match=f"publication {field} must be an array of nonblank strings"):
        importer.Publication(**json.loads(json.dumps(fields)))


def test_publication_rejects_nontext_sequence_and_copies_credits():
    with pytest.raises(ValueError, match="publication authors"):
        importer.Publication("en", "https://globalvoices.org/work/", b"")
    authors = ["Writer"]
    publication = importer.Publication("en", "https://globalvoices.org/work/", authors)
    authors.append(" ")
    assert publication.authors == ("Writer",)


def test_disjoint_short_medium_long_and_reviewed_reverse_direction(cache_factory):
    pair = "de-en"
    groups = [group(pair, "d", "e", "d1;1", "d2;2", ";3", "d4;4", "d5;5",
                    "d7;7", "d1;1"),  # Crossing rejects the entire group.
              group(pair, "d", "e", "d1;1", "d2;2", ";3", "d4;4", "d5;5", "d7;7"),
              group(pair, "d", "e", "d7;7"),  # Same content as the long excerpt.
              group(pair, "d", "e", "d1 d2 d3;1 2 3")]  # Overlaps the first accepted window.
    lengths = [15, 10, 24, 300, 260, 24, 1020]
    cache, pins = cache_factory(
        {"de": {"d": article("de", "d", [("Deutsch " * 50) + str(i) for i in range(7)]).replace('<s id="', '<s id="d')},
         "en": {"e": article("en", "e", [f"english{i} " * size for i, size in enumerate(lengths)])}},
        {pair: groups},
    )
    assert rows(cache, (pair,))[0] == []
    staged, receipt = rows(cache, (pair,), include_staged=True)
    assert receipt["complete"]
    assert receipt["emitted_sha256"] == sha256("".join(encode(row) + "\n" for row in staged).encode()).hexdigest()
    stats = receipt["pairs"]["en-de"]
    assert stats["eligibility"] == {"review_missing": 4}
    assert stats["candidate_issues"] == {"duplicate_occurrence": 1}
    assert stats["link_issues"]["overlap_or_crossing"] == 1
    assert [row["tier"] for row in staged] == ["short", "medium", "long", "short"]
    assert [row["merged"] for row in staged] == [True, True, False, False]
    assert [row["length"]["count"] for row in staged] == [25, 560, 1020, 49]
    assert all(row["split"] == "quarantine" for row in staged)
    assert all("license" not in row["provenance"]["source_detail"] for row in staged)
    approvals = {row["provenance"]["source_detail"]["review_key"]: review(row) for row in staged}
    trained, promoted = rows(cache, (pair,), expected_sha256=pins, reviews=approvals)
    assert promoted["content_pins_verified"]
    assert [row["id"] for row in trained] == [row["id"] for row in staged[:3]]
    assert promoted["pairs"]["en-de"]["candidate_issues"] == {"duplicate_content": 1, "overlapping_publication": 1}
    short = trained[0]
    assert short["split"] == "train"
    assert [(s["language"], s["role"]) for s in short["sides"]] == [
        ("en", "source_publication"), ("de", "human_translation"),
    ]
    assert short["provenance"]["constituents"][0]["sentence_ids"] == (("1",), ("d1",))
    detail = short["provenance"]["source_detail"]
    assert detail["license"] == "CC-BY-3.0"
    assert detail["source_publication"]["canonical_url"] == "https://globalvoices.org/e/"
    assert detail["target_publication"]["translators"] == ["Published Translator"]
    assert detail["target_publication"]["canonical_url"] == "https://de.globalvoices.org/d/"
    approval = approvals[detail["review_key"]]
    for field in ("direction_evidence", "human_evidence", "rights_evidence"):
        assert field not in detail
        private_ref = getattr(approval, field)
        assert detail[field + "_sha256"] == sha256(private_ref.encode()).hexdigest()
        assert private_ref not in encode(short)
    key = importer.work_fingerprint("http://www.globalvoicesonline.org/canonical-work/?legacy=1")
    assert {row["provenance"]["work_fingerprint"] for row in trained} == {key}
    excluded, heldout = rows(cache, (pair,), expected_sha256=pins, reviews=approvals, holdout_work_fingerprints={key})
    assert excluded == []
    assert heldout["pairs"]["en-de"]["candidate_issues"]["holdout_work"] == 3
    json.dumps(promoted)


def test_script_tags_and_cjk_lengths_without_an_english_pivot(cache_factory):
    pair = "zhs-zht"
    cache, pins = cache_factory(
        {"zhs": {"s": article("zhs", "simplified", ["简" * 510])},
         "zht": {"t": article("zht", "traditional", ["簡" * 510])}},
        {pair: [group(pair, "s", "t", "1;1")]},
    )
    (stage,), receipt = rows(cache, (pair,), include_staged=True)
    assert stage["pair"] == "zh-Hans-zh-Hant"
    assert stage["length"] == {"side": "zh-Hans", "unit": "cjk_units", "count": 510}
    assert stage["tier"] == "medium"
    assert stage["origin"] == "full_document"
    assert receipt["pairs"][stage["pair"]]["tiers"]["medium"] == {
        "quarantined_full_document": 1, "quarantined_native": 1,
    }
    key = stage["provenance"]["source_detail"]["review_key"]
    evidence = review(stage, source_lang="zh-Hant")
    cases = [
        (replace(evidence, rights="explicit_exception"), "explicit_exception"),
        (replace(evidence, rights="third_party"), "third_party"),
        (replace(evidence, rights_evidence=""), "rights_unverified"),
        (replace(evidence, direction_evidence=""), "direction_unverified"),
        (replace(evidence, human_evidence=""), "human_provenance_unverified"),
        (replace(evidence, target=replace(evidence.target, canonical_url="https://zhs.globalvoices.org/different/")),
         "canonical_publication_unverified"),
        (replace(evidence, target=replace(evidence.target, translators=())), "translator_unverified"),
    ]
    for invalid, reason in cases:
        output, report = rows(cache, (pair,), expected_sha256=pins, reviews={key: invalid})
        assert output == []
        assert report["pairs"][stage["pair"]]["eligibility"] == {reason: 1}
    output, report = rows(cache, (pair,), reviews={key: evidence})
    assert output == []
    assert report["pairs"][stage["pair"]]["eligibility"] == {"object_hashes_unpinned": 1}
    (trained,), _ = rows(cache, (pair,), expected_sha256=pins, reviews={key: evidence})
    assert [s["language"] for s in trained["sides"]] == ["zh-Hant", "zh-Hans"]
    assert trained["id"] == stage["id"]


def test_caps_apply_to_all_groups_and_incomplete_stream_cannot_finalize(cache_factory, monkeypatch):
    pair = "en-es"
    monkeypatch.setattr(gv, "MAX_LINKS_PER_GROUP", 2)
    monkeypatch.setattr(importer, "MAX_SIDE_CHARS", 160)
    cache, pins = cache_factory(
        {"en": {"e": article("en", "en", ["one " * 30, "two " * 150, "three " * 24])},
         "es": {"s": article("es", "es", ["uno " * 30, "dos " * 150, "tres " * 24])}},
        {pair: [group(pair, "e", "s", "1;1", "2;2", "3;3"), group(pair, "e", "s", "1;1", "2;2"),
                group(pair, "e", "s", "3;3")]},
    )
    output, capped = rows(cache, (pair,), include_staged=True, max_groups_per_pair=2)
    stats = capped["pairs"][pair]
    assert stats["groups"] == 2 and stats["group_cap_truncated"]
    assert capped["complete"] and not capped["full_scan"] and not stats["fully_scanned"]
    assert stats["group_issues"] == {"malformed_link_group": 1}
    assert stats["link_issues"] == {"link_text_cap": 1}
    assert len(output) == 1 and output[0]["length"]["count"] == 30
    key = output[0]["provenance"]["source_detail"]["review_key"]
    approvals = {key: review(output[0])}
    _, reviewed_prefix = rows(cache, (pair,), expected_sha256=pins, reviews=approvals, max_groups_per_pair=2)
    assert reviewed_prefix["complete"] and not reviewed_prefix["full_scan"]
    _, reviewed_whole = rows(cache, (pair,), expected_sha256=pins, reviews=approvals, max_groups_per_pair=3)
    assert reviewed_whole["complete"] and reviewed_whole["full_scan"]
    assert reviewed_whole["pairs"][pair]["fully_scanned"]
    receipt = {}
    stream = importer.iter_candidates(cache, receipt, pairs=(pair,), include_staged=True)
    assert next(stream)["id"] == output[0]["id"]
    stream.close()
    assert receipt["complete"] is False
    assert receipt["full_scan"] is False
    with pytest.raises(gv.PilotError, match="content pin mismatch"):
        rows(cache, (pair,), expected_sha256=pins | {"raw/en.zip": "0" * 64})


def test_staging_keeps_conflicting_versions_and_promotion_deduplicates(cache_factory):
    pair = "en-es"
    first = article("en", "shared", ["First " * 25])
    second = article("en", "shared", ["Second " * 25])
    cache, pins = cache_factory(
        {"en": {"a": first, "b": second, "duplicate": first},
         "es": {"target": article("es", "translated", ["Traduccion " * 25])}},
        {pair: [group(pair, member, "target", "1;1") for member in ("a", "b", "duplicate")]},
    )
    staged, discovered = rows(cache, (pair,), include_staged=True)
    assert [row["provenance"]["raw_location"]["from_member"].rsplit("/", 1)[1] for row in staged] == [
        "a.xml", "b.xml", "duplicate.xml",
    ]
    assert discovered["pairs"][pair]["candidate_issues"] == {}
    approvals = {row["provenance"]["source_detail"]["review_key"]: review(row) for row in staged}
    promoted, report = rows(cache, (pair,), expected_sha256=pins, reviews=approvals)
    assert [row["id"] for row in promoted] == [staged[0]["id"]]
    assert report["pairs"][pair]["candidate_issues"] == {"conflicting_publication_member": 1, "duplicate_content": 1}
    review_b = staged[1]["provenance"]["source_detail"]["review_key"]
    promoted, _ = rows(cache, (pair,), expected_sha256=pins, reviews={review_b: approvals[review_b]})
    assert [row["id"] for row in promoted] == [staged[1]["id"]]


def test_ineligible_identical_text_does_not_hide_reviewable_occurrence(cache_factory):
    pair = "en-es"
    canonical = article("en", "reviewable", ["Source " * 25])
    missing = canonical.replace("<URL>http://globalvoices.org/reviewable/</URL>", "")
    cache, pins = cache_factory(
        {"en": {"missing": missing, "canonical": canonical},
         "es": {"target": article("es", "translation", ["Traduccion " * 25])}},
        {pair: [group(pair, member, "target", "1;1") for member in ("missing", "canonical", "canonical")]},
    )
    (first, second), staged = rows(cache, (pair,), include_staged=True)
    first_detail, second_detail = (row["provenance"]["source_detail"] for row in (first, second))
    assert first_detail["released_publications_in_opus_order"][0]["urls"] == []
    assert second_detail["released_publications_in_opus_order"][0]["urls"] == ["http://globalvoices.org/reviewable/"]
    assert first["id"] == second["id"] and first_detail["review_key"] != second_detail["review_key"]
    assert staged["emitted_rows"] == 2
    assert staged["pairs"][pair]["candidate_issues"] == {"duplicate_occurrence": 1}
    approval = review(second)
    reviews = {detail["review_key"]: approval for detail in (first_detail, second_detail)}
    (approved,), training = rows(cache, (pair,), expected_sha256=pins, reviews=reviews)
    assert approved["provenance"]["source_detail"]["review_key"] == second_detail["review_key"]
    assert training["emitted_rows"] == 1 and training["full_scan"]
    assert training["pairs"][pair]["eligibility"] == {"eligible": 1, "canonical_publication_unverified": 1}
    assert training["pairs"][pair]["candidate_issues"] == {"duplicate_content": 1}
