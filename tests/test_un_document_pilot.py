import gzip
import io
import zipfile
import zlib
from email.message import Message
from unittest.mock import Mock
from urllib.request import HTTPSHandler
from urllib.response import addinfourl

import pytest

from synth_mqm import un_document_pilot as pilot


def tei(lang, symbol="A/1", job=None, published="20010403", texts=("alpha beta", "gamma", "delta")):
    body = "".join(f'<s id="1:{i}" lang="{lang}">{text}</s>' for i, text in enumerate(texts, 1))
    return f"""<?xml version="1.0" encoding="utf-8"?>
<TEI.2><teiHeader><fileDesc><publicationStmt><date>{published}</date>
<idno type="symbol">{symbol}</idno><idno type="jobno">{job or lang}</idno></publicationStmt>
</fileDesc><profileDesc><langUsage><language ident="{lang}"/></langUsage></profileDesc>
</teiHeader><text><body><p id="1">{body}</p></body></text></TEI.2>""".encode()


def grp(pair, path="2001/a/1.xml", links=None, target=None):
    left, right = pair.split("-")
    if links is None:
        links = '<link type="1-1" xtargets="1:1;1:1" score="0.75"/>'
    return f'<linkGrp fromDoc="{left}/{path}.gz" toDoc="{right}/{target or path}.gz" score="0.5">{links}</linkGrp>'


def gzip_prefix(text):
    enc = zlib.compressobj(level=0, wbits=31)
    return enc.compress(text.encode()) + enc.flush(zlib.Z_SYNC_FLUSH)


def zip_bytes(lang, members):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, content in members.items():
            archive.writestr(f"UNPC/raw/{lang}/{path}", content)
    return buffer.getvalue()


def test_fetch_and_offline_replay_exact_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(zipfile, "ZIP_FILECOUNT_LIMIT", 1)  # Exercise the upstream ZIP64 index format.
    primary, duplicate, mismatched = ("2001/a/1.xml", "2001/a/2.xml", "2001/a/3.xml")
    data = {}
    lang_text = {
        "en": ("Alpha " * 1000, "nonconsecutive", "gamma " * 2000),
        "ru": ("слово " * 3000, "незвено", "слово " * 500),
        "zh": ("字" * 900, "中", "字" * 3000),
    }
    for lang in pilot.LANGUAGES:
        data[f"raw/{lang}.zip"] = zip_bytes(lang, {
            primary: tei(lang, texts=lang_text[lang]),
            duplicate: tei(lang, symbol="A/2", texts=tuple(t.upper() for t in lang_text[lang])),
            mismatched: tei(lang, symbol=f"{lang}/3", texts=lang_text[lang]),
            "2001/not_sampled.xml": b"UNUSED",
        })
    links = ('<link type="1-1" xtargets="1:1;1:1" score="0.75"/>'
             '<link type="1-0" xtargets="1:2;" score="0"/>'
             '<link type="1-1" xtargets="1:3;1:3" score="0.25"/>')
    for pair in pilot.PAIRS:
        inside = "".join([
            grp(pair, "2015/a/1.xml"),
            grp(pair, "2001/../different.xml"),
            grp(pair, target="2001/a/different.xml"),
            grp(pair, primary, links),
            grp(pair, duplicate, links),
            grp(pair, mismatched, links),
        ])
        blob = gzip_prefix(f"{pilot.DOCTYPE}<cesAlign>{inside}<linkGrp")
        key = f"xml/{pair}.xml.gz"
        data[key] = blob
    monkeypatch.setattr(pilot, "ASSETS", {k: pilot.Asset(len(v), f"{i:032x}") for i, (k, v) in enumerate(data.items())})
    monkeypatch.setattr(pilot, "PREFIX", len(data["xml/en-zh.xml.gz"]))
    mock_fetch = Mock(side_effect=lambda key, asset, start, length: data[key][start:start + length])
    monkeypatch.setattr(pilot, "fetch_range", mock_fetch)
    cache_dir = tmp_path / "private"
    report = pilot.run(pilot.RangeCache(cache_dir, True), 3)
    assert mock_fetch.call_count > 6  # ZIP indexes and individual members use distinct byte ranges.
    mock_fetch.reset_mock(side_effect=True)
    mock_fetch.side_effect = AssertionError("offline replay must not fetch")
    assert pilot.run(pilot.RangeCache(cache_dir, False), 3) == report
    assert report["train_ready"] is False
    assert report["selection"]["order"] == "opus_ces_prefix"
    assert "OPUS" in report["alignment_source"]
    assert report["range_bytes"] == sum(item["range_bytes"] for item in report["inputs"].values())
    expected = {
        "en-zh": {"en": {"1000": 1, "3000": 0}, "zh": {"1000": 1, "3000": 1}, "both": {"1000": 1, "3000": 0}},
        "en-ru": {"en": {"1000": 1, "3000": 0}, "ru": {"1000": 1, "3000": 1}, "both": {"1000": 1, "3000": 0}},
        "ru-zh": {"ru": {"1000": 1, "3000": 1}, "zh": {"1000": 1, "3000": 1}, "both": {"1000": 0, "3000": 0}},
    }
    for pair in pilot.PAIRS:
        left, right = pair.split("-")
        assert report["pairs"][pair] == {
            "status": "measured",
            "prefix": {"complete_prefix_groups": 6, "invalid_or_mismatched_reference": 2, "outside_release_years": 1},
            "sampled_groups": 3,
            "outcomes": {"accepted": 1, "duplicate_pair": 1, "metadata_mismatch": 1},
            "units": {left: pilot.UNITS[left], right: pilot.UNITS[right]},
            "contiguous_documents_at_least": expected[pair],
            "maximum_contiguous_units": {left: 2000 if left == "en" else 3000, right: 3000},
            "accepted_blocks": 2,
            "accepted_two_sided_links": 2,
            "two_sided_links_with_empty_or_wrong_language_sentence": 0,
            "mean_opus_link_score": 0.5,
            "linked_sentences": {left: 2, right: 2},
            "total_sentences_in_accepted_documents": {left: 3, right: 3},
        }
    assert "A/1" not in str(report) and "Alpha" not in str(report)
    asset = pilot.ASSETS["xml/en-zh.xml.gz"]
    path = cache_dir / f"{asset.etag}.0.{pilot.PREFIX}.range"
    original = path.read_bytes()
    path.write_bytes(original[:-1] + bytes([original[-1] ^ 0xFF]))
    with pytest.raises(pilot.PilotError, match="cached_range_integrity_failure"):
        pilot.run(pilot.RangeCache(cache_dir, False), 3)


def test_link_blocks_require_adjacency_on_both_sides():
    a = pilot.parse_document(tei("en", texts=("one", "two three", "four")), "en", "2001/a/1.xml")
    b = pilot.parse_document(tei("zh", texts=("中文", "标点", "汉")), "zh", "2001/a/1.xml")
    links = (
        pilot.Link((("1:1", "1:2"), ("1:1",)), 0.5),
        pilot.Link((("1:3",), ("1:3",)), 1.0),
    )
    assert pilot.aligned_blocks((a, b), links) == ([(3, 2), (1, 1)], [0.5, 1.0], [3, 2], 0)


def test_mixed_language_sentence_breaks_run_without_losing_document_identity():
    a = pilot.parse_document(tei("ru").replace(b'id="1:2" lang="ru"', b'id="1:2" lang="en"'), "ru", "2001/a/1.xml")
    b = pilot.parse_document(tei("zh", texts=("中文", "标点", "汉")), "zh", "2001/a/1.xml")
    links = tuple(pilot.Link(((f"1:{i}",), (f"1:{i}",)), 0.5) for i in range(1, 4))
    assert pilot.aligned_blocks((a, b), links) == ([(2, 2), (1, 1)], [0.5, 0.5], [2, 2], 1)


def test_no_readable_pair_is_explicit_not_a_measured_zero():
    groups = [pilot.Group("2001/a/1.xml", ())]
    docs = {"en": {}, "zh": {"2001/a/1.xml": "invalid_document"}}
    report = pilot.profile_pair("en-zh", groups, {}, docs)
    assert report["status"] == "unmeasured"
    assert report["unmeasured_reason"] == "no_readable_document_pairs"
    assert report["outcomes"] == {"missing_member": 1}


@pytest.mark.parametrize("has_block", [False, True])
def test_cli_requires_verified_blocks_but_not_threshold_hits(has_block, tmp_path, monkeypatch):
    path = "2001/a/1.xml"
    docs = {lang: {path: pilot.parse_document(tei(lang), lang, path)} for lang in ("en", "ru")}
    link = pilot.Link((("1:1",), ("1:1",) if has_block else ()), 0.5)
    report = pilot.profile_pair("en-ru", [pilot.Group(path, (link,))], {}, docs)
    cache_dir = tmp_path / "ranges"
    cache_dir.mkdir(mode=0o700)
    monkeypatch.setattr(pilot.os, "geteuid", lambda: 1, raising=False)
    monkeypatch.setattr(pilot.sys, "argv", ["un_document_pilot", "--cache-dir", str(cache_dir)])
    monkeypatch.setattr(pilot, "run", lambda *_: {"pairs": {"en-ru": report}})
    if has_block:
        assert report["status"] == "measured"
        assert report["accepted_blocks"] == 1
        assert report["contiguous_documents_at_least"]["both"] == {"1000": 0, "3000": 0}
        assert pilot.main() == 0
    else:
        assert report["status"] == "unmeasured"
        assert report["unmeasured_reason"] == "no_verified_blocks"
        assert report["outcomes"] == {"no_aligned_block": 1}
        assert report["contiguous_documents_at_least"] is None
        assert report["maximum_contiguous_units"] is None
        assert pilot.main() == 1


@pytest.mark.parametrize("bad", [
    (("1:3",), ("1:1",)),  # Reuses an already-linked right sentence.
    (("1:1",), ("1:3",)),  # Goes backwards on the left.
    (("1:3",), ("1:9",)),  # Unresolved right ID.
    (("1:1", "1:3"), ("1:3",)),  # Skips a released left sentence in a single link.
])
def test_invalid_order_duplicate_and_unknown_ids_reject_entire_pair(bad):
    docs = tuple(pilot.parse_document(tei(lang), lang, "2001/a/1.xml") for lang in ("en", "ru"))
    previous = () if len(bad[0]) > 1 else (pilot.Link((("1:2",), ("1:1",)), 0.5),)
    with pytest.raises(pilot.PilotError, match="invalid_alignment_links"):
        pilot.aligned_blocks(docs, (*previous, pilot.Link(bad, 1.0)))


@pytest.mark.parametrize("links", [
    '<link type="2-1" xtargets="1:1;1:1" score="0.75"/>',
    '<link type="1-1" xtargets="1:1;1:1" score="NaN"/>',
])
def test_bad_link_attributes_have_an_explicit_rejection(links):
    packed = gzip.compress(f'<cesAlign>{grp("en-zh", links=links)}</cesAlign>'.encode())
    groups, stats = pilot.link_prefix(packed, "en-zh", 1)
    assert (groups, stats["complete_prefix_groups"]) == ([pilot.Group("2001/a/1.xml", None)], 1)


def test_xml_declarations_bounds_and_embedded_metadata(monkeypatch):
    dangerous = b'<!DOCTYPE cesAlign [<!ENTITY x "expanded">]><cesAlign/>'
    with pytest.raises(pilot.PilotError, match="prohibited_xml_declaration"):
        pilot.link_prefix(gzip.compress(dangerous), "en-zh", 1)
    with pytest.raises(pilot.PilotError, match="prohibited_xml_declaration"):
        pilot.parse_document(b'<!DOCTYPE TEI.2 SYSTEM "file:///private">' + tei("en"), "en", "2001/a/1.xml")
    with pytest.raises(pilot.PilotError, match="invalid_document"):
        pilot.parse_document(tei("en"), "ru", "2001/a/1.xml")
    with pytest.raises(pilot.PilotError, match="invalid_document"):
        pilot.parse_document(tei("en", published="20150403"), "en", "2001/a/1.xml")
    monkeypatch.setattr(pilot, "LINK_XML_LIMIT", 20)
    with pytest.raises(pilot.PilotError, match="alignment_prefix_limit_or_trailing_data"):
        pilot.link_prefix(gzip.compress(b"<cesAlign>" + b" " * 1000), "en-zh", 1)


def test_range_ignoring_server_body_is_never_read(monkeypatch):
    source = Mock()
    source.__enter__ = Mock(return_value=source)
    source.__exit__ = Mock(return_value=False)
    source.status = 200
    monkeypatch.setattr(pilot.HTTP, "open", Mock(return_value=source))
    name = "raw/en.zip"
    with pytest.raises(pilot.PilotError, match="unexpected_range_response"):
        pilot.fetch_range(name, pilot.ASSETS[name], 0, 16)
    source.read.assert_not_called()


@pytest.mark.parametrize("status", [302, 308])
def test_redirect_body_is_neither_read_nor_followed(monkeypatch, status):
    key = "raw/en.zip"
    headers = Message()
    headers["Location"] = "https://example.org/benign"
    body = io.BytesIO(b"benign redirect body")
    body.read = Mock(wraps=body.read)
    requests = []

    def respond(request):
        requests.append(request.full_url)
        assert len(requests) == 1, "redirect must not be followed"
        response = addinfourl(body, headers, request.full_url, status)
        response.msg = "Redirect"
        return response

    handler = next(handler for handler in pilot.HTTP.handlers if isinstance(handler, HTTPSHandler))
    monkeypatch.setattr(handler, "https_open", respond)
    with pytest.raises(pilot.PilotError, match="range_request_failed"):
        pilot.fetch_range(key, pilot.ASSETS[key], 0, 16)
    assert requests == [pilot.BASE + key]
    body.read.assert_not_called()
    assert body.closed
