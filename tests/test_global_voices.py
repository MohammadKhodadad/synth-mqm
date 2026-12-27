import contextlib
import gzip
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from xml.sax.saxutils import escape

from synth_mqm import global_voices as gv


def article(sizes, *, english=False, work="private-work"):
    url = f"<URL>https://globalvoices.org/{work}/</URL>" if english and work else ""
    sentences = "".join(
        f'<s id="{i + 1}.1">{"word " * n if english else "字" * n}</s>'
        for i, n in enumerate(sizes)
    )
    return f"<document>{url}<P>{sentences}</P></document>"


def attrs(en="e", other="x", source="en", destination="es"):
    left, right = (en, other) if source == "en" else (other, en)
    return {"fromDoc": f"{source}/{left}.xml.gz", "toDoc": f"{destination}/{right}.xml.gz"}


def zip_bytes(language, docs):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in docs.items():
            archive.writestr(f"GlobalVoices/raw/{language}/{name}.xml", content)
    return data.getvalue()


def alignment(groups):
    xml = ['<?xml version="1.0"?>', '<!DOCTYPE cesAlign SYSTEM "unused.dtd">',
           '<cesAlign xmlns="urn:ces" version="1.0">']
    for attributes, links in groups:
        args = " ".join(f'{key}="{escape(value)}"' for key, value in attributes.items())
        xml += [f"<linkGrp {args}>"]
        xml += [f'<link xtargets="{escape(link)}"/>' if link is not None else "<link/>" for link in links]
        xml += ["</linkGrp>"]
    return gzip.compress(("".join(xml) + "</cesAlign>").encode(), mtime=0)


class GlobalVoicesTest(unittest.TestCase):
    def setUp(self):
        # Fixtures stay in the checkout; they do not fetch or use any real text.
        fixture = self.enterContext(tempfile.TemporaryDirectory(dir=Path.cwd()))
        self.cache = Path(fixture)
        (self.cache / "raw").mkdir(mode=0o700)
        (self.cache / "xml").mkdir(mode=0o700)

    def write(self, name, data):
        (self.cache / name).write_bytes(data)

    def measure(self, english, target, groups, *, source="en", destination="es"):
        lang = destination if source == "en" else source
        self.write("raw/en.zip", zip_bytes("en", english))
        self.write(f"raw/{lang}.zip", zip_bytes(lang, target))
        zipped = ((i, attributes, links) for i, (attributes, links) in enumerate(groups))
        with gv.ArticleArchive(self.cache / "raw/en.zip") as en, gv.ArticleArchive(
            self.cache / f"raw/{lang}.zip"
        ) as other:
            return gv.measure(en, other, zipped, source=source, destination=destination,
                              total=len(groups), limit=1000, seed=1729)[0]

    def test_both_thresholds_and_unique_english_works(self):
        sizes = {
            "a": [100] * 10, "b": [3000], "c": [2999], "d": [999], "e": [3000], "f": [1000],
            "g": [1000],
        }
        english = {doc: article(words, english=True, work=(
            "f" if doc == "g" else doc if doc != "e" else None
        )) for doc, words in sizes.items()}
        target = {doc: article([10] * 10 if doc == "a" else [1]) for doc in sizes}
        pairs = [(attrs(doc, doc), [f"{i}.1;{i}.1" for i in range(1, 10)] if doc == "a" else ["1.1;1.1"])
                 for doc in sizes]
        result = self.measure(english, target, pairs)
        self.assertEqual(result["thresholds"], {
            "whole_1000": {"candidate_link_groups": 6, "unique_english_works": 4,
                           "candidate_link_groups_without_english_work_key": 1},
            "contiguous_1000": {"candidate_link_groups": 5, "unique_english_works": 3,
                                "candidate_link_groups_without_english_work_key": 1},
            "whole_3000": {"candidate_link_groups": 2, "unique_english_works": 1,
                           "candidate_link_groups_without_english_work_key": 1},
            "contiguous_3000": {"candidate_link_groups": 2, "unique_english_works": 1,
                                "candidate_link_groups_without_english_work_key": 1},
        })

    def test_forward_gaps_and_weighted_omissions_do_not_create_whole_candidates(self):
        result = self.measure(
            {"a": article([600, 1, 600], english=True),
             "b": article([3000] + [1] * 9, english=True)},
            {"a": article([6, 1, 6]), "b": article([999] + [1] * 9)},
            [(attrs("a", "a"), ["1.1;1.1", "3.1;3.1"]),
             (attrs("b", "b"), [" ".join(f"{n}.1" for n in range(1, 10)) + ";"
                                + " ".join(f"{n}.1" for n in range(2, 11))])],
        )
        self.assertEqual(result["thresholds"]["whole_1000"]["candidate_link_groups"], 0)
        self.assertEqual(result["thresholds"]["contiguous_3000"]["candidate_link_groups"], 1)
        self.assertEqual(result["link_issues"], {"forward_gap": 1})
        self.assertEqual(result["pooled_coverage"]["target_alnum_characters"]["aligned"], 21)
        self.assertEqual(result["pooled_coverage"]["english_words"]["aligned"], 4208)

    def test_broken_links_contiguity_empty_sides_and_crossing(self):
        en = gv.parse_article(article([1100, 0, 900, 900, 400], english=True), english=True)
        target = gv.parse_article(article([2] * 5), english=False)
        issues = Counter()
        blocks = gv.block_metrics(
            ["1.1;1.1", ";2.1", "2.1;2.1", "3.1 5.1;3.1", None,
             "bogus;3.1", "3.1 4.1;3.1 4.1", "5.1;5.1"],
            en, target, en_first=True, issues=issues,
        )
        self.assertEqual([block.words for block in blocks], [1100, 2200])
        self.assertEqual(issues, {
            "one_sided_or_empty_link": 1, "empty_sentence": 1,
            "noncontiguous_or_unordered_ids": 1, "invalid_xtargets": 1, "unknown_sentence_id": 1,
        })
        for links in (["3.1;2.1", "1.1;3.1"], ["1.1;3.1", "3.1;1.1"], ["1.1;1.1"] * 2):
            with self.subTest(links=links):
                problems = Counter()
                self.assertFalse(gv.block_metrics(links, en, target, en_first=True, issues=problems))
                self.assertEqual(problems, {"overlap_or_crossing": 1})

    def test_reversed_link_order_respects_distinct_raw_sentence_ids_and_namespaces(self):
        english = (
            '<document xmlns="urn:article"><TITLE>not a counted sentence</TITLE>'
            '<URL>http://www.globalvoicesonline.org/work/?x=y#frag</URL>'
            '<P><s xml:id="first">one <b>two</b> three</s><s id="second">four</s></P></document>'
        )
        result = self.measure(
            {"e": english}, {"x": '<document><s id="plain">eins zwei</s></document>'},
            [(attrs(source="de", destination="en"), ["plain; first \t second "])],
            source="de", destination="en",
        )
        self.assertEqual(result["pooled_coverage"]["english_words"],
                         {"aligned": 4, "total": 4, "fraction": 1.0})
        self.assertEqual(result["read_counts"]["heavily_aligned_article_pairs"], 1)
        self.assertEqual(result["read_counts"]["readable_pairs_without_english_work_key"], 0)

    def test_malformed_references_and_items_are_not_silently_dropped(self):
        result = self.measure(
            {"e": article([1000], english=True), "bad": "<document>", "ids": (
                '<document><s id="x">hi</s><s id="x">hello</s></document>'
            )},
            {"x": "<document><s id='x'><w>eins</w></s></document>"},
            [
                ({"fromDoc": "en/../../e.xml.gz", "toDoc": "es/x.xml.gz"}, []),
                (attrs("missing"), ["1.1;x"]),
                (attrs("bad"), ["1.1;x"]),
                (attrs("ids"), None),
                (attrs("ids", "missing"), ["x;x"]),
            ],
        )
        self.assertEqual(result["group_and_article_issues"], {
            "empty_link_group": 1, "invalid_document_reference": 1, "english_missing_zip_member": 1,
            "target_nested_sentence_or_tokenized_article": 2, "english_unreadable_article_ParseError": 1,
            "malformed_link_group": 1, "english_invalid_or_duplicate_sentence_id": 1,
            "target_missing_zip_member": 1,
        })
        self.assertEqual(result["read_counts"]["sampled_link_groups"], 5)
        self.assertEqual(result["read_counts"]["groups_with_two_readable_articles"], 0)
        self.assertEqual(result["read_counts"]["groups_without_two_readable_articles"], 5)

    def test_both_parsers_reject_internal_subsets_but_accept_external_doctypes(self):
        valid_article = '<document><s id="1">word</s></document>'
        valid_alignment = '<cesAlign><linkGrp/></cesAlign>'
        path = self.cache / "xml/en-es.xml.gz"
        for root, payload in (("document", valid_article), ("cesAlign", valid_alignment)):
            with self.subTest(root=root):
                internal = f'<!DOCTYPE {root} [<!ENTITY unused "harmless">]>{payload}'.encode("utf-16")
                external = f'<!DOCTYPE {root} PUBLIC "-//Fixture//DTD Test//EN" "unused.dtd">{payload}'
                if root == "document":
                    self.assertEqual(gv.parse_article(external.encode(), english=True).sizes, [1])
                    with self.assertRaisesRegex(gv.PilotError, "xml_internal_subset_not_allowed"):
                        gv.parse_article(internal, english=True)
                else:
                    path.write_bytes(gzip.compress(external.encode()))
                    self.assertEqual(list(gv.link_groups(path)), [(0, {}, None)])
                    path.write_bytes(gzip.compress(internal))
                    with self.assertRaisesRegex(gv.PilotError, "xml_internal_subset_not_allowed"):
                        list(gv.link_groups(path))

    def test_sampling_spans_entire_file_and_parser_checks_trailing_xml(self):
        total, limit = 111, 9
        chosen = gv.sample_ordinals(total, limit, 1729, "en-es")
        self.assertEqual(chosen, gv.sample_ordinals(total, limit, 1729, "en-es"))
        self.assertNotEqual(chosen, gv.sample_ordinals(total, limit, 1730, "en-es"))
        self.assertEqual(gv.sample_ordinals(4, 9, 1729, "en-es"), set(range(4)))
        self.assertEqual(len(chosen), limit)
        for i in range(limit):
            self.assertEqual(len(chosen & set(range(i * total // limit, (i + 1) * total // limit))), 1)
        path = self.cache / "xml/en-es.xml.gz"
        payload = alignment([(attrs(), ["1.1;1.1", None])] * total)
        path.write_bytes(payload)
        groups = list(gv.link_groups(path, chosen))
        self.assertEqual(len(groups), total)
        self.assertEqual({i for i, _, links in groups if links == ["1.1;1.1", None]}, chosen)
        path.write_bytes(gzip.compress(gzip.decompress(payload) + b"<broken>"))
        with self.assertRaises(gv.ET.ParseError):
            list(gv.link_groups(path, chosen))

    def test_offline_cli_hashes_inputs_and_deduplicates_across_distinct_variants(self):
        mark = "DO-NOT-LOG"
        files = {"raw/en.zip": zip_bytes("en", {mark: article([3000], english=True, work=mark)})}
        for lang in ("zhs", "zht"):
            files[f"raw/{lang}.zip"] = zip_bytes(lang, {mark: article([5])})
            files[f"xml/en-{lang}.xml.gz"] = alignment(
                [(attrs(mark, mark, destination=lang), ["1.1;1.1"])]
            )
        for name, data in files.items():
            self.write(name, data)
        output = io.StringIO()
        with patch.dict(gv.OBJECTS, {key: len(data) for key, data in files.items()}, clear=True), \
                patch.dict(gv.LINK_BYTES, dict.fromkeys(("en-zhs", "en-zht")), clear=True), \
                patch.object(gv, "build_opener", side_effect=AssertionError("must be offline")), \
                contextlib.redirect_stdout(output):
            self.assertEqual(gv.main(["--cache-dir", str(self.cache)]), 0)
        raw = output.getvalue()
        self.assertNotIn(mark, raw)
        report = json.loads(raw)
        self.assertEqual(report["unique_english_works_across_readable_pairs"]["contiguous_3000"], 1)
        self.assertEqual([p["english_linked_target"] for p in report["pairs"].values()],
                         ["zh-Hans", "zh-Hant"])
        for pair in report["pairs"].values():
            self.assertEqual(pair["read_counts"]["sampled_link_groups"], 1)
            self.assertEqual(pair["read_counts"]["member_reads_complete"], 2)
        for name, content in files.items():
            self.assertEqual(report["inputs"][name], {
                "url": gv.BASE + name, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest(),
            })

    def test_unsupported_article_and_pair_encodings_are_metadata_only(self):
        files = {
            "raw/en.zip": zip_bytes("en", {"e": article([1000], english=True)}),
            "raw/es.zip": zip_bytes("es", {
                "x": '<?xml version="1.0" encoding="unsupported-fixture"?><document/>',
                "y": article([2]),
            }),
            "raw/fr.zip": zip_bytes("fr", {"x": article([2])}),
            "xml/en-es.xml.gz": alignment([(attrs(), ["1.1;1.1"]), (attrs(other="y"), ["1.1;1.1"])]),
            "xml/en-fr.xml.gz": gzip.compress(b'<?xml version="1.0" encoding="utf-32"?><cesAlign/>'),
        }
        for name, data in files.items():
            self.write(name, data)
        report_output, errors = io.StringIO(), io.StringIO()
        with (
            patch.dict(gv.OBJECTS, {key: len(data) for key, data in files.items()}, clear=True),
            patch.dict(gv.LINK_BYTES, dict.fromkeys(("en-fr", "en-es")), clear=True),
            contextlib.redirect_stdout(report_output),
            contextlib.redirect_stderr(errors),
        ):
            self.assertEqual(gv.main(["--cache-dir", str(self.cache)]), 1)
        self.assertFalse(errors.getvalue())
        self.assertNotIn("unsupported-fixture", report_output.getvalue())
        pairs = json.loads(report_output.getvalue())["pairs"]
        self.assertEqual(pairs["en-fr"], {
            "status": "unreadable_input", "error_type": "unsupported_xml_encoding",
        })
        self.assertEqual(pairs["en-es"]["group_and_article_issues"], {"target_unsupported_xml_encoding": 1})
        self.assertEqual(pairs["en-es"]["read_counts"]["groups_without_two_readable_articles"], 1)
        self.assertEqual(pairs["en-es"]["thresholds"]["whole_1000"]["candidate_link_groups"], 1)

    def test_fetch_rejects_short_responses_and_reuses_only_pinned_cache(self):
        class Response(io.BytesIO):
            status = 200
            headers = {"Content-Length": "4"}

        name = "raw/en.zip"
        with patch.dict(gv.OBJECTS, {name: 4}, clear=True), patch.object(gv, "build_opener") as opener:
            network = opener.return_value.open
            network.return_value = Response(b"abc")
            with self.assertRaisesRegex(gv.PilotError, "truncated response"):
                gv.catalog(self.cache, fetch=True)
            self.assertFalse(any((self.cache / "raw").iterdir()))
            network.return_value = Response(b"abcd")
            cached = gv.catalog(self.cache, fetch=True)
            network.assert_called_with(gv.BASE + name, timeout=60)
            self.assertEqual((self.cache / name).read_bytes(), b"abcd")
            network.reset_mock()
            self.assertEqual(gv.catalog(self.cache, fetch=True), cached)
            network.assert_not_called()
            self.write(name, b"wrong size")
            with self.assertRaisesRegex(gv.PilotError, "pinned size"):
                gv.catalog(self.cache)


if __name__ == "__main__":
    unittest.main()
