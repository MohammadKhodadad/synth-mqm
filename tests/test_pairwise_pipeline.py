import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest

from synth_mqm import pairwise_pipeline as pipeline
from synth_mqm.pairwise_assemble import TOPICAL_SEPARATOR, assemble, assembly_limits, count_units, counting_side, top_neighbors
from synth_mqm.pairwise_embeddings import mean_pool_normalize
from synth_mqm.pairwise_pipeline import PROFILE_DEFAULTS, RawFile, acquire, fetch, load_config, verify
from synth_mqm.pairwise_profile import profile


def pinned(root, kind, name, payload, langs=(), git=False, repo="sample/dataset"):
    digest = hashlib.sha256(payload).hexdigest()
    if git:
        digest = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload, usedforsecurity=False).hexdigest()
    ref = RawFile(kind, repo, "a" * 40, name, len(payload), digest, langs)
    path = ref.local(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return ref


def jsonl(rows):
    return b"".join(json.dumps(row).encode() + b"\n" for row in rows)


def test_pin_and_holdout_policy(tmp_path, capsys):
    path = Path("configs/pairwise/pairwise-v1.json")
    config, profile_limits, files = load_config(path)
    assert len(files) == 39
    assert sum(file.size for file in files) == 6_444_643_738
    assert len([file for file in files if file.kind == "un_pc"]) == 10
    assert len([file for file in files if file.kind == "wmt24pp" and file.holdout]) == 10
    assert len([file for file in files if file.kind == "opus100" and file.holdout]) == 6
    assert config["excluded"].keys() == {"CCAligned"}
    assembly = assembly_limits(config, profile_limits)
    assert assembly["rows_per_file_by_source"] == {"multi_eurlex": 5000}
    assert assembly["targets_by_source"] == {"multi_eurlex": {"short": 1000, "medium": 2000, "long": 3000}}
    assert profile_limits["rows_per_file"] == assembly["rows_per_file"] == 2000
    assert pipeline.main(["--config", str(path), "--out-dir", str(tmp_path / "absent"), "--plan"]) == 0
    assert not (tmp_path / "absent").exists()
    assert json.loads(capsys.readouterr().out)["total_bytes"] == 6_444_643_738
    config["sources"][0]["files"][0][0] = "../bad.tar.gz"
    bad = tmp_path / "invalid.json"
    bad.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="invalid pinned file"):
        load_config(bad)


def test_atomic_repair_and_verified_skip(tmp_path, monkeypatch):
    payload = b"complete file"
    ref = pinned(tmp_path, "wmt24pp", "en-fr_FR.jsonl", payload, git=True)
    path = ref.local(tmp_path)

    class Opener:
        data = b"wrong content"
        calls = 0

        def open(self, url, *, timeout):
            assert url == f"https://huggingface.co/datasets/{ref.repo}/resolve/{ref.revision}/{ref.path}"
            self.calls += 1
            return io.BytesIO(self.data)

    opener = Opener()
    path.write_bytes(b"x" * ref.size)
    with pytest.raises(ValueError, match="digest"):
        fetch(ref, path, opener)
    assert verify(ref, path) == ("invalid", None)
    assert list(path.parent.iterdir()) == [path]
    monkeypatch.setattr(pipeline, "build_opener", lambda *args: opener)
    with monkeypatch.context() as blocked:
        blocked.setattr(pipeline.shutil, "disk_usage", lambda root: pipeline.shutil._ntuple_diskusage(0, 0, 0))
        with pytest.raises(ValueError, match="insufficient free disk"):
            acquire([ref], tmp_path)
        assert opener.calls == 1
    opener.data = payload
    acquire([ref], tmp_path)
    acquire([ref], tmp_path)
    assert opener.calls == 2
    assert verify(ref, path) == ("verified", hashlib.sha256(payload).hexdigest())


def test_archive_only_profiles_canonical_members_and_counts_long_lengths(tmp_path):
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w:gz") as archive:
        for name in ("../stray.jsonl", "./train.jsonl", "test.jsonl", "dev.jsonl"):
            content = jsonl([
                {"celex_id": "PRIVATE_ACT", "text": {"en": "cafe\u0301-test " * 1000, "de": "  lange\tVersion  "}},
                {"celex_id": "PRIVATE_ACT2", "text": {"en": "term " * 3000, "de": " \n "}},
            ])
            item = tarfile.TarInfo(name)
            item.size = len(content)
            archive.addfile(item, io.BytesIO(content))
    ref = pinned(tmp_path, "multi_eurlex", "data/full.tar.gz", payload.getvalue(), ("en", "de"))
    result = profile([ref], tmp_path, PROFILE_DEFAULTS)["files"][0]
    assert set(result["members"]) == {"train.jsonl", "test.jsonl", "dev.jsonl"}
    dev = result["members"]["dev.jsonl"]["strata"][0]
    assert dev["holdout"] and dev["split"] == "validation"
    assert dev["units_seen"] == 2 and dev["clean_units"] == 1
    assert dev["lengths"]["de"]["characters"]["sum"] == len("lange Version")
    assert dev["english_word_thresholds"]["1000"]["qualifying_candidates"] == 1
    assert dev["english_word_thresholds"]["3000"]["qualifying_candidates"] == 0
    assert "PRIVATE_ACT" not in json.dumps(result)
    assert not (tmp_path / "stray.jsonl").exists()


def test_wmt_keeps_locale_groups_separate_and_drops_bad_rows(tmp_path):
    def row(doc, num, **extra):
        return {
            "document_id": doc, "segment_id": num, "lp": "en-pt_BR", "domain": "news",
            "is_bad_source": False, "source": "term " * 1000, "target": "PRIVATE_TEXT ", "original_target": "ignored",
        } | extra

    ref = pinned(tmp_path, "wmt24pp", "en-pt_BR.jsonl", jsonl([
        row("canary", 0, domain="canary"), row("bad", 1), row("good", 2),
        row("bad", 3, is_bad_source=True), row("good", 4), row("good", 5), row("empty", 6, target=" \t"),
    ]))
    missing = RawFile("wmt24pp", ref.repo, ref.revision, "en-pt_PT.jsonl", ref.size, ref.digest, ())
    result = profile([ref, missing], tmp_path, PROFILE_DEFAULTS)
    file = result["files"][0]
    segments, groups = file["strata"]
    assert segments["holdout"] and groups["holdout"]
    assert segments["clean_units"] == 4
    assert groups["clean_units"] == 1 and groups["english_word_thresholds"]["3000"]["qualifying_candidates"] == 1
    assert groups["candidate_locations"] == [{"first_sample_row": 2, "segments": 3}]
    assert result["files"][1]["status"] == "missing"
    assert "PRIVATE_TEXT" not in json.dumps(result)
    limited = profile([ref], tmp_path, PROFILE_DEFAULTS | {"rows_per_file": 4})["files"][0]
    assert not limited["group_stats_available"] and not limited["strata"][1]["clean_units"]
    ref.local(tmp_path).write_bytes(b"partial")
    assert "strata" not in profile([ref], tmp_path, PROFILE_DEFAULTS)["files"][0]


def parquet_payload(rows):
    pa = pytest.importorskip("pyarrow")
    from pyarrow import parquet

    output = io.BytesIO()
    parquet.write_table(pa.Table.from_pylist(rows), output, row_group_size=1)
    return output.getvalue()


def test_par3_profiles_bounded_groups_without_flipping_or_joining_editions(tmp_path):
    row = {"source_lang": "fr", "target_lang": "en", "source": " source ", "human_translations": ["term " * 3000, "other"]}
    ref = pinned(tmp_path, "par3", "data/train-00000-of-00001.parquet", parquet_payload([
        row, row, row | {"source_lang": "en", "target_lang": "fr"},
    ]), ("fr", "zh"))
    limits = PROFILE_DEFAULTS | {"rows_per_file": 2, "par3_human_versions_per_row": 1}
    file = profile([ref], tmp_path, limits)["files"][0]
    assert file["rows_sampled"] == 2
    assert file["rejected"] == {"alternative_slots_above_cap": 1, "out_of_scope_direction": 1}
    fragment = file["strata"][0]
    assert fragment["unit"] == "paragraph_fragment"
    assert fragment["english_word_thresholds"]["3000"]["candidate_locations"] == [
        {"row_group": 0, "row_in_group": 0, "human_alternative_slot": 0}
    ]


def test_dochplt_needs_links_on_both_nonempty_pages(tmp_path):
    row = {"lang_pair": "en-ja", "src_doc": {"ids": ["a", "b"], "sentences": ["long " * 3000, " "]},
           "tgt_doc": {"ids": ["c", "d"], "sentences": ["日本語", " "]},
           "alignment": [{"src": ["a", "b"], "tgt": ["c"]}]}
    ref = pinned(tmp_path, "dochplt", "en-ja/train-00000-of-00001.parquet", parquet_payload([
        row, row | {"alignment": [{"src": ["a", "b"], "tgt": ["d"]}]},
        row | {"alignment": [{"src": ["a", "unknown"], "tgt": ["c"]}]},
    ]))
    file = profile([ref], tmp_path, PROFILE_DEFAULTS)["files"][0]
    assert file["rows_with_80pct_released_link_coverage"] == 1
    long = file["strata"][0]["english_word_thresholds"]["3000"]
    assert long["clean_units_at_or_above"] == 3 and long["candidate_locations"] == [{"row_group": 0, "row_in_group": 0}]


def assembly_run(files, root, *, embedder=None, **override):
    path = assemble(files, root, assembly_limits({"clean_merge": override}, PROFILE_DEFAULTS), {}, embedder=embedder)
    manifest = json.loads(path.read_bytes())
    raw = path.with_name(manifest["output"]["file"]).read_bytes()
    assert manifest["output"]["sha256"] == hashlib.sha256(raw).hexdigest()
    assert manifest["output"]["file"] == f"pairs-{manifest['output']['sha256']}.jsonl"
    assert manifest["output"]["bytes"] == len(raw)
    rows = [json.loads(line) for line in raw.splitlines()]
    assert manifest["output"]["rows"] == len(rows)
    return manifest, rows


def linked_pages(key, src, tgt, links):
    return {
        "lang_pair": "en-ja", "src_doc_id": f"{key}-en", "tgt_doc_id": f"{key}-ja",
        "src_doc": {"ids": [f"s{i}" for i in range(len(src))], "sentences": src},
        "tgt_doc": {"ids": [f"t{i}" for i in range(len(tgt))], "sentences": tgt},
        "alignment": [{"src": [f"s{i}" for i in a], "tgt": [f"t{i}" for i in b]} for a, b in links],
    }


def test_assembly_prefers_native_globally_then_fills_with_same_page_merge(tmp_path):
    early = linked_pages("early", ["first " * 150, "second " * 150, "third " * 250, "unlinked"],
                         ["はじめ", "初", "続き"], [([0, 1], [0, 1]), ([2], [2])])
    late = linked_pages("late", ["native " * 500], ["ネイティブ"], [([0], [0])])
    early_file = pinned(tmp_path, "dochplt", "en-ja/train-00000-of-00002.parquet", parquet_payload([early]))
    late_file = pinned(tmp_path, "dochplt", "en-ja/train-00001-of-00002.parquet", parquet_payload([late]))
    manifest, rows = assembly_run([late_file, early_file], tmp_path, cap_per_source_tier=1)
    medium = [row for row in rows if row["tier"] == "medium"]
    assert [(row["origin"], row["merged"]) for row in medium] == [("full_document", False)]
    group = manifest["sources"]["dochplt"]["tiers"]["medium"]
    assert group["selected"] == {"native": 1, "merged": 0} and group["not_selected_cap"]["merged"] == 1
    manifest, rows = assembly_run([early_file, late_file], tmp_path, cap_per_source_tier=2)
    medium = [row for row in rows if row["tier"] == "medium"]
    assert [row["merged"] for row in medium] == [False, True]
    constituents = medium[1]["provenance"]["constituents"]
    assert [block["spans"] for block in constituents] == [[[0, 2], [0, 2]], [[2, 3], [2, 3]]]
    assert constituents[0]["sentence_ids"] == [["s0", "s1"], ["t0", "t1"]]
    assert medium[1]["length"]["count"] == 550
    assert [row["origin"] for row in rows if row["tier"] == "short"] == ["excerpt", "excerpt"]
    assert manifest["sources"]["dochplt"]["tiers"]["medium"]["shortfall"] == 0
    assert manifest["sources"]["dochplt"]["tiers"]["long"]["shortfall"] == 2
    same_manifest, same_rows = assembly_run([late_file, early_file], tmp_path, cap_per_source_tier=2)
    assert (manifest, rows) == (same_manifest, same_rows)


def test_assembly_rejects_bad_links_and_never_merges_across_gap_or_work(tmp_path):
    left = ["a " * 345, "b " * 345, "c " * 345]
    right = ["一", "二", "三"]
    cases = [
        linked_pages("left-gap", left, right, [([0], [0]), ([2], [1])]),
        linked_pages("right-gap", left, right, [([0], [0]), ([1], [2])]),
        linked_pages("crossing", left, right, [([0], [1]), ([1], [0])]),
        linked_pages("not-contiguous", left, right, [([0, 2], [0, 1])]),
        linked_pages("reversed", left, right, [([1, 0], [0])]),
        linked_pages("unknown", left, right, [([9], [0])]),
        linked_pages("blank-linked", left[:2] + [""], right, [([1, 2], [0, 1])]),
        linked_pages("work-1", left, right, [([0], [0])]),
        linked_pages("work-2", left, right, [([1], [1])]),
    ]
    file = pinned(tmp_path, "dochplt", "en-ja/train-00000-of-00001.parquet", parquet_payload(cases))
    manifest, rows = assembly_run([file], tmp_path, parquet_row_groups=9)
    assert rows and all((row["tier"], row["origin"], row["merged"]) == ("short", "excerpt", False) for row in rows)
    assert manifest["inputs"][0]["screened_out"] == {
        "incomplete_page_coverage": 4, "missing_malformed_or_reordered_links": 5,
    }
    assert manifest["sources"]["dochplt"]["tiers"]["medium"]["shortfall"] == 1000


def test_assembly_localized_legal_articles_holdouts_and_boundary_gates(tmp_path):
    def act(celex, headings, words="term", section=False):
        text = {}
        for lang, first, second, ending in headings:
            boundary = {"en": "CHAPTER II Additional rules", "fr": "CHAPITRE II Suite",
                        "pt": "CAPÍTULO II Regras", "es": "CAPÍTULO II Normas"}[lang]
            text[lang] = f"Preamble\n{first}\n{words} " + "body " * 155
            text[lang] += ("\n" + boundary if section else "") + f"\n{second}\n" + "matter " * 160 + f"\n{ending}\n"
            text[lang] += "Article 99\nannex content"  # Never extend article spans into the annex.
        return {"celex_id": celex, "text": text}

    localized = [("en", "Article 1", "Article 2", "ANNEX I Tables"),
                 ("fr", "Article premier", "Article 2", "ANNEXE I Tableaux"),
                 ("pt", "Artigo 1 .º", "Artigo 2°", "ANEXO I Quadros"),
                 ("es", "Artículo 1", "Artículo 2", "ANEXO I Tablas")]
    changed = localized[:1] + [("fr", "Article premier", "Article 3", "ANNEXE")]
    train = [act("good", localized), act("section", localized, words="section", section=True),
             act("mismatched", changed), act("gap", [
                 ("en", "Article 1", "Article 3", "ANNEX I"), ("fr", "Article premier", "Article 3", "ANNEXE I"),
             ], words="missing")]
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w:gz") as archive:
        for name, content in (("dev.jsonl", [act("HELD_OUT", localized)]), ("./train.jsonl", train),
                              ("test.jsonl", [act("HELD_OUT", localized)])):
            data = jsonl(content)
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    file = pinned(tmp_path, "multi_eurlex", "data/full.tar.gz", payload.getvalue(), ("en", "fr", "pt", "es"))
    manifest, rows = assembly_run([file], tmp_path)
    assert manifest["inputs"][0]["rows_sampled"] == 4
    assert "HELD_OUT" not in json.dumps(rows) and "celex_id" not in json.dumps(manifest)
    merges = [row for row in rows if row["merged"]]
    assert len(merges) == 6
    for row in merges:
        assert row["provenance"]["source_detail"]["celex_id"] == "good"
        assert [block["key"] for block in row["provenance"]["constituents"]] == [1, 2]
        assert all("annex content" not in side["text"] for side in row["sides"])
    assert not any(row["origin"] == "full_document" for row in rows)
    assert manifest["inputs"][0]["screened_out"]["full_act_annex_not_aligned"] == 13


def test_assembly_measures_tiers_keeps_native_segments_and_counts_par3_work_once(tmp_path):
    def row(n):
        return {"translation": {"en": "PRIVATE-TEXT " * n, "es": "texto", "pt": "outro"}}

    src = {"source_lang": "zh", "target_lang": "en", "book": "PRIVATE_BOOK", "para_id": 1, "source": "古文",
           "human_translations": ["short", "native " * 3000, "longer " * 3001]}
    refs = [
        pinned(tmp_path, "scielo", "en-pt-es/train-00000-of-00001.parquet",
               parquet_payload([row(n) for n in (499, 500, 999, 1000, 3000)] + [row(499)])),
        pinned(tmp_path, "un_pc", "es-zh/train-00000-of-00001.parquet", parquet_payload([
            {"translation": {"es": "cuenta " * 1000, "zh": "字"}},
        ])),
        pinned(tmp_path, "opus100", "en-fr/train-00000-of-00001.parquet", parquet_payload([
            {"translation": {"en": "opus", "fr": "segment"}},
        ])),
        pinned(tmp_path, "opus100", "de-fr/test-00000-of-00001.parquet", b"not a training parquet"),
        pinned(tmp_path, "wmt24pp", "en-fr_FR.jsonl", b"not training JSONL", git=True),
        pinned(tmp_path, "par3", "data/train-00000-of-00001.parquet", parquet_payload([
            src, src | {"human_translations": ["other " * 1000]}, src | {"para_id": 2, "source": "新"},
        ]), ("zh", "ja")),
    ]
    manifest, rows = assembly_run(refs, tmp_path, par3_human_versions_per_row=2)
    scielo = [row for row in rows if row["source"] == "scielo" and row["pair"] == "en-es"]
    assert sorted(((row["tier"], row["length"]["count"]) for row in scielo), key=lambda item: item[1]) == [
        ("short", 499), ("medium", 500), ("medium", 999), ("long", 1000), ("long", 3000),
    ]
    assert all(row["origin"] == "segment" and not row["merged"] for row in rows if row["source"] != "par3")
    par3 = [row for row in rows if row["source"] == "par3"]
    assert len(par3) == 2 and manifest["sources"]["par3"]["selected_distinct_known_works"] == 1
    assert all(row["length"]["count"] == 3000 and row["sides"][0]["role"] == "original_source"
               and row["provenance"]["source_detail"]["human_alternative_slot"] == 1
               and "Mandarin" in row["provenance"]["source_detail"]["source_language_limitation"] for row in par3)
    assert next(row["length"] for row in rows if row["source"] == "un_pc") == {
        "side": "es", "unit": "non_cjk_word_tokens", "count": 1000,
    }
    assert counting_side(("zh", "ja")) == (1, "cjk_units")
    assert count_units("漢かな・글abc9𠀀", "cjk_units") == 5
    assert [file["rows_sampled"] for file in manifest["inputs"] if file["assembly_status"] == "holdout"] == [0, 0]
    assert manifest["sources"]["scielo"]["pairs"]["en-es"]["long"]["selected_ge_3000_by_unit"]["native"] == {
        "english_words": 1,
    }
    assert "PRIVATE-TEXT" not in json.dumps(manifest) and "PRIVATE_BOOK" not in json.dumps(manifest)


def test_assembly_cli_requires_pinned_integrity_and_is_explicit(tmp_path):
    ref = pinned(tmp_path, "opus100", "en-fr/train-00000-of-00001.parquet", b"broken")
    ref.local(tmp_path).unlink()
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "stage": "acquire", "out_dir": str(tmp_path),
        "sources": [{"kind": ref.kind, "repo": ref.repo, "revision": ref.revision,
                     "files": [[ref.path, ref.size, ref.digest]]}],
    }))
    assert pipeline.main(["--config", str(config), "--clean-merge"]) == 1
    assert not (tmp_path / "clean_merge").exists()


def test_assembly_round_robins_native_files_and_backfills_shared_cap(tmp_path):
    def file_for(lang, size):
        return pinned(tmp_path, "un_pc", f"en-{lang}/train-00000-of-00001.parquet", parquet_payload([
            {"translation": {"en": f"Sample {i}", lang: f"Match {i}"}} for i in range(size)
        ]))

    spanish, french, russian = file_for("es", 6), file_for("fr", 1), file_for("ru", 6)
    manifest, rows = assembly_run([russian, french, spanish], tmp_path, cap_per_source_tier=6, rows_per_file=4)
    assert [row["pair"] for row in rows] == ["en-es", "en-fr", "en-ru", "en-es", "en-ru", "en-es"]
    source = manifest["sources"]["un_pc"]
    assert {pair: tiers["short"]["selected_total"] for pair, tiers in source["pairs"].items()} == {
        "en-es": 3, "en-fr": 1, "en-ru": 2,
    }
    assert [entry["rows_sampled"] for entry in manifest["inputs"]] == [4, 1, 4]
    assert source["tiers"]["short"]["shortfall"] == 0


def test_assembly_balances_pairs_inside_each_tier_despite_interleaved_lengths(tmp_path):
    def file_for(lang, lengths):
        rows = [{"translation": {"en": f"Sample {i} " + "token " * (n - 2), lang: "Match"}}
                for i, n in enumerate(lengths)]
        return pinned(tmp_path, "opus100", f"en-{lang}/train-00000-of-00001.parquet", parquet_payload(rows))

    ref_es = file_for("es", [10, 11, 12])
    ref_fr = file_for("fr", [500, 501, 13])
    manifest, rows = assembly_run([ref_es, ref_fr], tmp_path, cap_per_source_tier=2)
    assert [row["pair"] for row in rows if row["tier"] == "short"] == ["en-es", "en-fr"]
    assert [row["pair"] for row in rows if row["tier"] == "medium"] == ["en-fr", "en-fr"]
    assert manifest["sources"]["opus100"]["tiers"]["short"]["selected"]["native"] == 2


def test_assembly_rejects_mismatched_structure_and_ambiguous_or_empty_articles(tmp_path):
    valid = {
        "en": "CHAPTER I Scope\nArticle 1\nRegulation substance\nArticle 2\nActual end text",
        "fr": "CHAPITRE 1 Objet\nArticle premier\nTexte essentiel\nArticle 2\nFinal utile",
        "pt": "CAPÍTULO 1.º Escopo\nArtigo 1er\nTexto essencial\nArtigo 2.o\nFinal útil",
    }
    rows = [
        {"celex_id": "valid", "text": valid},
        {"celex_id": "annex_mismatch", "text": {"en": valid["en"] + "\nANNEX I\nA\nANNEX II\nB",
                                               "fr": valid["fr"] + "\nANNEXE I\nA"}},
        {"celex_id": "chapter_mismatch", "text": {"en": valid["en"], "fr": valid["fr"].replace("CHAPITRE 1", "CHAPITRE II")}},
        {"celex_id": "unsupported", "text": {"en": valid["en"].replace("Article 2", "Article 1a\nAdded\nArticle 2"),
                                              "fr": valid["fr"]}},
        {"celex_id": "empty", "text": {"en": valid["en"], "fr": valid["fr"].replace("Final utile", "1.\n(a)")}},
    ]
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w:gz") as archive:
        content = jsonl(rows)
        member = tarfile.TarInfo("train.jsonl")
        member.size = len(content)
        archive.addfile(member, io.BytesIO(content))
    file = pinned(tmp_path, "multi_eurlex", "data/full.tar.gz", payload.getvalue(), ("en", "fr", "pt"))
    manifest, samples = assembly_run([file], tmp_path)
    full = {row["pair"]: row for row in samples if row["origin"] == "full_document"}
    assert set(full) == {"en-fr", "en-pt", "fr-pt"}
    assert all(row["provenance"]["source_detail"]["celex_id"] == "valid" for row in full.values())
    assert all(row["provenance"]["source_detail"]["celex_id"] not in {"annex_mismatch", "chapter_mismatch", "unsupported"}
               for row in samples)
    assert not any(row["merged"] for row in samples)  # EOF isn't a safe constituent boundary.
    assert manifest["inputs"][0]["screened_out"]["empty_or_nontext_article_body"] == 1
    assert manifest["inputs"][0]["screened_out"]["ambiguous_or_reordered_article_heading"] == 1


def test_assembly_withholds_annex_bearing_acts_and_treats_parts_as_boundaries(tmp_path):
    en = "Article 1\nRegulation substance\nArticle 2\nActual end text"
    fr = "Article premier\nTexte essentiel\nArticle 2\nFinal utile"
    de = "Artikel 1\nVerordnungstext\nArtikel 2\nAbschlusstext"
    pt = "Artigo 1.º\nPrimeiro texto\nArtigo 2°\nSegundo texto"
    rows = [
        {"celex_id": "one_part", "text": {"en": en.replace("Article 2", "PART II Scope\nArticle 2"), "fr": fr}},
        {"celex_id": "all_parts", "text": {
            "en": en.replace("Article 2", "PART II Scope\nArticle 2"),
            "fr": fr.replace("Article 2", "PARTIE 2 Objet\nArticle 2"),
            "de": de.replace("Artikel 2", "TEIL II Geltung\nArtikel 2"),
            "pt": pt.replace("Artigo 2", "PARTE 2.º Escopo\nArtigo 2"),
        }},
        {"celex_id": "annex_body_mismatch", "text": {
            "en": f"{en}\nANNEX I\nUnaligned tables",
            "fr": f"{fr}\nANNEXE 1",
        }},
        {"celex_id": "annex_articles_mismatch", "text": {
            "en": f"{en}\nANNEX I\nArticle 1\nUnaligned labels\nArticle 2\nUnaligned tables",
            "fr": f"{fr}\nANNEXE 1\nArticle premier\nNon aligné",
        }},
        {"celex_id": "one_unnumbered_annex_after_signature", "text": {
            "en": f"{en}\nDone at Brussels.\nANNEX — LIST OF RESTRICTED PRODUCTS\nEnglish table",
            "fr": f"{fr}\nFait à Bruxelles.",
        }},
        {"celex_id": "matching_unnumbered_annexes", "text": {
            "en": f"{en}\nDone at Brussels.\nANNEX LIST OF RESTRICTED PRODUCTS\nA list",
            "fr": f"{fr}\nFait à Bruxelles.\nAnnexe: Liste des produits\nUne liste",
        }},
    ]
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w:gz") as archive:
        content = jsonl(rows)
        member = tarfile.TarInfo("train.jsonl")
        member.size = len(content)
        archive.addfile(member, io.BytesIO(content))
    file = pinned(tmp_path, "multi_eurlex", "data/full.tar.gz", payload.getvalue(), ("en", "fr", "de", "pt"))
    manifest, samples = assembly_run([file], tmp_path)
    full = [row for row in samples if row["origin"] == "full_document"]
    assert len(full) == 6
    assert all(row["provenance"]["source_detail"]["celex_id"] == "all_parts" for row in full)
    assert not any(row["provenance"]["source_detail"]["celex_id"] in {
        "one_part", "one_unnumbered_annex_after_signature",
    } for row in samples)
    assert all(row["provenance"]["source_detail"]["celex_id"] != "all_parts" for row in samples if row["merged"])
    assert any(row["provenance"]["source_detail"]["celex_id"] == "annex_body_mismatch"
               and row["origin"] == "excerpt" for row in samples)
    assert not any("Unaligned" in side["text"] or "Non aligné" in side["text"] for row in samples for side in row["sides"])
    assert manifest["inputs"][0]["screened_out"]["full_act_annex_not_aligned"] == 3
    assert manifest["inputs"][0]["screened_out"]["legal_structure_mismatch_or_missing"] == 2


def test_assembly_manifest_is_atomic_commit_point(tmp_path, monkeypatch):
    file = pinned(tmp_path, "opus100", "en-fr/train-00000-of-00001.parquet", parquet_payload([
        {"translation": {"en": "first", "fr": "premier"}},
        {"translation": {"en": "second", "fr": "deuxième"}},
    ]))
    old, _ = assembly_run([file], tmp_path, cap_per_source_tier=1)
    output = tmp_path / "clean_merge"
    manifest = output / "manifest.json"
    original = manifest.read_bytes()
    previous_rows = output / old["output"]["file"]
    original_rows = previous_rows.read_bytes()
    replace = Path.replace

    def fail_on_publish(src, target):
        if target == manifest:
            raise OSError("simulated manifest publication failure")
        return replace(src, target)

    with monkeypatch.context() as scoped:
        scoped.setattr(Path, "replace", fail_on_publish)
        with pytest.raises(OSError, match="simulated manifest"):
            assembly_run([file], tmp_path, cap_per_source_tier=2)
    assert manifest.read_bytes() == original
    assert previous_rows.read_bytes() == original_rows
    newer, _ = assembly_run([file], tmp_path, cap_per_source_tier=2)
    assert newer["output"]["file"] != old["output"]["file"]
    assert previous_rows.read_bytes() == original_rows


class FakeEmbedder:
    metadata = {"model": "test-only"}

    def __init__(self, vectors):
        self.vectors = vectors
        self.batches = []

    def embed(self, texts):
        self.batches.append(texts)
        return [self.vectors[text.split()[0]] for text in texts]


def test_topical_follows_native_and_same_work_and_serializes_mirrored_boundaries(tmp_path):
    pytest.importorskip("numpy")
    early = linked_pages("early", ["Samework " * 300, "Neighbors " * 300, "unlinked"],
                         ["はじめ", "初", "続き"], [([0], [0]), ([1], [1])])
    native = linked_pages("native", ["Native " * 510], ["ネイティブ"], [([0], [0])])
    alpha = linked_pages("alpha", ["Botany " * 260], ["植物"], [([0], [0])])
    beta = linked_pages("beta", ["Orchards " * 255], ["果樹園"], [([0], [0])])
    one = pinned(tmp_path, "dochplt", "en-ja/train-00000-of-00002.parquet", parquet_payload([early, alpha]))
    two = pinned(tmp_path, "dochplt", "en-ja/train-00001-of-00002.parquet", parquet_payload([native, beta]))
    embedder = FakeEmbedder({"Botany": [1, 0, 0], "Orchards": [0.8, 0.6, 0], "Native": [0, 1, 0],
                             "Samework": [0, 0, 1]})
    args = {"targets_by_source": {"dochplt": {"short": 1, "medium": 3, "long": 1}}, "cap_per_source_tier": 1,
            "topical": {"batch_size": 2, "max_members": 2, "min_similarity": 0.7}}
    manifest, rows = assembly_run([two, one], tmp_path, embedder=embedder, **args)
    medium = [row for row in rows if row["tier"] == "medium"]
    assert [(row["origin"], row["merged"]) for row in medium] == [
        ("full_document", False), ("excerpt", True), ("topical_bundle", False),
    ]
    bundle = medium[-1]
    assert bundle["length"] == {"side": "en", "unit": "english_words", "count": 515}
    assert bundle["provenance"]["embedding_side"] == {"language": "en", "role": "released_src_page"}
    assert [item["similarity_to_seed"] for item in bundle["provenance"]["members"]] == [None, 0.8]
    for side, expected in enumerate((["Orchards", "Botany"], ["果樹園", "植物"])):
        text = bundle["sides"][side]["text"]
        chunks = [text[slice(*item["output_char_spans"][side])] for item in bundle["provenance"]["members"]]
        assert [chunk.split()[0] for chunk in chunks] == expected
        assert text == TOPICAL_SEPARATOR.join(chunks)
    assert [member["provenance"]["source_detail"]["page_ids"][0] for member in bundle["provenance"]["members"]] == [
        "beta-en", "alpha-en",
    ]
    assert [batch[0].split()[0] for batch in embedder.batches] == ["Samework", "Orchards"]
    tiers = manifest["sources"]["dochplt"]["tiers"]
    assert tiers["medium"]["selected_seed_member_similarity"] == {"links": 1, "max": 0.8, "mean": 0.8}
    assert tiers["medium"]["selected"] == {"native": 1, "merged": 1, "topical_bundle": 1}
    assert tiers["short"]["selected"]["topical_bundle"] == 0
    assert tiers["long"]["topical_pool_exhausted_with_shortfall"] and tiers["long"]["shortfall"] == 1
    assert assembly_run([one, two], tmp_path, embedder=embedder, **args) == (manifest, rows)


def test_topical_does_not_cross_corpus_pair_holdout_or_known_work(tmp_path):
    pytest.importorskip("numpy")

    def opus(word, lang):
        return parquet_payload([{"translation": {"en": (word + " ") * 260, lang: f"Match {word}"}}])

    file = "en-fr/train-00000-of-00001.parquet"
    book = {"source_lang": "fr", "target_lang": "en", "book": "same"}
    refs = [
        pinned(tmp_path, "opus100", file, opus("Mercury", "fr")),
        pinned(tmp_path, "opus100", file, opus("Venus", "fr"), repo="sample/other"),
        pinned(tmp_path, "opus100", "en-es/train-00000-of-00001.parquet", opus("Saturn", "es")),
        pinned(tmp_path, "opus100", "en-fr/test-00000-of-00001.parquet", b"not a training parquet"),
        pinned(tmp_path, "par3", "data/train-00000-of-00001.parquet", parquet_payload([
            book | {"para_id": 1, "source": "Jupiter", "human_translations": ["Storm " * 260]},
            book | {"para_id": 2, "source": "Neptune", "human_translations": ["Ocean " * 260]},
        ]), ("fr", "ja")),
    ]
    embedder = FakeEmbedder({"Jupiter": [1, 0], "Neptune": [1, 0]})
    manifest, rows = assembly_run(refs, tmp_path, embedder=embedder, topical={"max_members": 2},
                                  rows_per_file=7, rows_per_file_by_source={"par3": 2})
    assert embedder.batches == [["Jupiter", "Neptune"]]  # No pooling across lanes; use Par3's released source.
    assert not any(row["origin"] == "topical_bundle" for row in rows)
    assert manifest["sources"]["par3"]["tiers"]["medium"]["topical_pool_exhausted_with_shortfall"]
    assert [entry["rows_sampled"] for entry in manifest["inputs"] if entry["holdout"]] == [0]
    assert sorted((entry["rows_per_file_limit"], entry["rows_sampled"]) for entry in manifest["inputs"]
                  if not entry["holdout"]) == [(2, 2), (7, 1), (7, 1), (7, 1)]


def test_topical_keeps_constituents_unique_and_respects_batch_and_pool_caps(tmp_path):
    pytest.importorskip("numpy")
    words = ("Maple", "Willow", "Pine", "Beech", "Ash", "Fir", "Gum")
    ref = pinned(tmp_path, "opus100", "en-fr/train-00000-of-00001.parquet", parquet_payload([
        {"translation": {"en": (word + " ") * 255, "fr": target}}
        for word, target in zip(words, ("Érable", "Saule", "Pin", "Hêtre", "Frêne", "Sapin", "Gommier"), strict=True)
    ]))
    embedder = FakeEmbedder(dict.fromkeys(words, [1, 0]))
    manifest, rows = assembly_run([ref], tmp_path, embedder=embedder, cap_per_source_tier=2,
                                  topical={"max_members": 4, "batch_size": 2, "pool_per_source": 6})
    bundles = [row for row in rows if row["origin"] == "topical_bundle"]
    assert [row["tier"] for row in bundles] == ["long", "medium"]
    assert [len(row["provenance"]["members"]) for row in bundles] == [4, 2]
    ids = [member["id"] for bundle in bundles for member in bundle["provenance"]["members"]]
    assert len(set(ids)) == len(ids)
    assert [len(batch) for batch in embedder.batches] == [2, 2, 2]
    stats = manifest["sources"]["opus100"]["topical_search"]
    assert stats["pool"] == stats["embedded"] == 6 and stats["pool_reached_cap"]
    assert stats["tested_seeds"] == {"long": 3, "medium": 1}


def test_topical_does_not_force_bundles_below_similarity_length_or_duplicate_gates(tmp_path):
    pytest.importorskip("numpy")
    members = [
        ("Birch " * 240, "Bouleau"),
        ("Walnut " * 240, "Noyer"),
        ("Rivers " * 260, "Rivières"),
        ("Comets " * 260, "Comètes"),
        ("Phrase ecosystem " * 130, "Écosystème"),
        ("Phrase ecosystem " * 130 + "!", "Formulation"),
    ]
    ref = pinned(tmp_path, "opus100", "en-fr/train-00000-of-00001.parquet", parquet_payload([
        {"translation": {"en": left, "fr": right}} for left, right in members
    ]))
    embedder = FakeEmbedder({"Birch": [1, 0, 0, 0], "Walnut": [1, 0, 0, 0], "Rivers": [0, 1, 0, 0],
                             "Comets": [0, 0, 1, 0], "Phrase": [0, 0, 0, 1]})
    config = {"topical": {"max_members": 2}, "cap_per_source_tier": 1}
    manifest, rows = assembly_run([ref], tmp_path, embedder=embedder, **config)
    assert [row["origin"] for row in rows] == ["segment"]
    tiers = manifest["sources"]["opus100"]["tiers"]
    assert tiers["medium"]["topical_pool_exhausted_with_shortfall"]
    assert tiers["medium"]["candidates"]["topical_bundle"] == 0
    assert assembly_run([ref], tmp_path, embedder=embedder, **config) == (manifest, rows)


def test_topical_neighbor_budget_caps_rejected_near_duplicates(tmp_path):
    pytest.importorskip("numpy")
    count, budget = 7, 2
    common = "Shared regulations govern wetland conservation and the preservation of native species across habitats "
    ref = pinned(tmp_path, "opus100", "en-fr/train-00000-of-00001.parquet", parquet_payload([
        {"translation": {"en": common * 20 + f"Amendment {i}", "fr": f"Version {i}"}} for i in range(count)
    ]))
    embedder = FakeEmbedder({"Shared": [1, 0]})
    manifest, rows = assembly_run([ref], tmp_path, embedder=embedder, cap_per_source_tier=1,
                                  topical={"max_members": 2, "max_neighbors_per_seed": budget})
    source = manifest["sources"]["opus100"]
    search = source["topical_search"]
    assert search["tested_seeds"] == {"medium": count}
    assert search["tested_neighbors"] == {"medium": count * budget}
    assert search["truncated_seeds"] == {"medium": count}
    assert search["omitted_neighbors"] == {"medium": count * (count - 1 - budget)}
    assert [row["origin"] for row in rows] == ["segment"]
    assert source["tiers"]["medium"]["topical_neighbor_budget_truncated"]
    assert not source["tiers"]["medium"]["topical_pool_exhausted_with_shortfall"]
    assert source["tiers"]["long"]["topical_pool_exhausted_with_shortfall"]


def test_topical_top_k_resolves_cutoff_ties_in_sample_order():
    np = pytest.importorskip("numpy")
    scores = np.array([0.80, 0.90, 1.0, 0.80, 0.95, 0.80, 0.54, 0.92])
    active = np.array([True, True, True, True, False, True, True, True])
    indices, omitted = top_neighbors(scores, active, 2, 0.60, 4)
    assert (list(indices), omitted) == ([7, 1, 0, 3], 1)


def test_topical_cli_fails_closed_without_verified_assets(tmp_path, capsys):
    ref = pinned(tmp_path, "opus100", "en-fr/train-00000-of-00001.parquet", b"never read")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "stage": "acquire", "out_dir": str(tmp_path), "clean_merge": {"topical": {"model_dir": "not-staged"}},
        "sources": [{"kind": ref.kind, "repo": ref.repo, "revision": ref.revision,
                     "files": [[ref.path, ref.size, ref.digest]]}],
    }))
    argv = ["--config", str(config), "--clean-merge"]
    assert pipeline.main(argv) == 1
    assert "missing pinned MiniLM asset" in capsys.readouterr().err
    local = tmp_path / "provided"
    local.mkdir()
    (local / "model_quint8_avx2.onnx").write_bytes(b"bad")
    assert pipeline.main([*argv, "--model-dir", str(local)]) == 1
    assert "failed size/SHA-256 verification" in capsys.readouterr().err
    assert not (tmp_path / "clean_merge").exists()


def test_minilm_pool_excludes_padding_and_l2_normalizes_each_row():
    np = pytest.importorskip("numpy")
    hidden = np.array([[[3, 0], [0, 4], [99, 99]], [[0, 8], [99, 99], [99, 99]]], dtype=np.float32)
    mask = np.array([[1, 1, 0], [1, 0, 0]], dtype=np.int64)
    result = mean_pool_normalize(hidden, mask)
    np.testing.assert_allclose(result, [[0.6, 0.8], [0.0, 1.0]], rtol=1e-6)
