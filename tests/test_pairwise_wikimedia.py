import gzip
import json
import os
import stat
import subprocess
from hashlib import sha256
from io import BytesIO

import pytest

from synth_mqm import pairwise_wikimedia as cx
from synth_mqm import pairwise_wikimedia_prepare as prep

RELEASE = "20261225"
AGGREGATE = "cx-corpora._2_.text.json.gz"
TARGET = "cx-corpora._2fr.text.json.gz"
NAMED = "cx-corpora.de2fr.text.json.gz"


def _index(files):
    return cx.parse_inventory(RELEASE, "\n".join(
        f'<a href="{name}">{name}</a> 25-Dec-2026 15:37 {size}' for name, size in files.items()
    ).encode())


def _section(tid, sid, source, target, mt=None, lane=("de", "fr")):
    return {
        "id": f"{tid}/{sid}", "sourceLanguage": lane[0], "targetLanguage": lane[1],
        "source": {"content": source}, "target": {"content": target},
        "mt": {"content": mt, "engine": "invented"} if mt is not None else None,
    }


def _proof(tid, left, right, lane=("de", "fr")):
    pub = {"translationId": str(tid), "publishedDate": "20261115010203", "stats": {"human": .4}}
    out = {"publication": pub}
    pages = {"de": "10", "fr": "20", "ja": "30", "zh": "40"}
    for role, lang, blocks in zip(("source", "target"), lane, (left, right), strict=True):
        title = "Invented " + lang
        page = pages[lang]
        pub.update({f"{role}Language": lang, f"{role}Title": title, f"{role}RevisionId": page + "1",
                    f"{role}URL": f"//{lang}.wikipedia.org/wiki/{title}"})
        out[role] = {"revision_id": page + "1", "page_id": page, "title": title, "language": lang, "namespace": 0,
                     "license": cx.LICENSE, "evidence_sha256": "d" * 64, "blocks": blocks, "shadow_blocks": []}
    return out


def _inputs(path, shards, evidence):
    sizes = {}
    pins = []
    for name, rows in shards.items():
        raw = rows if isinstance(rows, bytes) else json.dumps(rows, ensure_ascii=False).encode()
        compressed = gzip.compress(raw, mtime=0)
        p = path / name
        p.write_bytes(compressed)
        sizes[name] = len(compressed)
        pins.append((p, cx.DumpPin(RELEASE, name, len(compressed), sha256(compressed).hexdigest())))
    meta = path / "evidence.jsonl"
    for row in evidence:
        tid = row["publication"]["translationId"]
        if "section_corroboration" not in row:
            sections = [rec for rows in shards.values() if isinstance(rows, list) for rec in rows
                        if rec["id"].startswith(tid + "/")]
            row["section_corroboration"] = [_corroborate(rec) for rec in sections]
    raw = "".join(json.dumps(x) + "\n" for x in evidence).encode()
    meta.write_bytes(raw)
    return _index(sizes), pins, meta, sha256(raw).hexdigest()


def _corroborate(section):
    tid, sid = section["id"].split("/", 1)
    revisions = {"de": "101", "fr": "201", "ja": "301", "zh": "401"}
    return {
        "translation_id": tid, "section_id": sid, "method": "verified_human_post_edit",
        "source_revision_id": revisions[section["sourceLanguage"]],
        "target_revision_id": revisions[section["targetLanguage"]],
        "source_sha256": sha256(cx._content(section, "source").encode()).hexdigest(),
        "target_sha256": sha256(cx._content(section, "target").encode()).hexdigest(),
        "evidence_sha256": "a" * 64,
    }


def _scratch_path(tmp_path):
    parent = tmp_path / "private"
    cx.private_workspace(parent, create=True)
    return parent / "stage"


def _run(tmp_path, inputs, protect=()):
    receipt = cx.Receipts()
    scratch = _scratch_path(tmp_path)
    rows = list(cx.iter_candidates(*inputs, scratch=scratch, receipts=receipt, protected_work_keys=protect))
    assert not scratch.exists()
    assert receipt.complete
    return rows, receipt.report()


def test_partition_priority_and_structural_direction(tmp_path):
    r1 = _section(1, "0", "Eins der Palast", "Un palais")
    r2 = _section(2, "0", "Un palais", "Eins der Palast", lane=("fr", "de"))
    r3 = _section(3, "mwAQ", "花は白かった", "花朵是白色的", lane=("ja", "zh"))
    p1 = _proof(1, ["Eins der Palast"], ["Un palais"])
    p2 = _proof(2, ["Un palais"], ["Eins der Palast"], ("fr", "de"))
    p3 = _proof(3, ["花は白かった"], ["花朵是白色的"], ("ja", "zh"))
    inputs = _inputs(tmp_path, {AGGREGATE: [r2, r3], TARGET: [], NAMED: [r1]}, [p1, p2, p3])
    inventory = inputs[0]
    assert len(inventory.lane_files) == 56
    assert [inventory.lane_files[pair] for pair in [("de", "fr"), ("ja", "fr"), ("ja", "zh")]] == [
        NAMED, TARGET, AGGREGATE,
    ]
    rows, receipt = _run(tmp_path, inputs)
    assert [row["pair"] for row in rows] == ["de-fr", "fr-de", "ja-zh"]
    assert [row["sides"][0]["role"] for row in rows] == ["original_source"] * 3
    assert [row["sides"][1]["role"] for row in rows] == ["published_target"] * 3
    assert rows[0]["id"] != rows[1]["id"]
    assert rows[0]["provenance"]["work_fingerprint"] == rows[1]["provenance"]["work_fingerprint"]
    assert rows[2]["length"] == {"count": 6, "side": "ja", "unit": "cjk_units"}
    assert receipt["lanes"]["fr-de"]["candidate_reversed_content_retained"] == 1
    assert receipt["lanes"]["fr-de"]["candidate_same_work_retained"] == 1
    assert receipt["lanes"]["fr-ja"] == {}
    details = rows[0]["provenance"]["source_detail"]
    assert details["original_source"]["revision_id"] == "101"
    assert details["published_target"]["license"] == cx.LICENSE
    assert details["published_target"]["article_url"] == "https://fr.wikipedia.org/wiki/Invented_fr"
    assert details["dump_sha256"] == receipt["inputs"]["dumps"][NAMED]["sha256"]
    rows, receipt = _run(tmp_path, inputs, details["work_keys"])
    assert [row["pair"] for row in rows] == ["ja-zh"]
    assert receipt["counts"]["translation_protected_work_overlap"] == 2


def test_reconstructs_only_jointly_adjacent_revision_blocks(tmp_path):
    src = ["Eins im Park", "Zwei im Park", "Drei im Park", "Vier im Park", "Fünf im Park", "Sechs im Park"]
    tgt = ["Un au parc", "Deux au parc", "Trois au parc", "Quatre au parc", "Cinq au parc", "Six au parc"]
    rows = [_section(1, "mwX", src[1], tgt[1], "Deux près du lac"),
            _section(1, "mwZ", src[0], tgt[0]), _section(1, "3", src[2], None),
            _section(1, "3", src[2], tgt[2]), _section(1, "11", src[3], tgt[3]),
            _section(1, "12", src[4], tgt[4]), _section(1, "13", src[5], tgt[5])]
    # A target-only intervening block and a duplicate source/target position both forbid an invented run.
    tgt.insert(4, "Note distincte")
    rows.append(_section(1, "mwQ", src[4], tgt[5]))
    rows.append(_section(9, "0", "Ein weiterer Text", "Un autre texte"))
    result, receipt = _run(tmp_path, _inputs(tmp_path, {AGGREGATE: rows}, [_proof(1, src, tgt)]))
    assert [row["merged"] for row in result] == [True, False, False]
    assert [(row["sides"][0]["text"], row["sides"][1]["text"]) for row in result] == [
        ("Eins im Park Zwei im Park", "Un au parc Deux au parc"),
        ("Vier im Park", "Quatre au parc"), ("Sechs im Park", "Six au parc"),
    ]
    assert all(row["origin"] == "excerpt" for row in result)
    assert result[0]["provenance"]["constituents"][1]["mt_status"] == "recorded_mt_differs"
    assert result[0]["provenance"]["source_detail"]["human_verified"] is False
    lane = receipt["lanes"]["de-fr"]
    assert lane["section_duplicate_id"] == lane["translation_missing_publication"] == 1
    assert lane["section_ambiguous_position"] == 2


def test_dedup_and_provenance_mt_gates(tmp_path):
    left = ["Wolf im Wald", "Bär im Wald", "Fox", "123", "Vogel am See"]
    right = ["Loup dans la forêt", "Ours dans la forêt", "Fox", "456", "Oiseau au lac"]
    rows = [_section(1, i, a, b, mt) for i, (a, b, mt) in enumerate(zip(
        left, right, ["loup, DANS LA FORÊT!", None, None, None, None], strict=True
    ))]
    rows[4].pop("mt")
    rows += [_section(tid, "x", left[1], right[1]) for tid in range(2, 7)]
    evidence = [_proof(tid, left, right) for tid in range(1, 7)]
    evidence[2]["target"]["blocks"] = ["Autre phrase publiée"]
    evidence[3]["target"]["license"] = None
    evidence[4]["publication"]["targetRevisionId"] = "0"
    evidence[5]["target"]["namespace"] = 118
    result, receipt = _run(tmp_path, _inputs(tmp_path, {AGGREGATE: rows}, evidence))
    assert len(result) == 1
    assert result[0]["sides"][1]["text"] == "Ours dans la forêt"
    for reason in ["section_raw_mt_identity", "section_source_copy", "section_nonlexical", "section_mt_unverifiable",
                   "section_not_unique_in_both_revisions", "translation_attribution_unverified",
                   "translation_revision_unverified", "translation_non_article_namespace",
                   "candidate_duplicate_directed_content"]:
        assert receipt["counts"][reason] == 1


def test_exact_revision_and_last_mt_difference_do_not_replace_corroboration(tmp_path):
    left = ["Wolf im Wald", "Bär im Wald", "Fuchs im Wald", "Fisch im Fluss", "Vogel am See"]
    right = ["Loup dans la forêt", "Ours dans la forêt", "Renard dans la forêt", "Poisson au fleuve", "Oiseau au lac"]
    rows = [_section(1, i, a, b, mt) for i, (a, b, mt) in enumerate(zip(
        left, right, ["Un cheval", None, None, None, None], strict=True
    ))]
    proof = _proof(1, left, right)
    valid = _corroborate(rows[4])
    proof["section_corroboration"] = [
        _corroborate(rows[1]) | {"target_sha256": "b" * 64}, _corroborate(rows[2]), _corroborate(rows[2]),
        _corroborate(rows[3]) | {"target_revision_id": "999"}, valid,
    ]
    result, receipt = _run(tmp_path, _inputs(tmp_path, {AGGREGATE: rows}, [proof]))
    assert [(row["sides"][1]["text"], row["merged"]) for row in result] == [(right[-1], False)]
    assert receipt["counts"]["section_independent_human_corroboration_unverified"] == 4
    assert result[0]["provenance"]["constituents"][0]["human_corroboration"] == {
        "method": valid["method"], "evidence_sha256": valid["evidence_sha256"],
    }


def test_excluded_nested_occurrence_blocks_direct_paragraph(tmp_path):
    parser = prep._Paragraphs()
    parser.feed('<div class="mw-parser-output"><div><p>A</p></div><p>A</p><p>B</p></div>')
    parser.close()
    assert parser.blocks == ["", "A", "B"]
    assert parser.shadow_blocks == ["A"]
    proof = _proof(1, parser.blocks, ["Un", "Deux"])
    proof["source"]["shadow_blocks"] = parser.shadow_blocks
    rows = [_section(1, "0", "A", "Un"), _section(1, "1", "B", "Deux")]
    result, receipt = _run(tmp_path, _inputs(tmp_path, {AGGREGATE: rows}, [proof]))
    assert [row["sides"][0]["text"] for row in result] == ["B"]
    assert receipt["counts"]["section_shadow_occurrence_ambiguous"] == 1


def test_identical_claims_keep_capture_refs_but_conflicting_claims_quarantine(tmp_path):
    section = _section(1, "0", "Eins im Park", "Un au parc")
    proof = _proof(1, ["Eins im Park"], ["Un au parc"])
    refs = [{"url": f"https://en.wikipedia.org/w/api.php?offset={n}", "sha256": "3" * 64,
             "retrieved_utc": "2026-12-27T01:00:00Z"} for n in (42, 43)]
    origins = [proof | {"review_origin": {"publication_capture": ref}} for ref in refs]
    rows, receipt = _run(tmp_path, _inputs(tmp_path, {AGGREGATE: [section]}, origins))
    assert len(rows) == 1
    assert receipt["counts"]["evidence_identical_observation_deduplicated"] == 1
    actual = rows[0]["provenance"]["source_detail"]["publication_capture_ref_sha256"]
    assert actual == sorted(cx.fingerprint(ref) for ref in refs)
    conflict = origins[1] | {"publication": origins[1]["publication"] | {"stats": {"human": .1}}}
    rows, receipt = _run(tmp_path, _inputs(tmp_path, {AGGREGATE: [section]}, [origins[0], conflict]))
    assert rows == []
    assert receipt["counts"]["translation_conflicting_publication"] == 1


@pytest.mark.parametrize("bad", [
    b'[{},]', b'[{}] null', b'[{}', b'["not an object"]', b'[\xff]', b'[{"a":1,"a":2}]', b'[{"a":NaN}]',
])
def test_failed_preflight_never_yields_or_leaves_scratch(tmp_path, bad):
    inputs = _inputs(tmp_path, {AGGREGATE: bad}, [])
    scratch = _scratch_path(tmp_path)
    receipt = cx.Receipts()
    with pytest.raises(ValueError):
        next(cx.iter_candidates(*inputs, scratch=scratch, receipts=receipt))
    assert not receipt.complete
    assert not scratch.exists()


def test_partition_mismatch_and_file_pin_are_fatal(tmp_path):
    section = _section(1, "x", "Eins am See", "Un au lac")
    inputs = _inputs(tmp_path, {AGGREGATE: [section], NAMED: []}, [])
    scratch = _scratch_path(tmp_path)
    with pytest.raises(ValueError, match="unexpectedly present"):
        list(cx.iter_candidates(*inputs, scratch=scratch, receipts=cx.Receipts()))
    inputs[1][0][0].write_bytes(b"altered")
    with pytest.raises(ValueError, match="hash mismatch"):
        list(cx.iter_candidates(*inputs, scratch=scratch, receipts=cx.Receipts()))


def test_incomplete_pack_fails_before_emission(tmp_path):
    r1 = _section(1, "0", "Eins der Palast", "Un palais")
    p1 = _proof(1, ["Eins der Palast"], ["Un palais"])
    inventory, pins, evidence, digest = _inputs(tmp_path, {NAMED: [r1], AGGREGATE: []}, [p1])
    with pytest.raises(ValueError, match="all inventoried"):
        next(cx.iter_candidates(inventory, pins[:1], evidence, digest, scratch=_scratch_path(tmp_path),
                                receipts=cx.Receipts()))


def test_fetch_checks_inventory_hash_and_does_not_overwrite(tmp_path, monkeypatch):
    data = gzip.compress(b"[]")
    index = _index({AGGREGATE: len(data)})

    class Response(BytesIO):
        headers = {"Content-Length": str(len(data))}

    monkeypatch.setattr(cx, "_open", lambda _: Response(data))
    digest = sha256(data).hexdigest()
    with pytest.raises(ValueError, match="hash mismatch"):
        cx.fetch_dump(index, AGGREGATE, tmp_path, expected_sha256="0" * 64)
    assert not list(tmp_path.iterdir())
    pin = cx.fetch_dump(index, AGGREGATE, tmp_path, expected_sha256=digest)
    assert pin.sha256 == digest
    with pytest.raises(FileExistsError):
        cx.fetch_dump(index, AGGREGATE, tmp_path)
    assert (tmp_path / AGGREGATE).read_bytes() == data


def test_private_scratch_setup_and_close(tmp_path):
    r1 = _section(1, "0", "Eins der Palast", "Un palais")
    p1 = _proof(1, ["Eins der Palast"], ["Un palais"])
    inputs = _inputs(tmp_path, {AGGREGATE: [r1]}, [p1])
    scratch = _scratch_path(tmp_path)
    receipt = cx.Receipts()
    rows = cx.iter_candidates(*inputs, scratch=scratch, receipts=receipt)
    try:
        next(rows)
        stage = scratch / "stage.sqlite"
        if os.name == "posix":
            assert stat.S_IMODE(scratch.stat().st_mode) == 0o700
            assert stat.S_IMODE(stage.stat().st_mode) == 0o600
        else:
            acl = subprocess.run([
                "powershell.exe", "-NoProfile", "-Command",
                "(Get-Acl -LiteralPath $env:CX_DIR).Sddl; (Get-Acl -LiteralPath $env:CX_DB).Sddl",
            ], env=os.environ | {"CX_DIR": str(scratch), "CX_DB": str(stage)}, text=True, capture_output=True,
                check=True).stdout.strip().splitlines()
            assert all(value.split("D:", 1)[1].endswith((";;;OW)", ";;;SY)")) for value in acl)
            directory, db = (value.split("D:", 1)[1] for value in acl)
            assert directory.startswith("P")
            assert {entry.rsplit(";;;", 1)[1].split(")")[0] for entry in directory.split("(")[1:]} == {"OW", "SY"}
            assert {entry.rsplit(";;;", 1)[1].split(")")[0] for entry in db.split("(")[1:]} == {"OW", "SY"}
    finally:
        rows.close()
    assert not scratch.exists()
    assert not receipt.complete


@pytest.mark.skipif(os.name != "posix", reason="POSIX nominated-parent permissions")
def test_scratch_rejects_nonprivate_parent(tmp_path):
    tmp_path.chmod(0o755)
    try:
        with pytest.raises(ValueError, match="parent must be private"):
            with cx._scratch(tmp_path / "stage"):
                pytest.fail("shared scratch parent accepted")
    finally:
        tmp_path.chmod(0o700)


@pytest.mark.skipif(os.name != "nt", reason="Windows DACL checks")
def test_reject_existing_inheriting_windows_workspace(tmp_path):
    ordinary = tmp_path / "inherited"
    ordinary.mkdir()
    with pytest.raises(ValueError, match="protected owner/SYSTEM DACL"):
        prep._local_dir(ordinary)
    with pytest.raises(ValueError, match="protected owner/SYSTEM DACL"):
        with cx._scratch(ordinary / "scratch"):
            pytest.fail("shared Windows scratch parent accepted")
    assert not list(ordinary.iterdir())
    secure = tmp_path / "secure"
    prep._local_dir(secure)
    prep._local_dir(secure)  # Verify a protected stage resumed from an earlier invocation.


def test_private_work_requires_git_exclusion_and_no_tracked_paths(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    assert cx._git(repo, "init", "-q").returncode == 0
    with pytest.raises(ValueError, match="Git-excluded"):
        prep._local_dir(repo / "unignored")
    assert not (repo / "unignored").exists()
    (repo / ".gitignore").write_text("private/\n", encoding="utf-8")
    private = repo / "private"
    prep._local_dir(private)
    (private / "fixture.txt").write_text("invented\n", encoding="utf-8")
    assert cx._git(repo, "add", "-f", "private/fixture.txt").returncode == 0
    with pytest.raises(ValueError, match="tracked files"):
        prep._local_dir(private)


def test_protected_workspace_rejects_shared_descendant(tmp_path):
    stage = tmp_path / "stage"
    prep._local_dir(stage)
    child = stage / "publications"
    prep._descendant(stage, child, directory=True, create=True)
    shared = child / "de-fr"
    shared.mkdir()
    if os.name == "nt":
        subprocess.run(["icacls.exe", str(shared), "/grant", "*S-1-5-32-545:(OI)(CI)RX"],
                       capture_output=True, check=True)
    else:
        shared.chmod(0o755)
    capture = shared / "saved.json"
    capture.write_bytes(b'{"fixture":true}')
    pattern = "protected owner/SYSTEM DACL|must be private"
    with pytest.raises(ValueError, match=pattern):
        prep._archive(stage, capture)
    with pytest.raises(ValueError, match=pattern):
        prep._new(stage, shared / "proof.json", b"invented")
    with pytest.raises(ValueError, match=pattern):
        prep._local_dir(shared / "outputs", root=stage)
    assert list(shared.iterdir()) == [capture]


def test_protected_workspace_rejects_junction_or_symlink_descendant(tmp_path):
    stage, outside = tmp_path / "stage", tmp_path / "outside"
    prep._local_dir(stage)
    prep._local_dir(outside)
    (outside / "fixture.json").write_bytes(b'{"fixture":true}')
    link = stage / "revisions"
    if os.name == "nt":
        subprocess.run([
            "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
            "New-Item -ItemType Junction -Path $env:CX_LINK -Target $env:CX_TARGET | Out-Null",
        ], env=os.environ | {"CX_LINK": str(link), "CX_TARGET": str(outside)}, capture_output=True, check=True)
    else:
        link.symlink_to(outside, target_is_directory=True)
    try:
        with pytest.raises(ValueError, match="symbolic link or reparse point"):
            prep._archive(stage, link / "fixture.json")
        with pytest.raises(ValueError, match="symbolic link or reparse point"):
            prep._new(stage, link / "proofs" / "fixture.json", b"invented")
        assert not (outside / "proofs").exists()
    finally:
        if os.name == "nt":
            link.rmdir()
        else:
            link.unlink()


def test_evidence_helper_replays_small_invented_pack_only(tmp_path, monkeypatch):
    agg = tmp_path / AGGREGATE
    r1 = _section(1, "a", "Ein stiller Garten", "Un jardin calme")
    publication = _proof(1, [], [])["publication"]
    agg.write_bytes(gzip.compress(json.dumps([r1]).encode(), mtime=0))
    index = f'<a href="{AGGREGATE}">{AGGREGATE}</a> a b {agg.stat().st_size}'.encode()
    monkeypatch.setattr(cx, "fetch_inventory", lambda release: (cx.parse_inventory(release, index), index))
    calls = []

    def capture(obj, name, url):
        calls.append(name)
        raw = json.dumps(obj).encode()
        return cx.ApiCapture(url, raw, sha256(raw).hexdigest())

    def page(src, tgt, offset, limit):
        assert (src, tgt, limit) == ("de", "fr", 1)
        url = ("https://en.wikipedia.org/w/api.php?action=query&list=cxpublishedtranslations"
               f"&from=de&to=fr&offset={offset}&limit=1")
        return capture({"result": {"translations": [publication] if offset in (42, 43) else []}}, f"pub{offset}", url)

    def revision(lang, rev, rendered=False):
        role = "source" if lang == "de" else "target"
        page = int(rev[:-1])
        text = r1[role]["content"]
        if rendered:
            body = f'<div class="mw-parser-output"><h2>X</h2><p>{text}</p><div>gap</div><p>Other</p></div>'
            obj = {"parse": {"pageid": page, "title": "Invented " + lang, "revid": int(rev), "text": body}}
        else:
            obj = {"query": {"pages": [{"pageid": page, "title": "Invented " + lang, "ns": 0,
                                       "revisions": [{"revid": int(rev), "timestamp": "2026-11-15T01:00:00Z"}]}]}}
        query = f"action=parse&oldid={rev}" if rendered else f"action=query&revids={rev}"
        return capture(obj, f"{lang}-{rev}-{rendered}", f"https://{lang}.wikipedia.org/w/api.php?{query}")

    monkeypatch.setattr(cx, "capture_publication_page", page)
    monkeypatch.setattr(cx, "capture_revision", revision)
    monkeypatch.setattr(prep.time, "sleep", lambda _seconds: None)
    stage, out = tmp_path / "stage", tmp_path / "out"
    prep._inventory(stage, RELEASE)
    lane = ("de", "fr")
    assert prep.capture(stage, lane, requests=2, page_size=1, start_offset=42)["counts"]["paused_at_request_budget"] == 1
    assert prep.capture(stage, lane, requests=4, page_size=1, start_offset=42)["counts"]["publication_repeated_payload"] == 1
    assert prep.capture(stage, lane, requests=1, page_size=1, start_offset=42)["publication_pagination_exhausted"]
    assert len(calls) == len(set(calls)) == 7
    assert prep.capture(stage, lane, requests=1, page_size=1, start_offset=42)["requests"] == 0
    proof = _corroborate(r1)
    queue = prep.review_queue(stage, lane, "1", agg, sha256(agg.read_bytes()).hexdigest())
    assert queue["sections"][0]["target_sha256"] == proof["target_sha256"]
    reviews = {}
    for lang, rev in (("de", "101"), ("fr", "201")):
        path = stage / "revisions" / lang / rev / "proposal-v2.json"
        payload = path.read_bytes()
        assert json.loads(payload)["blocks"][::2] == ["", ""]
        reviews[f"{lang}:{rev}"] = {"decision": "approve", "license": cx.LICENSE,
                                    "proposal_sha256": sha256(payload).hexdigest(), "reviewer": "Fixture reviewer",
                                    "rights_basis": "Invented license review", "projection_reviewed": True}

    local_capture = b"Invented independently corroborating capture for tests only."
    pin = sha256(local_capture).hexdigest()
    review_file = stage / "review.json"
    decision = {"decision": "approve", "reviewer": "Fixture reviewer", "basis": "Invented independent evidence",
                "capture_sha256": pin, "source_revision_id": "101", "target_revision_id": "201",
                **{k: proof[k] for k in ("source_sha256", "target_sha256", "method")}}
    review_file.write_text(json.dumps({"reviews": reviews, "sections": {"1": {"a": decision}}}), encoding="utf-8")
    review_pin = sha256(review_file.read_bytes()).hexdigest()
    missing = prep.prepare(stage, review_file, review_pin, out)
    assert missing["counts"]["section_independent_capture_missing_or_unpinned"] == 1
    assert prep.audit(stage, tmp_path, out / missing["evidence_file"], missing["evidence_sha256"], out)["candidates"] == 0
    shard_sha = sha256(agg.read_bytes()).hexdigest()
    failed = prep.review_queue(stage, lane, "1", agg, shard_sha, evidence=out / missing["evidence_file"],
                               evidence_sha256=missing["evidence_sha256"])
    assert failed["screen"]["counts"]["section_independent_human_corroboration_unverified"] == 1
    prep._new(stage, stage / "independent" / f"{pin}.capture", local_capture)
    approved = prep.prepare(stage, review_file, review_pin, out)
    assert approved["counts"]["section_review_attestation_prepared"] == 1
    assert approved["counts"]["publication_identical_observation_deduplicated"] == 1
    joined = json.loads((out / approved["evidence_file"]).read_bytes())
    capture_refs = joined["review_origin"]["publication_captures"]
    assert len(capture_refs) == 2 and capture_refs[0]["url"] != capture_refs[1]["url"]
    assert prep.prepare(stage, review_file, review_pin, out) == approved
    report = prep.audit(stage, tmp_path, out / approved["evidence_file"], approved["evidence_sha256"], out)
    assert report["candidates"] == 1
    matched = prep.review_queue(stage, lane, "1", agg, shard_sha, evidence=out / approved["evidence_file"],
                                evidence_sha256=approved["evidence_sha256"])
    assert matched["screen"]["strictly_matched_section_runs"] == [["a"]]
    monkeypatch.setattr(prep, "_cached_rows", lambda _stage: iter([
        (lane, publication, capture_refs[0]), (lane, publication | {"stats": {"human": .1}}, capture_refs[1]),
    ]))
    conflict = prep.prepare(stage, review_file, review_pin, out)
    assert conflict["counts"]["publication_conflicting_observations"] == 1
    assert (out / conflict["evidence_file"]).read_bytes() == b""
