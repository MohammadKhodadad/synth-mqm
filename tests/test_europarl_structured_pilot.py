import gzip
import hashlib
import io
import json
import stat
import subprocess
import sys
import tarfile
from contextlib import nullcontext

import pytest

from synth_mqm import europarl_structured_pilot as pilot


def source_archive(members):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, text in members:
            info = tarfile.TarInfo(name)
            if text is None:
                info.type = tarfile.SYMTYPE
                info.linkname = "../../secret"
                archive.addfile(info)
            else:
                payload = text.encode()
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
    return buffer.getvalue()


UPSTREAM_SPLITTER_LINE = 'my $preprocessor = "$Bin/tools/split-sentences.perl -q";'
INTERPRETED_SPLITTER_LINE = 'my $preprocessor = "perl -w -- $Bin/tools/split-sentences.perl -q";'


def pinned_tool_fixture(tmp_path, monkeypatch, aligner, splitter=""):
    payload = source_archive([
        (name, aligner if name == "sentence-align-corpus.perl" else splitter if name == "tools/split-sentences.perl" else "")
        for name in pilot.TOOL_FILES
    ])
    path = tmp_path / "tools.tgz"
    path.write_bytes(payload)
    monkeypatch.setattr(pilot, "TOOLS_BYTES", len(payload))
    monkeypatch.setattr(pilot, "TOOLS_SHA256", hashlib.sha256(payload).hexdigest())
    return path, payload


def test_pinned_tool_install_only_changes_nested_invocation(tmp_path, monkeypatch):
    aligner = f"# first\n{UPSTREAM_SPLITTER_LINE}\n# last\n"
    path, payload = pinned_tool_fixture(tmp_path, monkeypatch, aligner, "# unchanged\n")
    pilot.install_tools(path, tmp_path)
    rewritten = (tmp_path / "sentence-align-corpus.perl").read_bytes()
    assert rewritten == aligner.replace(UPSTREAM_SPLITTER_LINE, INTERPRETED_SPLITTER_LINE).encode()
    splitter = tmp_path / "tools" / "split-sentences.perl"
    assert splitter.read_bytes() == b"# unchanged\n"
    assert path.read_bytes() == payload
    if sys.platform == "linux":
        assert not (stat.S_IMODE(splitter.stat().st_mode) & 0o111)


@pytest.mark.parametrize("aligner", ["# no declaration\n", f"{UPSTREAM_SPLITTER_LINE}\n{UPSTREAM_SPLITTER_LINE}\n"])
def test_pinned_tool_install_fails_closed_on_unexpected_invocation(tmp_path, monkeypatch, aligner):
    path, _ = pinned_tool_fixture(tmp_path, monkeypatch, aligner)
    with pytest.raises(pilot.PilotError, match="unexpected official aligner splitter invocation"):
        pilot.install_tools(path, tmp_path)
    assert not (tmp_path / "sentence-align-corpus.perl").exists()


@pytest.mark.skipif(sys.platform != "linux" or not pilot.shutil.which("perl"), reason="requires Linux and Perl")
def test_nested_perl_splitter_does_not_need_execute_permission(tmp_path, monkeypatch):
    aligner = f"use FindBin qw($Bin);\n{UPSTREAM_SPLITTER_LINE}\n" + 'print `$preprocessor`;\nexit($? != 0);\n'
    path, _ = pinned_tool_fixture(tmp_path, monkeypatch, aligner, '#!/usr/bin/perl -w\nprint "synthetic\\n";\n')
    pilot.install_tools(path, tmp_path)
    assert pilot.run_official(tmp_path, ["sentence-align-corpus.perl"], capture=True) == b"synthetic\n"


def proceedings(*rows):
    return pilot.parse_proceedings("\n".join(rows) + "\n")


def words(count):
    return " ".join(["fixture"] * count)


def test_scan_is_exact_allowlist_and_never_admits_v7_test_quarter():
    included = pilot.SESSIONS[0]
    archive = source_archive([
        (f"txt/en/{included}", "fixture"),
        (f"txt/pt/{included}", "alvo"),
        (f"txt/fr/{included}.late", "wrong suffix"),
        (f"txt/fr/../fr/{included}", "unsafe alias"),
        ("txt/en/ep-00-11-09.txt", "held-out"),
        ("txt/en/ep-00-09-30.txt", "not sampled"),
    ])
    sample = pilot.scan_source(io.BytesIO(archive), (included, "ep-00-11-09.txt"))
    assert sample == {("en", included): b"fixture", ("pt", included): b"alvo"}
    assert pilot.train_session("ep-00-09-30.txt")
    assert not pilot.train_session("ep-00-10-01.txt")
    assert not pilot.train_session("ep-00-12-31-001.txt")
    assert pilot.train_session("ep-01-01-01.txt")
    assert not pilot.train_session("ep-04-02-30.txt")
    assert all(map(pilot.train_session, pilot.SESSIONS))


@pytest.mark.parametrize("duplicate", [False, True])
def test_scan_rejects_unsafe_selected_members(duplicate):
    selected = f"txt/en/{pilot.SESSIONS[0]}"
    members = [(selected, "one"), (selected, "two")] if duplicate else [(selected, None)]
    reason = "invalid selected source member" if duplicate else "unsupported source archive member type"
    with pytest.raises(pilot.PilotError, match=reason):
        pilot.scan_source(io.BytesIO(source_archive(members)))


@pytest.mark.parametrize("member_type", [
    tarfile.XHDTYPE, tarfile.XGLTYPE, tarfile.GNUTYPE_LONGNAME, tarfile.GNUTYPE_LONGLINK, tarfile.GNUTYPE_SPARSE,
])
def test_scan_rejects_extension_header_before_attempting_declared_metadata_read(member_type):
    info = tarfile.TarInfo("metadata")
    info.type, info.size = member_type, 2**30
    header_only = gzip.compress(info.tobuf(format=tarfile.GNU_FORMAT))
    with pytest.raises(pilot.PilotError, match="unsupported source archive member type"):
        pilot.scan_source(io.BytesIO(header_only))


def test_scan_has_expanded_budget_and_checks_gzip_trailer(monkeypatch):
    archive = source_archive([(f"txt/en/{pilot.SESSIONS[0]}", "fixture")])
    corrupted = archive[:-8] + bytes([archive[-8] ^ 1]) + archive[-7:]
    with pytest.raises(gzip.BadGzipFile, match="CRC"):
        pilot.scan_source(io.BytesIO(corrupted))
    monkeypatch.setattr(pilot, "MAX_EXPANDED_BYTES", 512)
    with pytest.raises(pilot.PilotError, match="expanded scan budget"):
        pilot.scan_source(io.BytesIO(archive))


def test_verified_rows_break_at_one_sided_holes_and_at_chapter_and_document_boundaries():
    chapter = '<CHAPTER ID="01">'
    speaker1, speaker2 = '<SPEAKER ID="01" NAME="Alice">', '<SPEAKER ID="02">'
    raw_en = proceedings(chapter, speaker1, words(1100), words(2), words(1500), speaker2, words(1500),
                         "<CHAPTER ID=2>", speaker1, words(600))
    raw_target = proceedings(chapter, speaker1, "un", "deux", speaker2, "trois", "<CHAPTER ID=2>", speaker1, "quatre")
    aligned_target = proceedings(chapter, speaker1, "un", "", "deux", speaker2, "trois",
                                 "<CHAPTER ID=2>", speaker1, "quatre")
    counts = pilot.PairCounts()
    counts.consume(raw_en, raw_target, raw_en, aligned_target)
    next_en = proceedings(chapter, speaker1, words(800))
    next_target = proceedings(chapter, speaker1, "alvo")
    counts.consume(next_en, next_target, next_en, next_target)
    report = counts.report()
    assert report["verified_aligned_turns"] == 4
    assert report["bilingual_alignment_rows"] == 5
    assert report["unaligned_rows"] == 1
    assert report["aligned_english_words"] == 5500
    assert report["speaker_contiguous_lengths"] == {
        "runs": 5, "max_english_words": 1500, "at_least_1000_english_words": 3, "at_least_3000_english_words": 0,
    }
    assert report["chapter_contiguous_lengths"] == {
        "runs": 4, "max_english_words": 3000, "at_least_1000_english_words": 2, "at_least_3000_english_words": 1,
    }


def test_matching_tags_do_not_rescue_dropped_output_or_bridge_target_only_turn():
    c, a, b, gap = "<CHAPTER ID=1>", "<SPEAKER ID=1>", "<SPEAKER ID=3>", "<SPEAKER ID=2>"
    end = "<SPEAKER ID=4>"
    en = proceedings(c, a, "<P>", words(1600), b, words(1500), end, words(3000))
    target = proceedings(c, a, "<P>", "eins", gap, "nur", b, "drei", end, "dropped part", "vier")
    aligned_target = proceedings(c, a, "<P>", "eins", b, "drei", end, "vier")
    counts = pilot.PairCounts()
    counts.consume(en, target, en, aligned_target)
    report = counts.report()
    assert report["rejected_english_turns"] == 1
    assert report["chapter_contiguous_lengths"] == {
        "runs": 2, "max_english_words": 1600, "at_least_1000_english_words": 2, "at_least_3000_english_words": 0,
    }


def test_output_reordering_and_duplicate_speaker_ids_are_not_accepted():
    c, a, b = "<CHAPTER ID=1>", "<SPEAKER ID=1>", "<SPEAKER ID=2>"
    raw = proceedings(c, a, "one", b, "two")
    reordered = proceedings(c, b, "two", a, "one")
    counts = pilot.PairCounts()
    counts.counts["sampled_documents"] = 1
    counts.consume(raw, raw, reordered, reordered)
    assert counts.report()["rejected_structure_documents"] == 1
    assert counts.report()["input_status"] == "no_valid_structure"
    with pytest.raises(pilot.PilotError, match="ambiguous speaker"):
        proceedings(c, a, "one", a, "another")


def test_empty_bilingual_output_is_unmeasured_even_when_audited():
    c, a = "<CHAPTER ID=1>", "<SPEAKER ID=1>"
    en = proceedings(c, a, "words")
    target = proceedings(c, a, "Wörter")
    output = proceedings(c, a, "words", ""), proceedings(c, a, "", "Wörter")
    counts = pilot.PairCounts()
    counts.counts["sampled_documents"] = 1
    counts.consume(en, target, *output)
    report = counts.report()
    assert report["audited_documents"] == 1
    assert report["unaligned_rows"] == 2
    assert report["input_status"] == "no_bilingual_rows"


def test_paragraph_budget_includes_headers_and_exact_limit_and_excludes_before_alignment(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "MAX_PARAGRAPH_ROWS", 2)
    en = "<CHAPTER ID=1>\n<SPEAKER ID=1>\nfirst\nsecond\n<P>\nthird\n"
    overflow = "heading\n\nthird line\n" + en
    assert pilot.within_paragraph_budget(en)
    assert not pilot.within_paragraph_budget(overflow)
    assert not pilot.within_paragraph_budget(en.replace("<P>", "<P >"))

    def split_only(_workspace, args, *, stdin=None, capture=False):
        assert args[0] == "tools/split-sentences.perl" and capture
        return stdin

    monkeypatch.setattr(pilot, "run_official", split_only)
    name = pilot.SESSIONS[0]
    rows = pilot.profile_pairs({("en", name): en.encode(), ("de", name): overflow.encode()}, tmp_path)
    assert rows["en-de"]["input_status"] == "resource_excluded"
    assert rows["en-de"]["rejected_resource_documents"] == 1
    assert rows["en-de"]["rejected_structure_documents"] == 0
    assert not (tmp_path / "txt" / "de" / name).exists()


def test_tool_time_limit_kills_entire_process_group(tmp_path, monkeypatch):
    signals = []

    class TimeoutProcess:
        pid = 123

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def communicate(self, *, input, timeout):
            assert timeout == pilot.COMMAND_TIMEOUT
            raise subprocess.TimeoutExpired("fixture", timeout)

    def start_process(_command, **kwargs):
        assert kwargs["start_new_session"]
        return TimeoutProcess()

    monkeypatch.setattr(pilot.subprocess, "Popen", start_process)
    monkeypatch.setattr(pilot.os, "killpg", lambda pid, sig: signals.append((pid, sig)), raising=False)
    monkeypatch.setattr(pilot.signal, "SIGKILL", 9, raising=False)
    with pytest.raises(pilot.PilotError, match="exceeded its time limit"):
        pilot.run_official(tmp_path, ["fixture"], capture=True)
    assert signals == [(123, 9)]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux POSIX resource limits")
def test_tool_resource_limits_are_inherited_by_descendants(tmp_path):
    grandson = (
        "import resource as r; print(*(r.getrlimit(k)[1] for k in (r.RLIMIT_AS, r.RLIMIT_FSIZE, r.RLIMIT_CPU)))"
    )
    child = f"import subprocess, sys; subprocess.run([sys.executable, '-I', '-c', {grandson!r}], check=True)"
    with (tmp_path / "limits").open("w+b") as output:
        pilot.run_limited_command(tmp_path, [sys.executable, "-I", "-c", child], None, output)
        output.seek(0)
        observed = [int(value) for value in output.read().split()]
    caps = [pilot.MAX_TOOL_ADDRESS_BYTES, pilot.MAX_TOOL_OUTPUT_BYTES, pilot.MAX_TOOL_CPU_SECONDS]
    assert all(0 < limit <= cap for limit, cap in zip(observed, caps, strict=True))


@pytest.mark.parametrize("empty_output", [False, True])
def test_profile_reports_all_four_pairs_and_never_saves_text_in_report(tmp_path, monkeypatch, empty_output):
    name = pilot.SESSIONS[0]
    en = f"<CHAPTER ID=1>\n<SPEAKER ID=1>\n{words(1000)}\n"
    target = "<CHAPTER ID=1>\n<SPEAKER ID=1>\nprivate-fixture-marker\n"
    payload = source_archive([(f"txt/{lang}/{name}", en if lang == "en" else target) for lang in ("en", "fr", "de", "pt")])
    source = tmp_path / "source.tgz"
    source.write_bytes(payload)
    monkeypatch.setattr(pilot, "SOURCE_BYTES", len(payload))
    monkeypatch.setattr(pilot.shutil, "which", lambda _: "perl")
    monkeypatch.setattr(pilot, "install_tools", lambda *_: None)
    monkeypatch.setattr(pilot, "private_workspace", lambda path: nullcontext(path))

    def offline_tool(workspace, args, *, stdin=None, capture=False):
        if capture:
            assert stdin and args[-1] in pilot.LANGUAGES
            return stdin
        for lang in ("en", args[-1]):
            output = workspace / "aligned" / f"en-{args[-1]}" / lang / name
            output.parent.mkdir(parents=True)
            output.write_bytes(b"" if empty_output else (workspace / "txt" / lang / name).read_bytes())

    monkeypatch.setattr(pilot, "run_official", offline_tool)
    report = pilot.profile(source, tmp_path / "tools.tgz", tmp_path)
    assert report["source_archive_sha256"] == hashlib.sha256(payload).hexdigest()
    assert report["sampled_source_files_by_language"] == {"en": 1, "fr": 1, "de": 1, "es": 0, "pt": 1}
    assert report["pairs"]["en-es"]["input_status"] == "no_pair_inputs"
    expected_status = "no_bilingual_rows" if empty_output else "measured"
    assert report["status"] == expected_status
    for lang in ("fr", "de", "pt"):
        pair = report["pairs"][f"en-{lang}"]
        assert pair["input_status"] == expected_status
        assert pair["audited_documents"] == 1
        assert pair["documents_with_bilingual_rows"] == int(not empty_output)
        assert pair["speaker_contiguous_lengths"]["at_least_1000_english_words"] == int(not empty_output)
    assert "private-fixture-marker" not in json.dumps(report)
