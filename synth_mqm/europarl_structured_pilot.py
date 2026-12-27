"""Aggregate-only pilot using dated Europarl v7 files and the official aligner."""

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
from collections import Counter
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import date
from pathlib import Path

BASE = "https://www.statmt.org/europarl/v7/"
TARGETS = ("de", "fr", "es", "pt")
LANGUAGES = ("en", *TARGETS)
SOURCE_BYTES = 1_570_461_714
TOOLS_BYTES = 8755
TOOLS_SHA256 = "e49cd9fd2c86a599c2c24a6567c23d2ad04eca7e112f9c4a60bf86f6f1d4015f"
MIB = 1024**2
MAX_MEMBER_BYTES = 2 * MIB
MAX_SAMPLE_BYTES = 32 * MIB
MAX_TAR_MEMBERS = 300_000
MAX_EXPANDED_BYTES = 12 * 1024**3
MAX_PARAGRAPH_ROWS = 128
MAX_TOOL_OUTPUT_BYTES = 4 * MAX_MEMBER_BYTES
MAX_TOOL_ADDRESS_BYTES = 384 * MIB
MAX_TOOL_CPU_SECONDS = 120
COMMAND_TIMEOUT = 180
SESSIONS = (
    "ep-97-01-30.txt", "ep-97-12-17.txt", "ep-98-04-01.txt", "ep-01-06-14.txt",
    "ep-03-06-05.txt", "ep-03-09-04.txt", "ep-05-06-07.txt", "ep-05-07-05.txt",
    "ep-05-11-17.txt", "ep-06-03-14.txt", "ep-07-06-27-003.txt", "ep-08-05-19-022.txt",
    "ep-09-10-20-015.txt", "ep-11-03-09-010-03.txt",
)
HELD_OUT_START = date(2000, 10, 1)
HELD_OUT_END = date(2001, 1, 1)
CHAPTER = re.compile(r'^<CHAPTER ID=(?:"([0-9]+)"|([0-9]+))\s*>$', re.ASCII)
SPEAKER = re.compile(r'^<SPEAKER ID=(?:"([0-9]+)"|([0-9]+))(?:\s[^<>]*)?>$', re.ASCII)
WORD = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")
THRESHOLDS = (1000, 3000)
ALIGNER = "sentence-align-corpus.perl"
UPSTREAM_SPLITTER = b'my $preprocessor = "$Bin/tools/split-sentences.perl -q";\n'
INTERPRETED_SPLITTER = b'my $preprocessor = "perl -w -- $Bin/tools/split-sentences.perl -q";\n'
TOOLKIT_RUNTIME_ADAPTATION = "perl-interpreted-splitter-v1"
TOOL_FILES = (
    ALIGNER,
    "tools/split-sentences.perl",
    *(f"tools/nonbreaking_prefixes/nonbreaking_prefix.{lang}" for lang in LANGUAGES),
)
STATUS_ORDER = ("measured", "no_bilingual_rows", "resource_excluded", "no_valid_structure", "no_pair_inputs")
LIMITED_EXEC = """
import os
import resource
import sys

for kind, requested in zip((resource.RLIMIT_AS, resource.RLIMIT_FSIZE, resource.RLIMIT_CPU), sys.argv[1:4]):
    limit = int(requested)
    hard = resource.getrlimit(kind)[1]
    if hard != resource.RLIM_INFINITY:
        limit = min(limit, hard)
    resource.setrlimit(kind, (limit, limit))
os.execvp(sys.argv[4], sys.argv[4:])
"""


class PilotError(Exception):
    """Invalid input or unavailable pilot prerequisites."""


def train_session(name):
    match = re.fullmatch(r"ep-([0-9]{2})-([0-9]{2})-([0-9]{2})(?:-[0-9]+)*\.txt", name)
    if not match:
        return False
    year, month, day = map(int, match.groups())
    try:
        sitting = date(year + (1900 if year >= 96 else 2000), month, day)
    except ValueError:
        return False
    return date(1996, 4, 1) <= sitting < date(2011, 12, 1) and not HELD_OUT_START <= sitting < HELD_OUT_END


class DigestReader:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()
        self.count = 0

    def read(self, size):
        block = self.stream.read(size)
        self.digest.update(block)
        self.count += len(block)
        return block


class BoundedReader:
    def __init__(self, stream):
        self.stream = stream
        self.remaining = MAX_EXPANDED_BYTES

    def read(self, size):
        block = self.stream.read(min(size, self.remaining + 1))
        self.remaining -= len(block)
        if self.remaining < 0:
            raise PilotError("source archive exceeded expanded scan budget")
        return block


class SourceTarInfo(tarfile.TarInfo):
    def _proc_member(self, archive):
        # This hook runs after the fixed header and before tarfile reads extension bodies.
        if self.type not in (tarfile.REGTYPE, tarfile.AREGTYPE, tarfile.DIRTYPE):
            raise PilotError("unsupported source archive member type")
        return super()._proc_member(archive)


def scan_source(stream, sessions=SESSIONS):
    """Read only the allowlisted file members; never extract archived paths."""
    expected = {f"txt/{lang}/{name}": (lang, name) for lang in LANGUAGES for name in sessions if train_session(name)}
    seen, sample = set(), {}
    retained = 0
    with gzip.GzipFile(fileobj=stream) as expanded:
        bounded = BoundedReader(expanded)
        with tarfile.open(mode="r|", fileobj=bounded, bufsize=128 * 1024, tarinfo=SourceTarInfo) as archive:
            for ordinal, member in enumerate(archive, 1):
                archive.members.clear()
                if ordinal > MAX_TAR_MEMBERS:
                    raise PilotError("source archive exceeded member count budget")
                if (key := expected.get(member.name)) is None:
                    continue
                if key in seen or not member.isfile() or member.issparse() or not 0 < member.size <= MAX_MEMBER_BYTES:
                    raise PilotError("duplicate, oversized, or invalid selected source member")
                seen.add(key)
                retained += member.size
                if retained > MAX_SAMPLE_BYTES:
                    raise PilotError("selected source bytes exceeded sample budget")
                sample[key] = archive.extractfile(member).read()
        while bounded.read(128 * 1024):
            pass  # Drain through the gzip trailer for CRC verification.
    return sample


def install_tools(input_path, workspace):
    with input_path.open("rb") as stream:
        payload = stream.read(TOOLS_BYTES + 1)
    if len(payload) != TOOLS_BYTES or hashlib.sha256(payload).hexdigest() != TOOLS_SHA256:
        raise PilotError("tools archive does not match the official pinned digest")
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        for name in TOOL_FILES:
            member = archive.getmember(name)
            if not member.isfile() or member.issparse():
                raise PilotError("invalid official tool member")
            contents = archive.extractfile(member).read()
            if name == ALIGNER:
                # Preserve noexec: the pinned upstream aligner otherwise starts the splitter by its shebang.
                lines = contents.splitlines(keepends=True)
                if lines.count(UPSTREAM_SPLITTER) != 1:
                    raise PilotError("unexpected official aligner splitter invocation")
                lines[lines.index(UPSTREAM_SPLITTER)] = INTERPRETED_SPLITTER
                contents = b"".join(lines)
            out = workspace / name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(contents)
            out.chmod(0o600)


@dataclass
class Proceedings:
    turns: dict


def parse_proceedings(text):
    """Read the source or official aligner output in physical LF row order."""
    chapters = set()
    turns, chapter, turn = {}, None, None
    for physical_line in text.split("\n"):
        line = physical_line.strip()
        if line.startswith(("<CHAPTER", "<SPEAKER", "<P>")) and not physical_line.startswith("<"):
            raise PilotError("indented structural tag")
        if match := CHAPTER.fullmatch(line):
            chapter = int(match.group(1) or match.group(2))
            if chapter in chapters:
                raise PilotError("ambiguous chapter IDs")
            chapters.add(chapter)
            turn = None
        elif match := SPEAKER.fullmatch(line):
            if chapter is None:
                raise PilotError("speaker outside chapter")
            turn = (chapter, int(match.group(1) or match.group(2)))
            if turn in turns:
                raise PilotError("ambiguous speaker IDs")
            turns[turn] = []
        elif line.startswith(("<CHAPTER", "<SPEAKER")):
            raise PilotError("unrecognized structural tag")
        elif turn is not None:
            turns[turn].append(line)
    if text.endswith("\n") and turn is not None and turns[turn][-1] == "":
        turns[turn].pop()  # The terminal split sentinel is not a physical row.
    return Proceedings(turns)


def visible_tokens(lines):
    tokens = []
    for line in lines:
        if line == "<P>":
            continue
        if line.startswith("<"):
            return None
        tokens.extend(line.split())
    return tokens


def within_paragraph_budget(text):
    """Cap each alignment matrix at (MAX_PARAGRAPH_ROWS + 1)**2 cells."""
    count = 0
    for line in text.removesuffix("\n").split("\n"):
        if line.startswith("<P>") or CHAPTER.fullmatch(line) or SPEAKER.fullmatch(line):
            count = 0
        else:
            count += 1
            if count > MAX_PARAGRAPH_ROWS:
                return False
    return True


def aligned_rows(raw_en, raw_target, aligned_en, aligned_target):
    """Require exhaustive monotone coverage of both official preprocessed turns."""
    if aligned_en is None or aligned_target is None or len(aligned_en) != len(aligned_target):
        return None
    for raw, aligned in ((raw_en, aligned_en), (raw_target, aligned_target)):
        original = visible_tokens(raw)
        if not original or original != visible_tokens(aligned):
            return None
    spans = []
    for left, right in zip(aligned_en, aligned_target, strict=True):
        if left == right == "<P>":
            continue
        if left == "<P>" or right == "<P>":
            return None
        spans.append(len(WORD.findall(left)) if left and right else None)
    return spans


class Lengths:
    def __init__(self):
        self.count = self.max_words = 0
        self.at_least = Counter()

    def add(self, words):
        if words:
            self.count += 1
            self.max_words = max(self.max_words, words)
            for threshold in THRESHOLDS:
                self.at_least[threshold] += words >= threshold

    def report(self):
        return {
            "runs": self.count,
            "max_english_words": self.max_words,
            **{f"at_least_{n}_english_words": self.at_least[n] for n in THRESHOLDS},
        }


class PairCounts:
    def __init__(self):
        self.speaker = Lengths()
        self.chapter = Lengths()
        self.counts = Counter(dict.fromkeys((
            "sampled_documents", "missing_english_documents", "missing_target_documents",
            "rejected_structure_documents", "rejected_resource_documents", "audited_documents",
            "documents_with_bilingual_rows",
            "audited_english_turns", "audited_target_turns",
            "rejected_english_turns", "verified_aligned_turns", "turns_with_bilingual_rows",
            "bilingual_alignment_rows", "unaligned_rows", "aligned_english_words",
        ), 0))

    def consume(self, raw_en, raw_target, aligned_en, aligned_target):
        en, target = raw_en.turns, raw_target.turns
        left, right = aligned_en.turns, aligned_target.turns
        # The complete output order must be monotone with respect to each input.
        if list(left) != list(right) or any(list(out) != [key for key in raw if key in out]
                                            for raw, out in ((en, left), (target, right))):
            self.counts["rejected_structure_documents"] += 1
            return
        self.counts["audited_documents"] += 1
        self.counts["audited_english_turns"] += len(en)
        self.counts["audited_target_turns"] += len(target)
        start_rows = self.counts["bilingual_alignment_rows"]
        target_pos = {key: i for i, key in enumerate(target)}
        prior, chapter_words = None, 0
        for key, lines in en.items():
            spans = aligned_rows(lines, target[key], left.get(key), right.get(key)) if key in target else None
            if not spans:
                self.counts["rejected_english_turns"] += 1
                self.chapter.add(chapter_words)
                prior, chapter_words = None, 0
                continue
            if prior is None or prior[0] != key[0] or target_pos[key] != target_pos[prior] + 1:
                self.chapter.add(chapter_words)
                chapter_words = 0
            prior = key
            self.counts["verified_aligned_turns"] += 1
            self.counts["turns_with_bilingual_rows"] += any(words is not None for words in spans)
            speaker_words = 0
            for words in spans:
                if words is None:
                    self.counts["unaligned_rows"] += 1
                    self.chapter.add(chapter_words)
                    self.speaker.add(speaker_words)
                    chapter_words = speaker_words = 0
                else:
                    self.counts["bilingual_alignment_rows"] += 1
                    self.counts["aligned_english_words"] += words
                    chapter_words += words
                    speaker_words += words
            self.speaker.add(speaker_words)
        self.chapter.add(chapter_words)
        self.counts["documents_with_bilingual_rows"] += self.counts["bilingual_alignment_rows"] > start_rows

    def report(self):
        if self.counts["bilingual_alignment_rows"]:
            status = "measured"
        elif self.counts["audited_documents"]:
            status = "no_bilingual_rows"
        elif self.counts["rejected_resource_documents"]:
            status = "resource_excluded"
        else:
            status = "no_valid_structure" if self.counts["sampled_documents"] else "no_pair_inputs"
        return {
            "input_status": status,
            **self.counts,
            "speaker_contiguous_lengths": self.speaker.report(),
            "chapter_contiguous_lengths": self.chapter.report(),
        }


def checked_text(payload):
    if len(payload) > MAX_TOOL_OUTPUT_BYTES or (payload and not payload.endswith(b"\n")):
        raise PilotError("oversized or unterminated proceedings output")
    return payload.decode("utf-8")


def run_limited_command(workspace, args, stdin, output):
    command = [
        sys.executable, "-I", "-B", "-c", LIMITED_EXEC,
        str(MAX_TOOL_ADDRESS_BYTES), str(MAX_TOOL_OUTPUT_BYTES), str(MAX_TOOL_CPU_SECONDS), *args,
    ]
    try:
        with subprocess.Popen(
            command, cwd=workspace, start_new_session=True,
            stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
            stdout=output, stderr=subprocess.DEVNULL,
            env={"PATH": os.environ.get("PATH", os.defpath), "LC_ALL": "C", "PERL_HASH_SEED": "0", "PERL_PERTURB_KEYS": "0"},
        ) as process:
            try:
                process.communicate(input=stdin, timeout=COMMAND_TIMEOUT)
                if process.returncode:
                    raise PilotError("official Perl toolkit failed or exceeded a resource limit")
            finally:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
    except (OSError, subprocess.SubprocessError):
        raise PilotError("official Perl toolkit failed or exceeded its time limit") from None


def run_official(workspace, args, *, stdin=None, capture=False):
    if not capture:
        run_limited_command(workspace, ["perl", *args], stdin, subprocess.DEVNULL)
        return None
    path = workspace / ".splitter-stdout"
    output = path.open("x+b")
    try:
        with output:
            run_limited_command(workspace, ["perl", *args], stdin, output)
            output.seek(0)
            return output.read(MAX_TOOL_OUTPUT_BYTES + 1)
    finally:
        path.unlink()


@contextmanager
def private_workspace(workspace):
    workspace = workspace.resolve()
    if os.name != "posix" or os.geteuid() == 0 or not re.fullmatch(r"/[a-zA-Z0-9_/.-]+", str(workspace)):
        raise PilotError("run as a non-root POSIX user with a shell-safe absolute workspace path")
    if (parent := workspace.parent.stat()).st_uid != os.geteuid() or stat.S_IMODE(parent.st_mode) & 0o077:
        raise PilotError("workspace parent must be private and owned by the invoking user")
    workspace.mkdir(mode=0o700)
    try:
        yield workspace
    finally:
        shutil.rmtree(workspace)


def profile_pairs(sample, workspace):
    prepared, over_budget = {}, set()
    for lang in LANGUAGES:
        (workspace / "txt" / lang).mkdir(parents=True)
    for (lang, name), payload in sorted(sample.items()):
        try:
            checked_text(payload)
        except (PilotError, UnicodeError):
            continue
        split = run_official(workspace, ["tools/split-sentences.perl", "-q", "-l", lang], stdin=payload, capture=True)
        try:
            text = checked_text(split)
            if not within_paragraph_budget(text):
                over_budget.add((lang, name))
                continue
            parsed = parse_proceedings(text)
        except (PilotError, UnicodeError):
            continue
        if parsed.turns:
            prepared[lang, name] = parsed
            (workspace / "txt" / lang / name).write_bytes(payload)
    pairs = {}
    for target in TARGETS:
        counts = PairCounts()
        shared = [name for name in SESSIONS if ("en", name) in sample and (target, name) in sample]
        counts.counts["sampled_documents"] = len(shared)
        counts.counts["missing_english_documents"] = sum(("en", name) not in sample for name in SESSIONS)
        counts.counts["missing_target_documents"] = sum((target, name) not in sample for name in SESSIONS)
        eligible = []
        for name in shared:
            en_key, target_key = ("en", name), (target, name)
            if en_key in over_budget or target_key in over_budget:
                counts.counts["rejected_resource_documents"] += 1
            elif en_key not in prepared or target_key not in prepared:
                counts.counts["rejected_structure_documents"] += 1
            else:
                eligible.append(name)
        if eligible:
            run_official(workspace, [ALIGNER, "en", target])
        for name in eligible:
            aligned = []
            for lang in ("en", target):
                with (workspace / "aligned" / f"en-{target}" / lang / name).open("rb") as output:
                    payload = output.read(MAX_TOOL_OUTPUT_BYTES + 1)
                try:
                    aligned.append(parse_proceedings(checked_text(payload)))
                except (PilotError, UnicodeError):
                    counts.counts["rejected_structure_documents"] += 1
                    break
            else:
                counts.consume(prepared["en", name], prepared[target, name], *aligned)
        pairs[f"en-{target}"] = counts.report()
    return pairs


def profile(source, tools, work_dir):
    if shutil.which("perl") is None:
        raise PilotError("the official toolkit requires Perl")
    if source.stat().st_size != SOURCE_BYTES:
        raise PilotError("source archive is not the expected official byte size")
    with private_workspace(work_dir) as workspace, source.open("rb") as stream:
        install_tools(tools, workspace)
        reader = DigestReader(stream)
        sample = scan_source(reader)
        if reader.count != SOURCE_BYTES:
            raise PilotError("source archive size changed during scan")
        pairs = profile_pairs(sample, workspace)
        statuses = {p["input_status"] for p in pairs.values()}
        return {
            "source": "europarl-v7-official-toolkit",
            "status": next(status for status in STATUS_ORDER if status in statuses),
            "source_archive_url": BASE + "europarl.tgz",
            "source_archive_bytes": reader.count,
            "source_archive_sha256": reader.digest.hexdigest(),
            "tools_archive_url": BASE + "tools.tgz",
            "tools_archive_sha256": TOOLS_SHA256,
            "tools_runtime_adjustment": TOOLKIT_RUNTIME_ADAPTATION,
            "split": {
                "included": "fixed official v7 train-eligible sitting-file sample",
                "held_out_dates": ["2000-10-01", "2000-12-31"],
                "out_of_scope": "all v7 files outside the fixed sample; Europarl-ST and other releases",
            },
            "requested_session_files": len(SESSIONS),
            "sampled_unique_session_files": len({name for _, name in sample}),
            "sampled_source_files_by_language": {lang: sum(key[0] == lang for key in sample) for lang in LANGUAGES},
            "sampled_source_bytes": sum(map(len, sample.values())),
            "pairs": pairs,
        }


def smoke_test(tools, work_dir):
    """Exercise the pinned toolkit and actual guarded launcher without corpus input."""
    header = "<CHAPTER ID=1>\n<SPEAKER ID=1>\n<P>\n"
    bodies = {
        "en": "First fixture. Second fixture.\n",
        "de": "Erstes Beispiel. Zweites Beispiel.\n",
        "fr": "Premier exemple. Deuxième exemple.\n",
        "es": "Primer ejemplo. Segundo ejemplo.\n",
        "pt": "Primeiro exemplo. Segundo exemplo.\n",
    }
    sample = {(lang, SESSIONS[0]): (header + body).encode() for lang, body in bodies.items()}
    with private_workspace(work_dir) as workspace:
        install_tools(tools, workspace)
        pairs = profile_pairs(sample, workspace)
    for counts in pairs.values():
        if (counts["input_status"], counts["documents_with_bilingual_rows"], counts["bilingual_alignment_rows"],
                counts["aligned_english_words"]) != ("measured", 1, 2, 4):
            raise PilotError("unexpected synthetic official toolkit smoke result")
    return {
        "status": "synthetic_smoke_passed",
        "tools_archive_sha256": TOOLS_SHA256,
        "tools_runtime_adjustment": TOOLKIT_RUNTIME_ADAPTATION,
        "pairs": {pair: {"bilingual_alignment_rows": 2, "aligned_english_words": 4} for pair in pairs},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source-tar", type=Path)
    mode.add_argument("--smoke-test", action="store_true", help="run synthetic English and all four target sides")
    parser.add_argument("--tools-tar", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True, help="nonexistent child of a private directory")
    args = parser.parse_args()
    try:
        report = smoke_test(args.tools_tar, args.work_dir) if args.smoke_test else profile(args.source_tar, args.tools_tar, args.work_dir)
    except PilotError as exc:
        parser.exit(1, f"Europarl v7 pilot blocked: {exc}\n")
    except (OSError, tarfile.TarError, EOFError, ValueError):
        parser.exit(1, "Europarl v7 pilot blocked: unreadable archive, workspace or official output\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
