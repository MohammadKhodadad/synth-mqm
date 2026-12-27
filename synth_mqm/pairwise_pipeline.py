"""Acquire pinned Hugging Face data files; profile or assemble verified local bytes offline."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, build_opener
from uuid import uuid4

KINDS = {"multi_eurlex", "par3", "dochplt", "un_pc", "scielo", "opus100", "wmt24pp"}
PROFILE_DEFAULTS = {
    "rows_per_file": 2000,
    "parquet_row_groups": 8,
    "parquet_batch_size": 16,
    "json_line_bytes": 8388608,
    "par3_human_versions_per_row": 3,
    "long_english_words": 200,
    "wmt_min_group_segments": 3,
}
CHUNK = 1024 * 1024


@dataclass(frozen=True)
class RawFile:
    kind: str
    repo: str
    revision: str
    path: str
    size: int
    digest: str
    languages: tuple[str, ...]

    @property
    def url(self):
        return f"https://huggingface.co/datasets/{self.repo}/resolve/{self.revision}/{quote(self.path)}"

    @property
    def config_name(self):
        if self.kind == "wmt24pp":
            return self.path.removeprefix("en-").removesuffix(".jsonl")
        if self.kind == "multi_eurlex":
            return "all_languages"
        if self.kind == "par3":
            return "default"
        return self.path.split("/")[0]

    @property
    def split(self):
        if self.kind == "multi_eurlex":
            return "archive"
        if self.kind == "wmt24pp":
            return "train"  # Hub publication split, never training-eligible here.
        return self.path.rsplit("/", 1)[-1].split("-")[0]

    @property
    def holdout(self):
        return self.kind == "wmt24pp" or self.split in {"test", "validation"}

    def local(self, root):
        return root / "raw" / self.repo / self.revision / self.path

    def metadata(self):
        return {
            "source": self.kind, "repo": self.repo, "revision": self.revision,
            "path": self.path, "bytes": self.size, "config": self.config_name, "split": self.split,
            "holdout": None if self.kind == "multi_eurlex" else self.holdout,
            "expected_digest": self.digest, "digest_type": "sha256" if len(self.digest) == 64 else "git_blob_sha1",
        }


def load_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    if config["stage"] != "acquire":
        raise ValueError("config stage must be acquire; use --profile or --clean-merge explicitly")
    profile = config.get("profile", {})
    if profile.keys() - PROFILE_DEFAULTS.keys():
        raise ValueError("unknown profile limit")
    limits = PROFILE_DEFAULTS | profile
    if any(type(value) is not int or value < 1 for value in limits.values()):
        raise ValueError("profile limits must be positive integers")
    files = []
    seen = set()
    for source in config["sources"]:
        kind, repo, revision = (source[key] for key in ("kind", "repo", "revision"))
        if (
            kind not in KINDS or not re.fullmatch(r"[\w-]+/[\w.-]+", repo, re.ASCII)
            or repo.split("/")[1] in {".", ".."} or not re.fullmatch(r"[a-f0-9]{40}", revision)
        ):
            raise ValueError("expected a supported source with a Hugging Face repo and an immutable commit")
        languages = tuple(source.get("languages", []))
        if any(not re.fullmatch("[a-z]{2}", lang) for lang in languages) or len(languages) != len(set(languages)):
            raise ValueError(f"invalid languages for {repo}")
        if kind in {"par3", "multi_eurlex"} and len(languages) < 2:
            raise ValueError(f"explicit language list required for {repo}")
        for name, size, digest in source["files"]:
            parts = name.split("/")
            if (
                any(not re.fullmatch(r"[\w.-]+", part, re.ASCII) or part in {".", ".."} for part in parts)
                or type(size) is not int or size < 1 or not re.fullmatch(r"[a-f0-9]{40}(?:[a-f0-9]{24})?", digest)
            ):
                raise ValueError(f"invalid pinned file in {repo}")
            file = RawFile(kind, repo, revision, name, size, digest, languages)
            expected = {"multi_eurlex": ".tar.gz", "wmt24pp": ".jsonl"}.get(kind, ".parquet")
            if not name.endswith(expected) or (repo, revision, name) in seen:
                raise ValueError(f"unsupported or duplicate file: {name}")
            if kind == "wmt24pp" and not re.fullmatch(r"en-[a-z]{2}_[A-Z]{2}\.jsonl", name):
                raise ValueError("WMT requires an explicit English-source locale filename")
            if expected == ".parquet":
                if not re.fullmatch(r"[^/]+/(?:train|test)-\d{5}-of-\d{5}\.parquet", name):
                    raise ValueError(f"parquet selector must be an exact train/test shard: {name}")
                if kind not in {"par3", "dochplt"} and not re.fullmatch(r"[a-z]{2}(?:-[a-z]{2}){1,2}", parts[0]):
                    raise ValueError(f"missing language pair/triple: {name}")
                if kind == "dochplt" and parts[0] != "en-ja":
                    raise ValueError("this DocHPLT adapter only supports en-ja")
            seen.add((repo, revision, name))
            files.append(file)
    if not files:
        raise ValueError("no pinned source files")
    return config, limits, files


def checked_copy(file, source, target=None):
    sha = hashlib.sha256()
    git = None
    if len(file.digest) == 40:
        git = hashlib.sha1(f"blob {file.size}\0".encode("ascii"), usedforsecurity=False)
    size = 0
    while block := source.read(CHUNK):
        size += len(block)
        if size > file.size:
            raise ValueError(f"file larger than pinned size: {file.path}")
        sha.update(block)
        if git is not None:
            git.update(block)
        if target is not None:
            target.write(block)
    if size != file.size or (git or sha).hexdigest() != file.digest:
        raise ValueError(f"pinned size/digest mismatch: {file.path}")
    return sha.hexdigest()


def verify(file, path):
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError(f"not a regular raw file: {path}")
    if not path.exists():
        return "missing", None
    if path.stat().st_size != file.size:
        return "invalid", None
    with path.open("rb") as source:
        try:
            return "verified", checked_copy(file, source)
        except ValueError:
            return "invalid", None


class HttpsRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise ValueError("refusing a non-HTTPS download redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(file, path, opener):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.{uuid4().hex}.part")
    try:
        with opener.open(file.url, timeout=120) as response, pending.open("xb") as dest:
            sha = checked_copy(file, response, dest)
            dest.flush()
            os.fsync(dest.fileno())
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    return sha


def acquire(files, root):
    checked = [(file, *verify(file, file.local(root))) for file in files]
    needed = sum(file.size for file, state, _ in checked if state != "verified")
    root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(root).free
    print(f"Disk preflight: {needed:,} new bytes; {free:,} bytes free", flush=True)
    if free < needed:
        raise ValueError("insufficient free disk space for pending pinned downloads")
    opener = build_opener(HttpsRedirect())
    for file, state, sha in checked:
        if state != "verified":
            print(f"Downloading {file.repo}/{file.path} ({file.size:,} bytes)", flush=True)
            sha = fetch(file, file.local(root), opener)
        print(f"{'Verified existing' if state == 'verified' else 'Verified download'} {file.repo}/{file.path} sha256={sha}", flush=True)


def write_report(root, report):
    output = root / "profile.json"
    pending = output.with_name(f".{output.name}.{uuid4().hex}.part")
    try:
        with pending.open("x", encoding="utf-8", newline="\n") as dest:
            json.dump(report, dest, indent=2, ensure_ascii=False)
            dest.write("\n")
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out-dir", type=Path, help="override the config's local output directory")
    parser.add_argument("--model-dir", type=Path, help="override the directory of pinned local MiniLM assets for --clean-merge")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--plan", action="store_true", help="show pinned selections without downloads or writes")
    modes.add_argument("--profile", action="store_true", help="offline profile of verified local files")
    modes.add_argument("--clean-merge", action="store_true", help="offline internal assembly of verified training data")
    args = parser.parse_args(argv)
    try:
        if args.model_dir is not None and not args.clean_merge:
            raise ValueError("--model-dir requires --clean-merge")
        config, limits, files = load_config(args.config)
        root = args.out_dir or Path(config["out_dir"])
        if args.plan:
            print(json.dumps({
                "files": [file.metadata() for file in files], "total_bytes": sum(file.size for file in files),
                "profile": limits, "excluded": config.get("excluded", {}),
            }, indent=2))
        elif args.profile:
            from .pairwise_profile import profile

            report = profile(files, root, limits)
            report["excluded"] = config.get("excluded", {})
            root.mkdir(parents=True, exist_ok=True)
            print(write_report(root, report))
            if report["verified_files"] != len(files):
                print("Profile is partial: some files were missing or failed pinned integrity checks.", file=sys.stderr)
                return 1
        elif args.clean_merge:
            from .pairwise_assemble import assemble, assembly_limits

            print(assemble(files, root, assembly_limits(config, limits), config.get("excluded", {}), model_dir=args.model_dir))
        else:
            acquire(files, root)
    except (ImportError, OSError, ValueError, KeyError, TypeError) as exc:
        print(f"pairwise: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
