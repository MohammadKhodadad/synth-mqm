"""Pinned local RTT assets. No model index refresh or runtime package installation."""

import hashlib
import json
import shutil
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile

import requests

# Official argosopentech/argospm-index index.json, served by argos-net.com/v1.
# Keep versions and SHA-256s together: changing either can change generated text.
PACKS = {
    "bn_en": ("1_9", "1fdc080e676a930bae436b82bf856077191b1497c086d3d3d15cf63a7ad476fe"),
    "en_bn": ("1_9", "2b70f590df0170315323442816391552519b6f0d3aa6c2d1184b562a682465a7"),
    "de_en": ("1_3", "becc2b0011f8249fcb89be9ecb75ba0d876b1fab93c28ee6ff0420936897d637"),
    "en_de": ("1_3", "6cd847f0c06c9c66013e6b0932e07fd54a6d90894659c02bf6c5247b72fb25b1"),
    "es_en": ("1_9", "c54df2b62fceaf54a3ce5d97db6bf56efd7940063329f6778f4212d2acb370d4"),
    "en_es": ("1_0", "d698d0ef87ad70d5d184b7fa6965905bf4368f09a2bb9ffb165a79bac96af0c4"),
    "fr_en": ("1_9", "3b3052fee6bb1e8e8e632a26a723eb2a2c7710dfe73ba61ffd9b83e85d4f14c1"),
    "en_fr": ("1_9", "3a65ed83364f4e7b06e30f9dd823db1934899ed3ce839e63f46dc7b09dc797b4"),
    "hi_en": ("1_1", "f99eadf297073c0f5a320df5d634ebb73e9ab0b819404edf7bd0a0daf6b1ce43"),
    "en_hi": ("1_1", "60470a003a9c7339db8c060ed8eafc7cf999ba90dfa5dceebd8d0a4f75f1d3f0"),
    "id_en": ("1_9", "b494f6109dd7ceae32cb44cc721a14039abce938dc773a70087e73301ef4fed4"),
    "en_id": ("1_9", "fe5773201222806cfc802a094c5758ada6c25e10dbdd306d0c46bf200aac25fd"),
    "ja_en": ("1_1", "623e3477959a815eb0a5ef53e09079ae8f1f9d3bbcd230473baf28c03fb83335"),
    "en_ja": ("1_1", "16300cc4eaa85320520cabcf433b63d01be40ef6966251de72043a083408f716"),
    "pt_en": ("1_9", "ae76df6f650895c16f2b582065014fab496755ca846ecb19fae81d51f332a38e"),
    "en_pt": ("1_9", "0c5350a2fa5b923de1346edc0d42e08e38bab2e33cede3a0b9a48eb4281ad8a9"),
    "ru_en": ("1_9", "e9ba8bf722d10a4a4c39f74289d5938fd47eac08dbe4ed0afd22d89445a5c3ac"),
    "en_ru": ("1_9", "591d743ae103752b88ffc38785c50421320f4eff93c8967e0d3d2e14d4e27811"),
    "sw_en": ("1_11", "2db0e60b4af88a60a540469190c2fd549d9d007389e93259f74c27817c3b5448"),
    "en_sw": ("1_11", "994bf9e19f00dd1566ad59e95879a7ea24de19f7b4fc89ab0dcce860580353f2"),
    "zh_en": ("1_9", "62e7af5a3a48b530e47b7b3e5c78c2de79073ecd815750d2bf3ab35b4a67da2d"),
    "en_zh": ("1_9", "433e7c4f034d87fbe2353161e05f18646d7999452f801a4e1f0378522b9850ab"),
}

MINISBD = {
    "en": "6fa9f3a3b201687bd43e329b2b0736789efc97b37883b5b759b31988dca9f353",
    "fr": "f9392ffd67104d9d633c9254e5095048ce64da6a04212d3dc02940425f8c3af4",
    "de": "00320fe47a79269bf4a85b4e3aa9a4b367fcc2528af23aa41cbad0203b35d1e7",
    "pt": "db0a8c8f273fde33b902aa660356549986de7b83f881e8538c49dceb1feb1f2f",
    "es": "9774dd5ed1bd2d0566fa8d12ee59fd1d2c57b97127d004e03aa2b7b1cc6b2652",
    "zh-hans": "b2a6e45ebb43df44ac3c8e4100ea1cb30ec8319c5698b678ed3f203e5edc5d0e",
    "ja": "5ef874606b0afe24cc799b737ba1d9c09259e80ddee7646fc557a8f9e0e1017c",
    "ru": "53c65ef031698d99fd0c736275eeb3c37f4694613c5c0d4423745741b0843138",
    "hi": "16924ea9912aec3d6759dbf0652a82508a8e3ec840b20941b30d264eba1798d1",
    "id": "10d29d9261c0a0a50334754d33d0272df71eba1522ef174b337e7869d364c80e",
}


def _download(url: str, dest: Path, sha256: str) -> None:
    digest = hashlib.sha256()
    with requests.get(url, stream=True, timeout=(15, 120)) as response, dest.open("xb") as out:
        response.raise_for_status()
        for chunk in response.iter_content(1024 * 1024):
            if out.tell() + len(chunk) > 320 * 1024 * 1024:
                raise ValueError(f"Oversized model download: {url}")
            digest.update(chunk)
            out.write(chunk)
    if digest.hexdigest() != sha256:
        raise ValueError(f"SHA-256 mismatch for {url}")


def _check_pack(path: Path, pair: str) -> None:
    meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    if (f"{meta.get('from_code')}_{meta.get('to_code')}" != pair
            or not meta.get("package_version") or meta.get("type", "translate") != "translate"
            or not (path / "model/model.bin").is_file()
            or not any((path / name).is_file() for name in ("sentencepiece.model", "bpe.model"))):
        raise ValueError(f"Incomplete or invalid Argos pack for {pair}: {path}")


def _install(packages: Path, pair: str) -> None:
    if pair not in PACKS:
        raise ValueError(f"No pinned Argos pack for {pair}; install it manually in {packages}")
    version, digest = PACKS[pair]
    name = f"translate-{pair}-{version}"
    # Argos treats every directory in packages/ as an installed pack. Publish only complete packs.
    stage = packages.parent / f".argos-{uuid4().hex}"
    stage.mkdir()
    try:
        archive = stage / "pack.zip"
        _download(f"https://argos-net.com/v1/{name}.argosmodel", archive, digest)
        with ZipFile(archive) as z:
            # Only copy data files to fixed destinations; never extract legacy pickled Stanza models.
            for member in z.namelist():
                rel = member.partition("/")[2]
                if rel in {
                    "metadata.json", "README.md", "sentencepiece.model", "bpe.model", "model/model.bin",
                    "model/shared_vocabulary.txt", "model/shared_vocabulary.json", "model/config.json",
                }:
                    dest = stage / "pack" / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(member) as src, dest.open("xb") as out:
                        shutil.copyfileobj(src, out)
        _check_pack(stage / "pack", pair)
        (stage / "pack").rename(packages / name)
    finally:
        shutil.rmtree(stage)


def ensure_packs(packages: Path, languages: set[str], *, offline: bool) -> None:
    """Provision both English relay directions for each non-English language."""
    packages.mkdir(parents=True, exist_ok=True)
    pairs = {pair for lang in languages - {"en"} for pair in (f"en_{lang}", f"{lang}_en")}
    for path in packages.iterdir():
        if path.is_dir():
            meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
            pair = f"{meta.get('from_code')}_{meta.get('to_code')}"
            if pair in pairs:
                _check_pack(path, pair)
                pairs.remove(pair)
    if offline and pairs:
        raise ValueError(f"--offline: missing Argos packs {sorted(pairs)} in {packages}; "
                         "run once online to populate the cache")
    for pair in sorted(pairs):
        _install(packages, pair)


def ensure_splitter(cache: Path, lang: str, *, offline: bool) -> Path:
    """Use Argos's chosen MiniSBD language, including its aliases and English fallback."""
    from minisbd import models

    if lang not in MINISBD:
        raise ValueError(f"No pinned MiniSBD model for {lang}")
    target = cache / f"{lang}.onnx"
    for path in (target, Path(models.cache_dir) / target.name):
        if path.is_file():
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() == MINISBD[lang]:
                    return path.resolve()
    if offline:
        raise ValueError(f"--offline: missing or invalid MiniSBD model {target}; run once online to populate the cache")
    cache.mkdir(exist_ok=True)
    stage = cache / f".{uuid4().hex}"
    try:
        _download(f"https://github.com/LibreTranslate/MiniSBD/releases/download/v0.0.1/{lang}.onnx", stage, MINISBD[lang])
        stage.replace(target)
    finally:
        stage.unlink(missing_ok=True)
    return target.resolve()
