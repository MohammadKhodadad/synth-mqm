"""Offline preflight and model cache tests; no real model downloads or paid calls."""

import hashlib
import io
import json
from pathlib import Path
from unittest.mock import MagicMock, Mock
from zipfile import ZipFile

import pytest
from minisbd import models

from synth_mqm import argos_models, orchestrator

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "configs" / "triplets-8lang-pilot1000.json"


def test_real_pilot_preflight_covers_pivots_before_acquisition(tmp_path, monkeypatch):
    translator = Mock()
    translator.prepare.side_effect = ValueError("missing model")
    monkeypatch.setattr(orchestrator, "ArgosTranslator", Mock(return_value=translator))
    monkeypatch.setattr(orchestrator, "_stage_base", lambda *a, **kw: pytest.fail("unexpected acquisition"))
    packages = tmp_path / "custom"
    with pytest.raises(orchestrator.OrchestratorError, match="missing model"):
        orchestrator.run_pipeline(
            PILOT, repo_root=tmp_path, echo=False, start_ticker=False,
            overrides={"argos_packages_dir": str(packages), "no_llm": True, "offline": True},
        )
    translator.prepare.assert_called_once_with(
        packages, set("en fr de es pt ja zh ru hi bn sw id".split()), offline=True,
    )
    with pytest.raises(ValueError, match="live OpenAI"):
        orchestrator.run_pipeline(PILOT, repo_root=tmp_path, overrides={"offline": True})


def test_no_setup_for_disabled_zero_and_injected_translators(tmp_path, monkeypatch):
    provider = Mock()
    monkeypatch.setattr(orchestrator, "ArgosTranslator", provider)
    rtt = {"enabled": True, "count": 1, "pivots": ["de"]}
    cfg = {"languages": ["en", "fr"], "rtt_perturbation": rtt}
    for overrides in ({"rtt_translator": Mock()}, {"rtt_translator_factory": Mock()}):
        orchestrator._prepare_rtt(cfg, tmp_path, overrides, Mock())
    rtt["count"] = 0
    orchestrator._prepare_rtt(cfg, tmp_path, {}, Mock())
    rtt.update(count=1, enabled=False)
    orchestrator._prepare_rtt(cfg, tmp_path, {}, Mock())
    provider.assert_not_called()
    rtt["enabled"] = True
    orchestrator._prepare_rtt(cfg, tmp_path, {}, Mock())
    provider.return_value.prepare.assert_called_once_with(tmp_path, {"en", "fr", "de"}, offline=False)


def _archive(pair):
    src, tgt = pair.split("_")
    data = io.BytesIO()
    with ZipFile(data, "w") as z:
        z.writestr("root/metadata.json", json.dumps({"from_code": src, "to_code": tgt, "package_version": "1.9"}))
        z.writestr("root/model/model.bin", b"weights")
        z.writestr("root/sentencepiece.model", b"tokenizer")
        z.writestr("root/stanza/unsafe.pt", b"never extract")
        z.writestr("root/../../unexpected", b"never extract")
    return data.getvalue()


def test_packs_verified_atomic_and_reused(tmp_path, monkeypatch):
    packages = tmp_path / "packages"
    get = MagicMock()
    monkeypatch.setattr(argos_models.requests, "get", get)
    with pytest.raises(ValueError, match="--offline"):
        argos_models.ensure_packs(packages, {"en", "fr"}, offline=True)
    get.assert_not_called()
    response = get.return_value.__enter__.return_value
    response.iter_content.return_value = [b"corrupt"]
    with pytest.raises(ValueError, match="SHA-256"):
        argos_models.ensure_packs(packages, {"en", "fr"}, offline=False)
    assert list(tmp_path.iterdir()) == [packages] and not list(packages.iterdir())
    payloads = [_archive(pair) for pair in ("en_fr", "fr_en")]
    for pair, payload in zip(("en_fr", "fr_en"), payloads, strict=True):
        monkeypatch.setitem(argos_models.PACKS, pair, ("1_9", hashlib.sha256(payload).hexdigest()))
    response.iter_content.side_effect = [[payload] for payload in payloads]
    argos_models.ensure_packs(packages, {"en", "fr"}, offline=False)
    assert len(list(packages.iterdir())) == 2
    assert not list(tmp_path.rglob("unexpected")) and not list(tmp_path.rglob("*.pt"))
    get.reset_mock()
    for offline in (True, False):
        argos_models.ensure_packs(packages, {"en", "fr"}, offline=offline)
    get.assert_not_called()


def test_splitter_cache_miss_and_reuse(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "cache_dir", str(tmp_path / "legacy"))
    monkeypatch.setitem(argos_models.MINISBD, "en", hashlib.sha256(b"onnx").hexdigest())
    get = MagicMock()
    monkeypatch.setattr(argos_models.requests, "get", get)
    cache = tmp_path / "minisbd"
    with pytest.raises(ValueError, match="--offline"):
        argos_models.ensure_splitter(cache, "en", offline=True)
    get.assert_not_called()
    get.return_value.__enter__.return_value.iter_content.return_value = [b"onnx"]
    model = argos_models.ensure_splitter(cache, "en", offline=False)
    assert model.read_bytes() == b"onnx"
    assert argos_models.ensure_splitter(cache, "en", offline=True) == model
    get.assert_called_once()
