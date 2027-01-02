"""GLASS uses the real typed selection and splice kernels, with offline fixture translations."""

import json
import sqlite3
from contextlib import ExitStack, closing
from pathlib import Path

import pytest

from synth_mqm import glass_rtt as stage


def _row(key="p", source="A", text=None):
    sentences = [f"The committee carefully reviewed the latest annual report on regional employment for district {i}."
                 for i in range(8)]
    return {"id": key, "origin": "document", "source": source, "pair": "de-en", "tier": "medium",
            "split": "validation", "provenance": {},
            "sides": [{"language": "de", "text": "Original"}, {"language": "en", "text": text or " ".join(sentences)}]}


@pytest.fixture
def config():
    cfg = json.loads(Path("configs", "pairwise", "glass-v1.json").read_text(encoding="utf-8"))
    cfg["rtt_perturbation"]["selection"]["density_tiers"] = {"heavy": {"fraction": [1, 1], "weight": 1}}
    return cfg


@pytest.fixture
def backend(monkeypatch):
    class Fixture:
        calls = []
        identity = {"lanes": {lang: {"status": "ready", "versions": {f"en->{lang}": "1", f"{lang}->en": "1"}}
                              for lang in ("fr", "de", "pt", "es", "hi", "id")}}

        def translate(self, source, target, text):
            self.calls.append((source, target, text))
            assert "en" in (source, target)
            return text.replace("carefully", "closely") if target == "en" else text

        def send(self, request):
            base, plan, seed = request
            rows, info = stage.typed.build_rtt_rows([], [base], [], plan, seed, translator=stage._Relay(self))
            self.response = (rows[0]["annotations"]["rtt"] if rows else None, info["skip_counts"])

        def poll(self, timeout):
            return True

        def recv(self):
            return self.response

    fake = Fixture()
    monkeypatch.setattr(stage, "_start", lambda *args: (Fixture(), fake.identity))
    monkeypatch.setattr(stage, "wait", lambda pipes, timeout: list(pipes))
    return fake


def _run(tmp_path, config, rows, counter=len):
    path = stage.run_rtt(iter(rows), config, counter, tmp_path / "out", tmp_path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize(("kind", "separator"), [("multi_hop", stage.SEPARATOR), ("low_resource", stage.LEGACY_SEPARATOR)])
def test_typed_natural_and_flattened_bundle(tmp_path, config, backend, kind, separator):
    options = config["rtt_perturbation"]
    options["types"] = {kind: options["types"][kind]}
    text = _row()["sides"][1]["text"]
    left, right = text.split("district 3. ")
    left += "district 3."
    left = left.replace("district 1. ", "district 1.\n\n")
    offset = len(left + separator)
    text = left + separator + right
    row = _row(text=text)
    row["sides"][0]["text"] = "A" + separator + "B"
    row.update(origin=stage.BUNDLE, provenance={"separator": separator, "members": [
        {"output_char_spans": [[0, 1], [0, len(left)]]},
        {"output_char_spans": [[1 + len(separator), 2 + len(separator)], [offset, len(text)]]},
    ]})
    result, = _run(tmp_path, config, [row])
    assert result["method"] == "rtt_" + kind and result["status"] == "ok"
    assert result["label_status"] == "rtt_generated_pending_audit" and not result["preference_eligible"]
    assert result["actual_density"] == 6 / 8 and result["selection_mode"] == "mixed"
    assert result["rtt"]["hops"] in options["types"][kind]["hops"]
    assert set(result["rtt"]["pivot_chain"]) <= set(options["types"][kind]["pivots"])
    assert result["text"].count(separator) == text.count(separator)
    assert result["text"].count("closely") == 6
    for segment in result["rtt"]["segments"]:
        assert text[segment["segment_start"]:segment["segment_end"]] == segment["source_sentence"]
        assert segment["member_index"] == int(segment["segment_start"] >= offset)
    assert all(stage.SEPARATOR not in request[-1] for request in backend.calls)


def test_balanced_cap_and_checkpoint(tmp_path, config, backend):
    config["rtt_perturbation"]["target_candidates"] = 2
    rows = [_row("1"), _row("2"), _row("3", source="B")]
    results = _run(tmp_path, config, rows)
    assert {r["status"] for r in results[:2]} == {"ok"}
    assert "3" in {r["pair_id"] for r in results[:2]}
    assert results[2]["reason"] == "target_reached"
    backend.calls.clear()
    assert _run(tmp_path, config, reversed(rows)) == results and not backend.calls
    rows[0]["split"] = "test"
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        _run(tmp_path, config, rows)


@pytest.mark.parametrize("workers", [1, 2])
def test_interruption_durably_consumes_lease(tmp_path, config, backend, workers):
    config["rtt_perturbation"].update(budget_seconds=3, lease_seconds=3, workers=workers, threads_per_worker=1)
    rows = [_row(str(i)) for i in range(workers)]

    def interrupt(text):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path, config, rows, interrupt)
    backend.calls.clear()
    results = _run(tmp_path, config, rows)
    assert all(result["reason"] == "budget_exhausted" for result in results) and not backend.calls
    db = sqlite3.connect(tmp_path / "out" / "rtt.sqlite3")
    assert db.execute("SELECT charged_ns, interrupted FROM rtt_budget").fetchone() == (3 * stage.NSEC, 1)
    db.close()


def test_parallel_dispatch_preserves_order_and_charges_batch_once(tmp_path, config, backend, monkeypatch):
    rows = [_row(str(i)) for i in range(5)]
    options = config["rtt_perturbation"]
    options["target_candidates"] = 3
    serial_dir = tmp_path / "serial"
    serial_dir.mkdir()
    serial = _run(serial_dir, config, rows)
    options.update(workers=2, threads_per_worker=2, budget_seconds=5, lease_seconds=4)
    now = 0
    batches = []

    def ready(pipes, timeout):
        nonlocal now
        batch = list(pipes)
        batches.append(batch)
        now += 2 * stage.NSEC
        return batch[::-1]

    monkeypatch.setattr(stage, "monotonic_ns", lambda: now)
    monkeypatch.setattr(stage, "wait", ready)
    assert _run(tmp_path, config, rows) == serial
    assert [len(batch) for batch in batches] == [2, 1]
    assert batches[1][0] is batches[0][0]
    with closing(sqlite3.connect(tmp_path / "out" / "rtt.sqlite3")) as db:
        assert db.execute("SELECT charged_ns FROM rtt_budget").fetchone() == (4 * stage.NSEC,)


def test_parallel_timeout_keeps_completed_sibling(tmp_path, config, backend, monkeypatch):
    config["rtt_perturbation"].update(workers=2, threads_per_worker=1, budget_seconds=3, lease_seconds=3)
    now = 0

    def ready(pipes, timeout):
        nonlocal now
        if len(pipes) == 2:
            return [list(pipes)[1]]
        now += 3 * stage.NSEC
        return []

    monkeypatch.setattr(stage, "monotonic_ns", lambda: now)
    monkeypatch.setattr(stage, "wait", ready)
    first, second, third = _run(tmp_path, config, [_row(str(i)) for i in range(3)])
    assert first["reason"] == "lease_timeout"
    assert second["status"] == "ok"
    assert third["reason"] == "budget_exhausted"


def test_no_candidate_and_invalid_type(tmp_path, config, backend):
    results = _run(tmp_path, config, [_row(), _row("tiny", text="Tiny.")], lambda _: 8193)
    assert {r["reason"] for r in results} == {"token_limit", "no_eligible_sentence"}
    assert all(r["status"] == "no_candidate" and "text" not in r for r in results)
    config["rtt_perturbation"]["types"]["multi_hop"]["type"] = "single_round"
    with pytest.raises(ValueError, match="unsupported"):
        _run(tmp_path, config, [_row()])


def test_offline_worker_with_no_assets(tmp_path, config):
    with ExitStack() as stack:
        deadline = stage.monotonic_ns() + 30 * stage.NSEC
        pipe, identity = stage._start(stack, tmp_path / "absent", {"hi"}, deadline)
        assert identity["lanes"]["hi"]["status"] == "missing_packages_directory"
        plan = stage._plans(config["rtt_perturbation"], config["seed"])["low_resource", "heavy"]
        row = _row()
        selection = stage._send(row, plan, config["seed"], pipe, deadline)
        result = stage._candidate(row, len, 8192, selection, stage._receive(pipe, deadline))
        assert result["reason"] == "no_available_pivot"
