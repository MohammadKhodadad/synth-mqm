"""End-to-end dataset builder (v1): select diverse Wikipedia documents, attach topics, and build the
BETTER / DEFAULT / WORSE candidate ladder for each document.

Stages
1. Load documents JSONL (default: data/pilot/<lp>/pilot_docs.jsonl from the CX acquisition pilot).
2. Fetch Wikipedia categories/descriptions (cached) and select `num_docs` documents from different
   topics (default: one per requested topic; `--topics auto` or explicit `--doc-ids` supported).
3. DEFAULT + raw CX MT rows, deterministic batch 1-2 perturbations, doc-level stress variants.
4. LLM stages through a pluggable backend (OpenAI `gpt-6-luna` by default; offline `replay` backend
   for tests/demos):
     - BETTER  : minimal-edit improvement of DEFAULT (edits + rationales, validated)
     - WORSE   : language-dependent DEMETR/SMAUG error types (one sentence per op, validated)
5. Write a self-contained dataset folder (documents.jsonl, candidates.jsonl, manifest.json,
   usage.json, failures.jsonl, audit_sheet.csv, REPORT.md, LICENSE-DATA.md, reader.html).

No MQM judge/annotation pass is run in this iteration (per scope); construction labels and
pending-audit flags remain explicit.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import statistics as st
import tempfile
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import __version__
from .doc_stress import DOC_STRESS_OPS, make_doc_stress_rows
from .improve import (
    IMPROVE_SCHEMA,
    NO_OP_BETTER_REASON,
    build_improve_system_prompt,
    build_improve_user_prompt,
    build_improved_row,
    validate_improve_payload,
)
from .llm import (
    DEFAULT_MODEL,
    ChatResponse,
    JSONRequest,
    LLMConfigError,
    LLMError,
    LLMValidationError,
    OpenAIBatchBackend,
    OpenAIJSONBackend,
    ReplayBackend,
    load_env,
    resolve_model_name,
    run_json_requests,
)
from .llm_perturb import (
    LLM_OPS,
    PERTURB_SCHEMA,
    build_llm_perturb_row,
    build_perturb_system_prompt,
    build_perturb_user_prompt,
    select_op_sentences,
    select_sentence_context,
    validate_llm_perturb_payload,
)
from .perturb import PERTURBATIONS, apply_perturbation, extract_entities, is_junk_sentence, split_sentences
from .scoring import score_errors
from .topics import DEFAULT_TOPICS, select_diverse_docs

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = "1.0"
IMPROVE_PROMPT_VERSION = "improve-v2"
PERTURB_PROMPT_VERSION = "perturb-v1"
KIND_ORDER = {"cx_pe": 0, "cx_mt": 1, "agent_improved": 2, "perturbed": 3, "llm_perturbed": 4, "doc_stress": 5}
PRICE_TABLE_DATE = "2026-12-16"


def utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_doc_url(url: Any) -> Any:
    """Normalise a source/target article URL (CX dumps occasionally contain 'https:https://…')."""
    if not isinstance(url, str):
        return url
    s = url.strip()
    for scheme in ("https://", "http://"):
        i = s.find(scheme)
        if i > 0:
            s = s[i:]
            break
    if s.startswith(("http://", "https://")):
        s = s.replace(" ", "_")
    return s


def clean_doc_urls(doc: dict[str, Any]) -> dict[str, Any]:
    meta = doc.get("meta")
    if isinstance(meta, dict):
        for key in ("sourceURL", "targetURL"):
            if key in meta:
                meta[key] = clean_doc_url(meta[key])
    return doc


# --------------------------------------------------------------------------------------------
# Deterministic candidates (DEFAULT + raw MT + batch 1-2 perturbations) — same schema as pilot.
# --------------------------------------------------------------------------------------------


def build_pools(selected_docs: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    tgt_sentences_by_doc: dict[str, list[str]] = {}
    ents_by_doc: dict[str, list[str]] = {}
    for d in selected_docs:
        text = d["target_text"]
        sents = []
        for s in split_sentences(text):
            if "\n" in s.text or is_junk_sentence(s.text):
                continue
            if 8 <= len(s.text.split()) <= 30 and s.text.endswith(".") and s.text[0].isupper():
                sents.append(s.text)
        tgt_sentences_by_doc[d["doc_id"]] = sents
        ents_by_doc[d["doc_id"]] = extract_entities(text)
    pools: list[dict[str, Any]] = []
    for d in selected_docs:
        did = d["doc_id"]
        sents: list[str] = []
        ents: list[str] = []
        for other in selected_docs:
            if other["doc_id"] == did:
                continue
            sents.extend(tgt_sentences_by_doc[other["doc_id"]])
            ents.extend(ents_by_doc[other["doc_id"]])
        rng.shuffle(sents)
        rng.shuffle(ents)
        pools.append({"sentence_pool": sents[:3000], "entity_pool": list(dict.fromkeys(ents))[:3000]})
    return pools


def build_deterministic_rows(
    selected_docs: list[dict[str, Any]],
    pools: list[dict[str, Any]],
    src: str,
    tgt: str,
    seed: int,
) -> list[dict[str, Any]]:
    lp = f"{src}2{tgt}"
    rows: list[dict[str, Any]] = []
    for doc, pool in zip(selected_docs, pools, strict=True):
        did = doc["doc_id"]
        meta = doc.get("meta") or {}
        target_text = doc["target_text"]
        source_text = doc["source_text"]
        mt_text = doc["mt_text"]
        base = {
            "doc_id": did, "lang_pair": lp, "source_lang": src, "target_lang": tgt,
            "source_title": meta.get("sourceTitle"), "target_title": meta.get("targetTitle"),
            "source_url": meta.get("sourceURL"), "target_url": meta.get("targetURL"),
            "published_date": meta.get("publishedDate"), "doc_stats": doc["stats"],
        }
        pe_words = len(target_text.split())
        pe_errors: list[dict[str, Any]] = []
        rows.append({
            **base, "record_id": f"{lp}-{did}-cx_pe", "candidate_kind": "cx_pe", "perturbation": None,
            "candidate_text": target_text,
            "annotations": {
                "label_status": "clean_seed_assumed", "errors": pe_errors, "scores": score_errors(pe_errors, pe_words),
                "note": "Published human post-edited CX translation; treated as error-free seed. Not guaranteed MQM-clean in reality.",
            },
        })
        mt_stats = doc["stats"]
        rows.append({
            **base, "record_id": f"{lp}-{did}-cx_mt", "candidate_kind": "cx_mt", "perturbation": None,
            "candidate_text": mt_text,
            "annotations": {
                "label_status": "unlabeled_proxy_only", "errors": [], "scores": None,
                "proxy": {
                    "mt_words": mt_stats.get("mt_words"), "mt_coverage_words": mt_stats.get("mt_coverage_words"),
                    "pe_edit_rate_mt_to_target": mt_stats.get("pe_edit_rate_mt_to_target"),
                    "mt_engines": mt_stats.get("mt_engines"),
                },
                "note": "Raw CX machine translation; no MQM label this iteration (judge pass out of scope).",
            },
        })
        ctx = {"source_text": source_text, "sentence_pool": pool["sentence_pool"], "entity_pool": pool["entity_pool"]}
        seed_rng = random.Random(f"{seed}:{did}")
        kind_seeds = {kind: seed_rng.getrandbits(64) for kind in PERTURBATIONS}
        for kind in PERTURBATIONS:
            res = apply_perturbation(target_text, kind, random.Random(kind_seeds[kind]), ctx)
            if res is None:
                continue
            err = res["error"]
            new_text = res["text"]
            rows.append({
                **base, "record_id": f"{lp}-{did}-p_{kind}", "candidate_kind": "perturbed", "perturbation": kind,
                "candidate_text": new_text,
                "annotations": {"label_status": "gold_by_construction", "errors": [err], "scores": score_errors([err], max(1, len(new_text.split())))},
            })
    return rows


# --------------------------------------------------------------------------------------------
# Stats helpers
# --------------------------------------------------------------------------------------------


def _quantile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    vals = sorted(vals)
    idx = min(len(vals) - 1, max(0, int(p * (len(vals) - 1))))
    return vals[idx]


def _desc(vals: list[float]) -> dict[str, float]:
    vals = [float(v) for v in vals if v is not None]
    if not vals:
        return {"n": 0, "median": 0, "p90": 0, "max": 0}
    return {"n": len(vals), "median": round(st.median(vals), 2), "p90": round(_quantile(vals, 0.9), 2), "max": round(max(vals), 2)}


def compute_selected_stats(selected: list[dict[str, Any]]) -> dict[str, Any]:
    src_w = [d["stats"].get("source_words", 0) for d in selected]
    tgt_w = [d["stats"].get("target_words", 0) for d in selected]
    n_sec = [d["stats"].get("n_source_sections", 0) for d in selected]
    mt_cov = [d["stats"].get("mt_coverage_words", 0.0) for d in selected]
    pe_rate = [d["stats"].get("pe_edit_rate_mt_to_target") for d in selected if d["stats"].get("pe_edit_rate_mt_to_target") is not None]
    engines: Counter = Counter()
    for d in selected:
        engines.update(d["stats"].get("mt_engines") or {})
    return {
        "source_words": _desc(src_w), "target_words": _desc(tgt_w), "source_sections": _desc(n_sec),
        "mt_coverage_words": _desc(mt_cov), "pe_edit_rate_mt_to_target": _desc(pe_rate),
        "mt_engines": dict(engines),
    }


# --------------------------------------------------------------------------------------------
# Backend factory & LLM loops
# --------------------------------------------------------------------------------------------


class _NoLLMBackend:
    """Placeholder used with --no-llm so deterministic builds need no API key or client."""

    name = "none"
    model = "none"
    source = None


def resolve_configured_model(model: str | None) -> str:
    """Resolve the model id from CLI arg > OPENAI_MODEL env > default (`gpt-6-luna`)."""
    return resolve_model_name(model or os.environ.get("OPENAI_MODEL") or DEFAULT_MODEL)


def make_backend(args: argparse.Namespace, cache_dir: Path, repo_root: Path):
    kind = (getattr(args, "backend", None) or "openai").lower()
    if kind == "replay":
        rp = getattr(args, "replay_file", None)
        if not rp:
            raise LLMConfigError("--replay-file is required with --backend replay")
        path = Path(rp)
        if not path.exists():
            raise LLMConfigError(f"replay file not found: {path}")
        return ReplayBackend.from_file(
            path,
            model=getattr(args, "replay_model", None) or "replay",
            default_provider=getattr(args, "replay_provider", None) or "replay",
        )
    if kind in ("openai", "openai-batch", "batch"):
        perturb_max = getattr(args, "perturb_max_output_tokens", None)
        sem_retries = getattr(args, "max_semantic_retries", None)
        common = dict(
            model=resolve_configured_model(getattr(args, "model", None)),
            cache_dir=cache_dir,
            repo_root=repo_root,
            reasoning_effort=getattr(args, "reasoning_effort", None) or "low",
            max_output_tokens=1024 if perturb_max is None else int(perturb_max),
            max_semantic_retries=2 if sem_retries is None else int(sem_retries),
        )
        if kind in ("openai-batch", "batch"):
            poll = getattr(args, "batch_poll_interval", None)
            timeout = getattr(args, "batch_timeout", None)
            resume_raw = getattr(args, "batch_resume", None)
            resume_ids = [x.strip() for x in str(resume_raw).split(",") if x.strip()] if resume_raw else []
            return OpenAIBatchBackend(
                **common,
                batch_dir=cache_dir.parent / "llm_batch",
                poll_interval=10.0 if poll is None else float(poll),
                batch_timeout=86400.0 if timeout is None else float(timeout),
                resume_batch_ids=resume_ids,
            )
        return OpenAIJSONBackend(**common)
    raise LLMConfigError(f"Unknown backend {kind!r} (expected 'openai', 'openai-batch' or 'replay')")


def _log_call(calls: list[dict[str, Any]], *, request_id: str, kind: str, doc_id: str, op: str | None,
              status: str, resp: ChatResponse | None = None, problems: Any = None, error: str | None = None,
              usage: dict[str, Any] | None = None, cost_usd: float | None = None, attempts: int | None = None,
              provider: str | None = None, model: str | None = None, batch: bool = False,
              batch_id: str | None = None) -> None:
    entry: dict[str, Any] = {"request_id": request_id, "kind": kind, "doc_id": doc_id, "op": op, "status": status}
    if resp is not None:
        entry.update({
            "provider": resp.provider, "model": resp.model, "cached": resp.cached, "attempts": resp.attempts,
            "usage": resp.usage, "cost_usd": resp.cost_usd, "latency_sec": resp.latency_sec,
        })
        if getattr(resp, "batch", False):
            entry["batch"] = True
            entry["batch_id"] = getattr(resp, "batch_id", None)
    elif usage is not None or cost_usd is not None:
        # Usage from a rejected/refused/truncated/errored call (no ChatResponse) — keep the billed tokens.
        entry.update({
            "provider": provider, "model": model, "cached": False, "attempts": attempts or 0,
            "usage": usage or {}, "cost_usd": cost_usd,
        })
        if batch:
            entry["batch"] = True
            entry["batch_id"] = batch_id
    if problems is not None:
        entry["problems"] = problems
    if error:
        entry["error"] = str(error)[:600]
    calls.append(entry)


def _log_rejected_error(calls: list[dict[str, Any]], failures: list[dict[str, Any]], *, backend: Any, kind: str,
                        request_id: str, doc_id: str, op: str | None, exc: LLMValidationError) -> None:
    _log_call(calls, request_id=request_id, kind=kind, doc_id=doc_id, op=op, status="rejected",
              problems=exc.problems, error=str(exc), usage=exc.usage, cost_usd=exc.cost_usd,
              attempts=exc.attempts, provider=getattr(backend, "name", None), model=getattr(backend, "model", None),
              batch=bool(getattr(exc, "batch", False)), batch_id=getattr(exc, "batch_id", None))
    failure: dict[str, Any] = {"request_id": request_id, "kind": kind, "doc_id": doc_id,
                               **({"op": op} if op else {}), "status": "rejected", "error": str(exc)[:600]}
    exc_problems = getattr(exc, "problems", None)
    if "no_effective_edits" in str(exc_problems) or "no_op_better_rejected" in str(exc_problems):
        failure["reason"] = NO_OP_BETTER_REASON
        failure["problems"] = exc_problems
        failure["no_op_better"] = True
    if getattr(exc, "response_text", None):
        failure["response_excerpt"] = str(exc.response_text)[:1500]
    failures.append(failure)


def run_llm_improvements(backend, selected: list[dict[str, Any]], lp: str, src: str, tgt: str, *,
                         max_output_tokens: int, calls: list[dict[str, Any]], failures: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    system = build_improve_system_prompt(src, tgt)
    docs_by_rid: dict[str, dict[str, Any]] = {}
    requests: list[JSONRequest] = []
    for doc in selected:
        did = doc["doc_id"]
        request_id = f"improve:{lp}:{did}:{IMPROVE_PROMPT_VERSION}"
        user = build_improve_user_prompt(doc)
        target_for_validation = doc["target_text"]

        def validator(payload: dict[str, Any], _target: str = target_for_validation, _doc_id: str = did) -> tuple[bool, Any]:
            ok, problems, _ = validate_improve_payload(payload, _target, _doc_id)
            return ok, problems

        requests.append(JSONRequest(
            request_id=request_id, system=system, user=user, schema_name="translation_improvement",
            schema=IMPROVE_SCHEMA, validator=validator, max_output_tokens=max_output_tokens,
        ))
        docs_by_rid[request_id] = doc
    results = run_json_requests(backend, requests)
    for req in requests:
        request_id = req.request_id
        doc = docs_by_rid[request_id]
        did = doc["doc_id"]
        res = results.get(request_id)
        if isinstance(res, LLMValidationError):
            _log_rejected_error(calls, failures, backend=backend, kind="improve", request_id=request_id, doc_id=did,
                                op=None, exc=res)
            continue
        if res is None:
            raise LLMError(f"no response produced for improve request {request_id!r}")
        resp: ChatResponse = res
        # re-validate successful payload to obtain the full info dict
        ok, problems, info = validate_improve_payload(resp.parsed, doc["target_text"], did)
        if not ok:
            _log_call(calls, request_id=request_id, kind="improve", doc_id=did, op=None, status="rejected", resp=resp, problems=problems)
            failure = {"request_id": request_id, "kind": "improve", "doc_id": did, "status": "rejected", "problems": problems}
            if info.get("rejection_reason") == NO_OP_BETTER_REASON or info.get("no_op_better"):
                failure["reason"] = NO_OP_BETTER_REASON
                failure["no_op_better"] = True
            failures.append(failure)
            continue
        # use the mechanically reconstructed text and normalized edits (no-ops dropped)
        payload = {"doc_id": did, "improved_text": info["improved_text"], "edits": info["edits"]}
        row = build_improved_row(lp, doc, payload, info, provenance={
            "provider": resp.provider, "model": resp.model, "request_id": resp.request_id, "cached": resp.cached,
        })
        rows.append(row)
        _log_call(calls, request_id=request_id, kind="improve", doc_id=did, op=None, status="accepted", resp=resp)
    return rows


def run_llm_perturbations(backend, selected: list[dict[str, Any]], lp: str, src: str, tgt: str, *,
                          ops: list[str], seed: int, max_output_tokens: int, calls: list[dict[str, Any]],
                          failures: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not ops:
        return rows
    system = build_perturb_system_prompt(src, tgt)
    requests: list[JSONRequest] = []
    meta_by_rid: dict[str, dict[str, Any]] = {}
    for doc in selected:
        did = doc["doc_id"]
        sent_map = select_op_sentences(doc["target_text"], ops, seed, did)
        for op in ops:
            sentence = sent_map.get(op)
            if not sentence:
                failures.append({"request_id": None, "kind": "llm_perturb", "doc_id": did, "op": op,
                                 "status": "skipped_no_sentence",
                                 "reason": "no unique prose sentence of eligible length in this document"})
                continue
            request_id = f"perturb:{lp}:{did}:{op}:{PERTURB_PROMPT_VERSION}"
            user = build_perturb_user_prompt(
                op, sentence, tgt, context=select_sentence_context(doc["target_text"], sentence),
            )

            def validator(payload: dict[str, Any], _op: str = op, _sent: str = sentence) -> tuple[bool, Any]:
                # Classic pipeline keeps legacy replay-fixture compatibility; MetaDocEval QC/verifier is
                # enforced in the triplet LLM tier.
                ok, problems, _ = validate_llm_perturb_payload(_op, _sent, payload, enforce_qc=False)
                return ok, problems

            requests.append(JSONRequest(
                request_id=request_id, system=system, user=user, schema_name="single_error_perturbation",
                schema=PERTURB_SCHEMA, validator=validator, max_output_tokens=max_output_tokens,
            ))
            meta_by_rid[request_id] = {"doc": doc, "op": op, "sentence": sentence}
    results = run_json_requests(backend, requests)
    for req in requests:
        request_id = req.request_id
        meta = meta_by_rid[request_id]
        doc, op, sentence = meta["doc"], meta["op"], meta["sentence"]
        did = doc["doc_id"]
        res = results.get(request_id)
        if isinstance(res, LLMValidationError):
            _log_rejected_error(calls, failures, backend=backend, kind="llm_perturb", request_id=request_id,
                                doc_id=did, op=op, exc=res)
            continue
        if res is None:
            raise LLMError(f"no response produced for llm_perturb request {request_id!r}")
        resp: ChatResponse = res
        payload = resp.parsed
        if payload.get("skip") is True:
            _log_call(calls, request_id=request_id, kind="llm_perturb", doc_id=did, op=op, status="skipped", resp=resp)
            failures.append({"request_id": request_id, "kind": "llm_perturb", "doc_id": did, "op": op, "status": "skipped",
                             "reason": str(payload.get("reason") or "")[:300], "target_sentence": sentence})
            continue
        ok, problems, info = validate_llm_perturb_payload(op, sentence, payload, enforce_qc=False)
        if not ok:
            _log_call(calls, request_id=request_id, kind="llm_perturb", doc_id=did, op=op, status="rejected", resp=resp, problems=problems)
            failures.append({"request_id": request_id, "kind": "llm_perturb", "doc_id": did, "op": op, "status": "rejected", "problems": problems})
            continue
        row, err = build_llm_perturb_row(lp, doc, op, sentence, payload, provenance={
            "provider": resp.provider, "model": resp.model, "request_id": resp.request_id, "cached": resp.cached,
        })
        if row is None:
            _log_call(calls, request_id=request_id, kind="llm_perturb", doc_id=did, op=op, status="rejected", resp=resp, error=err)
            failures.append({"request_id": request_id, "kind": "llm_perturb", "doc_id": did, "op": op, "status": "rejected", "error": err})
            continue
        rows.append(row)
        _log_call(calls, request_id=request_id, kind="llm_perturb", doc_id=did, op=op, status="accepted", resp=resp)
    return rows


# --------------------------------------------------------------------------------------------
# Report / manifest helpers
# --------------------------------------------------------------------------------------------


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x).replace("|", "\\|").replace("\n", " ") for x in r) + " |")
    return "\n".join(out)


def write_report(out_dir: Path, manifest: dict[str, Any], selected: list[dict[str, Any]], rows: list[dict[str, Any]],
                 usage: dict[str, Any], failures: list[dict[str, Any]]) -> None:
    lp = manifest["lang_pair"]
    llm = manifest["llm"]
    backend_label = llm.get("backend")
    lines: list[str] = []
    lines.append(f"# Dataset report — {manifest['name']} ({lp})")
    lines.append("")
    lines.append(f"- Created: {manifest['created_utc']} · pipeline v{manifest['pipeline_version']} · schema v{manifest['schema_version']} · seed {manifest['seed']}")
    lines.append(f"- Documents: **{len(selected)}** long Wikipedia CX documents, one per topic: " + ", ".join(f"`{d.get('topic')}` ({d['doc_id']})" for d in selected))
    lines.append(f"- Candidate rows: **{len(rows)}**")
    lines.append("- Labels: deterministic perturbations + doc-level stress = gold by construction; BETTER (`agent_improved`) = claimed minimal-edit improvement (pending independent audit); LLM-perturbed rows = exact span by diff but **pending audit**; raw MT = unlabeled. **No MQM judge/annotation pass was run in this iteration.**")
    lines.append(f"- License: {manifest['license']} — see `LICENSE-DATA.md` and per-record source/target URLs.")
    lines.append("")
    provider_label = llm.get("provider")
    if isinstance(provider_label, list):
        provider_label = ", ".join(str(x) for x in provider_label) or "n/a (no LLM calls)"
    lines.append("## LLM backend (read this first)")
    lines.append("")
    lines.append(f"- Backend: **{backend_label}** · model label: **{llm.get('model')}** · provider label: **{provider_label}**")
    if backend_label in ("openai", "openai-batch"):
        price_line = (f"- Model price table: {llm.get('price_table_date')} (`gpt-6-luna`: $0.10 in / $0.50 out / $1M, cached input $0.01; "
                      "reasoning tokens billed as output).")
        if backend_label == "openai-batch" or llm.get("batch"):
            price_line += (" **Batch API: 50% off — $0.05 in / $0.25 out / $1M, cached input $0.005; cost_usd in `usage.json` is computed at batch rates.**")
        lines.append(price_line)
    elif llm.get("replay_source"):
        lines.append(f"- Replay source: `{llm.get('replay_source')}` — these are **recorded/offline responses**, not live API calls (cost $0).")
    else:
        lines.append("- No LLM backend used (`--no-llm`): deterministic candidates only.")
    lines.append(f"- Prompt/schema versions: improve `{manifest['prompt_versions']['improve']}`, perturb `{manifest['prompt_versions']['perturb']}`")
    usage_line = (
        f"- Requests logged: {usage['summary'].get('requests', 0)} · cached hits: {usage['summary'].get('cached_hits', 0)} · "
        f"input tokens: {usage['summary'].get('input_tokens', 0)} (cached {usage['summary'].get('cached_input_tokens', 0)}, "
        f"cache-write {usage['summary'].get('cache_write_tokens', 0)}) · "
        f"output tokens: {usage['summary'].get('output_tokens', 0)} (reasoning {usage['summary'].get('reasoning_tokens', 0)}) · "
        f"cost USD: {usage['summary'].get('cost_usd', 0.0)}"
    )
    if usage["summary"].get("cost_complete") is False:
        usage_line += f" (unpriced calls: {usage['summary'].get('unpriced_calls', 0)} — cost is a lower bound)"
    lines.append(usage_line)
    if llm.get("batch") or llm.get("batch_ids"):
        batch_ids = llm.get("batch_ids") or []
        lines.append(f"- Batch API jobs: {len(batch_ids)} ({', '.join(f'`{b}`' for b in batch_ids[:10])}"
                     f"{' …' if len(batch_ids) > 10 else ''}) · {llm.get('batch_requests', 0)} requests billed at batch rates (50% off).")
    lines.append("")
    lines.append("## Documents")
    lines.append("")
    doc_rows = []
    for d in selected:
        w = d.get("wiki") or {}
        m = d.get("meta") or {}
        doc_rows.append([
            d["doc_id"], d.get("topic"), d.get("primary_topic"), m.get("sourceTitle"), m.get("targetTitle"),
            d["stats"].get("source_words"), d["stats"].get("target_words"), d["stats"].get("n_source_sections"),
            d["stats"].get("mt_engines"), (w.get("description") or "")[:90],
        ])
    lines.append(_md_table(["doc_id", "topic", "primary (classifier)", "source title", "target title", "src words", "tgt words", "sections", "MT engines", "description"], doc_rows))
    lines.append("")
    lines.append("## Candidate counts")
    lines.append("")
    by_kind = Counter(r.get("candidate_kind") for r in rows)
    by_status = Counter((r.get("annotations") or {}).get("label_status", "?") for r in rows)
    by_topic = Counter(r.get("topic") for r in rows)
    lines.append(_md_table(["candidate_kind", "rows"], [[k, v] for k, v in sorted(by_kind.items(), key=lambda kv: KIND_ORDER.get(kv[0], 99))]))
    lines.append("")
    lines.append(_md_table(["label_status", "rows"], [[k, v] for k, v in sorted(by_status.items())]))
    lines.append("")
    lines.append(_md_table(["topic", "rows"], [[k, v] for k, v in by_topic.items()]))
    lines.append("")
    # perturbation yield table
    lines.append("## Perturbation yield")
    lines.append("")
    det_rows = [r for r in rows if r.get("candidate_kind") == "perturbed"]
    llm_rows = [r for r in rows if r.get("candidate_kind") == "llm_perturbed"]
    stress_rows = [r for r in rows if r.get("candidate_kind") == "doc_stress"]
    det_counts = Counter(r.get("perturbation") for r in det_rows)
    llm_counts = Counter(r.get("op") for r in llm_rows)
    stress_counts = Counter(r.get("perturbation") for r in stress_rows)
    op_rows = []
    for k, spec in PERTURBATIONS.items():
        n_app = det_counts.get(k, 0)
        op_rows.append([f"`{k}`", "deterministic (batch 1-2)", spec.get("mqm"), spec.get("severity"), n_app,
                        f"{n_app}/{len(selected)} docs applied"])
    for k, spec in LLM_OPS.items():
        if not manifest["config"].get("llm_ops") or k not in manifest["config"]["llm_ops"]:
            continue
        acc = llm_counts.get(k, 0)
        skipped = sum(1 for f in failures if f.get("kind") == "llm_perturb" and f.get("op") == k and f.get("status") in ("skipped", "skipped_no_sentence"))
        rej = sum(1 for f in failures if f.get("kind") == "llm_perturb" and f.get("op") == k and f.get("status") == "rejected")
        op_rows.append([f"`llm_{k}`", "LLM perturber (batch 3, pending audit)", f"{spec['category']}/{spec['subcategory']}", spec["severity"], acc, f"{acc}/{len(selected)} docs accepted; skipped {skipped}, rejected {rej}"])
    for k in DOC_STRESS_OPS:
        n_st = stress_counts.get(k, 0)
        op_rows.append([f"`{k}`", "doc-level stress", "varies", "varies", n_st, f"{n_st}/{len(selected)} docs"])
    lines.append(_md_table(["op", "kind", "MQM type", "severity", "applied rows", "notes"], op_rows))
    lines.append("")
    lines.append("## Usage (per kind)")
    lines.append("")
    lines.append(_md_table(["kind", "requests", "accepted", "skipped", "rejected", "input tokens", "output tokens", "cost USD"], [
        [k, v.get("requests", 0), v.get("accepted", 0), v.get("skipped", 0), v.get("rejected", 0), v.get("input_tokens", 0), v.get("output_tokens", 0), v.get("cost_usd", 0.0)]
        for k, v in usage["summary"].get("by_kind", {}).items()
    ]))
    lines.append("")
    if failures:
        lines.append("## Failures / skips (first 20)")
        lines.append("")
        lines.append(_md_table(["kind", "doc_id", "op", "status", "detail"], [
            [f.get("kind"), f.get("doc_id"), f.get("op"), f.get("status"), str(f.get("error") or f.get("reason") or f.get("problems") or "")[:140]]
            for f in failures[:20]
        ]))
        lines.append("")
    lines.append("## Label trust levels")
    lines.append("")
    lines.append(_md_table(["label_status", "meaning"], [
        ["gold_by_construction", "deterministic perturbations + doc-level stress: error type/severity/span/score fixed by construction"],
        ["clean_seed_assumed", "DEFAULT human post-edited CX translation; treated as clean seed (not guaranteed MQM-clean in reality)"],
        ["agent_claimed_improvement", "BETTER minimal edits with rationales; same-model claim, pending independent judge/human audit"],
        ["llm_generated_pending_audit", "LLM perturber edits: span exact by diff, but whether the requested error was truly introduced is pending audit"],
        ["unlabeled_proxy_only", "raw CX machine translation; no MQM label this iteration"],
    ]))
    lines.append("")
    lines.append("## Reproduce")
    lines.append("")
    lines.append("```powershell")
    lines.append("uv sync")
    lines.append("uv run pytest -q")
    lines.append("uv run synth-mqm build-dataset " + manifest.get("reproduce_args", ""))
    lines.append("uv run synth-mqm build-dataset " + manifest.get("reproduce_args_replay", ""))
    lines.append("```")
    lines.append("")
    lines.append("See `audit_sheet.csv` for the pending-audit items (BETTER docs + LLM-perturbed rows) and `manifest.json` for hashes/config/usage.")
    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _clip(text: str, limit: int = 500) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def write_audit_sheet(out_dir: Path, rows: list[dict[str, Any]]) -> None:
    """Export the pending-audit items (BETTER rows + LLM-perturbed rows) with usable context.

    BETTER rows get one line per claimed edit (all edits); LLM-perturbed rows get the edited
    sentence with the error span marked as [[...]] plus the original sentence with the changed
    region marked.
    """
    path = out_dir / "audit_sheet.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["record_id", "doc_id", "topic", "candidate_kind", "op", "edit_index", "label_status",
                    "mqm_type", "mqm_severity", "original_excerpt", "changed_excerpt",
                    "original_context_marked", "context_marked", "note", "audit_verdict", "audit_notes"])
        for r in rows:
            kind = r.get("candidate_kind")
            ann = r.get("annotations") or {}
            status = ann.get("label_status")
            rid, did, topic = r.get("record_id"), r.get("doc_id"), r.get("topic")
            if kind == "agent_improved":
                edits = r.get("edits") or []
                if not edits:
                    w.writerow([rid, did, topic, kind, "", "", status, "", "", "", "", "", "",
                                "0 edits claimed (target accepted as-is)", "", ""])
                    continue
                work = r.get("default_text") or ""
                for j, e in enumerate(edits, 1):
                    orig, new = str(e.get("original") or ""), str(e.get("improved") or "")
                    pos = work.find(orig)
                    if pos >= 0:
                        ctxt = (work[max(0, pos - 80):pos] + "[[" + orig + "]]"
                                + work[pos + len(orig):pos + len(orig) + 80])
                        work = work.replace(orig, new, 1)
                    else:
                        ctxt = "[[" + orig + "]]"
                    w.writerow([rid, did, topic, kind, "", j, status, str(e.get("category") or ""),
                                str(e.get("severity") or ""), _clip(orig), _clip(new), "", _clip(ctxt, 600),
                                _clip(str(e.get("reason") or ""), 400), "", ""])
            elif kind == "llm_perturbed":
                e = (ann.get("errors") or [{}])[0]
                llm = ann.get("llm") or {}
                edited_sent = str(llm.get("edited_sentence") or "")
                orig_sent = str(llm.get("original_sentence") or "")
                ctext = str(r.get("candidate_text") or "")
                ctx_edited = edited_sent
                pos = ctext.find(edited_sent) if edited_sent else -1
                if pos >= 0:
                    s_rel, e_rel = int(e.get("span_start", 0)) - pos, int(e.get("span_end", 0)) - pos
                    if 0 <= s_rel <= e_rel <= len(edited_sent):
                        ctx_edited = edited_sent[:s_rel] + "[[" + edited_sent[s_rel:e_rel] + "]]" + edited_sent[e_rel:]
                ctx_orig = orig_sent
                if orig_sent and edited_sent:
                    try:
                        from .llm_perturb import single_edit_region
                        o_s, o_e, _, _ = single_edit_region(orig_sent, edited_sent)
                        ctx_orig = orig_sent[:o_s] + "[[" + orig_sent[o_s:o_e] + "]]" + orig_sent[o_e:]
                    except Exception:
                        pass
                w.writerow([rid, did, topic, kind, r.get("op") or r.get("perturbation"), "", status,
                            str(e.get("type") or ""), str(e.get("severity") or ""),
                            _clip(str(e.get("original_span_text") or e.get("removed_text") or "")),
                            _clip(str(e.get("span_text") or "")), _clip(ctx_orig, 600), _clip(ctx_edited, 600),
                            _clip(str(e.get("note") or ""), 300), "", ""])


# --------------------------------------------------------------------------------------------
# Main builder
# --------------------------------------------------------------------------------------------


def build_dataset(args: argparse.Namespace) -> Path:
    t_start = time.time()
    repo_root = REPO_ROOT
    load_env(repo_root)
    lp = args.lp
    if "2" not in lp:
        raise SystemExit("--lp must look like 'en2is' (source2target)")
    src, tgt = lp.split("2", 1)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir) if args.out_dir else data_dir / "datasets" / args.name
    docs_path = Path(args.docs_jsonl) if args.docs_jsonl else data_dir / "pilot" / lp / "pilot_docs.jsonl"
    if not docs_path.exists():
        raise SystemExit(f"documents file not found: {docs_path}. Run scripts/run_pilot.py for the language pair first.")
    all_docs = [clean_doc_urls(json.loads(line)) for line in docs_path.open(encoding="utf-8")]
    pilot_summary: dict[str, Any] = {}
    ps_path = docs_path.parent / "summary.json"
    if ps_path.exists():
        try:
            pilot_summary = json.loads(ps_path.read_text(encoding="utf-8"))
        except Exception:
            pilot_summary = {}

    # -- 1. topic selection -------------------------------------------------------------------
    topics_raw = args.topics
    topics: list[str] | None = None
    auto_topics = False
    if topics_raw is not None:
        tr = topics_raw.strip()
        low = tr.lower()
        if low == "auto":
            auto_topics = True
        elif low in ("none", "null"):
            if not args.doc_ids:
                raise SystemExit("--topics none/null requires --doc-ids (use 'auto' for automatic distinct-topic selection)")
        elif tr:
            topics = list(dict.fromkeys(t.strip() for t in tr.split(",") if t.strip()))
    doc_ids = list(dict.fromkeys(x.strip() for x in args.doc_ids.split(",") if x.strip())) if args.doc_ids else None
    if topics is None and doc_ids is None and not auto_topics:
        topics = list(DEFAULT_TOPICS)
    cache_dir = data_dir / "cache"
    wiki_cache = cache_dir / "wiki_meta"
    try:
        selected, sel_info = select_diverse_docs(
            all_docs, topics=topics, n_docs=args.num_docs, cache_dir=wiki_cache, doc_ids=doc_ids,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if not selected:
        raise SystemExit("No documents selected. Check --topics/--doc-ids and the documents file.")
    if sel_info.get("unfilled_topics"):
        print(f"[warn] topics with no matching document: {sel_info['unfilled_topics']}; filled with fallback docs if possible.", flush=True)
    print(f"[select] {len(selected)} docs: " + ", ".join(f"{d['doc_id']} ({d.get('topic')} / {d.get('primary_topic')}, {d['stats'].get('source_words')}w)" for d in selected), flush=True)

    # -- 2. backend ---------------------------------------------------------------------------
    if args.no_llm:
        # Deterministic-only build: never construct an API client (works without a key/network).
        backend = _NoLLMBackend()
    else:
        backend = make_backend(args, cache_dir / "llm", repo_root)
    print(f"[llm] backend={backend.name} model={backend.model}" + (f" source={getattr(backend, 'source', None)}" if backend.name == "replay" else ""), flush=True)

    calls: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []

    # -- 3. deterministic + doc-level candidates ----------------------------------------------
    pools = build_pools(selected, args.seed)
    det_rows = build_deterministic_rows(selected, pools, src, tgt, args.seed)
    stress_rows = make_doc_stress_rows(lp, selected, args.seed)
    rows.extend(det_rows)
    rows.extend(stress_rows)
    print(f"[base] deterministic rows={len(det_rows)} doc_stress rows={len(stress_rows)}", flush=True)

    # -- 4. LLM stages ------------------------------------------------------------------------
    llm_ops: list[str] = []
    ops_raw = (args.llm_ops or "").strip()
    if ops_raw and ops_raw.lower() not in ("none", "off"):
        if ops_raw.lower() == "all":
            llm_ops = list(LLM_OPS)
        else:
            llm_ops = list(dict.fromkeys(x.strip() for x in ops_raw.split(",") if x.strip()))
            bad = [x for x in llm_ops if x not in LLM_OPS]
            if bad:
                raise SystemExit(f"Unknown --llm-ops: {bad}. Valid: {list(LLM_OPS)}")
    if not args.no_llm:
        improve_rows: list[dict[str, Any]] = []
        try:
            improve_rows = run_llm_improvements(
                backend, selected, lp, src, tgt, max_output_tokens=args.improve_max_output_tokens, calls=calls, failures=failures,
            )
            rows.extend(improve_rows)
            print(f"[llm] BETTER accepted {len(improve_rows)}/{len(selected)} docs", flush=True)
            llm_rows = run_llm_perturbations(
                backend, selected, lp, src, tgt, ops=llm_ops, seed=args.seed,
                max_output_tokens=args.perturb_max_output_tokens, calls=calls, failures=failures,
            )
            rows.extend(llm_rows)
            print(f"[llm] WORSE LLM-perturbed accepted {len(llm_rows)} rows across {len(selected)} docs", flush=True)
        except LLMError as exc:
            # Fatal API/config error: abort without writing a half dataset. (Replay missing entries / 401 land here.)
            print(f"\n[LLM ERROR] {type(exc).__name__}: {exc}", flush=True)
            if backend.name.startswith("openai"):
                print("Hint: check OPENAI_API_KEY in .env (an expired/invalid key gives 401), or run with "
                      "--backend replay --replay-file <fixture.jsonl> for an offline build.", flush=True)
            raise
    else:
        print("[llm] --no-llm set: skipping BETTER and LLM-perturbed tiers", flush=True)

    # -- 5. add topics, canonical sort --------------------------------------------------------
    topic_by_doc = {d["doc_id"]: d.get("topic") for d in selected}
    doc_order = {d["doc_id"]: i for i, d in enumerate(selected)}
    for r in rows:
        r["topic"] = topic_by_doc.get(r["doc_id"])
        r.setdefault("schema_version", SCHEMA_VERSION)
    rows.sort(key=lambda r: (doc_order.get(r.get("doc_id"), 999), KIND_ORDER.get(r.get("candidate_kind"), 99),
                             str(r.get("perturbation") or r.get("op") or ""), str(r.get("record_id") or "")))

    # -- 6. write outputs (staged; final dir replaced only when the build is complete) --------
    final_out_dir = out_dir
    final_out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{final_out_dir.name}.staging-", dir=str(final_out_dir.parent)))
    try:
        usage, manifest = _write_outputs(
            stage, final_out_dir, args=args, backend=backend, selected=selected, all_docs=all_docs,
            pilot_summary=pilot_summary, sel_info=sel_info, lp=lp, docs_path=docs_path, data_dir=data_dir,
            topics=topics, doc_ids=doc_ids, llm_ops=llm_ops, rows=rows, calls=calls, failures=failures,
            t_start=t_start,
        )
        # Render the HTML reader inside staging: a reader failure aborts the build (no half dataset).
        from .reader import render_reader
        render_reader(lp, stage)
        _finalize_staging(stage, final_out_dir)
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)

    print(f"[done] {final_out_dir} | rows={len(rows)} | backend={backend.name} | cost_usd={usage['summary']['cost_usd']} | elapsed={time.time() - t_start:.1f}s", flush=True)
    return final_out_dir


def _finalize_staging(stage: Path, out_dir: Path) -> None:
    """Move a fully written staging dir into place; keep the old dir until the swap succeeds."""
    backup: Path | None = None
    if out_dir.exists():
        backup = out_dir.with_name(f"{out_dir.name}.old-{os.getpid()}")
        if backup.exists():
            shutil.rmtree(backup)
        os.replace(out_dir, backup)
    try:
        os.replace(stage, out_dir)
    except Exception:
        if backup is not None and backup.exists() and not out_dir.exists():
            os.replace(backup, out_dir)
        raise
    if backup is not None:
        shutil.rmtree(backup, ignore_errors=True)


def _write_outputs(
    out_dir: Path, final_out_dir: Path, *, args: argparse.Namespace, backend, selected: list[dict[str, Any]],
    all_docs: list[dict[str, Any]], pilot_summary: dict[str, Any], sel_info: dict[str, Any], lp: str,
    docs_path: Path, data_dir: Path, topics: list[str] | None, doc_ids: list[str] | None, llm_ops: list[str],
    rows: list[dict[str, Any]], calls: list[dict[str, Any]], failures: list[dict[str, Any]], t_start: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Write all dataset files into `out_dir` (a staging directory). Returns (usage, manifest)."""
    docs_out = out_dir / "documents.jsonl"
    with docs_out.open("w", encoding="utf-8") as fh:
        for d in selected:
            d2 = dict(d)
            d2["schema_version"] = SCHEMA_VERSION
            fh.write(json.dumps(d2, ensure_ascii=False) + "\n")
    cand_out = out_dir / "candidates.jsonl"
    with cand_out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # usage summary
    by_kind: dict[str, dict[str, Any]] = {}

    def _kd(kind: str) -> dict[str, Any]:
        return by_kind.setdefault(kind, {"requests": 0, "accepted": 0, "skipped": 0, "rejected": 0, "input_tokens": 0,
                                         "cached_input_tokens": 0, "cache_write_tokens": 0, "output_tokens": 0,
                                         "reasoning_tokens": 0, "total_tokens": 0, "cost_usd": 0.0})

    unpriced_calls = 0
    for c in calls:
        kd = _kd(c.get("kind") or "?")
        kd["requests"] += 1
        status = c.get("status")
        if status == "accepted":
            kd["accepted"] += 1
        elif status == "skipped":
            kd["skipped"] += 1
        elif status == "rejected":
            kd["rejected"] += 1
        u = c.get("usage") or {}
        for key in ("input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens", "reasoning_tokens", "total_tokens"):
            kd[key] += int(u.get(key, 0) or 0)
        if c.get("cost_usd") is None and any(int(u.get(k, 0) or 0) for k in ("input_tokens", "output_tokens", "total_tokens")):
            unpriced_calls += 1  # model not in the price table -> cost unknown, never silently $0
        kd["cost_usd"] = round(kd["cost_usd"] + float(c.get("cost_usd") or 0.0), 8)
    for f in failures:
        if f.get("request_id") is None:  # e.g. skipped_no_sentence (no API call)
            kd = _kd(f.get("kind") or "?")
            kd["requests"] += 1
            kd["skipped"] += 1
    summary_usage = {
        "requests": sum(v["requests"] for v in by_kind.values()),
        "accepted": sum(v["accepted"] for v in by_kind.values()),
        "skipped": sum(v["skipped"] for v in by_kind.values()),
        "rejected": sum(v["rejected"] for v in by_kind.values()),
        "cached_hits": sum(1 for c in calls if c.get("cached")),
        "input_tokens": sum(int((c.get("usage") or {}).get("input_tokens", 0) or 0) for c in calls),
        "cached_input_tokens": sum(int((c.get("usage") or {}).get("cached_input_tokens", 0) or 0) for c in calls),
        "cache_write_tokens": sum(int((c.get("usage") or {}).get("cache_write_tokens", 0) or 0) for c in calls),
        "output_tokens": sum(int((c.get("usage") or {}).get("output_tokens", 0) or 0) for c in calls),
        "reasoning_tokens": sum(int((c.get("usage") or {}).get("reasoning_tokens", 0) or 0) for c in calls),
        "total_tokens": sum(int((c.get("usage") or {}).get("total_tokens", 0) or 0) for c in calls),
        "cost_usd": round(sum(float(c.get("cost_usd") or 0.0) for c in calls), 8),
        "cost_complete": unpriced_calls == 0,
        "unpriced_calls": unpriced_calls,
        "batch_requests": sum(1 for c in calls if c.get("batch")),
        "by_kind": by_kind,
    }
    usage = {"summary": summary_usage, "calls": calls, "failures": failures}
    (out_dir / "usage.json").write_text(json.dumps(usage, ensure_ascii=False, indent=1), encoding="utf-8")
    with (out_dir / "failures.jsonl").open("w", encoding="utf-8") as fh:
        for f in failures:
            fh.write(json.dumps(f, ensure_ascii=False) + "\n")
    write_audit_sheet(out_dir, rows)

    # manifest (also embeds the summary block the HTML reader expects)
    snapshot = pilot_summary.get("snapshot")
    pilot_funnel = pilot_summary.get("funnel") or {}
    funnel = {
        "docs_in_pilot": pilot_funnel.get("docs_in_pilot", len(all_docs)),
        "docs_passing_filters": pilot_funnel.get("docs_passing_filters", len(all_docs)),
        "docs_reconstructed": pilot_funnel.get("docs_reconstructed", len(all_docs)),
        "docs_selected": len(selected),
    }
    selected_stats = compute_selected_stats(selected)
    by_kind = dict(Counter(r.get("candidate_kind") for r in rows))
    by_status = dict(Counter((r.get("annotations") or {}).get("label_status", "?") for r in rows))
    by_topic = dict(Counter(r.get("topic") for r in rows))
    replay_source = getattr(backend, "source", None) if backend.name == "replay" else None
    batch_history = list(getattr(backend, "batch_history", None) or [])
    batch_ids = sorted({str(b.get("batch_id")) for b in batch_history if b.get("batch_id")})
    provider_labels = sorted({str(c.get("provider") or "") for c in calls if c.get("provider")})
    model_labels = sorted({str(c.get("model") or "") for c in calls if c.get("model")})
    manifest: dict[str, Any] = {
        "name": args.name,
        "pipeline_version": __version__,
        "schema_version": SCHEMA_VERSION,
        "created_utc": utc_now_iso(),
        "elapsed_sec": round(time.time() - t_start, 2),
        "lang_pair": lp,
        "seed": args.seed,
        "docs_jsonl": str(docs_path),
        "snapshot": snapshot,
        "funnel": funnel,
        "selected_stats": selected_stats,
        "license": "CC BY-SA 4.0 (Wikipedia articles + Wikimedia Content Translation corpora; attribution via source/target URLs, titles and publishedDate)",
        "topics_requested": sel_info.get("requested_topics"),
        "selection": sel_info,
        "docs": [
            {"doc_id": d["doc_id"], "topic": d.get("topic"), "primary_topic": d.get("primary_topic"),
             "source_title": (d.get("meta") or {}).get("sourceTitle"), "target_title": (d.get("meta") or {}).get("targetTitle"),
             "source_url": (d.get("meta") or {}).get("sourceURL"), "target_url": (d.get("meta") or {}).get("targetURL"),
             "source_revision_id": (d.get("meta") or {}).get("sourceRevisionId"),
             "target_revision_id": (d.get("meta") or {}).get("targetRevisionId"),
             "published_date": (d.get("meta") or {}).get("publishedDate"),
             "source_words": d["stats"].get("source_words"), "target_words": d["stats"].get("target_words"),
             "sections": d["stats"].get("n_source_sections"), "mt_engines": d["stats"].get("mt_engines"),
             "prose_ratio": d["stats"].get("prose_ratio") or (round(_prose(d), 3) if (d.get("target_text") is not None) else None),
             "wiki": d.get("wiki")}
            for d in selected
        ],
        "config": {
            "backend": backend.name, "model": backend.model,
            "reasoning_effort": getattr(args, "reasoning_effort", None) if backend.name.startswith("openai") else None,
            "llm_ops": llm_ops if not args.no_llm else [], "no_llm": bool(args.no_llm),
            "batch_poll_interval": getattr(args, "batch_poll_interval", None) if backend.name == "openai-batch" else None,
            "batch_timeout": getattr(args, "batch_timeout", None) if backend.name == "openai-batch" else None,
            "improve_max_output_tokens": args.improve_max_output_tokens, "perturb_max_output_tokens": args.perturb_max_output_tokens,
            "topics": topics, "doc_ids": doc_ids, "num_docs": args.num_docs, "docs_jsonl": str(docs_path),
            "data_dir": str(data_dir), "out_dir": str(final_out_dir), "seed": args.seed,
            "replay_file": str(args.replay_file) if getattr(args, "replay_file", None) else None,
            "replay_provider": getattr(args, "replay_provider", None), "replay_model": getattr(args, "replay_model", None),
        },
        "prompt_versions": {"improve": IMPROVE_PROMPT_VERSION, "perturb": PERTURB_PROMPT_VERSION},
        "llm": {
            "backend": backend.name, "model": backend.model,
            "provider": provider_labels[0] if len(provider_labels) == 1 else (provider_labels or None),
            "models_in_rows": model_labels,
            "replay_source": replay_source,
            "price_table_date": PRICE_TABLE_DATE,
            "requests": summary_usage["requests"], "accepted": summary_usage["accepted"], "skipped": summary_usage["skipped"],
            "rejected": summary_usage["rejected"], "cached_hits": summary_usage["cached_hits"],
            "input_tokens": summary_usage["input_tokens"], "cached_input_tokens": summary_usage["cached_input_tokens"],
            "cache_write_tokens": summary_usage["cache_write_tokens"],
            "output_tokens": summary_usage["output_tokens"], "reasoning_tokens": summary_usage["reasoning_tokens"],
            "cost_usd": summary_usage["cost_usd"], "cost_complete": summary_usage["cost_complete"],
            "unpriced_calls": summary_usage["unpriced_calls"],
            "batch": backend.name == "openai-batch" or bool(batch_ids),
            "batch_ids": batch_ids, "batches": batch_history,
            "batch_requests": summary_usage["batch_requests"],
            "resumed_batch_ids": sorted({str(b) for b in (getattr(backend, "_resumed_ids", None) or [])}),
            "cost_basis": "batch (50% off standard rates; cache writes 1.25x input)" if backend.name == "openai-batch" else "standard (cache writes 1.25x input)",
        },
        "counts": {"total_candidates": len(rows), "by_kind": by_kind, "by_label_status": by_status, "by_topic": by_topic},
    }
    manifest["reproduce_args"] = _reproduce_args(args, lp, docs_path, replay=False, out_dir=final_out_dir, data_dir=data_dir)
    manifest["reproduce_args_replay"] = _reproduce_args(args, lp, docs_path, replay=True, out_dir=final_out_dir, data_dir=data_dir)
    # files: hashes (computed for docs/candidates after first manifest write; manifest can't hash itself)
    files_info = {}
    for fname in ("documents.jsonl", "candidates.jsonl"):
        p = out_dir / fname
        files_info[fname] = {"rows": sum(1 for _ in p.open(encoding="utf-8")), "bytes": p.stat().st_size, "sha256": sha256_file(p)}
    manifest["files"] = files_info
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # data license / attribution file
    (out_dir / "LICENSE-DATA.md").write_text(
        "# Data license and attribution\n\n"
        "The documents and derived candidates in this dataset are derived from Wikipedia articles and the Wikimedia "
        "Content Translation (CX) corpora, which are licensed under **Creative Commons Attribution-ShareAlike 4.0 International "
        "(CC BY-SA 4.0)** (https://creativecommons.org/licenses/by-sa/4.0/).\n\n"
        "Attribution: Wikipedia contributors; source/target article URLs, titles and revision IDs are recorded in "
        "`documents.jsonl` and `manifest.json` for every document. Changes: translations were machine-translated/post-edited "
        "via Wikipedia Content Translation, then synthetically perturbed, improved (LLM) and/or stress-tested by this pipeline.\n\n"
        "Any redistribution of the text (including `reader.html`) must preserve attribution and the CC BY-SA 4.0 license.\n",
        encoding="utf-8",
    )

    write_report(out_dir, manifest, selected, rows, usage, failures)
    return usage, manifest


def _prose(d: dict[str, Any]) -> float:
    try:
        from .perturb import prose_ratio
        return prose_ratio(d.get("target_text") or "")
    except Exception:
        return 0.0


def _reproduce_args(args: argparse.Namespace, lp: str, docs_path: Path, *, replay: bool,
                    out_dir: Path | None = None, data_dir: Path | None = None) -> str:
    parts = [f"--lp {lp}", f"--name {args.name}"]
    if args.topics is not None:
        parts.append(f'--topics "{args.topics}"')
    if args.doc_ids:
        parts.append(f'--doc-ids "{args.doc_ids}"')
    if args.docs_jsonl:
        parts.append(f'--docs-jsonl "{args.docs_jsonl}"')
    if out_dir is not None and getattr(args, "out_dir", None):
        parts.append(f'--out-dir "{out_dir}"')
    if data_dir is not None and getattr(args, "data_dir", None) and \
            Path(data_dir).resolve() != (REPO_ROOT / "data").resolve():
        parts.append(f'--data-dir "{data_dir}"')
    if getattr(args, "seed", 13) != 13:
        parts.append(f"--seed {args.seed}")
    if getattr(args, "num_docs", 5) != 5:
        parts.append(f"--num-docs {args.num_docs}")
    if getattr(args, "improve_max_output_tokens", 8000) != 8000:
        parts.append(f"--improve-max-output-tokens {args.improve_max_output_tokens}")
    if getattr(args, "perturb_max_output_tokens", 1024) != 1024:
        parts.append(f"--perturb-max-output-tokens {args.perturb_max_output_tokens}")
    if getattr(args, "max_semantic_retries", 2) != 2:
        parts.append(f"--max-semantic-retries {args.max_semantic_retries}")
    if getattr(args, "llm_ops", None) and args.llm_ops != "all":
        parts.append(f'--llm-ops "{args.llm_ops}"')
    if getattr(args, "no_llm", False):
        parts.append("--no-llm")
    if replay:
        if getattr(args, "replay_file", None):
            parts.append(
                f'--backend replay --replay-file "{args.replay_file}" '
                f"--replay-provider {getattr(args, 'replay_provider', 'replay')} "
                f"--replay-model {getattr(args, 'replay_model', 'replay')}"
            )
        else:
            parts.append("--backend replay --replay-file <fixture.jsonl>")
    else:
        kind = (getattr(args, "backend", None) or "openai").lower()
        backend_flag = "openai-batch" if kind in ("openai-batch", "batch") else "openai"
        parts.append(
            f"--backend {backend_flag} --model {resolve_configured_model(getattr(args, 'model', None))} "
            f"--reasoning-effort {getattr(args, 'reasoning_effort', None) or 'low'}"
        )
        if backend_flag == "openai-batch":
            poll = getattr(args, "batch_poll_interval", 10.0)
            timeout = getattr(args, "batch_timeout", 86400.0)
            if poll != 10.0:
                parts.append(f"--batch-poll-interval {poll}")
            if timeout != 86400.0:
                parts.append(f"--batch-timeout {timeout}")
    return " ".join(parts)
