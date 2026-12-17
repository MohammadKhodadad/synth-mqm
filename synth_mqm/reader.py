"""Human-readable HTML reader for pilot folders and generated datasets.

Two layouts are supported:
* pilot folder (`data/pilot/<lp>/`): pilot_docs.jsonl + pilot_candidates.jsonl (+ optional
  agent_improved.jsonl / llm_perturbed_candidates.jsonl / doc_stress_candidates.jsonl) + summary.json
* dataset folder (`data/datasets/<name>/`): documents.jsonl + candidates.jsonl + manifest.json

Usage:
    python scripts/make_reader.py --lp en2is [--dataset-dir data/datasets/<name>]
"""

from __future__ import annotations

import argparse
import html
import json
from collections import Counter
from pathlib import Path
from typing import Any

from . import __version__
from .doc_stress import DOC_STRESS_OPS
from .llm_perturb import LLM_OPS
from .perturb import PERTURBATIONS, split_sentences
from .render import annotation_line

CSS = """
:root { --bg:#f7f7f5; --card:#fff; --ink:#1f2328; --muted:#6b7280; --line:#e3e5e8;
        --accent:#1a5fb4; --mark:#ffe08a; --del:#ffd0d0; --major:#b45309; --minor:#2563eb; --critical:#b91c1c; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.55 -apple-system, "Segoe UI", Roboto, Arial, sans-serif; }
header.top { background:#14213d; color:#fff; padding:26px 34px 20px; }
header.top h1 { margin:0 0 6px; font-size:24px; letter-spacing:-.2px; }
header.top p { margin:4px 0; color:#c9d3e6; font-size:13.5px; }
.wrap { max-width: 1560px; margin: 0 auto; padding: 22px 30px 80px; }
.grid2 { display:grid; grid-template-columns: 320px 1fr; gap: 24px; align-items:start; }
@media (max-width: 1100px) { .grid2 { grid-template-columns: 1fr; } }
aside.toc { position: sticky; top: 14px; background: var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 14px 10px; max-height: calc(100vh - 40px); overflow:auto; }
aside.toc h3 { margin:0 0 8px; font-size:13px; text-transform:uppercase; letter-spacing:.06em; color:var(--muted); }
aside.toc ol { margin:0; padding-left:20px; }
aside.toc li { margin:5px 0; }
aside.toc a { color: var(--accent); text-decoration:none; }
aside.toc a:hover { text-decoration:underline; }
aside.toc .w { color: var(--muted); font-size:12px; }
button { cursor:pointer; border:1px solid var(--line); background:#fff; border-radius:7px; padding:6px 10px; font-size:13px; }
button:hover { background:#f0f2f5; }
.controls { display:flex; gap:10px; margin-bottom:14px; flex-wrap:wrap; }
.stats { display:flex; gap:10px; flex-wrap:wrap; margin: 8px 0 18px; }
.stat { background:var(--card); border:1px solid var(--line); border-radius:9px; padding:10px 14px; min-width:130px; }
.stat .v { font-size:20px; font-weight:650; }
.stat .l { font-size:12px; color:var(--muted); }
details.doc { background:var(--card); border:1px solid var(--line); border-radius:12px; margin: 0 0 18px; overflow:hidden; }
details.doc > summary { cursor:pointer; padding:16px 20px; list-style:none; display:flex; gap:12px; align-items:baseline; flex-wrap:wrap; }
details.doc > summary::-webkit-details-marker { display:none; }
details.doc > summary .arrow { transition: transform .15s; display:inline-block; color:var(--muted); }
details.doc[open] > summary .arrow { transform: rotate(90deg); }
details.doc > summary h2 { margin:0; font-size:19px; display:inline; }
details.doc .body { padding: 4px 20px 22px; border-top:1px solid var(--line); }
.badges { display:flex; gap:6px; flex-wrap:wrap; margin: 10px 0 12px; }
.badge { font-size:12px; background:#eef2f7; color:#334155; border-radius:999px; padding:3px 9px; border:1px solid #dbe3ee; }
.badge.eng { background:#eefaf2; border-color:#cdebd8; color:#166534; }
.badge.pe { background:#fff7e6; border-color:#f3dfb5; color:#92400e; }
.links a { color:var(--accent); text-decoration:none; font-size:13.5px; margin-right:14px; }
.links a:hover { text-decoration:underline; }
h3.sec-title { font-size:14px; text-transform:uppercase; letter-spacing:.06em; color:var(--muted); margin: 20px 0 8px; }
.sec { border:1px solid var(--line); border-radius:9px; margin-bottom:10px; overflow:hidden; background:#fff; }
.sec-h { font-size:12px; color:var(--muted); padding:5px 11px; background:#f6f8fa; border-bottom:1px solid var(--line); font-family: ui-monospace, Consolas, monospace; }
.tri { display:grid; grid-template-columns: 1fr 1fr 1fr; }
@media (max-width: 1000px) { .tri { grid-template-columns: 1fr; } }
.col { padding: 10px 13px 12px; border-right:1px solid var(--line); min-width:0; }
.col:last-child { border-right:none; }
.col-h { font-size:11.5px; font-weight:650; text-transform:uppercase; letter-spacing:.05em; color:var(--muted); margin-bottom:5px; }
.col.src .col-h { color:#475569; } .col.mt .col-h { color:#9a3412; } .col.pe .col-h { color:#166534; }
.txt { white-space: pre-wrap; font-size:13.8px; line-height:1.5; overflow-wrap:anywhere; }
.txt.empty { color:#9ca3af; font-style:italic; }
.cand { border:1px solid var(--line); border-radius:9px; padding: 10px 13px 11px; margin-bottom:9px; background:#fff; }
.cand-head { display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin-bottom:6px; font-size:13px; }
code.op { background:#111827; color:#f9fafb; padding:2px 7px; border-radius:5px; font-size:12.5px; }
.pill { border-radius:999px; padding:2px 9px; font-size:12px; font-weight:600; border:1px solid; }
.pill.major { background:#fff4e5; color:var(--major); border-color:#f5d5a8; }
.pill.minor { background:#eef4ff; color:var(--minor); border-color:#c9d8f5; }
.pill.critical { background:#feecec; color:var(--critical); border-color:#f3c1c1; }
.weight { color:var(--muted); font-size:12.5px; }
.ctx { font-size:14px; line-height:1.6; margin: 4px 0 5px; }
mark { background:var(--mark); padding: 1px 2px; border-radius:3px; font-weight:600; }
mark.del { background:var(--del); font-weight:600; }
.cand .meta { font-size:12.5px; color:var(--muted); }
.cand pre { margin:6px 0 0; background:#f6f8fa; border:1px solid var(--line); border-radius:6px; padding:6px 9px; font-size:12px; overflow-x:auto; white-space:pre-wrap; }
.note { background:#fff8e6; border:1px solid #f3dfb5; color:#7c4a03; border-radius:9px; padding:10px 13px; font-size:13.5px; margin: 10px 0 16px; }
footer { color:var(--muted); font-size:12.5px; margin-top:30px; }
.ladder { display:grid; grid-template-columns: repeat(3, 1fr); gap:10px; margin: 12px 0 6px; }
@media (max-width: 900px) { .ladder { grid-template-columns: 1fr; } }
.tier { border-radius:9px; padding:9px 12px; border:1px solid var(--line); background:#fff; }
.tier.better { background:#eefaf2; border-color:#bfe6cc; }
.tier.default { background:#f3f6fb; border-color:#cfdcee; }
.tier.worse { background:#fff4f0; border-color:#f3cdbf; }
.tier-h { font-size:12px; font-weight:750; letter-spacing:.07em; }
.tier.better .tier-h { color:#166534; } .tier.default .tier-h { color:#1e3a8a; } .tier.worse .tier-h { color:#9a3412; }
.tier-t { font-size:13.5px; margin-top:2px; } .tier-d { font-size:12px; color:var(--muted); }
.badge.better { background:#eefaf2; border-color:#bfe6cc; color:#166534; }
table.edits { width:100%; border-collapse:collapse; font-size:13.2px; margin:8px 0 4px; }
table.edits th { text-align:left; font-size:11.5px; text-transform:uppercase; letter-spacing:.05em; color:var(--muted); padding:5px 8px; border-bottom:1px solid var(--line); }
table.edits td { vertical-align:top; padding:7px 8px; border-bottom:1px solid var(--line); }
del { background:#feecec; color:#8a1c1c; text-decoration:line-through; padding:0 2px; border-radius:3px; }
ins { background:#e6f7ea; color:#14532d; text-decoration:none; padding:0 2px; border-radius:3px; font-weight:600; }
"""


def esc(s: Any) -> str:
    return html.escape("" if s is None else str(s))


def context_html(text: str, err: dict[str, Any], width: int = 220) -> str:
    """Return escaped context around the error with the perturbed span highlighted."""
    s, e = err["span_start"], err["span_end"]
    target = None
    for sent in split_sentences(text):
        if sent.start <= s <= sent.end and len(sent.text) >= 20:
            target = sent
            break
    if target is None:
        a, b = max(0, s - width), min(len(text), e + width)
        prefix, suffix = text[a:s], text[e:b]
        if a > 0:
            prefix = "…" + prefix
        if b < len(text):
            suffix = suffix + "…"
    else:
        prefix, suffix = text[target.start:s], text[e:target.end]
        if len(prefix) > width:
            prefix = "…" + prefix[-width:]
        if len(suffix) > width:
            suffix = suffix[:width] + "…"
    mid = text[s:e]
    if mid:
        marked = f"<mark>{esc(mid)}</mark>"
    else:
        removed = err.get("removed_text") or ""
        shown = removed[:180] + ("…" if len(removed) > 180 else "")
        marked = f"<mark class=\"del\">⟦removed: {esc(shown)}⟧</mark>"
    return esc(prefix) + marked + esc(suffix)


def render_reader(lp: str, out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    dataset_mode = (out_dir / "documents.jsonl").exists() and (out_dir / "candidates.jsonl").exists()
    if dataset_mode:
        docs = [json.loads(line) for line in (out_dir / "documents.jsonl").open(encoding="utf-8")]
        rows = [json.loads(line) for line in (out_dir / "candidates.jsonl").open(encoding="utf-8")]
        summary = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        improved: dict[str, dict[str, Any]] = {
            r["doc_id"]: r for r in rows if r.get("candidate_kind") == "agent_improved"
        }
        if not lp or lp == "dataset":
            lp = summary.get("lang_pair") or "dataset"
    else:
        docs = [json.loads(line) for line in (out_dir / "pilot_docs.jsonl").open(encoding="utf-8")]
        rows = [json.loads(line) for line in (out_dir / "pilot_candidates.jsonl").open(encoding="utf-8")]
        for extra_name in ("llm_perturbed_candidates.jsonl", "doc_stress_candidates.jsonl"):
            extra_path = out_dir / extra_name
            if extra_path.exists():
                rows.extend(json.loads(line) for line in extra_path.open(encoding="utf-8"))
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        improved_path = out_dir / "agent_improved.jsonl"
        improved = {}
        if improved_path.exists():
            improved = {r["doc_id"]: r for r in (json.loads(line) for line in improved_path.open(encoding="utf-8"))}
    llm_meta: dict[str, Any] = (summary.get("llm") or {}) if dataset_mode else {}
    kind_counts = Counter(r.get("candidate_kind", "?") for r in rows)
    src_lang = lp.split("2")[0]
    tgt_lang = lp.split("2")[1]

    by_doc: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_doc.setdefault(r["doc_id"], []).append(r)

    funnel = summary["funnel"]
    sel = summary["selected_stats"]
    parts: list[str] = []
    parts.append("<!doctype html><html lang='en'><head><meta charset='utf-8'>")
    parts.append(f"<title>synth-mqm {'dataset' if dataset_mode else 'pilot'} reader — {lp}</title><style>{CSS}</style></head><body>")
    parts.append("<header class='top'>")
    parts.append(f"<h1>synth-mqm {'dataset' if dataset_mode else 'pilot'} reader — {esc(lp)}</h1>")
    pilot_n = funnel.get("docs_in_pilot", len(docs))
    anchored = summary.get("dataset_type") == "anchored"
    kind_labels = [
        ("anchor_clean", "English anchor (clean reference)"),
        ("anchor_perturbed", "English anchor perturbed (gold)"),
        ("anchor_doc_stress", "English anchor doc-level stress"),
        ("cx_pe", "clean PE"),
        ("cx_mt", "raw MT (unlabeled)"),
        ("agent_improved", "BETTER (claimed improvements)"),
        ("perturbed", "deterministic/anchored perturbed (gold)"),
        ("llm_perturbed", "LLM-perturbed (pending audit)"),
        ("doc_stress", "doc-level stress variants"),
    ]
    kind_bits = [f"{kind_counts[k]} {label}" for k, label in kind_labels if kind_counts.get(k)]
    parts.append(
        f"<p>Wikipedia Content Translation corpus (snapshot {esc(summary.get('snapshot'))}) · "
        f"{len(docs)} selected docs (pilot pool {pilot_n} docs; {funnel['docs_passing_filters']} passing filters, {funnel['docs_reconstructed']} reconstructed) · "
        f"{len(rows)} candidate rows — " + ", ".join(kind_bits) + "</p>")
    if anchored:
        parts.append(
            f"<p><b>ANCHORED dataset</b> — anchor language: <b>{esc(summary.get('anchor_lang'))}</b> · target languages: "
            f"<b>{esc(', '.join(summary.get('languages') or []))}</b> · {len(summary.get('anchors') or [])} anchors · "
            "English anchor has clean + perturbed English rows and <b>no BETTER (improvement) tier</b>; target languages have "
            "BETTER improvements against the English anchor + anchored/local perturbations.</p>")
    if dataset_mode:
        backend = llm_meta.get("backend")
        provider = llm_meta.get("provider")
        if isinstance(provider, list):
            provider = ", ".join(str(x) for x in provider)
        prov_text = (
            f"LLM tiers: backend {backend} · model label {llm_meta.get('model') or 'n/a'} · "
            f"provider {provider or 'n/a (no LLM calls)'} · requests {llm_meta.get('requests', 0)} "
            f"(accepted {llm_meta.get('accepted', 0)}, skipped {llm_meta.get('skipped', 0)}, rejected {llm_meta.get('rejected', 0)})"
        )
        if backend == "replay":
            prov_text += " — REPLAY: recorded/offline responses, NOT live API calls"
            if llm_meta.get("replay_source"):
                prov_text += f" (source: {llm_meta.get('replay_source')})"
        parts.append(f"<p class='provenance' style='color:#fde68a;font-weight:600'>{esc(prov_text)}</p>")
    parts.append("<p>Texts are CC BY-SA 4.0 (Wikipedia / Wikimedia Content Translation). Every doc links to its source and target article. "
                 "Perturbations edit a copy of the human post-edited target; the raw MT column is unlabeled (no LLM judge run yet).</p>")
    parts.append("</header><div class='wrap'>")

    if improved or kind_counts.get("llm_perturbed") or kind_counts.get("doc_stress"):
        parts.append(
            "<div class='note'><b>Quality ladder per document:</b> "
            "<b>BETTER</b> (agent-improved translation, minimal edits with rationales; claimed, pending independent judge) → "
            "<b>DEFAULT</b> (published human post-edited CX translation, assumed clean seed) → "
            "<b>WORSE</b> (copies of DEFAULT with MQM errors: batch 1–2 deterministic ops = exact gold labels; "
            "batch 3 LLM-perturbed ops for language-dependent error types = exact span by diff, <i>pending audit</i>; "
            "doc-level stress variants = whole-document failure modes, gold by construction). "
            "The raw MT column in the tri-view is the original CX machine translation (unlabeled, proxy stats only).</div>"
        )

    # Stat cards
    def st_card(v: str, label: str) -> str:
        return f"<div class='stat'><div class='v'>{esc(v)}</div><div class='l'>{esc(label)}</div></div>"

    parts.append("<div class='stats'>")
    parts.append(st_card(str(len(docs)), "docs in dataset"))
    if anchored:
        parts.append(st_card(str(len(summary.get("anchors") or [])), "anchors"))
    parts.append(st_card(str(funnel.get("docs_in_pilot", len(docs))), "docs in pilot pool"))
    parts.append(st_card(str(len(rows)), "candidate rows"))
    parts.append(st_card(str(kind_counts.get("perturbed", 0) + kind_counts.get("anchor_perturbed", 0)), "gold deterministic perturbed"))
    if kind_counts.get("llm_perturbed"):
        parts.append(st_card(str(kind_counts.get("llm_perturbed", 0)), "LLM-perturbed (pending audit)"))
    if kind_counts.get("doc_stress") or kind_counts.get("anchor_doc_stress"):
        parts.append(st_card(str(kind_counts.get("doc_stress", 0) + kind_counts.get("anchor_doc_stress", 0)), "doc-level stress variants"))
    sw = sel["source_words"]
    parts.append(st_card(f"{sw['median']:g} / {sw['max']:g}", "source words median / max"))
    parts.append(st_card(f"{sel['pe_edit_rate_mt_to_target']['median']:g}", "PE edit-rate median (proxy)"))
    parts.append(st_card(", ".join(f"{k} {v}" for k, v in sel["mt_engines"].items()), "MT engines (sections)"))
    parts.append("</div>")

    parts.append("<div class='controls'><button onclick=\"document.querySelectorAll('details.doc').forEach(d=>d.open=true)\">Expand all</button>"
                 "<button onclick=\"document.querySelectorAll('details.doc').forEach(d=>d.open=false)\">Collapse all</button></div>")

    # TOC
    toc = ["<aside class='toc'><h3>Documents</h3><ol>"]
    for d in docs:
        meta = d.get("meta") or {}
        toc.append(
            f"<li><a href='#doc-{esc(d['doc_id'])}'>{esc(meta.get('targetTitle') or d['doc_id'])}</a> "
            f"<span class='w'>{d['stats']['source_words']}w</span></li>")
    toc.append("</ol></aside>")
    parts.append("<div class='grid2'>" + "".join(toc) + "<main>")

    for i, d in enumerate(docs):
        meta = d.get("meta") or {}
        s = d["stats"]
        did = d["doc_id"]
        doc_rows = by_doc.get(did, [])
        det_rows = {r["perturbation"]: r for r in doc_rows if r.get("candidate_kind") in ("perturbed", "anchor_perturbed")}
        llm_rows = {
            (r.get("op") or str(r.get("perturbation", "")).removeprefix("llm_")): r
            for r in doc_rows if r.get("candidate_kind") == "llm_perturbed"
        }
        stress_rows = {r["perturbation"]: r for r in doc_rows if r.get("candidate_kind") in ("doc_stress", "anchor_doc_stress")}
        open_attr = " open" if i == 0 else ""
        parts.append(f"<details class='doc' id='doc-{esc(did)}'{open_attr}>")
        parts.append("<summary><span class='arrow'>▶</span>")
        parts.append(f"<h2>{esc(meta.get('targetTitle') or did)}</h2>")
        parts.append(f"<span class='muted' style='color:#6b7280'>({esc(meta.get('sourceTitle') or '')})</span></summary>")
        parts.append("<div class='body'>")
        links = []
        if meta.get("sourceURL"):
            links.append(f"<a href='{esc(meta['sourceURL'])}' target='_blank' rel='noopener'>source article ↗</a>")
        if meta.get("targetURL"):
            links.append(f"<a href='{esc(meta['targetURL'])}' target='_blank' rel='noopener'>target article ↗</a>")
        links.append(f"<span class='muted'>doc_id {esc(did)} · published {esc(meta.get('publishedDate') or '?')}</span>")
        parts.append("<div class='links'>" + "".join(links) + "</div>")
        badges = []
        if d.get("anchor_id"):
            badges.append(f"<span class='badge' style='background:#eef2ff;border-color:#c7d2fe;color:#3730a3'>anchor: {esc(d.get('anchor_id'))}</span>")
            badges.append(f"<span class='badge' style='background:#eef2ff;border-color:#c7d2fe;color:#3730a3'>lang: {esc(d.get('lang'))}{' (anchor lang)' if d.get('is_anchor') else ''}</span>")
        if d.get("topic"):
            badges.append(f"<span class='badge' style='background:#eef2ff;border-color:#c7d2fe;color:#3730a3'>topic: {esc(d['topic'])}</span>")
        badges += [
            f"<span class='badge'>{s['source_words']} source words</span>",
            f"<span class='badge'>{s['target_words']} target words</span>",
            f"<span class='badge'>{s['n_source_sections']} sections</span>",
            f"<span class='badge'>MT coverage {s['mt_coverage_words']}</span>",
            f"<span class='badge pe'>PE edit rate (proxy) {s['pe_edit_rate_mt_to_target']}</span>",
            f"<span class='badge eng'>MT: {esc(', '.join(f'{k} ×{v}' for k, v in s['mt_engines'].items()) or 'none')}</span>",
        ]
        parts.append("<div class='badges'>" + "".join(badges) + "</div>")

        # quality ladder + BETTER (agent-improved) block
        imp = improved.get(did)
        n_pert = len(det_rows) + len(llm_rows) + len(stress_rows)
        n_gold = len(det_rows) + len(stress_rows)
        imp_desc = f"{imp['validation']['n_edits']} claimed edits" if imp else "agent-improver not run on this doc"
        worse_desc = f"{n_pert} candidates · {n_gold} gold, {len(llm_rows)} LLM (pending audit)" if llm_rows else f"{n_pert} candidates · exact gold MQM labels"
        if d.get("is_anchor"):
            parts.append(
                "<div class='note' style='margin-top:6px'><b>ANCHOR LANGUAGE (English source text):</b> clean reference text "
                "(no BETTER/improvement tier and no translation DEFAULT for the anchor language); perturbed English and "
                "English doc-stress variants are listed below.</div>")
        else:
            parts.append(
                "<div class='ladder'>"
                f"<div class='tier better'><div class='tier-h'>BETTER</div><div class='tier-t'>agent-improved translation</div><div class='tier-d'>{esc(imp_desc)}</div></div>"
                "<div class='tier default'><div class='tier-h'>DEFAULT</div><div class='tier-t'>human post-edited translation (CX)</div><div class='tier-d'>assumed clean seed</div></div>"
                f"<div class='tier worse'><div class='tier-h'>WORSE</div><div class='tier-t'>perturbed copies of DEFAULT</div><div class='tier-d'>{esc(worse_desc)}</div></div>"
                "</div>"
            )
        if imp:
            v = imp["validation"]
            edits = imp.get("edits") or []
            parts.append("<h3 class='sec-title'>BETTER — agent-improved translation (claimed minimal edits; pending independent judge verification)</h3>")
            parts.append("<div class='cand'>")
            status = "✓ edits reproduce improved_text" if v.get("reconstructs_improved_text") else "✗ edits do NOT reproduce improved_text"
            extra = f" · {len(v['problems'])} validation problems" if v.get("problems") else ""
            prov = imp.get("provenance") or {}
            parts.append(
                f"<div class='meta' style='font-size:13px'><b>{v['n_edits']}</b> claimed edits · word similarity {v['word_diff']['word_similarity']} · "
                f"changed words {v['word_diff']['changed_words']} · {status}{esc(extra)}</div>"
                f"<div class='meta'>provenance: provider <b>{esc(prov.get('improver') or '?')}</b> · model <b>{esc(prov.get('model') or '?')}</b> · "
                f"request {esc(prov.get('request_id') or '?')} · cached {esc(prov.get('cached', False))} · label <code>{esc((imp.get('annotations') or {}).get('label_status') or '')}</code></div>"
            )
            if edits:
                parts.append("<table class='edits'><thead><tr><th>#</th><th>Claimed MQM error fixed</th><th>Original (DEFAULT)</th><th>Improved (BETTER)</th><th>Reason</th></tr></thead><tbody>")
                for j, e in enumerate(edits, 1):
                    sev = esc(e.get("severity") or "")
                    parts.append(
                        f"<tr><td>{j}</td><td><span class='pill {sev}'>{esc(e.get('category'))} · {sev}</span></td>"
                        f"<td><del>{esc(e.get('original'))}</del></td><td><ins>{esc(e.get('improved'))}</ins></td><td>{esc(e.get('reason'))}</td></tr>"
                    )
                parts.append("</tbody></table>")
            else:
                parts.append("<div class='meta'>No edits claimed for this document (target treated as already fine).</div>")
            parts.append(
                "<details style='margin-top:8px'><summary style='cursor:pointer;color:var(--accent);font-size:13px'>Show full BETTER translation</summary>"
                f"<div class='txt' style='margin-top:8px'>{esc(imp['candidate_text'])}</div></details>"
            )
            parts.append("</div>")

        # section-by-section tri-view (anchor docs: single clean English reference block)
        if d.get("is_anchor"):
            parts.append("<h3 class='sec-title'>ANCHOR (en) — clean English source text (reference)</h3>")
            parts.append("<div class='sec'><div class='col'><div class='txt'>" + esc(d.get("target_text") or "") + "</div></div></div>")
        else:
            parts.append("<h3 class='sec-title'>DEFAULT — source · raw MT · human post-edited translation (section by section)</h3>")
            for sec in d["sections"]:
                src_t = sec.get("source") or ""
                mt_t = sec.get("mt")
                tgt_t = sec.get("target") or ""
                if not (src_t or mt_t or tgt_t):
                    continue
                mt_html = f"<div class='txt'>{esc(mt_t)}</div>" if mt_t else "<div class='txt empty'>— no MT used in this section —</div>"
                eng = f" <span style='text-transform:none'>· {esc(sec.get('mt_engine'))}</span>" if sec.get("mt_engine") else ""
                parts.append(
                    "<div class='sec'>"
                    f"<div class='sec-h'>§{sec['seq'] + 1} · {esc(sec.get('section_id'))} · "
                    f"{len(src_t.split())} src words / {len((mt_t or '').split())} MT words / {len(tgt_t.split())} target words</div>"
                    "<div class='tri'>"
                    f"<div class='col src'><div class='col-h'>Source ({esc(src_lang)})</div><div class='txt'>{esc(src_t) or '<span class=empty>—</span>'}</div></div>"
                    f"<div class='col mt'><div class='col-h'>Raw MT{eng}</div>{mt_html}</div>"
                    f"<div class='col pe'><div class='col-h'>Human post-edited translation ({esc(tgt_lang)})</div><div class='txt'>{esc(tgt_t) or '<span class=empty>—</span>'}</div></div>"
                    "</div></div>"
                )

        # perturbations: deterministic (batch 1-2), LLM (batch 3), doc-level stress
        def render_card(op_name: str, r: dict[str, Any], origin: str, description: str = "") -> str:
            err = r["annotations"]["errors"][0]
            sev = err["severity"]
            orig = err.get("original_span_text")
            removed = err.get("removed_text")
            meta_bits = []
            if orig is not None:
                meta_bits.append(f"original <code>{esc(orig[:160])}</code> → <mark>{esc((err.get('span_text') or '')[:160])}</mark>")
            if removed:
                meta_bits.append(f"removed <code>{esc(removed[:160])}</code>")
            if not err.get("doc_level"):
                meta_bits.append(f"offsets {err['span_start']}–{err['span_end']}")
            meta_bits.append(f"origin: {esc(origin)}")
            if r.get("candidate_kind") == "llm_perturbed":
                lp_meta = ((r.get("annotations") or {}).get("llm") or {}).get("provenance") or {}
                meta_bits.append(
                    f"provenance: provider <b>{esc(lp_meta.get('provider') or '?')}</b> · model <b>{esc(lp_meta.get('model') or '?')}</b> · "
                    f"request <code>{esc(lp_meta.get('request_id') or '?')}</code> · cached {esc(lp_meta.get('cached', False))}"
                )
            if description:
                meta_bits.append(esc(description[:220]))
            if err.get("doc_level"):
                ctext = r["candidate_text"] or ""
                if not ctext.strip():
                    ctx_block = "<div class='ctx'><em>Document-level stress variant:</em> ⟨empty document⟩</div>"
                else:
                    excerpt = ctext[:360].replace("\n", " ")
                    more = "…" if len(ctext) > 360 else ""
                    ctx_block = f"<div class='ctx'><em>Document-level stress variant</em> — excerpt: “{esc(excerpt)}{more}”</div>"
            else:
                ctx_block = f"<div class='ctx'>{context_html(r['candidate_text'], err)}</div>"
            sc = r["annotations"]["scores"]
            status = r["annotations"].get("label_status", "")
            status_note = ""
            if status == "llm_generated_pending_audit":
                status_note = (" <span class='pill minor' style='background:#fff7e6;color:#92400e;border-color:#f3dfb5'>"
                               "LLM-perturbed · pending audit</span>")
            return (
                "<div class='cand'>"
                f"<div class='cand-head'><code class='op'>{esc(op_name)}</code>"
                f"<span class='pill {esc(sev)}'>{esc(err['type'])} · {esc(sev)}</span>{status_note}"
                f"<span class='weight'>weight {err['weight']:g} · penalty_total {sc['penalty_total']:g} · per-1k-words {sc['penalty_per_1k_words']:g} · raw score {sc['raw_quality_score_0_100']:g}/100</span></div>"
                f"{ctx_block}"
                f"<div class='meta'>{' · '.join(meta_bits)}</div>"
                f"<pre>{esc(annotation_line(r['annotations']['errors'], sc))}</pre>"
                "</div>"
            )

        parts.append("<h3 class='sec-title'>WORSE — deterministic perturbations of DEFAULT (batch 1–2) — gold MQM labels by construction</h3>")
        for kind, spec in PERTURBATIONS.items():
            r = det_rows.get(kind)
            if r:
                parts.append(render_card(kind, r, spec["research"], description=spec.get("description", "")))
        if llm_rows:
            parts.append("<h3 class='sec-title'>WORSE — LLM-perturbed candidates of DEFAULT (batch 3, language-dependent ops) — exact span by diff, pending audit</h3>")
            for op, spec in LLM_OPS.items():
                r = llm_rows.get(op)
                if r:
                    parts.append(render_card(f"llm_{op}", r, spec["research"], description=spec.get("description", "")))
        if stress_rows:
            parts.append("<h3 class='sec-title'>WORSE — document-level stress variants of DEFAULT (whole-document failure modes) — gold by construction</h3>")
            for op in DOC_STRESS_OPS:
                r = stress_rows.get(op)
                if r:
                    parts.append(render_card(op, r, "MetricX-24 / xCOMET / DEMETR baseline stress modes"))
        parts.append("</div></details>")

    parts.append("</main></div>")
    if dataset_mode:
        parts.append(f"<footer>Generated by synth-mqm {esc(__version__)} build-dataset from documents.jsonl + candidates.jsonl + manifest.json "
                     "(this reader was rendered from the dataset folder). "
                     "Source texts: Wikipedia / Wikimedia Content Translation, CC BY-SA 4.0.</footer>")
    else:
        parts.append("<footer>Generated by scripts/make_reader.py from data/pilot/" + esc(lp) + "/. "
                     "Source texts: Wikipedia / Wikimedia Content Translation, CC BY-SA 4.0.</footer>")
    parts.append("</div></body></html>")

    out = out_dir / "reader.html"
    out.write_text("".join(parts), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lp", help="e.g. en2is or en2cs (optional with --dataset-dir)")
    ap.add_argument("--data-dir", default=str(Path(__file__).resolve().parents[1] / "data"))
    ap.add_argument("--dataset-dir", default=None, help="dataset folder with documents.jsonl + candidates.jsonl + manifest.json")
    args = ap.parse_args()
    if args.dataset_dir:
        out_dir = Path(args.dataset_dir)
        out = render_reader(args.lp or "dataset", out_dir)
    else:
        if not args.lp:
            ap.error("--lp is required unless --dataset-dir is given")
        out_dir = Path(args.data_dir) / "pilot" / args.lp
        out = render_reader(args.lp, out_dir)
    print(out, out.stat().st_size)


if __name__ == "__main__":
    main()
