# Pairwise negatives pilot (internal)

This stage consumes the approved topical Base manifest and its existing 11,250-row JSONL. It verifies both SHA-256 approval pins, bytes, and row count before processing any pair. It does not acquire, assemble, split, publish, or contact an LLM. It needs neither the pairwise assembly modules nor the `pairwise`/`pairwise-topical` extras.

The pilot considers only long, native, structurally screened MultiEURLEX full acts in the original `train` split. It takes up to 25 pairs per EN–DE/ES/FR/PT lane, with deterministic seed ordering and at most one pair per known act across lanes. It records shortfalls instead of adding other sources or changing the split. English is the fixed **comparison query**, not a claim about the original language; both co-versions are copied unchanged from the Base. The legal screen does not establish bilingual adequacy, original direction, interchangeability, or release clearance.

Two existing deterministic operations produce separate sentence-deletion and sentence-duplication candidates from the fixed positive. An unambiguous, replayable edit is required for preference eligibility; the resulting labels are synthetic, not MQM audit judgments. Argos attempts a single `target -> en -> target` round trip on distinct sentences. The default targets 2–4 changed sentences, with at most 12 sentence attempts and CX-derived change and length gates. The Base flattened paragraphs, so this is **not** the CX distinct-paragraph, typed multi-hop, or low-resource policy. RTT is always `pending_audit` and never emits a preference triplet. The zero LLM budgets are enforced; nonzero budgets or enablement are rejected, not silently ignored.

## First run on a Linux server

Use the validated Base on the server, an isolated directory on a local filesystem, and the repository's locked Python environment. The normal dependencies already provide Argos Translate 1.11.0, MiniSBD 0.9.5, CTranslate2, SentencePiece, and ONNX Runtime; this stage adds no packages. Provision packages with network access **separately** from generation, or stage the same verified assets from an approved cache:

```bash
umask 077
uv sync --locked
export ARGOS_PACKAGES="$PWD/data/cache/pairwise-negatives-v1/argos/packages"
uv run --locked python - <<'PY'
import os
from pathlib import Path

from synth_mqm.argos_models import ensure_packs, ensure_splitter

packages = Path(os.environ["ARGOS_PACKAGES"])
languages = {"en", "de", "es", "fr", "pt"}
ensure_packs(packages, languages, offline=False)
for language in sorted(languages):
    ensure_splitter(packages.parent / "minisbd", language, offline=False)
PY
```

The required assets are the eight direct `en`↔`de/es/fr/pt` packs and five `en/de/es/fr/pt` MiniSBD splitters, using the existing pins. No extra model, tokenizer download, Stanza/spaCy asset, or API credential is needed. Use a dedicated cache so duplicate directions cannot shadow packs. Leave package files and Argos decoding settings unchanged during generation and resume. The stage checks the direct directions, binds offline splitters, checks the splitter pins, and fingerprints the actual model files and runtime, including effective beam and batch sizes.

Run the following smoke check with networking disabled (for example, `unshare --net` where authorized). It uses invented text and prints only lane status:

```bash
export ARGOS_DEVICE_TYPE=cpu
uv run --locked --offline python - <<'PY'
import os
from pathlib import Path

from synth_mqm.pairwise_rtt import LocalRtt

samples = {
    "de": "Die zuständige Behörde veröffentlicht die Ergebnisse am nächsten Montag.",
    "es": "La autoridad competente publicará los resultados el próximo lunes.",
    "fr": "L'autorité compétente publiera les résultats lundi prochain.",
    "pt": "A autoridade competente publicará os resultados na próxima segunda-feira.",
}
backend = LocalRtt(Path(os.environ["ARGOS_PACKAGES"]), samples)
ok = True
for lang, text in samples.items():
    status = backend.status(lang)
    try:
        if status == "ready":
            pivot = backend.translate(lang, "en", text)
            back = backend.translate("en", lang, pivot)
            status = "ok" if pivot.strip() and back.strip() else "empty"
    except Exception:
        status = "translation_error"
    print(lang, status)
    ok &= status == "ok"
raise SystemExit(0 if ok else 1)
PY
```

All four lanes should report `ok`; this checks that the models run, not that generated changes are negative examples. Then run inside the same network isolation. Point `BASE_MANIFEST` at the **approved** topical manifest, not any later experimental manifest. Keep `OUT` separate from the Base directory, and keep stdout logs private.

```bash
BASE_MANIFEST=/root/pairwise-acquire-v1/data/pairwise-v1/clean_merge/manifest.json
OUT="$PWD/data/pairwise-negatives-v1"
uv run --locked --offline python -m synth_mqm.pairwise_negatives \
    --config configs/pairwise/pairwise-v1.json \
    --base-manifest "$BASE_MANIFEST" \
    --argos-packages-dir "$ARGOS_PACKAGES" \
    --out-dir "$OUT"
```

## Read and verify the result

- `manifest.json` points to private digest-named `grouped-*.jsonl` and `triplets-*.jsonl`. Verify each file's SHA-256, bytes, and row count against `artifacts`. Grouped rows contain a real `negatives` array, exact Base sides, and provenance. Triplets repeat the exact source, positive, lane, and split, and link to the eligible deterministic variant by ID. Half-open edit offsets refer to the fixed positive; the rule evidence's displayed span refers to the negative.
- Reconcile group/triplet counts, lane selection and shortfall counts, underlying method outcomes and rejected/failed RTT attempts in the manifest. An exit of `0` means `complete` or `complete_with_shortfalls` (which includes soft misses such as unchanged round trips). `2` means an `incomplete` snapshot was written (RTT unavailable or unsuccessful due to an execution failure, or no eligible triplets). `1` means aborted; `130` means interrupted. After either, an earlier manifest may still exist; an aborted run does not certify it as a new result.
- `checkpoint.sqlite` contains private variant payloads. With unchanged config, Base, code, model assets and runtime settings, rerun the same command: successful/soft terminal variants are reused. Any provider error discards partial RTT edits and retries the entire RTT variant on resume. On a completed run, expect the same manifest and artifact hashes and a summary with all variants reused and zero written. A stale identity requires a fresh output path, including when initially missing model assets are added.
- Logs are JSON events with aggregate selection, preflight, progress, and summary fields. Check logs and artifact receipts without printing Base or output text. Do not publish, export, or use RTT for preference training without a separate audit.
