# Pairwise MQM v1 (private pilot)

This stage uses the approved, SHA-256-verified pairwise Base, not the old negatives-stage output. The default selection is **5 short, 10 medium, 15 long total** for MultiEURLEX EN–DE/ES/FR/PT, seed 13 from the published config. Language lanes are a filter, not separate quotas or a guarantee of language balance. It takes at most one pair per known work across all tiers. MultiEURLEX eligibility uses the inspected archive revision, train member, official co-versions and matching legal structure: native single-article excerpts or native complete acts for short/medium, only native complete acts for long. No topical bundles, cross-article merges, source substitutions, or truncation. English is a comparison query, not necessarily the original. Text is copied from the verified Base, including any canonicalization it performed upstream.

The default chooser uses seeded work-disjoint matching; a quota candidate must support at least one of the existing deterministic perturbations before it can be selected. Only as many candidates as needed are checked for this property, and the receipt distinguishes checks from the pre-screen census. Exact `--pair-id` requests are never replaced, but must pass the other eligibility checks, equal the requested quotas, and be from distinct works. Custom quotas and native rows from other sources are for offline inspection only. Paid pilot activation requires precisely 5 short, 10 medium and 15 long pairs from the approved MultiEURLEX Base.

## Inspect and plan offline

Use a private server-side output directory on a local filesystem, not the Base directory. Separately provision `RESERVATION_STATE` as a service-owned mode-0700 state directory, **outside the Base and artifact trees and excluded from artifact/checkpoint restore jobs**. Selection-only does not require this state. Provision the verified Argos and MiniSBD packs separately as described in the [negatives usage guide](pairwise-negatives-v1-usage.md); this command does not download assets. The following commands do not read API credentials or send judge requests:

```bash
umask 077
uv run --locked --offline python -m synth_mqm.pairwise_mqm \
  --config configs/pairwise/pairwise-v1.json --base-manifest "$BASE_MANIFEST" \
  --out-dir "$OUT" --select-only --source multi_eurlex --lanes de es fr pt --quotas 5 10 15 --seed 13

uv run --locked --offline python -m synth_mqm.pairwise_mqm \
  --config configs/pairwise/pairwise-v1.json --base-manifest "$BASE_MANIFEST" \
  --out-dir "$OUT" --source multi_eurlex --lanes de es fr pt --quotas 5 10 15 --seed 13 \
  --argos-packages-dir "$ARGOS_PACKAGES" --reservation-state-dir "$RESERVATION_STATE"
```

`selection.json` (selection only) and `plan.json` contain exact selected IDs, requested and achieved quotas, and shortfalls. For an explicit small cohort, repeat `--pair-id <id>` and supply matching total tier quotas. The dry run generates and checkpoints the sentence-deletion, sentence-duplication, and local Argos round-trip candidates on those pairs; it plans every unchanged target and every usable candidate, not only perturbations expected to worsen quality. A local no-op or inapplicable slot is logged as a generation shortfall (including on tiny excerpts); no selected pair is replaced. An incomplete selection, a pair with no usable candidate, an RTT execution/asset failure, or any whole-plan pricing failure blocks paid activation. Plan exit `2` reports a blocker; exit `0` reports a feasible plan, not completed judging.

## Explicit paid activation, after separate approval

Only for the approved public MultiEURLEX Base: rerun the dry-run command with the same arguments, directory and checkpoint, adding `--live-plan-sha256 <exact-dry-run-plan-sha256>`. Provide `OPENAI_API_KEY` via the process environment through the approved secret-handling procedure; do not echo it or put it in any command or artifact. The only endpoint is the official OpenAI Standard `/v1/responses` endpoint, fixed to `gpt-6-luna`, `low` reasoning, `store=false`, and no automatic truncation. The transport ignores proxy/base-url environment overrides, does not follow redirects and makes no retries.

Budget preflight prices the whole set before contacting the endpoint, using the entire serialized request in UTF-8 bytes plus a 4,096-token framing/schema allowance, at $0.125/M for all input and the inclusive 4,096-token output cap at $0.50/M. It rejects any request bound at or above 272,000 input tokens (pricing changes) or a whole plan above $2. Reported input/output/cache/reasoning details are preserved when valid, and missing cache-write detail is not assumed zero. Estimates and reservations are **not an invoice**.

Dry planning prepares the local SQLite ledger and the external reservation authority before publishing the approval hash. The hash binds both ledger identities and their original locations; an independent plan for identical texts has a different approval hash. The authority stores identity hashes, approved-plan/request hashes, worst-case amounts and outcome statuses/digests—not corpus text, judgments, or credentials.

The authority commits each reservation as pending before the local reservation mirror and network call. After the response is classified, the authority commits the outcome status and digest **before** the local result mirror. Resume compares the exact reservation and outcome records in both directions. Any disagreement—including an in-place rollback to after reservation but before local result—blocks all further paid calls. A model/tier/token-limit guard violation, a timeout or unverifiable response, or an unresolved reservation after interruption also blocks every subsequent request, not just a retry of the same one. Only a verified terminal response with compliant model, tier and bounded token usage permits progress; that response may still be unsuitable for training.

There is no automatic reconciliation or override. Preserve both ledgers and reconcile ambiguous or mismatched attempts with provider billing out of band before considering a separately approved recovery; do not edit the ledgers or resubmit uncertain requests.

Keep offline artifact copies for audit; they are not payable working directories. Resume needs the original directory, plan, local database file **and** external authority; a missing or replaced authority cannot be recreated by resume. Never roll the authority back to a previous copy or put it in the same backup/restore set as the artifacts. A whole-host snapshot rollback that restores both journals consistently cannot be detected by local software; after such a rollback, suspend submission and reconcile provider billing out of band before considering a new approval.

## Read the training output

Verify `manifest.json` against the digest-addressed private `groups-*.jsonl` by SHA-256, bytes and rows; reconcile selection, generation, group and candidate-status counts separately. Exit `2` in live mode means incomplete judging. Invalid, refused, incomplete, ambiguous and unscored candidates have no scores (not zero errors). Each valid annotation stores errors, exact half-open Unicode offsets, the weighted raw penalty and a normalized penalty per 1,000 **fixed English source words** shared by all candidates in a group. The judge gets only two language labels and the exact texts, with no group ID, roles, alternate candidates, edit evidence or scores. Roles and generation evidence are retained in private output. Only rows with `training_ready: true` have a scored unchanged target and at least one scored negative with no unscored candidates in the group. Incomplete groups remain for audit, explicitly labeled `incomplete_not_for_training`, with no preferences. In complete groups a preference requires strictly lower unchanged-target penalty; ties and reversals remain visible without preference labels. These are machine annotations, not human gold.

Post-judgment calibration is only association with synthetic edits: duplication checks target evidence overlapping the inserted region, RTT checks changed-target overlap without assuming a round trip introduced an error, and deletion compares the grounded omission count with the unchanged target without claiming bilingual localization. None of these checks validates semantic correctness. Verbatim matching and occurrence checks establish span grounding, not whether the judge picked the right repeated occurrence or correctly interpreted a legal provision.

## Method and limitations

This error-first, reference-free judge draws on [GEMBA-MQM](https://aclanthology.org/2023.wmt-1.64/) and [human document-context MQM](https://arxiv.org/html/2104.14478), including source-side omission evidence. The pilot uses one pass per candidate rather than [GEMBA-MQM v2's repeated judgments](https://aclanthology.org/2025.wmt-1.67/). [Research on long-document evaluation](https://aclanthology.org/2025.emnlp-main.402/) reports that long inputs can suppress error recall; the section-by-section prompt does not solve this. The stage avoids pretending the flattened Base has aligned focus windows. Independently calibrated bilingual review, including grounded source-side omission localization and long-act recall, is needed before any broader training or release decision.
