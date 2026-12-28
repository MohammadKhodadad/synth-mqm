"""Offline GLASS rule candidates for directed, verified token-Base rows."""

import random
from collections import Counter
from collections.abc import Callable
from hashlib import sha256

from .pairwise_token_base import BUNDLE, LEGACY_SEPARATOR, SEPARATOR
from .perturb import (
    NE_SWAP_STRICT_POLICY,
    PERTURBATIONS,
    TEXT_STRICT_POLICY,
    extract_entities,
    prose_sentences,
)
from .triplets import _compose_multi_perturbation, errors_in_distinct_sentences

_STRENGTHS = ("sparse", "medium", "heavy")
_LEGACY_MARKER = LEGACY_SEPARATOR.strip()


def _windows(row, text):
    """Bound composition cost and keep edits wholly inside original prose runs."""
    provenance = row["provenance"]
    if row.get("origin") == BUNDLE or "members" in provenance:
        spans = [m["output_char_spans"][1] for m in provenance["members"]]
        separator = provenance["separator"]
        offset = 0
        if separator not in (SEPARATOR, LEGACY_SEPARATOR) or len(spans) < 2:
            raise ValueError("invalid GLASS bundle lineage")
        for start, end in spans:
            if start != offset or not start < end <= len(text) or _LEGACY_MARKER in text[start:end]:
                raise ValueError("invalid GLASS target member span")
            if end != len(text) and not text.startswith(separator, end):
                raise ValueError("invalid GLASS target separator")
            offset = end + len(separator)
        if spans[-1][1] != len(text):
            raise ValueError("incomplete GLASS target member spans")
    else:
        if _LEGACY_MARKER in text:
            raise ValueError("missing GLASS bundle lineage")
        spans = [(0, len(text))]
    windows = []
    for index, (start, end) in enumerate(spans):
        size = 0
        for sent in prose_sentences(text[start:end], min_words=6):
            left, right = start + sent.start, start + sent.end
            gap = text[windows[-1][1]:left] if size else ""
            if not size or size == 4 or gap.strip() or "\n" in gap:
                size = 0
                windows.append((left, right, index))
            else:
                windows[-1] = (windows[-1][0], right, index)
            size += 1
    return windows


def _pools(text, donors):
    sentences, entities = set(), set()
    for donor in donors:
        for part in donor.split(_LEGACY_MARKER):
            sentences.update(s.text for s in prose_sentences(part) if s.text not in text)
            entities.update(extract_entities(part))
    return {"sentence_pool": sorted(sentences), "entity_pool": sorted(entities)}


def _assemble(text, changes):
    pieces, errors, replay = [], [], []
    cursor = delta = 0
    for (left, right, member), (ops, seed, result) in sorted(changes.items()):
        pieces.extend((text[cursor:left], result["text"]))
        offset = left + delta
        for error in result["errors"]:
            errors.append(error | {
                "member_index": member,
                "span_start": offset + error["span_start"],
                "span_end": offset + error["span_end"],
            })
        replay.append({"member_index": member, "original_span": [left, right], "operations": ops, "seed": seed})
        delta += len(result["text"]) - (right - left)
        cursor = right
    pieces.append(text[cursor:])
    return "".join(pieces), errors, replay


def _candidate(text, windows, rules, pools, evidence, counter, limit, seen):
    rng = random.Random(evidence["seed"])
    low, high = evidence["strength_range"]
    requested = rng.randint(low, high)
    evidence.update(requested_errors=requested, attempts=0, rejections={}, best_composed=0, shortfall=requested)
    if not rules["enabled"] or not windows:
        return dict(evidence, status="no_candidate", reason="disabled" if not rules["enabled"] else "no_eligible_prose")

    rejected = Counter()
    attempts = rules["attempts_per_operation"]
    ops = list(rules["operations"])
    order = list(windows)
    reason = "insufficient_eligible_operations"
    for attempt in range(attempts):
        evidence["attempts"] += 1
        rng.shuffle(ops)
        rng.shuffle(order)
        changes = {}
        count = 0
        for i, op in enumerate(ops):
            window = order[i % len(order)]
            left, right, _ = window
            # Replaying the existing prefix with its original seed delegates all
            # overlap checks and final span remapping to the triplet composer.
            prefix, seed, _ = changes.get(window, ([], f"{evidence['seed']}:{attempt}:{left}", None))
            combo = [*prefix, op]
            result, why = _compose_multi_perturbation(text[left:right], combo, seed, pools, per_op_attempts=attempts)
            if result is None:
                rejected[why] += 1
                continue
            if rules["distinct_sentences"] and not errors_in_distinct_sentences(result["text"], result["errors"]):
                rejected["not_distinct_sentences"] += 1
                continue
            changes[window] = (combo, seed, result)
            count += 1
            if count == requested:
                break
        evidence["best_composed"] = max(evidence["best_composed"], count)
        if count < low:
            rejected["insufficient_eligible_operations"] += 1
            continue
        candidate, errors, replay = _assemble(text, changes)
        if candidate in seen:
            reason = "duplicate_or_unchanged"
        elif rules["distinct_sentences"] and not errors_in_distinct_sentences(candidate, errors):
            reason = "not_distinct_sentences"
        elif (tokens := counter(candidate)) > limit:
            reason = "token_limit"
        else:
            seen.add(candidate)
            return dict(evidence, status="ok", text=candidate, errors=errors, token_count=tokens, shortfall=requested - count,
                        operations=[e["perturbation"] for e in errors], replay=replay, rejections=dict(rejected))
        rejected[reason] += 1
    return dict(evidence, status="no_candidate", reason=reason, rejections=dict(rejected))


def generate_rules(row: dict, config: dict, counter: Callable[[str], int], donors: list[str]) -> list[dict]:
    """Return sparse, medium and heavy outcomes. Callers isolate donors by split, target language and work.

    Replay each recorded operation sequence on its original target slice using
    the same donor pools and configured attempt limit. Error offsets instead
    refer to the complete, final negative target, including bundle separators.
    """
    rules = config["rule_perturbation"]
    ops = rules["operations"]
    if (rules["ne_swap_policy"] != NE_SWAP_STRICT_POLICY or rules["text_policy"] != TEXT_STRICT_POLICY
            or rules["candidates_per_pair"] != len(_STRENGTHS) or rules["attempts_per_operation"] < 1
            or len(ops) != len(set(ops)) or not set(ops) <= PERTURBATIONS.keys() - {"untranslated_insert"}):
        raise ValueError("unsupported GLASS rule policy")
    text = row["sides"][1]["text"]
    windows = _windows(row, text)
    pools = _pools(text, donors) if windows and rules["enabled"] else {}
    limit = min(8192, config["validation"]["max_tokens_per_side"])
    seen = {text}
    outcomes = []
    for strength in _STRENGTHS:
        method = f"rule_{strength}"
        seed = sha256(f"{config['seed']}:{row['id']}:{method}".encode()).hexdigest()
        evidence = {
            "method": method, "seed": seed, "eligible_windows": len(windows),
            "strength_range": list(rules["strength_tiers"][row["tier"]][strength]),
            "ne_swap_policy": rules["ne_swap_policy"], "text_policy": rules["text_policy"],
        }
        outcomes.append(_candidate(text, windows, rules, pools, evidence, counter, limit, seen))
    return outcomes
