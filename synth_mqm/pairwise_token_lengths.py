"""Pinned XLM-R length accounting and deterministic token-aware packing."""

from collections import defaultdict
from importlib.metadata import PackageNotFoundError, version

from .pairwise_final_pipeline import pinned_json
from .pairwise_negatives import StageError, fingerprint

COMET = "Unbabel/wmt22-comet-da"
COMET_REVISION = "2760a223ac957f30acfb18c8aa649b01cf1d75f2"
TOKENIZER = "FacebookAI/xlm-roberta-large"
TOKENIZER_REVISION = "c23d21b0620b635a76227c604d44e43a9f0ee389"
TOKENIZER_SHA256 = "a898ea75433890f6610f4e470b8ebeb0c21dce5c8dd61f892eb09eb5919d2e2c"
BOUNDS = {"short": (1, 512), "medium": (513, 2048), "long": (2049, 8192)}


def load_tokenizer(snapshot, revision, artifact_sha256, expected_version):
    if revision != TOKENIZER_REVISION or snapshot.name != revision:
        raise ValueError("expected the pinned XLM-R revision and local directory named after that revision")
    if artifact_sha256 != TOKENIZER_SHA256:
        raise ValueError("expected the pinned XLM-R tokenizer.json SHA-256")
    payload = pinned_json(snapshot / "tokenizer.json", artifact_sha256)
    try:
        installed = version("tokenizers")
    except PackageNotFoundError:
        raise ValueError("install the optional tokenizers package in the discovery environment") from None
    if installed != expected_version:
        raise ValueError(f"tokenizers package version does not match the requested pin (installed: {installed})")
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_str(payload.decode("utf-8"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    # The pinned XLM-R post-processor must insert the two sequence specials.
    if tokenizer.encode("", add_special_tokens=True).tokens != ["<s>", "</s>"]:
        raise ValueError("pinned tokenizer does not have the expected XLM-R single-sequence special tokens")
    metadata = {
        "comet_model": COMET, "comet_revision": COMET_REVISION,
        "repository": TOKENIZER, "revision": revision, "implementation": "tokenizers",
        "implementation_version": installed,
        "artifacts": {"tokenizer.json": {"sha256": artifact_sha256, "bytes": len(payload)}},
        "special_tokens": True, "truncation": False, "padding": False, "encode_sides_independently": True,
    }
    return lambda text: len(tokenizer.encode(text, add_special_tokens=True).ids), metadata


def tier(count):
    return next((name for name, (lo, hi) in BOUNDS.items() if lo <= count <= hi), None)


def counts(texts, count_tokens):
    return tuple(map(count_tokens, texts))


def join_pairs(pairs, separator):
    return tuple(separator.join(texts) for texts in zip(*pairs, strict=True))


def bundle_passages(sides, members, separator):
    """Recover complete bilingual passages from verified output character spans."""
    if len(sides) != 2 or not isinstance(separator, str) or not separator or len(members) < 2:
        raise StageError("invalid token bundle lineage")
    ends = [0, 0]
    passages = []
    for member in members:
        spans = member["output_char_spans"]
        if len(spans) != 2:
            raise StageError("invalid token bundle bilingual spans")
        rendered = []
        for i, (side, (start, end)) in enumerate(zip(sides, spans, strict=True)):
            text = side["text"]
            gap = separator if ends[i] else ""
            if (type(start) is not int or type(end) is not int or not ends[i] <= start < end <= len(text)
                    or text[ends[i]:start] != gap):
                raise StageError("invalid token bundle member span or explicit boundary")
            ends[i] = end
            rendered.append(side | {"text": text[start:end]})
        passages.append(rendered)
    if ends != [len(side["text"]) for side in sides]:
        raise StageError("token bundle lineage does not cover both complete sides")
    return passages


def marker_free_bundle(sides, passages):
    """Only for leakage checks: concatenate the span-verified passages with normal spaces."""
    return [side | {"text": " ".join(passage[i]["text"] for passage in passages)} for i, side in enumerate(sides)]


def bind_revision_sections(provenance, bilingual_sections):
    """Add page-scoped exact section identities that survive revision/position changes."""
    detail = provenance["source_detail"]
    articles = (detail["original_source"], detail["published_target"])
    for section, texts in zip(provenance["constituents"], bilingual_sections, strict=True):
        page_passages = [(article["language"], article["page_id"], text)
                         for article, text in zip(articles, texts, strict=True)]
        section["exact_page_pair_section_sha256"] = fingerprint(("cx-exact-section", sorted(page_passages)))
    return provenance


def split_aligned(blocks, texts, lengths, count_tokens, *, texts_of, on_overflow):
    """Keep a fitting contiguous run intact; otherwise greedily split at aligned boundaries."""
    if tier(max(lengths)):
        yield blocks, texts, lengths
        return
    current = []
    rendered = measured = ()
    for block in blocks:
        block_texts = texts_of(block)
        trial = join_pairs([*(texts_of(item) for item in current), block_texts], " ")
        trial_counts = counts(trial, count_tokens)
        if tier(max(trial_counts)):
            current.append(block)
            rendered, measured = trial, trial_counts
            continue
        if current:
            yield current, rendered, measured
        rendered, measured = block_texts, counts(block_texts, count_tokens) if current else trial_counts
        if tier(max(measured)):
            current = [block]
        else:
            on_overflow()
            current = []
    if current:
        yield current, rendered, measured


def _bundle_trials(pool, name, counts_of, rank):
    for group, members in sorted(pool.items()):
        ranked = sorted(members, key=lambda row: (-max(counts_of(row)), rank(row)))
        if name == "long":
            # Mixing opposite length imbalances too early can waste the scarce long-side tokens.
            sides = defaultdict(list)
            for row in ranked:
                source, target = counts_of(row)
                sides[int(source < target)].append(row)
            for side in (0, 1):
                yield group, sides[side]
        yield group, ranked


def pack_surplus(pool, count_tokens, deficits, cap, *, separator, counts_of, texts_of, key_of, rank, on_overflow):
    """Pack long before medium without reuse; accept a shared cap or caps by tier."""
    remaining = dict(deficits)
    if isinstance(cap, dict):
        remaining = {name: min(deficit, cap[name]) for name, deficit in remaining.items()}
        cap = sum(remaining.values())
    used = set()
    for name in ("long", "medium"):
        for group, members in _bundle_trials(pool, name, counts_of, rank):
            if cap <= 0 or remaining[name] <= 0:
                break
            pending = []
            for member in members:
                if key_of(member) in used:
                    continue
                trial = [*pending, member]
                if len(trial) < 2:
                    pending = trial
                    continue
                texts = join_pairs([texts_of(item) for item in trial], separator)
                lengths = counts(texts, count_tokens)
                if max(lengths) > BOUNDS[name][1]:
                    on_overflow(name, group)
                    continue
                pending = trial
                if tier(max(lengths)) == name:
                    used.update(map(key_of, pending))
                    cap -= 1
                    remaining[name] -= 1
                    yield group, pending, texts, lengths
                    pending = []
                    if cap <= 0 or remaining[name] <= 0:
                        break


def pack_stream(entries, name, count_tokens, *, target, separator, load, texts_of, on_overflow):
    """Pack one ordered lane/work stream, leaving unaccepted observations available for later passes."""
    from itertools import chain

    pending = []
    left = right = 2
    minimum, maximum = BOUNDS[name]
    for entry in chain(entries, [None]):
        if entry is not None:
            node, a, b = entry
            pending.append(entry)
            # Estimate only when to try encoding. Each standalone count includes both specials.
            left += a - 2
            right += b - 2
            if max(left, right) < target():
                continue
        if len(pending) < 2:
            continue
        members = [(node, load(node)) for node, _, _ in pending]
        while len(members) >= 2:
            texts = join_pairs([texts_of(row) for _, row in members], separator)
            measured = counts(texts, count_tokens)
            actual = max(measured)
            if actual > maximum:
                on_overflow()
                members.pop()
                continue
            if actual >= minimum and (entry is None or actual >= target() or len(members) < len(pending)):
                yield members, texts, measured
                pending = pending[len(members):]
                left = right = 2
                for _, a, b in pending:
                    left += a - 2
                    right += b - 2
            break
