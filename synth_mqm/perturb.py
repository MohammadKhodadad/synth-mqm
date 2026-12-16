"""Research-inspired, deterministic MQM-typed perturbations with exact gold spans.

Every perturbation edits exactly one locus in a clean target text and returns:
    new_text + one MQM error (category, severity, char span, weight, metadata).

Provenance of each operation (research):
* DEMETR (Karpinska et al., EMNLP 2022): 35 MQM-aligned perturbations with severities.
* SMAUG (Alves et al., WMT 2022): NE swap, number swap, negation, insertion, punctuation delete,
  mask in-filling (the mT5/Stanza based generators are language-specific; we use deterministic
  equivalents for number/entity swaps and leave model-based generation to a later stage).
* xCOMET (Guerreiro et al., TACL 2024): detached and oscillatory hallucinations.
* MetricX-24 (Juraska et al., WMT 2024): empty / unrelated / undertranslation / duplication /
  missing punctuation failure modes.

The MQM weights follow the WMT / Google convention implemented in scoring.py:
    critical = 25, major = 5, minor = 1, minor fluency/punctuation = 0.1.
DEMETR uses "critical" for many accuracy errors (NE, numbers, negation); the production WMT
annotations mostly use major/minor. For the pilot we use "major" for localized content errors
(weight 5) and "critical" (weight 25) only for full hallucination insertions, and record the
DEMETR severity in `source_inspiration` so the mapping is explicit and adjustable.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .scoring import make_error

_SENT_END_RE = re.compile(r'[.!?…]+["»”’\')\]]*')
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
_WORD_RE = re.compile(r"\S+")
_ALPHA_RE = re.compile(r"^[^\W\d_]+$", re.UNICODE)
_LATIN_UPPER = "A-ZÀ-ÖØ-Þ"
_ENTITY_RE = re.compile(
    rf"[{_LATIN_UPPER}][\w'’\-]+(?:\s+(?:[{_LATIN_UPPER}][\w'’\-]+|of|the|and|de|van|von|der|da|del|la)){{0,3}}"
)


@dataclass
class Sent:
    start: int
    end: int
    text: str

    @property
    def words(self) -> List[Tuple[int, int, str]]:
        """(start, end, token) relative to the sentence start."""
        return [(m.start(), m.end(), m.group()) for m in _WORD_RE.finditer(self.text)]


def split_sentences(text: str) -> List[Sent]:
    """Regex sentence splitter that keeps exact char offsets (good enough for perturbations)."""
    out: List[Sent] = []
    n = len(text)
    start = 0

    def add(s: int, e: int) -> None:
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            out.append(Sent(s, e, text[s:e]))

    for m in _SENT_END_RE.finditer(text):
        end = m.end()
        if end < n and not text[end].isspace():
            continue
        add(start, end)
        start = end
    add(start, n)
    return out


_JUNK_MARKERS = (
    "http", "www.", "archived from", "from the original on", "retrieved ", "↑", "isbn", "doi:",
    "pmid", "bibcode", "arxiv", "citace", "externí odkazy", "external links", "references",
    "reference list", "související články", "afrit af", "geymt þann", "sótt ",
)


def is_junk_sentence(text: str) -> bool:
    """Citation / reference / archive-footer lines that are not prose translation targets."""
    low = text.lower()
    if any(m in low for m in _JUNK_MARKERS):
        return True
    if text[:1] in "\"„“„'«":
        return True
    return False


def _eligible_sents(text: str, min_words: int = 8) -> List[Sent]:
    out: List[Sent] = []
    for s in split_sentences(text):
        if len(s.text.split()) < min_words:
            continue
        if "\n" in s.text:
            continue
        if s.text[-1] not in ".!?…" and s.text[-1] not in "\"'»”’)]":
            continue
        # Real sentence starts are capitalised (or quoted); lowercase fragments appear when an
        # abbreviation (e.g. "t.d." / "e.g.") tricks the splitter - skip them.
        if not (s.text[0].isupper() or s.text[0] in "\"'«“„"):
            continue
        if is_junk_sentence(s.text):
            continue
        out.append(s)
    return out


def prose_ratio(text: str) -> float:
    """Share of sentence-like units that look like real prose (not citations/references)."""
    total = 0
    prose = 0
    for s in split_sentences(text):
        if "\n" in s.text:
            continue
        if len(s.text.split()) < 8:
            continue
        if s.text[-1] not in ".!?…\"'»”’)]":
            continue
        total += 1
        if not is_junk_sentence(s.text):
            prose += 1
    return (prose / total) if total else 0.0


def _entity_spans(text: str) -> List[Tuple[int, int, str]]:
    """Heuristic named-entity spans: capitalised word sequences (1-4 words) in prose sentences."""
    ents: List[Tuple[int, int, str]] = []
    for sent in _eligible_sents(text, min_words=6):
        for m in _ENTITY_RE.finditer(sent.text):
            val = m.group().strip()
            if len(val) < 3:
                continue
            # A single capitalised word at sentence start is usually just sentence case.
            if m.start() == 0 and " " not in val and text.count(val) < 2:
                continue
            ents.append((sent.start + m.start(), sent.start + m.end(), val))
    ents.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    out: List[Tuple[int, int, str]] = []
    for s, e, v in ents:
        if out and s < out[-1][1]:
            continue
        out.append((s, e, v))
    return out


def extract_entities(text: str) -> List[str]:
    """Public helper: heuristic entity strings found in a text."""
    return [v for _, _, v in _entity_spans(text)]


def _mutate_number(orig: str, rng: random.Random) -> Optional[str]:
    """Change one digit of a number so that the length/format is preserved."""
    digit_idx = [i for i, ch in enumerate(orig) if ch.isdigit()]
    if not digit_idx:
        return None
    if orig.startswith("0") and len(orig) > 1:
        digit_idx = [i for i in digit_idx if i != 0]
        if not digit_idx:
            return None
    rng.shuffle(digit_idx)
    for i in digit_idx:
        ch = orig[i]
        choices = [str(d) for d in range(10) if str(d) != ch]
        if i == 0 and orig[0] == "0":
            continue
        new = orig[:i] + rng.choice(choices) + orig[i + 1 :]
        if new != orig:
            return new
    return None


# --------------------------------------------------------------------------------------
# Operations. Each returns (new_text, error_dict) or None.
# --------------------------------------------------------------------------------------


def _in_brackets(text: str, s: int, e: int) -> bool:
    """True if [s, e) sits inside an unclosed square bracket (e.g. a citation marker)."""
    return text.rfind("[", 0, s) > text.rfind("]", 0, s)


def op_num_swap(text: str, rng: random.Random, ctx: Dict[str, Any]) -> Optional[Tuple[str, Dict[str, Any]]]:
    cands: List[Tuple[int, int, str]] = []
    for sent in _eligible_sents(text, min_words=8):
        for m in _NUMBER_RE.finditer(sent.text):
            if not (1 <= len(m.group()) <= 12):
                continue
            s_abs = sent.start + m.start()
            e_abs = sent.start + m.end()
            if _in_brackets(text, s_abs, e_abs):
                continue
            if s_abs > 0 and text[s_abs - 1] in "/=#":
                continue
            if "http" in text[max(0, s_abs - 16) : s_abs].lower():
                continue
            cands.append((s_abs, e_abs, m.group()))
    if not cands:
        return None
    rng.shuffle(cands)
    for s, e, orig in cands:
        new_num = _mutate_number(orig, rng)
        if not new_num or new_num == orig:
            continue
        new_text = text[:s] + new_num + text[e:]
        err = make_error(
            "accuracy", "mistranslation", "major", s, s + len(new_num), new_num,
            perturbation="num_swap",
            original_span_text=orig,
            note="numeric value altered",
            source_inspiration="SMAUG transf-swp-num; DEMETR 10 incorrect numeric",
        )
        return new_text, err
    return None


def op_ne_swap(text: str, rng: random.Random, ctx: Dict[str, Any]) -> Optional[Tuple[str, Dict[str, Any]]]:
    ents = _entity_spans(text)
    if not ents:
        return None
    rng.shuffle(ents)
    for s, e, val in ents:
        others = [v for (s2, e2, v) in ents if v != val and not (s2 < e and s < e2)]
        pool = others if others else [v for v in ctx.get("entity_pool", []) if v != val]
        if not pool:
            continue
        repl = rng.choice(pool)
        # Avoid a no-op or turning an entity into a substring of itself.
        if repl == val or repl.lower() == val.lower():
            continue
        new_text = text[:s] + repl + text[e:]
        err = make_error(
            "accuracy", "mistranslation", "major", s, s + len(repl), repl,
            perturbation="ne_swap",
            original_span_text=val,
            note="named entity replaced by a different entity",
            source_inspiration="SMAUG transf-swp-ne; DEMETR 9 replaced named entity",
        )
        return new_text, err
    return None


_ABBREV = {
    "osv", "t.d", "td", "e.g", "etc", "sr", "jr", "dr", "st", "no", "vol", "ca", "o.fl",
    "þ.e", "p.e", "m.a", "m.fl", "f.eks", "eks", "bls", "nr", "útg", "al", "eds",
}


def op_punct_delete(text: str, rng: random.Random, ctx: Dict[str, Any]) -> Optional[Tuple[str, Dict[str, Any]]]:
    cands = []
    for sent in _eligible_sents(text, min_words=8):
        t = sent.text.rstrip()
        if len(t) < 25 or not t.endswith(".") or t.endswith(".."):
            continue
        words = t[:-1].split()
        if not words:
            continue
        last = words[-1].strip("\"'»“”()[]").lower()
        if len(last) < 4 or not _ALPHA_RE.match(last) or last in _ABBREV:
            continue
        # Filter list fragments / table rows: need several words of reasonable length.
        if sum(1 for w in t.split() if len(w) >= 4) < 4:
            continue
        cands.append((sent.start, t))
    if not cands:
        return None
    start, t = rng.choice(cands)
    dot = start + len(t) - 1
    new_text = text[:dot] + text[dot + 1 :]
    err = make_error(
        "fluency", "punctuation", "minor", dot, dot, "",
        perturbation="punct_delete",
        removed_text=".",
        note="sentence-final period removed",
        source_inspiration="DEMETR 27 omitted final punctuation (minor); SMAUG transf-del-punct-span",
    )
    return new_text, err


def op_word_swap(text: str, rng: random.Random, ctx: Dict[str, Any]) -> Optional[Tuple[str, Dict[str, Any]]]:
    sents = _eligible_sents(text, min_words=8)
    rng.shuffle(sents)
    for sent in sents:
        ws = sent.words
        pairs = []
        for i in range(1, len(ws) - 1):
            a, b = ws[i], ws[i + 1]
            if not (_ALPHA_RE.match(a[2]) and _ALPHA_RE.match(b[2])):
                continue
            if len(a[2]) < 3 or len(b[2]) < 3:
                continue
            if b[2][0].isupper():
                continue
            pairs.append((i, i + 1))
        if not pairs:
            continue
        i, j = rng.choice(pairs)
        s = sent.start + ws[i][0]
        e = sent.start + ws[j][1]
        between = text[sent.start + ws[i][1] : sent.start + ws[j][0]]
        orig_region = text[s:e]
        new_region = ws[j][2] + between + ws[i][2]
        new_text = text[:s] + new_region + text[e:]
        err = make_error(
            "fluency", "grammar", "minor", s, s + len(new_region), new_region,
            perturbation="word_swap",
            original_span_text=orig_region,
            note="two adjacent words swapped",
            source_inspiration="DEMETR 14 switched word order (minor)",
        )
        return new_text, err
    return None


def op_span_repeat(text: str, rng: random.Random, ctx: Dict[str, Any]) -> Optional[Tuple[str, Dict[str, Any]]]:
    sents = _eligible_sents(text, min_words=8)
    rng.shuffle(sents)
    for sent in sents:
        ws = sent.words
        starts: List[Tuple[int, int]] = []
        for i in range(1, len(ws)):
            for n in range(2, 5):
                if i + n > len(ws):
                    break
                chunk = ws[i : i + n]
                if not all(_ALPHA_RE.match(w[2]) for w in chunk):
                    continue
                # Require the words to be separated only by whitespace.
                ok = True
                for a, b in zip(chunk, chunk[1:]):
                    if not text[sent.start + a[1] : sent.start + b[0]].isspace():
                        ok = False
                        break
                if ok:
                    starts.append((i, n))
        if not starts:
            continue
        i, n = rng.choice(starts)
        s = sent.start + ws[i][0]
        e = sent.start + ws[i + n - 1][1]
        orig_span = text[s:e]
        new_region = f"{orig_span} {orig_span} {orig_span}"
        new_text = text[:s] + new_region + text[e:]
        err = make_error(
            "accuracy", "addition", "major", s, s + len(new_region), new_region,
            perturbation="span_repeat",
            original_span_text=orig_span,
            note="2-4 word span repeated three times (oscillatory hallucination)",
            source_inspiration="xCOMET oscillatory hallucination; DEMETR 1/2 word repetition",
        )
        return new_text, err
    return None


def op_sentence_duplicate(text: str, rng: random.Random, ctx: Dict[str, Any]) -> Optional[Tuple[str, Dict[str, Any]]]:
    sents = _eligible_sents(text, min_words=8)
    if not sents:
        return None
    sent = rng.choice(sents)
    ins = " " + sent.text
    new_text = text[: sent.end] + ins + text[sent.end :]
    ns = sent.end + 1
    err = make_error(
        "accuracy", "addition", "major", ns, ns + len(sent.text), sent.text,
        perturbation="sentence_duplicate",
        note="sentence duplicated",
        source_inspiration="MetricX duplication failure mode; DEMETR repetition",
    )
    return new_text, err


def op_sentence_delete(text: str, rng: random.Random, ctx: Dict[str, Any]) -> Optional[Tuple[str, Dict[str, Any]]]:
    sents = _eligible_sents(text, min_words=8)
    if len(sents) < 2:
        return None
    sent = rng.choice(sents)
    left = text[: sent.start].rstrip()
    right = text[sent.end :]
    # Keep a single separator when both sides of the cut were separated by whitespace.
    new_text = left + right
    err = make_error(
        "accuracy", "omission", "major", len(left), len(left), "",
        perturbation="sentence_delete",
        removed_text=sent.text,
        note="whole sentence omitted",
        source_inspiration="DEMETR omissions (20-24); MetricX undertranslation; coverage deletion",
    )
    return new_text, err


def op_untranslated_insert(text: str, rng: random.Random, ctx: Dict[str, Any]) -> Optional[Tuple[str, Dict[str, Any]]]:
    source_text = ctx.get("source_text") or ""
    src_sents = [
        s
        for s in split_sentences(source_text)
        if 5 <= len(s.text.split()) <= 40 and "\n" not in s.text and not is_junk_sentence(s.text)
    ]
    if not src_sents:
        return None
    rng.shuffle(src_sents)
    chunk = None
    for s in src_sents:
        words = [w for w in s.text.split() if any(ch.isalpha() for ch in w)]
        if len(words) < 4:
            continue
        k = rng.randint(3, min(7, len(words)))
        piece = " ".join(words[:k]).strip("\"'“”«»,;:()[]")
        if len(piece.split()) >= 3 and any(ch.isalpha() for ch in piece):
            chunk = piece
            break
    if not chunk:
        return None
    tgt_sents = _eligible_sents(text, min_words=6)
    pos = rng.choice(tgt_sents).end if tgt_sents else len(text)
    prefix = "" if pos == 0 else " "
    new_text = text[:pos] + prefix + chunk + text[pos:]
    ns = pos + len(prefix)
    err = make_error(
        "accuracy", "untranslated", "major", ns, ns + len(chunk), chunk,
        perturbation="untranslated_insert",
        note="source-language fragment left untranslated and inserted at a sentence boundary",
        source_inspiration="DEMETR 4 untranslated word / codemix (major); xCOMET untranslated",
    )
    return new_text, err


def op_unrelated_insert(text: str, rng: random.Random, ctx: Dict[str, Any]) -> Optional[Tuple[str, Dict[str, Any]]]:
    pool = ctx.get("sentence_pool") or []
    if not pool:
        return None
    candidates = [p for p in pool if p not in text]
    if not candidates:
        return None
    tgt_sents = _eligible_sents(text, min_words=6)
    pos = rng.choice(tgt_sents).end if tgt_sents else len(text)
    rng.shuffle(candidates)
    sentence = candidates[0]
    prefix = "" if pos == 0 else " "
    new_text = text[:pos] + prefix + sentence + text[pos:]
    ns = pos + len(prefix)
    err = make_error(
        "accuracy", "addition", "critical", ns, ns + len(sentence), sentence,
        perturbation="unrelated_insert",
        note="unrelated sentence from another document inserted (detached hallucination)",
        source_inspiration="xCOMET detached hallucination; DEMETR 33 unrelated translation; SMAUG insertion",
    )
    return new_text, err


# kind -> (function, mqm error type, severity, source)
PERTURBATIONS: Dict[str, Dict[str, Any]] = {
    "num_swap": {
        "fn": op_num_swap, "mqm": "accuracy/mistranslation", "severity": "major",
        "description": "one digit of a number changed",
        "research": "SMAUG transf-swp-num; DEMETR #10 incorrect numeric",
    },
    "ne_swap": {
        "fn": op_ne_swap, "mqm": "accuracy/mistranslation", "severity": "major",
        "description": "a named entity replaced by another entity",
        "research": "SMAUG transf-swp-ne; DEMETR #9 replaced named entity",
    },
    "punct_delete": {
        "fn": op_punct_delete, "mqm": "fluency/punctuation", "severity": "minor",
        "description": "sentence-final period removed (weight 0.1)",
        "research": "DEMETR #27 omitted final punctuation; SMAUG transf-del-punct-span",
    },
    "word_swap": {
        "fn": op_word_swap, "mqm": "fluency/grammar", "severity": "minor",
        "description": "two adjacent words swapped",
        "research": "DEMETR #14 switched word order (word swap)",
    },
    "span_repeat": {
        "fn": op_span_repeat, "mqm": "accuracy/addition", "severity": "major",
        "description": "2-4 word span repeated three times",
        "research": "xCOMET oscillatory hallucination; DEMETR #1/#2 word repetition",
    },
    "sentence_duplicate": {
        "fn": op_sentence_duplicate, "mqm": "accuracy/addition", "severity": "major",
        "description": "one sentence duplicated",
        "research": "MetricX duplication failure mode",
    },
    "sentence_delete": {
        "fn": op_sentence_delete, "mqm": "accuracy/omission", "severity": "major",
        "description": "one sentence omitted",
        "research": "DEMETR omissions; MetricX undertranslation; coverage deletion",
    },
    "untranslated_insert": {
        "fn": op_untranslated_insert, "mqm": "accuracy/untranslated", "severity": "major",
        "description": "source-language fragment inserted into the translation",
        "research": "DEMETR #4 untranslated word (codemix)",
    },
    "unrelated_insert": {
        "fn": op_unrelated_insert, "mqm": "accuracy/addition", "severity": "critical",
        "description": "unrelated sentence from another document inserted",
        "research": "xCOMET detached hallucination; DEMETR #33 unrelated translation; SMAUG insertion",
    },
}


def apply_perturbation(
    text: str, kind: str, rng: random.Random, ctx: Optional[Dict[str, Any]] = None
) -> Optional[Dict[str, Any]]:
    """Apply one perturbation. Returns {"text", "error"} or None if not applicable."""
    if kind not in PERTURBATIONS:
        raise KeyError(f"Unknown perturbation: {kind}")
    ctx = ctx or {}
    res = PERTURBATIONS[kind]["fn"](text, rng, ctx)
    if res is None:
        return None
    new_text, err = res
    if new_text == text:
        return None
    s, e = err["span_start"], err["span_end"]
    if not (0 <= s <= e <= len(new_text)):
        raise AssertionError(f"{kind}: bad span {s}:{e} for len {len(new_text)}")
    if new_text[s:e] != (err["span_text"] or ""):
        raise AssertionError(f"{kind}: span text mismatch: {new_text[s:e]!r} != {err['span_text']!r}")
    return {"text": new_text, "error": err}
