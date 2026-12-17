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
from typing import Any

from .scoring import make_error

# CJK scripts (kana, han, hangul, compatibility ideographs) are written without word spaces and use
# full-width sentence punctuation; count each CJK character as one word unit and split on 。！？.
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]")
_CJK_TERMINALS = "。！？"
_SENT_TERMINALS = ".!?…。！？"
_CLOSERS = "\"'»”’)]」』】）》〉"
_SENT_STARTS = "\"'«“„¿¡（「『【"

# Sentence end: terminal punctuation, optional inline citation markers like ".[1][2]", optional closers.
_SENT_END_RE = re.compile(r'[.!?…。！？]+(?:\s*\[\d+\])*["»”’\')\]」』】）》〉]*')
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
_WORD_RE = re.compile(r"\S+")
_ALPHA_RE = re.compile(r"^[^\W\d_]+$", re.UNICODE)
_LATIN_UPPER = "A-ZÀ-ÖØ-Þ"
_UPPER = "A-ZÀ-ÖØ-ÞА-ЯЁ"
_ENTITY_RE = re.compile(
    rf"[{_UPPER}][\w'’\-]+(?:\s+(?:[{_UPPER}][\w'’\-]+|of|the|and|de|van|von|der|da|del|la)){{0,3}}"
)


def has_cjk(text: str) -> bool:
    """True if the text contains CJK (kana / han / hangul) characters."""
    return bool(_CJK_RE.search(text or ""))


def word_count(text: str) -> int:
    """Whitespace-token count, with CJK characters counted individually (zh/ja have no word spaces)."""
    n = 0
    for tok in (text or "").split():
        cjk = len(_CJK_RE.findall(tok))
        n += (cjk + len(_CJK_RE.sub(" ", tok).split())) if cjk else 1
    return n


def sentence_start_ok(ch: str) -> bool:
    """Whether a character can start a prose sentence (uppercase letter, digit, quote, inverted mark, CJK)."""
    return bool(ch) and (ch.isupper() or ch.isdigit() or ch in _SENT_STARTS or bool(_CJK_RE.match(ch)))


@dataclass
class Sent:
    start: int
    end: int
    text: str

    @property
    def words(self) -> list[tuple[int, int, str]]:
        """(start, end, token) relative to the sentence start."""
        return [(m.start(), m.end(), m.group()) for m in _WORD_RE.finditer(self.text)]


def _false_sentence_boundary(text: str, m: re.Match[str]) -> bool:
    """True if a punctuation match is an abbreviation/initial/ordinal rather than a sentence end.

    Examples that must NOT split: "s.s. vélum", "D.Phil. prófi", "Þann 25. september", "Thomas W. Simons".
    """
    seg = m.group()
    if "." not in seg:
        return False
    nxt = text[m.end():].lstrip()[:1]
    # period followed by a lowercase word => abbreviation / ordinal inside the sentence
    # (unless citation markers follow the period, which normally mark a real sentence end)
    if "[" not in seg and nxt and nxt.islower():
        return True
    # single capital letter followed by a period => personal initial ("Thomas W. Simons")
    dot = m.start() + seg.rfind(".")
    k = dot - 1
    while k >= 0 and text[k].isalpha():
        k -= 1
    tok = text[k + 1:dot]
    if len(tok) == 1 and tok.isupper():
        return True
    return False


def split_sentences(text: str) -> list[Sent]:
    """Regex sentence splitter that keeps exact char offsets, with abbreviation/initial guards."""
    out: list[Sent] = []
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
        seg = m.group()
        cjk_term = any(ch in seg for ch in _CJK_TERMINALS)
        # CJK sentences are not followed by whitespace: always allow a split after 。！？
        if end < n and not text[end].isspace() and not cjk_term:
            continue
        if _false_sentence_boundary(text, m):
            continue
        add(start, end)
        start = end
    add(start, n)
    return out


_JUNK_MARKERS = (
    "http", "www.", "archived from", "from the original on", "retrieved ", "↑", "isbn", "doi:",
    "pmid", "bibcode", "arxiv", "citace", "externí odkazy", "external links", "references",
    "reference list", "související články", "afrit af", "geymt þann", "sótt ",
    "参考文献", "參考文獻", "参考资料", "外部リンク", "関連項目", "脚注", "примечания",
    "литература", "внешние ссылки", "см. также",
)


def is_junk_sentence(text: str) -> bool:
    """Citation / reference / archive-footer lines that are not prose translation targets."""
    low = text.lower()
    if any(m in low for m in _JUNK_MARKERS):
        return True
    if text[:1] in "\"„“„'«":
        return True
    return False


def _eligible_sents(text: str, min_words: int = 8) -> list[Sent]:
    out: list[Sent] = []
    for s in split_sentences(text):
        if word_count(s.text) < min_words:
            continue
        if "\n" in s.text:
            continue
        if s.text[-1] not in _SENT_TERMINALS and s.text[-1] not in _CLOSERS:
            continue
        # Real sentence starts are capitalised (or quoted / CJK); lowercase fragments appear when an
        # abbreviation (e.g. "t.d." / "e.g.") tricks the splitter - skip them.
        if not sentence_start_ok(s.text[0]):
            continue
        if is_junk_sentence(s.text):
            continue
        out.append(s)
    return out


def prose_sentences(text: str, min_words: int = 8) -> list[Sent]:
    """Public helper: prose, non-citation, capitalised sentences with exact offsets."""
    return _eligible_sents(text, min_words=min_words)


def prose_ratio(text: str) -> float:
    """Share of sentence-like units that look like real prose (not citations/references)."""
    total = 0
    prose = 0
    for s in split_sentences(text):
        if "\n" in s.text:
            continue
        if word_count(s.text) < 8:
            continue
        if s.text[-1] not in _SENT_TERMINALS and s.text[-1] not in _CLOSERS:
            continue
        total += 1
        if not is_junk_sentence(s.text):
            prose += 1
    return (prose / total) if total else 0.0


# Common capitalised function words / sentence adverbs that are not named entities.
_ENTITY_STOPWORDS = {
    "Þegar", "Hann", "Hún", "Þeir", "Þær", "Það", "Þessi", "Þetta", "Eins", "Auk", "Með", "Eftir",
    "Frá", "Árið", "Fyrir", "Einnig", "Síðan", "Áður", "Allt", "Bæði", "Aðeins", "Flestir", "Annar",
    "Önnur", "Fyrsti", "Fyrsta", "Seint", "Nú", "Hér", "Þar", "Svo", "En", "Og", "Sem", "Til", "Við",
    "Yfir", "Undir", "Milli", "Innan", "Utan", "Samkvæmt", "Samt", "Hjá", "Gegnum", "Rétt", "Nokkrir",
    "Nokkur", "Margir", "Mikill", "Lítill", "Stór", "Hæsti", "Lægsti", "Mikilfenglegast", "Loks", "Aftur",
    "Saman", "Oft", "Stundum", "Aldrei", "Bara", "Einn", "Ein", "Eitt", "The", "This", "That", "These",
    "Those", "When", "While", "However", "Also", "In", "On", "At", "By", "For", "From", "With", "And",
    "But", "Or", "As", "It", "He", "She", "They", "We", "You", "His", "Her", "Their", "Its", "A", "An",
}


def _entity_spans(text: str) -> list[tuple[int, int, str]]:
    """Heuristic named-entity spans: capitalised word sequences (1-4 words) in prose sentences."""
    ents: list[tuple[int, int, str]] = []
    for sent in _eligible_sents(text, min_words=6):
        st = sent.text
        for m in _ENTITY_RE.finditer(st):
            s0 = m.start()
            # Must start at a token boundary: skip matches inside dotted abbreviations ("Phil" in
            # "D.Phil."), hyphenated tokens or words/numbers.
            if s0 > 0 and (st[s0 - 1].isalnum() or st[s0 - 1] in "._'’-"):
                continue
            # Trailing dotted abbreviation fragment ("D." / "W." / "s.s.") is not an entity.
            val = m.group().strip()
            if not val or len(val) < 3 or val.endswith("."):
                continue
            # A single capitalised word at sentence start is usually just sentence case.
            if s0 == 0 and " " not in val:
                continue
            if " " not in val and (val in _ENTITY_STOPWORDS or val.lower() in _ENTITY_STOPWORDS):
                continue
            # Hyphenated single tokens ("U-laga", "Mið-") are terms/prefixes, not named entities.
            if " " not in val and "-" in val:
                continue
            ents.append((sent.start + s0, sent.start + s0 + len(val), val))
    ents.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    out: list[tuple[int, int, str]] = []
    for s, e, v in ents:
        if out and s < out[-1][1]:
            continue
        out.append((s, e, v))
    return out


def extract_entities(text: str) -> list[str]:
    """Public helper: heuristic entity strings found in a text."""
    return [v for _, _, v in _entity_spans(text)]


def _mutate_number(orig: str, rng: random.Random) -> str | None:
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


def op_num_swap(text: str, rng: random.Random, ctx: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    cands: list[tuple[int, int, str]] = []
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


def op_ne_swap(text: str, rng: random.Random, ctx: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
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


def op_punct_delete(text: str, rng: random.Random, ctx: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    cands: list[tuple[int, str, str]] = []
    for sent in _eligible_sents(text, min_words=8):
        t = sent.text.rstrip()
        if len(t) < 25:
            continue
        if t.endswith(".") and not t.endswith(".."):
            terminal = "."
        elif t.endswith("。"):
            terminal = "。"
        else:
            continue
        body = t[:-1]
        if terminal == ".":
            words = body.split()
            if not words:
                continue
            last = words[-1].strip("\"'»“”()[]").lower()
            if len(last) < 4 or not _ALPHA_RE.match(last) or last in _ABBREV:
                continue
            # Filter list fragments / table rows: need several words of reasonable length.
            if sum(1 for w in body.split() if len(w) >= 4) < 4:
                continue
        elif word_count(body) < 8:
            continue
        cands.append((sent.start, t, terminal))
    if not cands:
        return None
    start, t, terminal = rng.choice(cands)
    dot = start + len(t) - 1
    new_text = text[:dot] + text[dot + 1 :]
    err = make_error(
        "fluency", "punctuation", "minor", dot, dot, "",
        perturbation="punct_delete",
        removed_text=terminal,
        note="sentence-final period removed",
        source_inspiration="DEMETR 27 omitted final punctuation (minor); SMAUG transf-del-punct-span",
    )
    return new_text, err


def op_word_swap(text: str, rng: random.Random, ctx: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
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


def op_span_repeat(text: str, rng: random.Random, ctx: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    sents = _eligible_sents(text, min_words=8)
    rng.shuffle(sents)
    for sent in sents:
        ws = sent.words
        starts: list[tuple[int, int]] = []
        for i in range(1, len(ws)):
            for n in range(2, 5):
                if i + n > len(ws):
                    break
                chunk = ws[i : i + n]
                if not all(_ALPHA_RE.match(w[2]) for w in chunk):
                    continue
                # Require the words to be separated only by whitespace.
                ok = True
                for a, b in zip(chunk, chunk[1:], strict=False):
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


def op_sentence_duplicate(text: str, rng: random.Random, ctx: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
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


def op_sentence_delete(text: str, rng: random.Random, ctx: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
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


def op_untranslated_insert(text: str, rng: random.Random, ctx: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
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


def op_unrelated_insert(text: str, rng: random.Random, ctx: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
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


# ---- Batch 2: typography, spelling, omission variants (deterministic, language-agnostic) ----


def op_char_typo(text: str, rng: random.Random, ctx: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Delete one interior character or transpose two adjacent characters inside a long word."""
    sents = _eligible_sents(text, min_words=8)
    rng.shuffle(sents)
    for sent in sents:
        cands = [w for w in sent.words if len(w[2]) >= 6 and _ALPHA_RE.match(w[2])]
        if not cands:
            continue
        rng.shuffle(cands)
        for w in cands:
            s_rel, e_rel, tok = w
            i = rng.randint(1, len(tok) - 2)
            mode = rng.choice(["delete", "transpose"])
            if mode == "delete":
                new_tok = tok[:i] + tok[i + 1 :]
            else:
                if tok[i].lower() == tok[i + 1].lower():
                    continue
                new_tok = tok[:i] + tok[i + 1] + tok[i] + tok[i + 2 :]
            if new_tok == tok or len(new_tok) < 5:
                continue
            ns = sent.start + s_rel
            new_text = text[:ns] + new_tok + text[ns + len(tok) :]
            err = make_error(
                "fluency", "spelling", "minor", ns, ns + len(new_tok), new_tok,
                perturbation="char_typo",
                original_span_text=tok,
                note=f"single-character {'deletion' if mode == 'delete' else 'transposition'} inside a word (misspelling)",
                source_inspiration="DEMETR #25 misspelled word / #26 deleted character (minor)",
            )
            return new_text, err
    return None


def op_punct_add(text: str, rng: random.Random, ctx: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Duplicate an existing comma inside a prose sentence (extra punctuation)."""
    cands: list[int] = []
    for sent in _eligible_sents(text, min_words=8):
        for m in re.finditer(",", sent.text):
            i = m.start()
            if i == 0 or i >= len(sent.text) - 1:
                continue
            prev_ch, next_ch = sent.text[i - 1], sent.text[i + 1]
            if prev_ch.isdigit() and next_ch.isdigit():
                continue
            if prev_ch == "," or next_ch == ",":
                continue
            cands.append(sent.start + i)
    if not cands:
        return None
    pos = rng.choice(cands)
    new_text = text[:pos] + ",," + text[pos + 1 :]
    err = make_error(
        "fluency", "punctuation", "minor", pos, pos + 2, ",,",
        perturbation="punct_add",
        original_span_text=",",
        note="extra comma added (duplicated existing comma)",
        source_inspiration="DEMETR #28 added punctuation (minor)",
    )
    return new_text, err


def op_case_error(text: str, rng: random.Random, ctx: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Lowercase the sentence-initial capital letter of one sentence."""
    sents = [s for s in _eligible_sents(text, min_words=8) if s.text[0].isupper()]
    if not sents:
        return None
    sent = rng.choice(sents)
    new_first = sent.text[0].lower()
    if new_first == sent.text[0]:
        return None
    new_text = text[: sent.start] + new_first + text[sent.start + 1 :]
    err = make_error(
        "fluency", "spelling", "minor", sent.start, sent.start + 1, new_first,
        perturbation="case_error",
        original_span_text=sent.text[0],
        note="sentence-initial capital letter lowercased (casing error)",
        source_inspiration="DEMETR #30 lowercased sentence / #31 first word lowercased (minor)",
    )
    return new_text, err


_PAREN_RE = re.compile(r"\s?\(([^()]{12,180})\)")


def op_parenthetical_delete(text: str, rng: random.Random, ctx: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Delete a parenthetical phrase (3-18 words) from a prose sentence."""
    cands: list[tuple[int, int, str]] = []
    for sent in _eligible_sents(text, min_words=8):
        for m in _PAREN_RE.finditer(sent.text):
            inner = m.group(1)
            wc = len(inner.split())
            if not (3 <= wc <= 18):
                continue
            if not any(ch.isalpha() for ch in inner):
                continue
            # skip year/range-only parentheticals e.g. "(1563-1620)" or "(c. 1500)"
            if all(not any(ch.isalpha() for ch in tok) for tok in inner.split()):
                continue
            cands.append((sent.start + m.start(), sent.start + m.end(), m.group(0)))
    if not cands:
        return None
    s, e, removed = rng.choice(cands)
    new_text = text[:s] + text[e:]
    err = make_error(
        "accuracy", "omission", "major", s, s, "",
        perturbation="parenthetical_delete",
        removed_text=removed.strip(),
        note="parenthetical phrase omitted",
        source_inspiration="DEMETR #5 omitted prepositional phrase / #20 omitted adj/adv; coverage deletion",
    )
    return new_text, err


def op_word_drop(text: str, rng: random.Random, ctx: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Delete one content-like word (alphabetic, length >= 6, not sentence-initial) from a sentence."""
    sents = _eligible_sents(text, min_words=8)
    rng.shuffle(sents)
    for sent in sents:
        ws = sent.words
        cands = [
            (i, w) for i, w in enumerate(ws)
            if 1 <= i < len(ws) - 1 and len(w[2]) >= 6 and _ALPHA_RE.match(w[2]) and not w[2][0].isupper()
        ]
        if not cands:
            continue
        _, w = rng.choice(cands)
        s0, e0 = sent.start + w[0], sent.start + w[1]
        if s0 > 0 and text[s0 - 1] == " ":
            s0 -= 1
        elif e0 < len(text) and text[e0] == " ":
            e0 += 1
        new_text = text[:s0] + text[e0:]
        err = make_error(
            "accuracy", "omission", "major", s0, s0, "",
            perturbation="word_drop",
            removed_text=w[2],
            note="single content word deleted",
            source_inspiration="DEMETR #21-#24 omitted content verb/noun/subject/NE (critical in DEMETR)",
        )
        return new_text, err
    return None


_CLAUSE_BOUNDARY_RE = re.compile(r"[,;:—–]|\s-\s")

# Words that typically introduce a removable final clause (relative pronouns / conjunctions).
# Multilingual set covering en, is, cs, de, fr, es, it, nl, sv, da, nb + others for our pilot pairs.
_CLAUSE_STARTERS = {
    "sem", "er", "en", "að", "þar", "þegar", "ef", "og", "kde", "který", "která", "které", "kteří",
    "jež", "jenž", "což", "aby", "protože", "neboť", "když", "pokud", "ačkoli", "přestože", "jehož",
    "jejíž", "jejichž", "ale", "či", "nebo", "die", "der", "das", "dass", "weil", "ob", "wenn",
    "aber", "und", "that", "which", "who", "because", "when", "if", "and", "but", "or", "que", "qui",
    "car", "parce", "quand", "si", "mais", "et", "ou", "dat", "omdat", "als", "maar", "of", "om",
    "att", "som", "men", "fordi", "når", "hvis", "ett", "och", "eller", "där", "när",
    # Spanish / Portuguese
    "porque", "cuando", "pero", "donde", "quien", "quienes", "mientras", "aunque", "pues",
    "embora", "porém", "entretanto", "enquanto", "conforme", "pois", "mas", "onde", "quem", "cujo",
    # Russian
    "который", "которая", "которое", "которые", "которого", "которой", "которых", "котором", "которым",
    "что", "чтобы", "потому", "так", "когда", "если", "но", "или", "где", "пока", "хотя", "поскольку",
    "однако", "которую", "которыми", "чей", "чья", "чьи", "кем", "чем",
}


def op_sentence_truncate(text: str, rng: random.Random, ctx: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Drop the final clause of a long sentence (cut at its last top-level comma/semicolon/dash)."""
    sents = _eligible_sents(text, min_words=14)
    rng.shuffle(sents)
    for sent in sents:
        st = sent.text
        total_words = len(st.split())
        depth = 0
        cands: list[tuple[int, str, int]] = []
        for idx, ch in enumerate(st):
            if ch == "(":
                depth += 1
                continue
            if ch == ")":
                depth = max(0, depth - 1)
                continue
            if depth > 0:
                continue
            is_boundary = ch in ",;:"
            is_spaced_dash = ch in "—–" and 0 < idx < len(st) - 1 and st[idx - 1] == " " and st[idx + 1] == " "
            if not (is_boundary or is_spaced_dash):
                continue
            # skip decimal commas like "1,5"
            if ch == "," and 0 < idx < len(st) - 1 and st[idx - 1].isdigit() and st[idx + 1].isdigit():
                continue
            before = st[:idx].rstrip()
            k = len(before.split())
            if k < 5 or (total_words - k) < 4:
                continue
            if not (0.45 <= k / total_words <= 0.85):
                continue
            # Only cut before a clause starter (relative pronoun / conjunction) so the kept prefix
            # usually remains a well-formed sentence.
            after = st[idx + 1 :].lstrip(" ,;:—–-")
            m_next = re.match(r"[^\W\d_]+", after, re.UNICODE)
            if not m_next or m_next.group().lower() not in _CLAUSE_STARTERS:
                continue
            cands.append((idx, before, k))
        if not cands:
            continue
        # Use the LAST boundary so the removed part is the final clause (most natural undertranslation).
        i, before, k = cands[-1]
        new_sent = before.rstrip(",;:—–- ") + "."
        removed = st[i:].strip(" ,;:—–-")
        new_text = text[: sent.start] + new_sent + text[sent.end :]
        pos = sent.start + len(new_sent)
        err = make_error(
            "accuracy", "omission", "major", pos, pos, "",
            perturbation="sentence_truncate",
            removed_text=removed,
            original_span_text=sent.text,
            note=f"final clause removed at a punctuation boundary ({round((1 - k / total_words) * 100)}% of words dropped)",
            source_inspiration="MetricX undertranslation failure mode (words removed from the end; score 5-25)",
        )
        return new_text, err
    return None


# kind -> (function, mqm error type, severity, source)
PERTURBATIONS: dict[str, dict[str, Any]] = {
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
    "char_typo": {
        "fn": op_char_typo, "mqm": "fluency/spelling", "severity": "minor",
        "description": "one character deleted or two adjacent characters transposed inside a long word",
        "research": "DEMETR #25 misspelled word / #26 deleted character (minor)",
    },
    "punct_add": {
        "fn": op_punct_add, "mqm": "fluency/punctuation", "severity": "minor",
        "description": "extra comma added (existing comma duplicated; weight 0.1)",
        "research": "DEMETR #28 added punctuation (minor)",
    },
    "case_error": {
        "fn": op_case_error, "mqm": "fluency/spelling", "severity": "minor",
        "description": "sentence-initial capital letter lowercased",
        "research": "DEMETR #30 lowercased sentence / #31 first word lowercased (minor)",
    },
    "parenthetical_delete": {
        "fn": op_parenthetical_delete, "mqm": "accuracy/omission", "severity": "major",
        "description": "parenthetical phrase (3-18 words) omitted",
        "research": "DEMETR #5 omitted PP / #20 omitted adj-adv; coverage deletion",
    },
    "word_drop": {
        "fn": op_word_drop, "mqm": "accuracy/omission", "severity": "major",
        "description": "one content word (alphabetic, length >= 6) deleted",
        "research": "DEMETR #21-#24 omitted content verb/noun/subject/NE",
    },
    "sentence_truncate": {
        "fn": op_sentence_truncate, "mqm": "accuracy/omission", "severity": "major",
        "description": "final clause of a sentence removed at a comma/semicolon/dash boundary (25-60% of words dropped)",
        "research": "MetricX undertranslation failure mode (words removed from end)",
    },
}


def apply_perturbation(
    text: str, kind: str, rng: random.Random, ctx: dict[str, Any] | None = None
) -> dict[str, Any] | None:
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
