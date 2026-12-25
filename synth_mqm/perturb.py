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
_CLOSERS = "\"'»”’‘)]」』】）》〉"
_SENT_STARTS = "\"'«“„¿¡（「『【"

# Sentence end regex is defined after the ordinal/quote helpers below.
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
_WORD_RE = re.compile(r"\S+")
_ALPHA_RE = re.compile(r"^[^\W\d_]+$", re.UNICODE)
_LATIN_UPPER = "A-ZÀ-ÖØ-Þ"
_UPPER = "A-ZÀ-ÖØ-ÞА-ЯЁ"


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


# Uppercase German month/century/date-unit words that follow ordinal dots (26. Mai,
# 18. Jahrhunderts). Other languages use lowercase months and are handled by the lowercase guard.
_ORDINAL_FOLLOW_WORDS = {
    "Januar", "Jänner", "Februar", "Feb", "März", "Mrz", "April", "Apr", "Mai", "Juni",
    "Jun", "Juli", "Jul", "August", "Aug", "September", "Sep", "Sept", "Oktober", "Okt",
    "November", "Nov", "Dezember", "Dez", "Jahrhundert", "Jahrhunderts", "Jahrhunderte",
    "Jahrhunderten", "Jahrzehnt", "Jahrzehnts", "Jahr", "Jahre", "Jahren", "Jahres",
    "Jahrgang", "Band", "Bandes", "Kapitel", "Abschnitt", "Teil", "Auflage", "Ausgabe",
    "Jh", "Jhd", "Jahrh", "Jahrhundertwende", "Jahrtausend", "Jahrtausends",
}
_ABBREV_BEFORE_DOT = {
    "Jan", "Jän", "Feb", "Mrz", "Apr", "Jun", "Jul", "Aug", "Sep", "Sept", "Okt", "Nov",
    "Dez", "Jahrh", "Jhd", "Jh", "Nr", "Dr", "Prof", "St", "Str", "Abs", "Art", "Bd",
}
_CJK_QUOTE_CONTINUATIONS = set("ととはもがをにでへのや、")

_QUOTE_OPEN_CLOSE = {
    "«": "»", "‹": "›", "「": "」", "『": "』", "《": "》", "〈": "〉", "【": "】",
}
_QUOTE_CLOSERS = set(_QUOTE_OPEN_CLOSE.values()) | {"”"}


def _feed_quotes(stack: list[str], text: str, start: int = 0, end: int | None = None) -> bool:
    """Update a quote stack over text[start:end] (ASCII/fullwidth/curly/German/French/CJK).

    Uses surrounding characters to distinguish apostrophes/possessives and inch/foot marks (15",
    5') from quotation marks.
    """
    ok = True
    n = len(text)
    if end is None:
        end = n
    for i in range(start, end):
        ch = text[i]
        prev = text[i - 1] if i > 0 else ""
        nxt = text[i + 1] if i + 1 < n else ""
        if ch in ('"', '＂'):
            # Inch/second mark (15") unless it closes an already-open symmetric quote.
            if (
                prev.isdigit() and (not nxt or nxt.isspace() or not nxt.isalnum())
                and not (stack and stack[-1] == ch)
            ):
                continue
            if stack and stack[-1] == ch:
                stack.pop()
            else:
                stack.append(ch)
        elif ch == "'":
            # Apostrophe inside a word (don't), foot mark (5') or elided decade ('90s) is not a quote.
            if prev.isalnum() and nxt.isalnum():
                continue
            if (
                prev.isdigit() and (not nxt or not nxt.isalnum())
                and not (stack and stack[-1] == "'")
            ):
                continue
            if (
                nxt.isdigit()
                and (not prev or prev.isspace() or prev in "([{\"«“‘„—–-")
            ):
                continue
            if stack and stack[-1] == "'":
                stack.pop()
                continue
            # A word-final unmatched apostrophe before punctuation ("... with'.") is unbalanced.
            if prev.isalnum() and nxt in ".!?;:":
                ok = False
                continue
            # Opening single quote before a word at a boundary.
            if nxt.isalnum() and (not prev or prev.isspace() or prev in "([{\"«“‘„—–-"):
                stack.append("'")
                continue
            # A trailing apostrophe/quote fragment at end of text with no opener is unbalanced.
            if nxt == "" and prev.isalnum():
                ok = False
            elif not prev and nxt == "":
                ok = False
        elif ch == "‚":
            stack.append("‘")
        elif ch == "‘":
            if stack and stack[-1] == "‘":
                stack.pop()
            else:
                stack.append("’")
        elif ch == "’":
            if stack and stack[-1] in ("’", "‘"):
                stack.pop()
        elif ch == "„":
            stack.append("de")
        elif ch == "“":
            if stack and stack[-1] in ("de", "“"):
                stack.pop()
            else:
                stack.append("“")
        elif ch == "”":
            if stack and stack[-1] in ("“", "de"):
                stack.pop()
            else:
                ok = False
        elif ch in _QUOTE_OPEN_CLOSE:
            stack.append(_QUOTE_OPEN_CLOSE[ch])
        elif ch in _QUOTE_CLOSERS:
            if stack and stack[-1] == ch:
                stack.pop()
            else:
                ok = False
    return ok


def has_balanced_quotes(text: str) -> bool:
    """True when quote pairs in ``text`` are balanced (no orphan quote fragments)."""
    t = text or ""
    stack: list[str] = []
    ok = _feed_quotes(stack, t, 0, len(t))
    return ok and not stack


def _quote_fragment(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return True
    if t[0] in "»›」』》〉】”’＂":
        return True
    if t[-1] in "«‹「『《〈【„＂":
        return True
    return not has_balanced_quotes(t)


def _false_sentence_boundary(text: str, m: re.Match[str]) -> bool:
    """True if a punctuation match is an abbreviation/initial/ordinal rather than a sentence end.

    Examples that must NOT split: "s.s. vélum", "D.Phil. prófi", "Þann 25. september",
    "Thomas W. Simons", "Mitte des 18. Jahrhunderts", "am 26. Mai".
    """
    seg = m.group()
    if "." not in seg:
        return False
    dot = m.start() + seg.rfind(".")
    nxt = text[m.end():].lstrip()[:1]
    # period followed by a lowercase word => abbreviation / ordinal / date inside the sentence
    # (unless citation markers follow the period, which normally mark a real sentence end)
    if "[" not in seg and nxt and nxt.islower():
        return True
    # Ordinal/date dot after 1-4 digits followed by a German month/century/date unit (uppercase).
    if dot > 0 and text[dot - 1].isdigit():
        k = dot - 1
        while k >= 0 and text[k].isdigit():
            k -= 1
        ndigits = dot - k - 1
        if 1 <= ndigits <= 4:
            m_next = re.match(r"\s+([^\W\d_][\w-]*)", text[dot + 1:], re.UNICODE)
            if m_next and m_next.group(1) in _ORDINAL_FOLLOW_WORDS:
                return True
    # single capital letter followed by a period => personal initial ("Thomas W. Simons")
    k = dot - 1
    while k >= 0 and text[k].isalpha():
        k -= 1
    tok = text[k + 1:dot]
    if len(tok) == 1 and tok.isupper():
        return True
    # Known abbreviations before a year/number ("26. Okt. 1990", "18. Jahrh. 1990").
    if tok in _ABBREV_BEFORE_DOT and nxt.isdigit():
        return True
    return False


_SENT_END_RE = re.compile(
    r'[.!?…。！？]+(?:\s*\[\d+\])*["»”’\'‘“＂)\]」』】）》〉]*'
    r'(?:[ \t]*[»›”’‘」』】）》〉])?'
)


def split_sentences(text: str) -> list[Sent]:
    """Regex sentence splitter with exact offsets, abbreviation/ordinal/quote guards."""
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

    quote_stack: list[str] = []
    cursor = 0
    for m in _SENT_END_RE.finditer(text):
        end = m.end()
        seg = m.group()
        _feed_quotes(quote_stack, text, cursor, end)
        cursor = end
        cjk_term = any(ch in seg for ch in _CJK_TERMINALS)
        # CJK sentences are not followed by whitespace: allow a split after 。！？, except when a
        # closing CJK quote is embedded in a larger sentence ("「…。」と言った。" / quoting particle).
        if end < n and not text[end].isspace():
            if not cjk_term:
                continue
            if seg.rstrip()[-1:] in "」』】）》〉" and text[end] not in ".!?。！？":
                if text[end] in _CJK_QUOTE_CONTINUATIONS:
                    continue
                # Embedded quote followed by a new sentence starts a split at the closer.
        # A sentence-ending punctuation inside an open quote does not split until the quote closes;
        # this prevents orphan quote fragments from partial quoted sentences.
        if quote_stack:
            continue
        if _false_sentence_boundary(text, m):
            continue
        add(start, end)
        start = end
    add(start, n)
    return out


_JUNK_MARKERS = (
    "http://", "https://", "www.", "archived from", "from the original on",
    "wayback", "archive.org", "web.archive", "↑", "isbn", "doi:",
    "doi.org", "pmid", "pmc", "oclc", "bibcode", "arxiv", "jstor", "citace",
    "externí odkazy", "související články", "afrit af", "geymt þann",
    "sótt ", "参考文献", "參考文獻", "参考资料", "參考資料", "外部リンク", "外部連結",
    "外部链接", "関連項目", "脚注", "注釈", "出典", "参见", "參見", "примечания",
    "литература", "внешние ссылки", "ссылки", "источники", "библиография", "см. также",
    "原始内容存档", "原始內容存檔", "存档于", "存檔於", "（中文", "(中文", "（原始内容",
)
_JUNK_HEADING_WORDS = {
    "references", "reference", "reference list", "further reading", "bibliography",
    "citations", "sources", "external links", "notes", "see also",
    "参考", "參考", "参考文献", "參考文獻", "参考资料", "參考資料", "外部連結", "外部链接",
    "関連項目", "脚注", "注釈", "出典", "参见", "參見", "примечания", "литература",
    "внешние ссылки", "ссылки", "источники", "библиография",
}
_JUNK_RE = re.compile(
    r"(?i)(?:\bdoi\s*:\s*10\.|\b10\.\d{4,9}/|\bisbn(?:-1[03])?\b|\b97[89][-\d]{10,}\b|"
    r"\b(?:pp?|vol|no|eds?)\.\s*\d+\b|\[\d+\]|https?://|www\.)"
)
_YEAR_TAIL = r"(?:1[5-9]|20)\d{2}"
_PUBLISHER_CUE_RE = re.compile(
    r"(?i)\b(?:press|publisher|publishing|books?|verlag|editions?|academic|university\s+press|"
    r"college\s+press|copyright|published|accessed|retrieved|isbn|doi|pp?\.|vol\.)\b"
)
_CITATION_LINE_RE = re.compile(
    r"(?i)(?:\bisbn\b|\bdoi\b|\bpp?\.\s*\d|\bvol\.\s*\d|"
    r"\b(?:university press|academic press|verlag|publishing|editions?|press)\s*,\s*"
    r"(?:1[5-9]|20)\d{2}\b|"
    r"^(?:übersetzung aus|translated by|edited by|herausgegeben von)\b|"
    r"^(?!(?:hello|hi|hey|dear|goodbye|bye|thanks|thank\s+you|sorry|please|yes|no|well|oh|ah|welcome)\b)"
    r"[A-Z][\w'’-]+,\s*[A-Z][\w'’-]+\.\s+\S[^!?]*\.\s*$)"
)
_CITATION_ACCESS_RE = re.compile(
    r"(?i)\baccessed\s+(?:on\s+)?(?:\d{1,2}\s+[A-Za-z]+\s+)?(?:1[5-9]|20)\d{2}\b|"
    r"\bretrieved\s+(?:on\s+)?(?:\d{1,2}\s+[A-Za-z]+\s+)?(?:1[5-9]|20)\d{2}\b"
)
_ARCHIVE_FOOTER_RE = re.compile(
    r"(?i)(?:原始内容存档|原始內容存檔|存档于|存檔於|archived from|from the original on|"
    r"wayback machine|retrieved from|at the wayback|（中文|\(中文|afrit af|geymt þann|sótt )"
)
_TITLE_CONNECTORS = {
    "and", "of", "the", "de", "la", "del", "van", "von", "for", "und", "der", "die", "das",
    "y", "e", "&",
}


def _is_citation_tail(text: str) -> bool:
    """True for citation-like trailing parentheticals: book/publisher/year references.

    Examples: "(Rowman and Littlefield, 2000)", "(Theory and Applications of Microeconomics,
    2012)", "(published by Oxford University Press, 1998)", "(2012)". Ordinary explanatory tails
    such as "(organized by local volunteers, 2019)" are not flagged.
    """
    m = re.search(r"\(([^()]*)\)\s*[.!?]?\s*$", text or "")
    if not m:
        return False
    inner = m.group(1).strip()
    if not inner:
        return False
    if re.fullmatch(rf"(?:[cC]\.\s*|[cC][aA]\.\s*)?{_YEAR_TAIL}(?:\s*[-–—]\s*{_YEAR_TAIL})?", inner):
        return True
    if re.search(rf"\b{_YEAR_TAIL}\b", inner) and _PUBLISHER_CUE_RE.search(inner):
        return True
    m2 = re.fullmatch(rf"(.+?)\s*[,;]\s*{_YEAR_TAIL}(?:\s*[-–—]\s*{_YEAR_TAIL})?", inner)
    if m2:
        words = m2.group(1).split()
        if 1 <= len(words) <= 8 and all(w in _TITLE_CONNECTORS or (w[:1].isupper()) for w in words):
            return True
    return False


def _is_bare_publisher_year_line(line: str) -> bool:
    """Citation-like bare publisher/author line ("Rowman and Littlefield, 2000."), not prose."""
    m = re.match(r"^(.{2,80}),\s*(?:1[5-9]|20)\d{2}\.?\s*$", line or "")
    if not m:
        return False
    words = m.group(1).split()
    if not (1 <= len(words) <= 8):
        return False
    return all(w in _TITLE_CONNECTORS or (w[:1].isupper()) for w in words)


def _looks_like_citation_or_title_line(line: str) -> bool:
    t = (line or "").strip()
    if not t:
        return True
    if _CITATION_LINE_RE.search(t) or _ARCHIVE_FOOTER_RE.search(t):
        return True
    if _is_bare_publisher_year_line(t):
        return True
    return False


def _sentence_context_is_junk(text: str, sent: Sent) -> bool:
    """True if a sentence sits on a citation/bibliography/book-title line or citation block."""
    line_start = text.rfind("\n", 0, sent.start) + 1
    line_end = text.find("\n", sent.end)
    if line_end == -1:
        line_end = len(text)
    line = text[line_start:line_end].strip()
    # A line that itself is citation/title-like (e.g. "Wall Around the West ... (Rowman and
    # Littlefield, 2000)." or "Black Earth. Der Holocaust ... ISBN ...") is not prose.
    if _looks_like_citation_or_title_line(line) or _is_citation_tail(line):
        return True
    if any(m in line.lower() for m in _JUNK_MARKERS) and len(line) <= 500:
        return True
    if _CITATION_ACCESS_RE.search(line):
        return True
    # Neighbor lines are intentionally not used: short ordinary prose near a citation line must
    # remain eligible. Title/subtitle lines are caught by line-local markers/patterns above.
    return False


_SUBTITLE_LIKE_RE = re.compile(
    r"(?i)^(?:der|die|das|the|le|la|les|el|los|las)\b[^.!?]{2,80}"
    r"\b(?:und warum|and why|et pourquoi|y por qué|e por que|und wie|and how)\b[^.!?]*[.!?]$"
)


def is_junk_sentence(text: str) -> bool:
    """Citation / reference / archive-footer / URL / DOI / ISBN / quote-fragment lines."""
    t = (text or "").strip()
    if not t:
        return True
    low = t.lower()
    if low.strip(" .:：") in _JUNK_HEADING_WORDS:
        return True
    if any(m in low for m in _JUNK_MARKERS):
        return True
    if _JUNK_RE.search(t) or _ARCHIVE_FOOTER_RE.search(t):
        return True
    if (
        _CITATION_LINE_RE.search(t)
        or _is_citation_tail(t)
        or _CITATION_ACCESS_RE.search(t)
        or _is_bare_publisher_year_line(t)
    ):
        return True
    if _SUBTITLE_LIKE_RE.match(t):
        return True
    if _quote_fragment(t):
        return True
    return False


def is_strict_prose_sentence(text: str, min_words: int = 6) -> bool:
    """Strict heuristic prose-sentence eligibility shared by generator, pools and validator.

    Requires a complete, capitalised/terminal sentence unit with balanced quotes, no citation /
    reference / archive footer / URL / DOI / ISBN / title-like parenthetical tail, and at least
    ``min_words`` word units (CJK characters counted individually via word_count).
    """
    t = (text or "").strip()
    if not t or "\n" in t or "\r" in t or "\t" in t:
        return False
    if not sentence_start_ok(t[0]):
        return False
    if word_count(t) < min_words:
        return False
    # Last non-space character must be a terminal or a valid closing quote/closer after one.
    if t[-1] not in _SENT_TERMINALS and t[-1] not in _CLOSERS:
        return False
    if t[-1] in _CLOSERS:
        core = t.rstrip(_CLOSERS + " \t")
        if not core or core[-1] not in _SENT_TERMINALS:
            return False
    if is_junk_sentence(t):
        return False
    if _quote_fragment(t):
        return False
    if _SUBTITLE_LIKE_RE.match(t):
        return False
    if t.count("(") != t.count(")") or t.count("[") != t.count("]"):
        return False
    # Reject obvious mis-split ordinal/date fragments and dangling colon fragments.
    if re.fullmatch(r"(?:[A-Z][\w-]*\s+)?\d{1,4}\.", t):
        return False
    if t.endswith(":") or t.endswith(";"):
        return False
    return True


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
        if _sentence_context_is_junk(text, s):
            continue
        if not is_strict_prose_sentence(s.text, min_words=min_words):
            continue
        out.append(s)
    return out


def prose_sentences(text: str, min_words: int = 8) -> list[Sent]:
    """Public helper: strict prose, non-citation sentences with exact offsets."""
    return _eligible_sents(text, min_words=min_words)


# Classic replay compatibility selector (pre-P1-4 junk/quote-start behavior). New deterministic
# ops and strict pools use the strict helpers above; the archived classic LLM replay fixtures
# were recorded against this historical sentence selection.
_LEGACY_JUNK_MARKERS = (
    "http", "www.", "archived from", "from the original on", "retrieved ", "↑", "isbn", "doi:",
    "pmid", "bibcode", "arxiv", "citace", "externí odkazy", "external links", "references",
    "reference list", "související články", "afrit af", "geymt þann", "sótt ",
    "参考文献", "參考文獻", "参考资料", "外部リンク", "関連項目", "脚注", "примечания",
    "литература", "внешние ссылки", "см. также",
)


def legacy_is_junk_sentence(text: str) -> bool:
    """Pre-P1-4 citation/quote-start junk predicate (legacy RTT/anchored compatibility)."""
    low = text.lower()
    if any(m in low for m in _LEGACY_JUNK_MARKERS):
        return True
    return text[:1] in "\"„“„'«"


def legacy_prose_sentences(text: str, min_words: int = 8) -> list[Sent]:
    """Historical prose-sentence selection used only for classic replay-fixture compatibility."""
    out: list[Sent] = []
    for s in split_sentences(text):
        if word_count(s.text) < min_words:
            continue
        if "\n" in s.text:
            continue
        if s.text[-1] not in _SENT_TERMINALS and s.text[-1] not in _CLOSERS:
            continue
        if not sentence_start_ok(s.text[0]):
            continue
        if legacy_is_junk_sentence(s.text):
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
        if word_count(s.text) < 8:
            continue
        if s.text[-1] not in _SENT_TERMINALS and s.text[-1] not in _CLOSERS:
            continue
        total += 1
        if not is_junk_sentence(s.text) and not _sentence_context_is_junk(text, s):
            prose += 1
    return (prose / total) if total else 0.0


# Strict deterministic ne_swap policy (P1-3). This is a deterministic heuristic proper-name
# filter, NOT a full NER system: capitalized-token shape + multilingual function/common-word
# lexicons + script/length bounds. Public helpers are reused by the generator and validator.
NE_SWAP_STRICT_POLICY = "strict_v1"
NE_SWAP_STRICT_NOTE = "proper-name entity replaced by a different entity"
TEXT_STRICT_POLICY = "strict_v1"
ENTITY_MAX_TOKENS = 4
ENTITY_MAX_CHARS = 45

# Internal particles are allowed ONLY lowercase between two capitalized name tokens.
# Leading/trailing particles are rejected (e.g. "Blinder and", "Production of", "Préparer la").
# Coordination conjunctions (and/y/e/und/et) are intentionally NOT particles so separate names are
# never merged into one entity ("Paris and Berlin", "Snyder and Mark Hamill").
_ENTITY_PARTICLES = {
    "of", "the", "de", "von", "van", "der", "den", "da", "do", "dos", "das", "di",
    "du", "des", "la", "le", "les", "el", "al", "del", "della", "delle", "dei", "degli",
    "zu", "zum", "zur", "am", "im", "ten", "ter", "dem",
}
# A leading capitalized noble/name particle is valid only in this exact capitalized form and
# only before another name token (e.g. "Von Neumann"); lowercase leading particles are rejected.
_CAPITALIZED_LEADING_NAME_PARTICLES = {"Von", "Van"}
# Leading articles are not part of an entity span ("Les États-Unis d'Amérique" -> extract the
# proper name without the article); other leading function words reject the whole span.
_LEADING_ARTICLE_WORDS = {
    "the", "a", "an", "le", "la", "les", "un", "une", "des", "du", "der", "die", "das",
    "den", "dem", "el", "los", "las", "o", "os", "as", "um", "uma",
}
# Lowercase particles allowed inside a hyphenated name token (e.g. "Ростов-на-Дону").
_HYPHEN_INTERNAL_PARTICLES = {
    "на", "де", "ла", "ле", "ди", "да", "до", "ван", "фон", "дер", "дель", "дос", "ду",
}
_ROMAN_ORDINAL_RE = re.compile(r"^[IVXLCDM]+(?:e|er|ère|ere|ème|eme|st|nd|rd|th|º|ª)$")

# Lowercase function words / sentence adverbs / determiners / pronouns that cannot be a
# substantive token of a strict proper-name entity.
_ENTITY_STOPWORDS_LOWER = {
    # Icelandic capitalized sentence adverbs from the existing pilot lexicon
    "þegar", "hann", "hún", "þeir", "þær", "það", "þessi", "þetta", "eins", "auk", "með",
    "eftir", "frá", "árið", "fyrir", "einnig", "síðan", "áður", "allt", "bæði", "aðeins",
    "flestir", "annar", "önnur", "fyrsti", "fyrsta", "seint", "nú", "hér", "þar", "svo",
    "en", "og", "sem", "til", "við", "yfir", "undir", "milli", "innan", "utan", "samkvæmt",
    "samt", "hjá", "gegnum", "rétt", "nokkrir", "nokkur", "margir", "mikill", "lítill",
    "stór", "hæsti", "lægsti", "mikilfenglegast", "loks", "aftur", "saman", "oft",
    "stundum", "aldrei", "bara", "einn", "ein", "eitt",
    # English
    "the", "this", "that", "these", "those", "when", "while", "however", "also", "in", "on",
    "at", "by", "for", "from", "with", "and", "but", "or", "as", "it", "he", "she", "they",
    "we", "you", "his", "her", "their", "its", "a", "an", "thus", "then", "there", "here",
    "no", "not", "if", "of", "to", "into", "than", "so", "such", "many", "most", "some",
    "all", "one", "two", "three", "first", "second", "third", "during", "after", "before",
    "later", "earlier", "meanwhile", "only", "even", "who", "whom", "whose", "which", "what",
    "where", "why", "how", "because", "although", "though", "since", "until", "upon", "per",
    "among", "through", "throughout", "within", "without", "across", "along", "around",
    "behind", "below", "beneath", "beside", "beyond", "despite", "except", "inside",
    "outside", "toward", "towards", "underneath", "via", "versus", "plus", "minus", "near",
    "next", "like", "unlike", "regarding", "concerning", "according", "including",
    "following", "elsewhere", "moreover", "furthermore", "nevertheless", "otherwise",
    "instead", "indeed", "perhaps", "probably", "possibly", "usually", "generally",
    "typically", "commonly", "widely", "mainly", "mostly", "sometimes", "recently",
    "currently", "previously", "formerly", "initially", "finally", "eventually",
    "subsequently", "consequently", "accordingly", "additionally", "alternatively",
    "similarly", "likewise", "especially", "particularly", "notably", "importantly",
    "interestingly", "surprisingly", "unfortunately", "fortunately", "clearly",
    "obviously", "certainly", "definitely", "actually", "really", "simply", "merely",
    "roughly", "approximately", "nearly", "almost", "enough", "several", "various",
    "numerous", "different", "other", "another", "possible", "impossible",
    "likely", "unlikely", "available", "present", "absent", "necessary", "useful",
    "relevant", "related", "due", "able", "unable", "given", "based", "compared",
    "existing", "remaining", "overall", "full", "whole", "total", "half", "last",
    "previous", "average", "contrary", "known", "similar", "therefore",
    # French
    "le", "les", "un", "une", "et", "ou", "mais", "dans", "sur", "sous", "avec", "sans",
    "pour", "par", "au", "aux", "ce", "cet", "cette", "ces", "qui", "que", "quoi",
    "dont", "où", "quand", "si", "comme", "moins", "très", "tout", "tous", "toute",
    "toutes", "elle", "il", "ils", "elles", "nous", "vous", "je", "tu", "son", "sa", "ses",
    "leur", "leurs", "cependant", "toutefois", "ainsi", "donc", "alors", "puis", "aussi",
    "encore", "déjà", "ne", "se", "me", "te", "à", "été", "être", "avoir", "fait", "faire",
    "peut", "doit", "selon", "entre", "vers", "chez", "depuis", "pendant", "avant", "après",
    "contre", "des", "du", "dès", "surtout", "souvent", "toujours", "jamais", "ensuite",
    "enfin", "néanmoins", "pourtant", "peut-être", "probablement", "généralement", "actuellement", "principalement", "spécialement", "simplement",
    "première", "premier", "deuxième", "seconde", "troisième", "quatrième", "cinquième",
    # German
    "der", "die", "das", "den", "dem", "eine", "eines", "einem", "einer", "einen",
    "oder", "aber", "wenn", "als", "wie", "wo", "was", "wer", "mit", "zu", "zur",
    "zum", "aus", "bei", "nach", "vor", "über", "unter", "zwischen", "durch", "für",
    "gegen", "ohne", "um", "ist", "sind", "war", "waren", "wird", "werden", "hat", "haben",
    "sich", "nicht", "auch", "nur", "noch", "schon", "während", "jedoch", "deshalb",
    "darum", "diese", "dieser", "dieses", "diesen", "denen", "deren", "man", "er", "sie",
    "es", "wir", "ihr", "ich", "sein", "seine", "seinen", "ihre", "ihren", "kein",
    "keine", "vielleicht", "wahrscheinlich", "möglich", "allgemein", "besonders",
    "häufig", "immer", "nie", "niemals", "bereits", "trotzdem", "außerdem", "daher",
    "folglich", "insgesamt", "meistens", "ungefähr", "etwa", "fast",
    # Portuguese
    "o", "os", "uma", "uns", "umas", "do", "da", "dos", "em", "na", "nos", "nas", "por", "pelo", "pela", "pelos", "pelas", "para", "com", "sobre", "como", "quando", "enquanto", "porém", "quem", "onde", "não",
    "muito", "muita", "muitos", "muitas", "menos", "todo", "toda", "todos", "todas",
    "esta", "este", "estes", "estas", "esse", "essa", "esses", "essas", "seu", "sua",
    "seus", "suas", "ao", "aos", "às", "também", "além", "assim", "então", "depois",
    "antes", "após", "desde", "até", "contra", "sob", "foi", "foram", "ser",
    "estar", "tem", "têm", "ele", "ela", "eles", "elas", "nós", "eu", "você",
    "normalmente", "possível", "possivelmente", "geralmente", "atualmente",
    "principalmente", "especialmente", "simplesmente", "primeira", "primeiro",
    "segunda", "segundo", "terceira", "terceiro", "quarta", "quarto", "quinta", "quinto",
    # Spanish
    "el", "la", "los", "las", "unos", "unas", "del", "y", "u", "al", "con", "sin", "cuando",
    "mientras", "pero", "sino", "quien", "quienes", "donde", "muy", "más", "estos", "ese", "esa", "esos", "esas", "su", "sus", "mi",
    "mis", "tus", "lo", "ya", "además", "así", "entonces", "después",
    "hasta", "bajo", "fue", "fueron", "tiene", "tienen", "él", "ella",
    "ellos", "ellas", "nosotros", "yo", "tú", "posible", "posiblemente",
    "generalmente", "actualmente", "simplemente",
    "primera", "primero", "tercera", "tercero", "cuarta", "cuarto",
    # Russian
    "и", "в", "во", "не", "на", "но", "что", "как", "он", "она", "они", "мы", "вы", "я",
    "ты", "с", "со", "по", "к", "ко", "у", "о", "об", "от", "до", "за", "из", "для",
    "без", "при", "над", "под", "про", "через", "между", "если", "когда", "пока", "хотя",
    "чтобы", "или", "либо", "а", "же", "бы", "ли", "это", "этот", "эта", "эти", "тот",
    "та", "те", "все", "всё", "уже", "ещё", "также", "только", "его", "её", "их", "был",
    "была", "было", "были", "есть", "быть", "может", "можно", "нужно", "так", "там",
    "здесь", "где", "почему", "потому", "поэтому", "затем", "после", "перед", "среди",
    "около", "более", "менее", "очень", "сам", "сама", "само", "сами", "свой", "своя",
    "свои",
}
# Keep the historical capitalised stopword set for anchored.py compatibility.
_ENTITY_STOPWORDS = {w[:1].upper() + w[1:] for w in _ENTITY_STOPWORDS_LOWER if w}

# Frequent ordinary/common words (nouns, adjectives, verbs, months/days, nationalities, generic
# titles/institution words) that are not proper names on their own. Multiword names need at least
# one substantive token outside this lexicon and outside _ENTITY_STOPWORDS_LOWER.
_COMMON_NON_ENTITY_WORDS = {
    # English
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "monday", "tuesday", "wednesday", "thursday", "friday",
    "saturday", "sunday", "english", "french", "german", "portuguese", "spanish", "chinese",
    "japanese", "russian", "american", "british", "european", "african", "asian", "indian",
    "italian", "polish", "ukrainian", "israeli", "first", "second", "third", "fourth",
    "fifth", "new", "old", "north", "south", "east", "west", "government", "police", "army",
    "navy", "war", "world", "state", "university", "institute", "committee", "company",
    "ministry", "court", "party", "union", "council", "bureau", "department", "society",
    "association", "organization", "organisation", "production", "poetry", "earth",
    "history", "making", "modern", "book", "title", "report", "study", "research", "system",
    "model", "market", "price", "value", "rate", "public", "good", "goods", "example",
    "function", "positive", "negative", "economist", "economists", "theory", "concept",
    "change", "increase", "decrease", "result", "results", "effect", "effects", "level",
    "point", "points", "part", "parts", "form", "forms", "type", "types", "kind", "time",
    "times", "year", "years", "day", "days", "week", "weeks", "month", "months", "century",
    "centuries", "people", "person", "man", "woman", "child", "children", "country",
    "countries", "city", "cities", "place", "places", "area", "areas", "case", "cases",
    "fact", "facts", "group", "groups", "number", "numbers", "line", "lines", "side",
    "sides", "end", "ends", "start", "beginning", "process", "processes", "method",
    "methods", "problem", "problems", "question", "answer", "idea", "ideas", "reason",
    "reasons", "difference", "differences", "figure", "figures", "studies", "essays",
    "heartbeat", "structure", "manual", "prosody", "ear", "deaths", "measles", "web",
    "systematically", "poet", "unlocking", "press", "ed", "co", "ltd", "black",
    # French
    "préparer", "préparation", "salade", "demande", "puissance", "disponible", "limitée",
    "réalité", "monde", "entreprise", "entreprises", "mesure", "poésie", "ouvrage", "thèse",
    "économiste", "société", "coût", "coûts", "histoire", "guerre", "état", "internet",
    "livre", "livres", "théorie", "changement", "augmentation", "diminution", "résultat",
    "résultats", "effet", "niveau", "partie", "exemple", "exemples", "liste", "tableau",
    "temps", "année", "années", "jour", "jours", "homme", "femme",
    "personne", "personnes", "pays", "ville", "villes", "université", "groupe", "groupes",
    "problème", "problèmes", "réponse", "idée", "raison", "différence",
    # Portuguese / Spanish
    "figura", "febre", "lei", "historia", "história", "tirania", "oriental", "holocausto",
    "guerra", "mundo", "país", "pais", "cidade", "cidades", "universidade", "universidad",
    "sociedade", "sociedad", "governo", "gobierno", "estado", "produção", "producción",
    "custos", "costos", "custo", "costo", "preço", "precio", "valor", "valores", "mercado",
    "empresa", "empresas", "grupo", "grupos", "parte", "partes", "forma", "formas", "tipo",
    "tipos", "exemplo", "ejemplo", "exemplos", "ejemplos", "número", "numero", "números",
    "numeros", "século", "siglo", "séculos", "siglos", "arte", "poesia", "poesía", "livro",
    "libro", "livros", "libros", "teoria", "teoría", "conceito", "concepto", "mudança",
    "cambio", "aumento", "disminución", "diminuição", "resultado", "resultados", "efeito",
    "efecto", "nivel", "nível", "ponto", "punto", "linha", "línea", "tempo", "tiempo",
    "ano", "año", "anos", "años", "dia", "día", "dias", "días", "homem", "hombre", "mulher",
    "mujer", "pessoa", "persona", "pessoas", "personas", "grenze", "flugzeug", "amerikaner",
    "plutonen", "pensando", "terre", "norte", "acampamento",
    # German
    "gehorsam", "produktionshallen", "fixkosten", "kostenfunktion", "kapazitätsstufe",
    "kosteneinsatz", "grenzkosten", "durchschnittskosten", "preis", "preises", "folgenden",
    "rohstoffe", "amtszeit", "aspekt", "kampf", "weltordnung", "schriftsteller",
    "überlegenheit", "gewicht", "herausforderung", "geschichte", "englischen", "aufbau",
    "bausteine", "investitionen", "personal", "rolle", "forschungsschwerpunkt",
    "funktionsweisen", "kalten", "krieges", "vormonsunexpedition", "kosten", "ausgaben",
    "einnahmen", "produktion", "wirtschaft", "gesellschaft", "staat", "regierung", "markt",
    "unternehmen", "gruppe", "teil", "typ", "beispiel", "tabelle", "zeit", "jahr",
    "jahre", "tag", "tage", "mensch", "menschen", "land", "länder", "stadt", "städte",
    "universität", "frage", "antwort", "idee", "grund", "unterschied", "buch",
    "bücher", "theorie", "konzept", "änderung", "anstieg", "rückgang", "ergebnis",
    "ergebnisse", "wirkung", "punkt", "linie",
    # Russian
    "кровавые", "западного", "горного", "книга", "книги", "война", "войны", "история",
    "истории", "государство", "государства", "мир", "человек", "люди", "время", "год",
    "года", "годы", "город", "города", "страна", "страны", "работа", "работы", "жизнь",
    "власть", "право", "общество", "экономика", "производство", "издержки", "издержек",
    "цена", "цены", "рынок", "компания", "компании", "группа", "группы", "часть", "части",
    "форма", "формы", "тип", "типы", "пример", "примеры", "список", "таблица", "период",
    "век", "века", "день", "дня", "дни", "месяц", "месяцы", "университет", "университета",
    "университеты", "проблема", "вопрос", "ответ", "идея", "причина", "различие",
    "результат", "результаты", "эффект", "уровень", "точка", "линия", "теория",
    "концепция", "изменение", "рост", "снижение",
}

_ROMAN_NUMERALS = {
    "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV",
    "XV", "XVI", "XVII", "XVIII", "XIX", "XX", "XXI", "XXII", "XXIII", "XXIV", "XXV",
    "XXVI", "XXVII", "XXVIII", "XXIX", "XXX",
}
_CANDIDATE_TOKEN_RE = re.compile(r"[^\W\d_][\w'’\-]*", re.UNICODE)


def _char_script(ch: str) -> str | None:
    if not ch.isalpha():
        return None
    code = ord(ch)
    if 0x0400 <= code <= 0x052F or code in (0x0401, 0x0451):
        return "cyrillic"
    if ("A" <= ch <= "Z") or ("a" <= ch <= "z") or 0x00C0 <= code <= 0x024F:
        return "latin"
    return None


def _token_script(token: str) -> str | None:
    # Every alphabetic character must be Latin or Cyrillic; unknown scripts (e.g. Greek in
    # mixed-script acronyms like ΔL / СССΔ) are rejected rather than silently discarded.
    scripts = {_char_script(ch) for ch in token if ch.isalpha()}
    if len(scripts) != 1 or None in scripts:
        return None
    return next(iter(scripts))


def _is_acronym_token(token: str) -> bool:
    if not (2 <= len(token) <= 8) or token in _ROMAN_NUMERALS or _ROMAN_ORDINAL_RE.match(token):
        return False
    if not token[0].isalpha():
        return False
    letters = [ch for ch in token if ch.isalpha()]
    if len(letters) < 2:
        return False
    if not all(ch.isupper() for ch in letters):
        return False
    if any(not (ch.isupper() or ch.isdigit() or ch in "'’-") for ch in token):
        return False
    return _token_script(token) is not None


def _is_elision_token(token: str) -> bool:
    """French/Italian-style elision token: d'Arc, l'Europe, qu'...</? (only simple d'/l'/etc.)."""
    return (
        len(token) >= 3
        and token[0].casefold() in "dlmnjstc"
        and token[1] in "'’"
        and token[2].isalpha() and token[2].isupper()
        and _token_script(token) is not None
    )


def _is_name_token(token: str) -> bool:
    if len(token) < 2 or _ROMAN_ORDINAL_RE.match(token) or token in _ROMAN_NUMERALS:
        return False
    elision = _is_elision_token(token)
    if (not token[0].isupper()) and not elision:
        return False
    script = _token_script(token)
    if script is None:
        return False
    if token[0] in "'’-" or token[-1] in "'’-":
        return False
    for i, ch in enumerate(token):
        if ch.isalpha():
            if _char_script(ch) != script:
                return False
            continue
        if ch in "'’-":
            if i == 0 or i == len(token) - 1:
                return False
            if token[i + 1] in "'’-":
                return False
            nxt = token[i + 1]
            if nxt.isupper():
                continue
            if ch == "-":
                # Hyphenated names with a lowercase internal particle (Ростов-на-Дону).
                k = i + 1
                while k < len(token) and token[k].isalpha():
                    k += 1
                comp = token[i + 1:k]
                if comp.casefold() in _HYPHEN_INTERNAL_PARTICLES and k < len(token) and token[k] == "-":
                    continue
            return False
        return False
    # Roman ordinal forms with lowercase suffix (XIXe, XVIIIe, Xe, Ier) are not names/acronyms.
    if _ROMAN_ORDINAL_RE.match(token):
        return False
    # Notation/junk shape (e.g. CMg, XVe, TCn): two+ capitals followed by lowercase suffix.
    if "-" not in token and "'" not in token and "’" not in token:
        if len(token) >= 3 and token[:2].isupper() and token[2:].islower():
            return False
        # All-caps tokens are acronyms only (handled by _is_acronym_token, incl. Roman guard).
        if all(ch.isupper() for ch in token):
            return False
    return True


def _strict_entity_problems(text: Any) -> list[str]:
    """Reasons why ``text`` is not a strict proper-name entity (empty list if valid)."""
    problems: list[str] = []
    if not isinstance(text, str) or not text:
        return ["empty or non-string"]
    if has_cjk(text):
        return ["contains CJK"]
    if text != text.strip() or "  " in text:
        return ["leading/trailing/double whitespace"]
    if any(ch.isspace() and ch != " " for ch in text):
        return ["contains line break/tab"]
    if len(text) > ENTITY_MAX_CHARS:
        problems.append(f"too long ({len(text)} > {ENTITY_MAX_CHARS} chars)")
    parts = text.split(" ")
    if len(parts) > ENTITY_MAX_TOKENS:
        problems.append(f"too many tokens ({len(parts)} > {ENTITY_MAX_TOKENS})")
    if any(not p for p in parts):
        return ["empty token"]
    scripts: set[str] = set()
    substantive = 0
    strong = 0
    for idx, part in enumerate(parts):
        low = part.casefold()
        if part in _ENTITY_PARTICLES:
            if idx == 0 or idx == len(parts) - 1:
                problems.append(f"leading/trailing particle {part!r}")
            continue
        if low in _ENTITY_PARTICLES:
            if idx == 0 and part in _CAPITALIZED_LEADING_NAME_PARTICLES and len(parts) > 1:
                substantive += 1
                strong += 1
                scripts.add(str(_token_script(part)))
                continue
            problems.append(f"particle {part!r} must be lowercase/internal")
            continue
        if _is_acronym_token(part):
            substantive += 1
            strong += 1
            scripts.add(str(_token_script(part)))
            continue
        if not _is_name_token(part):
            problems.append(f"token {part!r} is not proper-name shape")
            continue
        substantive += 1
        scripts.add(str(_token_script(part)))
        if low in _ENTITY_STOPWORDS_LOWER:
            problems.append(f"stopword/function token {part!r}")
        elif low not in _COMMON_NON_ENTITY_WORDS:
            strong += 1
    if substantive == 0:
        problems.append("no substantive name token")
    elif strong == 0:
        problems.append("no substantive non-stopword/non-common token")
    if len(scripts) > 1:
        problems.append(f"mixed scripts {sorted(scripts)}")
    if not scripts and not problems:
        problems.append("missing script")
    return problems


def is_strict_named_entity(text: str) -> bool:
    """True if ``text`` passes the deterministic strict proper-name heuristic (not a full NER)."""
    return not _strict_entity_problems(text)


def _entity_tokens(text: str) -> list[str]:
    return text.split(" ")


def _entity_shape(text: str) -> str:
    tokens = _entity_tokens(text)
    if len(tokens) == 1:
        return "acronym" if _is_acronym_token(tokens[0]) else "single"
    return "multi"


def _normalized_entity_tokens(text: str) -> set[str]:
    return {tok.casefold() for tok in re.findall(r"[^\W_]+", text.casefold(), re.UNICODE)}


def strict_ne_swap_problems(original: str, replacement: str) -> list[str]:
    """Reasons a strict ne_swap original/replacement pair is invalid (empty list if valid)."""
    problems: list[str] = []
    for label, val in (("original", original), ("replacement", replacement)):
        if not isinstance(val, str) or not val:
            problems.append(f"{label} empty/non-string")
            continue
        val_probs = _strict_entity_problems(val)
        if val_probs:
            problems.append(f"{label} not strict named entity: {'; '.join(val_probs)}")
    if problems:
        return problems
    if original == replacement or original.casefold() == replacement.casefold():
        problems.append("case-variant/equal pair")
    if original.casefold() in replacement.casefold() or replacement.casefold() in original.casefold():
        problems.append("substring pair")
    shared = sorted(_normalized_entity_tokens(original) & _normalized_entity_tokens(replacement))
    if shared:
        problems.append(f"shared normalized token(s): {shared}")
    shape_a, shape_b = _entity_shape(original), _entity_shape(replacement)
    if shape_a != shape_b:
        problems.append(f"not comparable shape: {shape_a} vs {shape_b}")
    else:
        tok_a, tok_b = len(_entity_tokens(original)), len(_entity_tokens(replacement))
        if shape_a == "multi" and abs(tok_a - tok_b) > 1:
            problems.append(f"not comparable token count: {tok_a} vs {tok_b}")
        if shape_a == "acronym" and abs(tok_a - tok_b) != 0:
            problems.append("not comparable acronym token count")
    len_a, len_b = len(original), len(replacement)
    if max(len_a, len_b) / min(len_a, len_b) > 2.0:
        problems.append(f"not comparable length: {len_a} vs {len_b} chars")
    script_a, script_b = _token_script(original), _token_script(replacement)
    if script_a != script_b:
        problems.append(f"cross-script pair: {script_a} vs {script_b}")
    return problems


def entities_comparable(original: str, replacement: str) -> bool:
    """True if both strict entities have comparable shape and no shared/case/substring overlap."""
    return not strict_ne_swap_problems(original, replacement)


def _token_boundary_ok(sentence: str, start: int, end: int) -> bool:
    if start > 0 and (sentence[start - 1].isalnum() or sentence[start - 1] in "._'’-"):
        return False
    if end < len(sentence) and (sentence[end].isalnum() or sentence[end] == "_"):
        return False
    return True


def _entity_spans(text: str) -> list[tuple[int, int, str]]:
    """Strict heuristic named-entity spans in eligible prose sentences.

    Rejects CJK-containing sentences/spans, sentence-initial single capitalised words, common /
    function words, leading/trailing particles, bare common words before digits, long clauses
    (>4 tokens or >45 chars), mixed scripts and mixed-CJK text. No model/NER calls.
    """
    if not isinstance(text, str) or not text:
        return []
    ents: list[tuple[int, int, str]] = []
    for sent in _eligible_sents(text, min_words=6):
        st = sent.text
        if has_cjk(st):
            continue
        toks = [(m.start(), m.end(), m.group()) for m in _CANDIDATE_TOKEN_RE.finditer(st)]
        i = 0
        while i < len(toks):
            ts, te, raw = toks[i]
            if not _token_boundary_ok(st, ts, te) or not (
                _is_name_token(raw) or _is_acronym_token(raw)
            ):
                i += 1
                continue
            run = [(ts, te, raw)]
            j = i + 1
            while j < len(toks):
                ps, pe, praw = toks[j]
                if st[run[-1][1]:ps] != " ":
                    break
                if _is_name_token(praw) or _is_acronym_token(praw):
                    run.append((ps, pe, praw))
                    j += 1
                    continue
                if praw in _ENTITY_PARTICLES:
                    # One or more consecutive lowercase particles are allowed only between two
                    # capitalized name/acronym tokens (e.g. "Rio de la Plata", "Bank of America").
                    k = j
                    while k < len(toks) and toks[k][2] in _ENTITY_PARTICLES:
                        if k > j and st[toks[k - 1][1]:toks[k][0]] != " ":
                            break
                        k += 1
                    if (
                        k > j and k < len(toks)
                        and st[toks[k - 1][1]:toks[k][0]] == " "
                        and (_is_name_token(toks[k][2]) or _is_acronym_token(toks[k][2]))
                    ):
                        run.extend(toks[j:k])
                        j = k
                        continue
                break
            run_text = st[run[0][0]:run[-1][1]]
            valid = is_strict_named_entity(run_text)
            if not valid and len(run) > 1 and run[0][2].casefold() in _LEADING_ARTICLE_WORDS:
                trimmed = run[1:]
                while len(trimmed) > 1 and trimmed[0][2].casefold() in _LEADING_ARTICLE_WORDS:
                    trimmed = trimmed[1:]
                trimmed_text = st[trimmed[0][0]:trimmed[-1][1]]
                if is_strict_named_entity(trimmed_text):
                    run = trimmed
                    run_text = trimmed_text
                    valid = True
            if valid:
                first_raw = run[0][2]
                first_low = first_raw.casefold()
                has_internal_name_shape = (
                    "-" in first_raw or "'" in first_raw or "’" in first_raw
                )
                strong_single = bool(
                    _is_acronym_token(first_raw)
                    or (has_internal_name_shape and _is_name_token(first_raw))
                )
                prefix = st[:run[0][0]]
                at_sentence_start = not prefix.strip(_SENT_STARTS + " \t")
                if at_sentence_start:
                    if len(run) == 1:
                        # Sentence-initial single ordinary capitalized words are usually sentence
                        # case; acronyms and hyphenated/apostrophe names are stronger signals.
                        if not strong_single:
                            valid = False
                    elif (
                        first_low in _ENTITY_STOPWORDS_LOWER
                        or _ROMAN_ORDINAL_RE.match(first_raw)
                    ):
                        # Sentence-initial multiword candidates led by function words / stopwords
                        # / adjectives / adverbs are not named entities.
                        valid = False
            if valid:
                tail = st[run[-1][1]:]
                if re.match(r"\s+\d", tail):
                    valid = False
                if run[0][0] > 0 and st[run[0][0] - 1].isdigit():
                    valid = False
            if valid:
                ents.append((sent.start + run[0][0], sent.start + run[-1][1], run_text))
            i = max(j, i + 1)
    ents.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    out: list[tuple[int, int, str]] = []
    for s, e, v in ents:
        if out and s < out[-1][1]:
            continue
        out.append((s, e, v))
    return out


def extract_entities(text: str) -> list[str]:
    """Public helper: strict heuristic proper-name entity strings found in a text."""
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
    raw_pool = ctx.get("entity_pool")
    raw_pool = raw_pool if isinstance(raw_pool, list) else []
    rng.shuffle(ents)
    for s, e, val in ents:
        if not is_strict_named_entity(val):
            continue
        # Only the cross-document entity pool is used: never swap with another entity from the
        # same document/own sentence, and ignore invalid/non-comparable pool candidates.
        valid_pool: list[str] = []
        seen: set[str] = set()
        for cand in raw_pool:
            if not isinstance(cand, str) or cand in seen:
                continue
            if not is_strict_named_entity(cand):
                continue
            if strict_ne_swap_problems(val, cand):
                continue
            seen.add(cand)
            valid_pool.append(cand)
        if not valid_pool:
            continue
        repl = rng.choice(valid_pool)
        new_text = text[:s] + repl + text[e:]
        err = make_error(
            "accuracy", "mistranslation", "major", s, s + len(repl), repl,
            perturbation="ne_swap",
            original_span_text=val,
            note=NE_SWAP_STRICT_NOTE,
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
    if has_balanced_quotes(text) and not has_balanced_quotes(new_text):
        return None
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
    if has_balanced_quotes(text) and not has_balanced_quotes(new_text):
        return None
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
    candidates: list[str] = []
    seen: set[str] = set()
    for p in pool:
        if not isinstance(p, str) or p in seen or p in text:
            continue
        # Strict pristine pool: complete prose sentences only (no citation/book-title/subtitle/
        # archive-footer/URL/template/quote-fragment boilerplate).
        if not is_strict_prose_sentence(p, min_words=4):
            continue
        seen.add(p)
        candidates.append(p)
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
        cands = [
            w for w in sent.words
            if len(w[2]) >= 6 and _ALPHA_RE.match(w[2]) and not has_cjk(w[2])
        ]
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


_PAREN_SCAN_RE = re.compile(r"\(([^()]{12,180})\)")


def _parenthetical_content_units(text: str) -> int:
    """Count substantive explanatory word/CJK-character units in a parenthetical inner text."""
    if has_cjk(text):
        cjk_chars = len(_CJK_RE.findall(text))
        latin = [w.casefold() for w in re.findall(r"[^\W\d_]+", _CJK_RE.sub(" ", text), re.UNICODE)]
        content = [w for w in latin if len(w) >= 3 and w not in _ENTITY_STOPWORDS_LOWER]
        return cjk_chars + len(content)
    words = [w.casefold() for w in re.findall(r"[^\W\d_]+", text, re.UNICODE)]
    return sum(
        1 for w in words
        if len(w) >= 3 and w not in _ENTITY_STOPWORDS_LOWER
    )


def is_strict_parenthetical(inner: str, *, doc_has_cjk: bool = False) -> bool:
    """True when a parenthetical deletion is substantive and free of dates/citations/residue risk."""
    t = (inner or "").strip()
    if not t or len(t) > 180:
        return False
    if doc_has_cjk and not has_cjk(t):
        # Latin-script glosses/names inside CJK prose are low-value deletions.
        return False
    if re.search(r"\d", t):
        # Years/dates/ranges/number-only parentheticals (1563-1620, c. 1500, 1998, 18 de agosto...).
        return False
    if re.search(
        r"(?i)\b(?:dynasty|dynastie|dinast[ií]a|dinastia|династия|王朝|isbn|doi|issn|oclc|pmid|"
        r"jstor|arxiv|pp?\.|vol\.|no\.|eds?\.|et al\.?|verlag|"
        r"translated by|übersetzung|herausgegeben|citation|cited|university press|"
        r"academic press)\b",
        t,
    ):
        return False
    # Language/gloss markers are rejected only in gloss position: at the start, or after a
    # separator, optionally followed by ':'/'-' before the gloss text. Ordinary explanatory
    # parentheticals mentioning e.g. "the English parliament" are not rejected.
    if re.search(
        r"(?i)(?:^|[;,]\s*)(?:english|englisch|french|français|german|deutsch|spanish|español|"
        r"portuguese|português|italian|italiano|russian|русск\w*|latin|lit\.|literally|"
        r"aka|a\.k\.a\.|also known as)\s*(?::|-|–|—)?\s+\S",
        t,
    ):
        return False
    if not has_balanced_quotes(t) or "[" in t or "]" in t:
        return False
    if _quote_fragment(t):
        return False
    # Cross-reference/see-also parentheticals are low-substance deletions even when they contain
    # enough stopword-filtered words (e.g. "(see above for details)", "(see also the table below)").
    if re.search(
        r"(?i)^(?:see(?:\s+also)?|cf\.?|refer\s+to|compare(?:\s+with)?|"
        r"as\s+(?:above|below|noted|discussed|mentioned|described))\b",
        t,
    ):
        return False
    toks = t.split()
    if not (3 <= len(toks) <= 18):
        return False
    if _parenthetical_content_units(t) < 3:
        return False
    return True


def _parenthetical_deletion_candidate(text: str, ms: int, me: int) -> tuple[int, str] | None:
    """Compute clean deletion point/text for parentheses [ms,me); None if residue would remain."""
    after = text[me:]
    ds = ms
    # Include adjacent whitespace only when it does not join words or leave a space before punct.
    ws_start = ms
    while ws_start > 0 and text[ws_start - 1] in " \t":
        ws_start -= 1
    if ws_start < ms:
        if not after or after[0].isspace() or after[0] in ".,;:!?)]}>”’»":
            ds = ws_start
        else:
            ds = ms
    prev = text[ds - 1] if ds > 0 else ""
    nxt = text[me] if me < len(text) else ""
    if prev and nxt and prev.isalnum() and nxt.isalnum():
        return None
    # Do not leave a stray comma/semicolon/colon after deleting a parenthetical that had no
    # matching left delimiter ("The process (which ...), changed" -> "The process, changed").
    after_l = after.lstrip(" \t")
    before_r = text[:ds].rstrip()
    if after_l and after_l[0] in ",;:" and not before_r.endswith(after_l[0]):
        return None
    new_text = text[:ds] + text[me:]
    # Check local punctuation/spacing residue ONLY around the join (not the rest of the document).
    win_start = max(0, ds - 3)
    win_end = min(len(new_text), ds + 3)
    around = new_text[win_start:win_end]
    if re.search(
        r",[ \t]*[.!?;:,]|[,;:][ \t]*[,.]|[ \t]{2,}|\(\s*\)|\[\s*\]|[ \t][.,;:!?]|,[ \t]*,",
        around,
    ):
        return None
    if has_balanced_quotes(text) and not has_balanced_quotes(new_text):
        return None
    return ds, new_text


def op_parenthetical_delete(text: str, rng: random.Random, ctx: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Delete a substantive explanatory parenthetical (3-18 words) with clean punctuation."""
    cands: list[tuple[int, str, str]] = []
    for sent in _eligible_sents(text, min_words=8):
        sent_cjk = has_cjk(sent.text)
        for m in _PAREN_SCAN_RE.finditer(sent.text):
            inner = m.group(1)
            if not is_strict_parenthetical(inner, doc_has_cjk=sent_cjk):
                continue
            ms = sent.start + m.start()
            me = sent.start + m.end()
            cand = _parenthetical_deletion_candidate(text, ms, me)
            if cand is None:
                continue
            ds, new_text = cand
            cands.append((ds, text[ms:me], new_text))
    if not cands:
        return None
    s, removed, new_text = rng.choice(cands)
    err = make_error(
        "accuracy", "omission", "major", s, s, "",
        perturbation="parenthetical_delete",
        removed_text=removed,
        note="parenthetical phrase omitted",
        source_inspiration="DEMETR #5 omitted prepositional phrase / #20 omitted adj/adv; coverage deletion",
    )
    return new_text, err


def op_word_drop(text: str, rng: random.Random, ctx: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Delete one content-like non-CJK word (alphabetic, length >= 6, non-sentence-initial)."""
    sents = _eligible_sents(text, min_words=8)
    rng.shuffle(sents)
    for sent in sents:
        ws = sent.words
        cands = [
            (i, w) for i, w in enumerate(ws)
            if 1 <= i < len(ws) - 1 and len(w[2]) >= 6 and _ALPHA_RE.match(w[2])
            and not has_cjk(w[2]) and not w[2][0].isupper()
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
        if not has_balanced_quotes(new_sent) or _quote_fragment(new_sent):
            continue
        removed = st[i:].strip(" ,;:—–-")
        new_text = text[: sent.start] + new_sent + text[sent.end :]
        if has_balanced_quotes(text) and not has_balanced_quotes(new_text):
            continue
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
