"""Normalize released bilingual units without inferring document order or translation direction."""

import re
import tarfile
from collections import Counter, deque
from dataclasses import dataclass
from itertools import combinations, islice
from unicodedata import normalize

from .pairwise_profile import json_rows, parquet_rows

SEGMENT_SOURCES = {"un_pc", "scielo", "opus100"}
ASSEMBLY_COLUMNS = {
    "par3": ("book", "para_id", "source_lang", "target_lang", "source", "human_translations"),
    "dochplt": ("src_doc_id", "tgt_doc_id", "src_doc", "tgt_doc", "alignment", "lang_pair"),
}
LIMITATIONS = {
    "multi_eurlex": "Same released CELEX row and matching localized legal structure, not sentence alignment, "
                    "proof of an exact legal edition, or known translation direction.",
    "dochplt": "Released page IDs, positions and links are structural evidence, not verified translation adequacy, "
               "authorship or rights. Gaps on either side break joinable runs.",
    "par3": "Original non-English paragraph to one released human English alternative; book and paragraph IDs "
            "do not identify translation editions. The zh label is not evidence of contemporary Mandarin.",
    "un_pc": "Released translation segments without document/order metadata or established original direction.",
    "scielo": "Released translation segments without article/order metadata or established original direction.",
    "opus100": "Released training segments without work/order metadata or verified direction or rights.",
    "wmt24pp": "All pinned WMT24++ files are holdout, regardless of the Hub publication split.",
}


def clean(text):
    return " ".join(normalize("NFC", text).split()) if isinstance(text, str) else ""


def clean_lines(text):
    """Keep released line boundaries without inferring paragraphs from sentence IDs."""
    return "\n".join(map(clean, text.splitlines())).strip() if isinstance(text, str) else ""


def usable(text):
    return any(char.isalnum() for char in text)


def pair_order(langs):
    return tuple(sorted(langs, key=lambda lang: (lang != "en", lang)))


def pairs_for(file):
    if file.kind == "par3":
        yield from ((lang, "en") for lang in file.languages)
    elif file.kind == "dochplt":
        yield ("en", "ja")
    elif file.kind in SEGMENT_SOURCES or file.kind == "multi_eurlex":
        langs = file.languages if file.kind == "multi_eurlex" else file.config_name.split("-")
        yield from combinations(pair_order(langs), 2)


def excluded_file(file):
    return file.holdout or (file.kind != "multi_eurlex" and file.split != "train")


def round_robin(streams):
    active = deque(map(iter, streams))
    while active:
        stream = active.popleft()
        try:
            item = next(stream)
        except StopIteration:
            continue
        active.append(stream)
        yield item


@dataclass(frozen=True)
class Block:
    texts: tuple[str, str]
    spans: tuple[tuple[int, int], tuple[int, int]]
    key: int
    ids: tuple[tuple[str, ...], tuple[str, ...]] | None = None

    def metadata(self):
        return {"key": self.key, "spans": self.spans} | ({"sentence_ids": self.ids} if self.ids else {})


@dataclass(frozen=True)
class Unit:
    langs: tuple[str, str]
    roles: tuple[str, str]
    texts: tuple[str, str]
    origin: str
    evidence: str
    constituents: tuple[Block, ...] = ()
    # Work (or page pair) identity does not imply that all excerpts are interchangeable.
    work: str | tuple[str, str] | None = None
    detail: dict | None = None
    merged: bool = False


def runs(blocks, *, numbered=False):
    """Split a source row into runs contiguous in both original coordinate systems."""
    start = 0
    for i, (left, right) in enumerate(zip(blocks, blocks[1:], strict=False), 1):
        if (numbered and right.key != left.key + 1) or any(
            end != next_start for (_, end), (next_start, _) in zip(left.spans, right.spans, strict=True)
        ):
            yield blocks[start:i]
            start = i
    if blocks:
        yield blocks[start:]


def blocks_text(blocks):
    return tuple(" ".join(block.texts[side] for block in blocks) for side in (0, 1))


# Only standalone, numbered article headings in the languages shipped in this snapshot.
ARTICLE = {
    "en": r"article\s+([1-9][0-9]{0,4})",
    "de": r"artikel\s+([1-9][0-9]{0,4})",
    "fr": r"article\s+([1-9][0-9]{0,4}|premier|unique)(?:\s*er)?",
    "es": r"artículo\s+([1-9][0-9]{0,4}|único)",
    "pt": r"artigo\s+([1-9][0-9]{0,4}|único)(?:\s*\.?\s*(?:[oº°]|er))?",
}
ARTICLE_LIKE = re.compile(
    r"^(?:sole\s+article\s*$|(?:article|artikel|artículo|artigo)\s+(?:"
    r"[0-9]+(?:\s*$|[a-zº°.]|\s*[:–—-]|\s+(?:[a-z]\s*$|bis\b|ter\b|quater\b))"
    r"|[ivxlcdm]+(?:\s*$|\s*[.:–—-])|(?:sole|unique|únic[oa]|premier)(?:\s*$|\s*[.:–—-])))",
    re.IGNORECASE,
)
STRUCTURE_WORDS = {
    "annex": ("annex", "annexe", "annexes", "anexo", "anexos", "anhang", "anlage", "appendix",
              "apéndice", "apêndice", "appendice"),
    "chapter": ("chapter", "chapitre", "kapitel", "capítulo"),
    "part": ("part", "partie", "teil", "parte"),
    "section": ("section", "sección", "secção", "seção", "abschnitt"),
    "title": ("title", "titre", "titel", "título"),
}
STRUCTURE_KIND = {label: kind for kind, labels in STRUCTURE_WORDS.items() for label in labels}
STRUCTURE = re.compile(
    rf"^({'|'.join(STRUCTURE_KIND)})(?:"
    r"\s+([0-9]+(?:\s*\.?\s*(?:er|[º°]))?|[0-9]+[a-z]|[ivxlcdm]+[a-z]?|[a-z]|"
    r"premi(?:er|ère)|prim[ea]ir[oa]|primera?|erste[rs]?|únic[oa]|unique)(?=\s|[.:–—-]|$)"
    r"|\s*(?=[:.]|$))", re.IGNORECASE,
)
ANNEX_TITLE = re.compile(
    rf"^(?:{'|'.join(STRUCTURE_WORDS['annex'])})(?:\s*(?P<separator>[:‐‑‒–—−-])|\s+\S)",
    re.IGNORECASE,
)
SIGNATURE = re.compile(r"^(?:done at\b|fait à\b|hecho en\b|feito em\b|geschehen zu\b|brüssel,\s+den\b)", re.I)
ROMAN = re.compile(r"(?=[ivxlcdm])m{0,4}(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})")
BODY_WORD = re.compile(r"[^\W\d_]{2,}")


def structural_id(value):
    if value is None:
        return None
    value = value.casefold()
    if match := re.fullmatch(r"([0-9]+)(?:\s*\.?\s*(?:er|[º°]))?", value):
        return int(match[1])
    if ROMAN.fullmatch(value):
        values = [{"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}[char] for char in value]
        return sum(-n if i + 1 < len(values) and n < values[i + 1] else n for i, n in enumerate(values))
    return 1 if value in {"premier", "première", "primeiro", "primeira", "primera", "erste", "erster",
                          "única", "único", "unique"} else value


def structure_marker(line):
    if marker := STRUCTURE.match(line):
        return STRUCTURE_KIND[marker[1].casefold()], structural_id(marker[2])
    if (title := ANNEX_TITLE.match(line)) and (title["separator"] or line.isupper()):
        return "annex", None
    return None


@dataclass(frozen=True)
class LegalText:
    full: str
    lines: int
    articles: tuple[int, ...]
    structure: tuple
    body_keys: frozenset
    closed: dict
    ambiguous: bool = False


def legal_text(raw, lang, *, v2=False):
    if not isinstance(raw, str) or lang not in ARTICLE:
        return LegalText("", 0, (), (), frozenset(), {})
    lines = [clean(line) for line in raw.splitlines()]
    full = "\n".join(lines).strip() if v2 else " ".join(filter(None, lines))
    headings, structure, body_keys, closed = [], [], set(), {}
    active = None
    after_articles = False

    def close(stop, *, safe_boundary=True):
        if active:
            number, start = active
            body = " ".join(filter(None, lines[start + 1:stop]))
            if BODY_WORD.search(body):
                body_keys.add(number)
                if safe_boundary:
                    text = "\n".join(lines[start:stop]).rstrip() if v2 else " ".join((lines[start], body))
                    closed[number] = (text, (start, stop))

    for i, line in enumerate(lines):
        if marker := structure_marker(line):
            kind, _ = marker
            structure.append(marker)
            close(i)
            active = None
            if kind == "annex":
                after_articles = True
        elif SIGNATURE.match(line):
            close(i)
            active = None
            after_articles = True
        elif not after_articles and (heading := re.fullmatch(ARTICLE[lang], line, re.IGNORECASE)):
            close(i)
            label = heading[1]
            number = int(label) if label.isascii() and label.isdecimal() else 1
            if headings and number <= headings[-1]:
                return LegalText(full, len(lines), (), (), frozenset(), {}, True)
            headings.append(number)
            structure.append(("article", number))
            active = number, i
        elif not after_articles and ARTICLE_LIKE.match(line):
            return LegalText(full, len(lines), (), (), frozenset(), {}, True)
    # EOF can establish nonempty body text for the full native act, not a safe excerpt boundary.
    close(len(lines), safe_boundary=False)
    return LegalText(full, len(lines), tuple(headings), tuple(structure), frozenset(body_keys), closed)


def legal_units(file, row, rejected, merge, *, v2=False):
    celex = row.get("celex_id")
    text = row.get("text")
    if not isinstance(celex, str) or not celex.strip() or not isinstance(text, dict):
        rejected["invalid_act_row"] += 1
        return
    versions = {lang: legal_text(text.get(lang), lang, v2=v2) for lang in file.languages}

    def pair_units(pair):
        left, right = (versions[lang] for lang in pair)
        if not usable(left.full) or not usable(right.full):
            rejected["empty_or_nontext_side"] += 1
            return
        if left.ambiguous or right.ambiguous:
            rejected["ambiguous_or_reordered_article_heading"] += 1
            return
        if not left.articles or left.structure != right.structure:
            rejected["legal_structure_mismatch_or_missing"] += 1
            return
        blocks = tuple(
            Block((left.closed[num][0], right.closed[num][0]), (left.closed[num][1], right.closed[num][1]), num)
            for num in left.articles if num in left.closed and num in right.closed
        )
        roles = ("official_version", "official_version")
        detail = {"coordinate": "raw_line", "celex_id": celex}
        evidence = "same_release_row_matching_legal_structure"
        expected_bodies = frozenset(left.articles)
        if any(kind == "annex" for kind, _ in left.structure):
            rejected["full_act_annex_not_aligned"] += 1
        elif expected_bodies - (left.body_keys & right.body_keys):
            rejected["empty_or_nontext_article_body"] += 1
        elif left.articles == tuple(range(1, len(left.articles) + 1)):
            full_block = Block((left.full, right.full), ((0, left.lines), (0, right.lines)), 0)
            yield Unit(pair, roles, full_block.texts, "full_document", evidence, (full_block,), celex,
                       detail | {"legal_structure": left.structure})
        else:
            rejected["nonconsecutive_full_act_articles"] += 1
        for block in blocks:
            yield Unit(pair, roles, block.texts, "excerpt", evidence, (block,), celex, detail)
        yield from merge(pair, roles, evidence, runs(blocks, numbered=True), celex, detail)

    yield from round_robin(pair_units(pair) for pair in pairs_for(file))


def document(doc, *, v2=False):
    if not isinstance(doc, dict):
        return None
    ids, sentences = doc.get("ids"), doc.get("sentences")
    if not isinstance(ids, list) or not isinstance(sentences, list) or not ids or len(ids) != len(sentences):
        return None
    if not all(isinstance(key, str) and key for key in ids) or len(set(ids)) != len(ids):
        return None
    return {key: i for i, key in enumerate(ids)}, tuple(map(clean_lines if v2 else clean, sentences))


def page_blocks(left, right, links):
    if not isinstance(links, list) or not links:
        return None
    blocks = []
    end = (0, 0)
    for index, link in enumerate(links):
        if not isinstance(link, dict):
            return None
        spans, texts, ids = [], [], []
        for side, (label, (positions, sentences)) in enumerate(zip(("src", "tgt"), (left, right), strict=True)):
            keys = link.get(label)
            if not isinstance(keys, list) or not keys or not all(isinstance(k, str) and k in positions for k in keys):
                return None
            indices = [positions[k] for k in keys]
            start, stop = indices[0], indices[-1] + 1
            if start < end[side] or indices != list(range(start, stop)) or not all(
                usable(text) for text in sentences[start:stop]
            ):
                return None
            spans.append((start, stop))
            texts.append(" ".join(sentences[start:stop]))
            ids.append(tuple(keys))
        blocks.append(Block(tuple(texts), tuple(spans), index, tuple(ids)))
        end = tuple(stop for _, stop in spans)
    return tuple(blocks)


def website_units(file, row, rejected, merge, *, v2=False):
    pair = ("en", "ja")
    if row.get("lang_pair") != file.config_name:
        rejected["unexpected_lang_pair"] += 1
        return
    pages = row.get("src_doc_id"), row.get("tgt_doc_id")
    left, right = document(row.get("src_doc"), v2=v2), document(row.get("tgt_doc"), v2=v2)
    if not all(isinstance(page, str) and page.strip() for page in pages) or left is None or right is None:
        rejected["invalid_page_or_ids"] += 1
        return
    blocks = page_blocks(left, right, row.get("alignment"))
    if not blocks:
        rejected["missing_malformed_or_reordered_links"] += 1
        return
    complete = all(
        sum(block.spans[side][1] - block.spans[side][0] for block in blocks) == len(doc[1])
        for side, doc in enumerate((left, right))
    )
    if not complete:
        rejected["incomplete_page_coverage"] += 1
    roles = ("released_src_page", "released_tgt_page")
    detail = {"coordinate": "released_sentence", "page_ids": pages}
    evidence = "released_monotonic_sentence_links"
    if complete:
        yield Unit(pair, roles, blocks_text(blocks), "full_document", evidence, blocks, pages, detail)
    for block in blocks:
        if not complete or len(blocks) > 1:
            yield Unit(pair, roles, block.texts, "excerpt", evidence, (block,), pages, detail)
    yield from merge(pair, roles, evidence, runs(blocks), pages, detail,
                     exclude_span=(0, len(left[1]), 0, len(right[1])) if complete else None)


def paragraph_units(file, row, limits, rejected, count, *, v2=False):
    langs = row.get("source_lang"), row.get("target_lang")
    if langs[0] not in file.languages or langs[0] == "en" or langs[1] != "en":
        rejected["out_of_scope_direction"] += 1
        return
    book, paragraph = row.get("book"), row.get("para_id")
    if not isinstance(book, str) or not book.strip() or type(paragraph) is not int or paragraph < 0:
        rejected["invalid_book_or_paragraph_id"] += 1
        return
    render = clean_lines if v2 else clean
    source = render(row.get("source"))
    alternatives = row.get("human_translations")
    if not usable(source) or not isinstance(alternatives, list):
        rejected["empty_or_nontext_side"] += 1
        return
    cap = limits["par3_human_versions_per_row"]
    if len(alternatives) > cap:
        rejected["alternative_slots_above_cap"] += len(alternatives) - cap
    options = [(slot, text) for slot, alt in enumerate(alternatives[:cap]) if usable(text := render(alt))]
    if not options:
        rejected["no_usable_human_alternative"] += 1
        return
    slot, target = max(options, key=lambda item: count(item[1], "english_words"))
    if len(options) > 1:
        rejected["other_usable_alternatives_not_counted"] += len(options) - 1
    roles = ("original_source", "human_english_alternative")
    detail = {"book": book, "paragraph_id": paragraph, "human_alternative_slot": slot}
    if langs[0] == "zh":
        detail["source_language_limitation"] = "zh does not establish contemporary Mandarin"
    yield Unit(langs, roles, (source, target), "excerpt", "released_human_alternative", work=book, detail=detail)


def segment_units(file, row, rejected, *, v2=False):
    translations = row.get("translation")
    render = clean_lines if v2 else clean
    for pair in pairs_for(file):
        texts = tuple(render(translations.get(lang)) for lang in pair) if isinstance(translations, dict) else ("", "")
        if not all(usable(text) for text in texts):
            rejected["empty_or_nontext_side"] += 1
            continue
        yield Unit(pair, ("released_side", "released_side"), texts, "segment", "released_translation_row")


def normalize_file(file, path, limits, counts, merge, count, *, v2=False):
    """Yield (location, bilingual unit) from an already verified training input."""
    rejected = Counter()
    counts.update(rows_sampled=0, screened_out=rejected)
    if file.kind == "multi_eurlex":
        counts["archive_member_policy"] = {"train.jsonl": "sampled", "dev.jsonl": "holdout", "test.jsonl": "holdout"}
        with tarfile.open(path, "r|gz") as archive:
            for member in archive:
                if member.name.removeprefix("./") != "train.jsonl" or not member.isfile():
                    continue
                stream = archive.extractfile(member)
                if stream is None:
                    raise ValueError("unable to read MultiEURLEX train.jsonl")
                with stream:
                    for index, row in islice(json_rows(stream, limits["json_line_bytes"]), limits["rows_per_file"]):
                        counts["rows_sampled"] += 1
                        if row is not None:
                            for unit in legal_units(file, row, rejected, merge, v2=v2):
                                yield {"member": "train.jsonl", "row": index}, unit
                        else:
                            rejected["invalid_act_row"] += 1
                return
        raise ValueError("missing MultiEURLEX train.jsonl")
    for location, row in parquet_rows(file, path, limits, columns=ASSEMBLY_COLUMNS.get(file.kind, ("translation",))):
        counts["rows_sampled"] += 1
        if file.kind == "par3":
            candidates = paragraph_units(file, row, limits, rejected, count, v2=v2)
        elif file.kind == "dochplt":
            candidates = website_units(file, row, rejected, merge, v2=v2)
        else:
            candidates = segment_units(file, row, rejected, v2=v2)
        for unit in candidates:
            yield location, unit
