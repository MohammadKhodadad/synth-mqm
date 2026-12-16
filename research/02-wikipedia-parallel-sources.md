# Wikipedia as a source of long, truly translated documents

Checked live on 2026-12-16. Short answer: **same-topic Wikipedia articles are easy to find (langlinks / Wikidata), but they are usually not translations of each other. True source → MT → post-edited human translations, aligned at section level, do exist in bulk: the Wikimedia "Content Translation" (CX) corpus.** That is the closest thing to an "exact match" Wikipedia translation and it is natively a triplet.

---

## 1. Interlanguage links (langlinks / Wikidata sitelinks)

- We can query them trivially: `https://en.wikipedia.org/w/api.php?action=query&prop=langlinks&titles=Alan%20Turing&lllimit=500&format=json` → 165 language links for "Alan Turing" (verified from this machine).
- But a langlink means *same topic*, not *translation*. Articles are written independently; translations that started as translations get edited independently afterwards.
  - WikiMatrix paper (Schwenk et al. 2021): *"Some content on Wikipedia was human translated … Eventually, the translated articles have been later independently edited and are not parallel anymore."*
  - Langlais (2011, PARADOCS), manual analysis of 200 random FR–EN linked article pairs: **14% parallel, 11% noisy-parallel, 29% same-topic, 46% very-non-parallel**. A parallel-document classifier could find high-precision pairs (61% parallel in their "accepted" sample).
  - MT-WIKI (2017): langlinks give article pairs (e.g. 190k EN–ID, 436k EN–VI linked articles), but sentence alignment is needed and yields noisy parallel data.
- **Implication for MQM:** treating an independently written target article as the "translation" of the source article would produce spurious `accuracy/omission` and `accuracy/addition` errors. Not usable as MQM ground truth directly, except as *comparable* text for mining sentence pairs.

## 2. Content Translation (CX) corpus — the real "exact match" translations

Wikipedia's Content Translation tool lets an editor pick a source article, translate section by section (optionally with machine translation), then publish it. Wikimedia stores the **source text, the raw MT text, and the final human-edited translation, aligned at section level**.

### Access
- **API (per translation, includes everything):**
  - `https://en.wikipedia.org/w/api.php?action=query&list=cxpublishedtranslations&from=en&to=is&limit=5&format=json` → list of translation IDs + metadata.
  - `https://en.wikipedia.org/w/api.php?action=query&list=contenttranslationcorpora&translationid=108992&striphtml=true&format=json` → sections with `source`, `mt`, `user` (final translation) contents.
- **Dumps (bulk, weekly, only translations where editors made changes, i.e. human > 0):**
  - Index: `https://dumps.wikimedia.org/other/contenttranslation/` (latest snapshot at check: `20261211/`).
  - Per-pair files: `cx-corpora.en2de.text.json.gz`, `cx-corpora.en2de.text.tmx.gz`, HTML variants; small pairs aggregated in `cx-corpora._2_.text.json.gz`.
  - Snapshot 2026-12-11: **364 directed pair text-JSON files, ~7.6 GB compressed total**. A few sizes: en→es 511 MB, en→fr 383 MB, en→ar 379 MB, en→uk 293 MB, en→it 128 MB, en→ja 139 MB, en→zh 158 MB, en→ru 138 MB, en→he 213 MB, en→de 45 MB, en→hi 42 MB, en→pl 25 MB, en→sv 19 MB; de→en 18 MB, fr→en 19 MB, es→en 17 MB, zh→en 6 MB, ja→en 7 MB.

### Dump schema (verified on `cx-corpora.en2is.text.json.gz`, 2.0 MB)
A JSON array of section-level records:
```json
{
  "id": "114660/mwAQ",
  "sourceLanguage": "en",
  "targetLanguage": "is",
  "source": {"content": "Tongue-and-groove pliers …"},
  "mt": null,
  "target": {"content": "Nippiltangir …"}
}
```
- `id` = `<translationId>/<sectionId>`; group by prefix to rebuild a full document. Sections are blocks (headings, paragraphs, figures).
- `mt` is `null` when no MT was used; otherwise `{"engine": "Yandex" | "Google" | ... , "content": "..."}` = **unmodified raw MT of that section**.
- `target` = final published translation (translator-edited / post-edited, sometimes translated from scratch).
- Sample stats for en→is (small pair): **858 translations, 5,256 section records, 4,665 sections with MT**; the largest translation has **109 sections, 3,385 source words** → genuinely long documents.

### Metadata via `cxpublishedtranslations`
Each entry: `translationId`, `sourceTitle`, `targetTitle`, `sourceLanguage`, `targetLanguage`, `sourceURL`, `targetURL`, `publishedDate`, `sourceRevisionId`/`targetRevisionId` (often "0" for old entries — not reliable for versioning), and `stats: {any, human, mt, mtSectionsCount}` (fractions of content edited by humans vs left as MT). Useful for filtering (e.g. drop drafts/user-space pages such as `Notandi:...`, require main-namespace article titles and enough length).

### Caveats
- **Alignment is best-effort**: sections may be merged/split; source and target sections are not guaranteed 1:1; users can omit sections, add content, or reorder. Needs validation/alignment (length ratio, sentence counts, embedding/Vecalign alignment) before MQM annotation.
- **Not all entries are full translations**: some are stubs, partial, user-space drafts; some are translated from scratch (no MT); human-edit quality varies.
- **Dumps only include human-edited translations** (human > 0); API has the rest.
- **API corpora empty before 2016-01-22** (dumps may cover more).
- **License: CC BY-SA 4.0** (attribution + share-alike obligations on derived text).
- `sourceRevisionId` is often 0, so the "source version" is the section text captured at translation time, not necessarily the current article.

### Why it matters for synth-mqm
Each CX document gives us for free:
`source doc` + `raw MT doc` (natural MT errors, with error location by diffing against the target) + `human post-edited doc` (reference-quality translation of the same source, with PE edits as error signal).
Perfect seed for long-text triplets `(source, MT, PE)` and for calibrating a synthetic MQM pipeline. We can then also generate extra candidates (strong LLM / mid MT / weak MT / controlled injections) from the same source documents to get controlled quality tiers.

## 3. Other Wikipedia(-adjacent) parallel resources

| Resource | What it is | Size / coverage | Long docs? | Notes |
|---|---|---|---|---|
| **WikiMatrix** (Schwenk et al. 2021) | Mined parallel sentences from all of Wikipedia via LASER embeddings + margin | 135M sentence pairs, 1,620 LPs, 96 langs; CC BY-SA 4.0 | No (sentence pairs; source/target URLs let you group by article) | Global mining, *does not use* interlanguage links; noisy at low margin; threshold ~1.04 |
| **FLORES-200 / FLORES+** | 3,001 sentences from 842 web articles (Wikinews / Wikijunior / Wikivoyage — Wikimedia projects, not Wikipedia proper), professionally translated to ~200 languages | sentence-level, dev/devtest/test | No | CC BY-SA 4.0; benchmark; FLORES+ card says **not to be used as training data**; good for eval/calibration, not for long docs |
| **NICT Japanese–English Bilingual Corpus of Wikipedia's Kyoto Articles** | Japanese Wikipedia Kyoto-topic articles manually translated into English (3-step translation process recorded) | ~500k sentence pairs, 74 MB | Yes (article-level pairs) | Only ja→en; NICT terms (check license) |
| **Google wiki-translated-clusters-nli** | 5k English Wikipedia intros + versions in 10 languages + MT back to English | intros only | Short | Useful for cross-lingual doc alignment ideas, not full docs |
| **Wikipedia "Translated page" templates** (talk pages) | Editors record source article + revision ID (e.g. Czech corpus by Štromajerová et al. 2016) | varies by wiki | Yes | A way to find more true article translations + source revision IDs, including pre-CX ones |

## 4. Recommendation

1. **Use the CX corpus as the primary seed** for genuinely parallel long Wikipedia documents (source / MT / PE at section level). Start with high-resource pairs with large dumps (en→es, en→fr, en→de, en→ru, en→ja, en→zh, en→uk, …) and a small pair for a quick pilot (en→is: 858 translations, 2 MB).
2. **Filter hard**: main namespace, published articles, min. source length (e.g. ≥ 600 words), min. number of sections, non-trivial human edit ratio (`stats.human`), non-empty `target`, balance domains/topics, drop near-duplicates and translations that are >90% unedited MT if we want human-quality references (or keep them deliberately as "MT" tier).
3. **Rebuild documents** by concatenating sections in order (with paragraph/section IDs), keep `source`, `mt`, `target` separately per section.
4. **Add candidates**: run our own MT/LLM systems (strong / medium / weak) on the CX source docs → controlled quality tiers; optional controlled error injection for exact-span gold.
5. **Annotate**: MQM (GEMBA-MQM V2-style, line/section-by-section with full source context; or FSP) on each candidate, roll up to doc score; use the CX `mt → target` diff as a natural error signal to sanity-check the judge.
6. **Calibrate** against WMT MQM gold (en-de, en-es, ja-zh, en-ru, zh-en, he-en) before trusting any synthetic labels; also reserve FLORES+ / WMT as decontaminated eval.
7. **Keep license hygiene**: CC BY-SA 4.0 attribution for Wikipedia/CX text and WikiMatrix; don't mix in benchmark sets (FLORES+) as training data.

## 5. Quick commands

```powershell
# Language links for one article (same topic, not a translation)
Invoke-WebRequest "https://en.wikipedia.org/w/api.php?action=query&prop=langlinks&titles=Alan%20Turing&lllimit=500&format=json" -UseBasicParsing

# Published translations metadata (e.g. en -> is)
Invoke-WebRequest "https://en.wikipedia.org/w/api.php?action=query&list=cxpublishedtranslations&from=en&to=is&limit=5&format=json" -UseBasicParsing

# Section-aligned source / mt / user text for one translation
Invoke-WebRequest "https://en.wikipedia.org/w/api.php?action=query&list=contenttranslationcorpora&translationid=108992&striphtml=true&format=json" -UseBasicParsing
```

## 6. References

- Content Translation — Published translations (API + dumps + schema): https://www.mediawiki.org/wiki/Content_translation/Published_translations
- Dumps: https://dumps.wikimedia.org/other/contenttranslation/ ; API example: https://en.wikipedia.org/w/api.php?action=query&list=contenttranslationcorpora&translationid=108992&striphtml=true
- Schwenk et al. (2021). WikiMatrix: Mining 135M Parallel Sentences in 1620 Language Pairs from Wikipedia. EACL 2021. https://aclanthology.org/2021.eacl-main.115/ ; data: https://github.com/facebookresearch/LASER/tree/main/tasks/WikiMatrix ; OPUS: https://opus.nlpl.eu/legacy/WikiMatrix.php
- Langlais (2011). Identifying Parallel Documents from a Large Bilingual Collection of Texts: Application to Parallel Article Extraction in Wikipedia (PARADOCS). https://aclanthology.org/W11-1212.pdf
- Gamallo (2010). Wikipedia as multilingual source of comparable corpora. BUCC 2010. https://aclanthology.org/www.mt-archive.info/10/BUCC-2010-Gamallo.pdf
- MT-WIKI (2017): A Multilingual Parallel Corpus for Improving Machine Translation on Southeast Asian Languages. https://aclanthology.org/2017.mtsummit-papers.21.pdf
- Štromajerová, Baisa, Blahuš (2016). Between Comparable and Parallel: English-Czech Corpus from Wikipedia (Translated-page templates + revision IDs). https://nlp.fi.muni.cz/raslan/2016/paper03-Stromajerova_Baisa_Blahus.pdf
- FLORES-200: https://github.com/facebookresearch/flores/blob/main/flores200/README.md ; FLORES+: https://huggingface.co/datasets/openlanguagedata/flores_plus
- NICT Japanese–English Bilingual Corpus of Wikipedia's Kyoto Articles: https://alaginrc.nict.go.jp/WikiCorpus/index_E.html
- wiki-translated-clusters-nli: https://github.com/google-research-datasets/wiki-translated-clusters-nli
- Laxström, Giner, Thottingal (2015). Content Translation: Computer-assisted translation tool for Wikipedia articles. EAMT 2015.
