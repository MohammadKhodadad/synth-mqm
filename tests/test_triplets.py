"""Offline tests for the 8-language all-to-all triplet pipeline (no network, no live LLM calls)."""

from __future__ import annotations

import importlib.util
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import pytest

from synth_mqm import cli, triplets, wikipages
from synth_mqm.build_progress import BuildProgress, StageCheckpoint, compute_build_key, hash_payload
from synth_mqm.improve import _lang_name, build_improve_system_prompt
from synth_mqm.llm import ReplayBackend
from synth_mqm.perturb import apply_perturbation, split_sentences, word_count
from synth_mqm.pipeline import IMPROVE_PROMPT_VERSION, _NoLLMBackend
from synth_mqm.rtt_perturb import build_rtt_rows
from synth_mqm.scoring import error_weight

REPO = Path(__file__).resolve().parents[1]
LEGACY_CONFIGS = Path(__file__).parent / "fixtures" / "legacy_configs"
LANGS = ["en", "fr", "de", "pt", "es", "zh", "ja", "ru"]
ANCHOR_TITLES = ["Test Article", "Second Article", "Third Article"]

TEXTS: dict[str, dict[str, str]] = {
    "Test Article": {
        "en": "Marginal cost is the change in total cost that arises when the quantity produced changes by one unit. "
              "In 1998 the Oxford committee published a detailed report about production costs, but it did not mention the older factory. "
              "The average cost includes fixed expenses (such as buildings and machinery) while marginal cost ignores them. "
              "Economists often use this concept when they compare long-run decisions with short-run decisions.",
        "fr": "Le coût marginal est la variation du coût total qui résulte d'une augmentation d'une unité de la production. "
              "En 1998, le comité de Paris a publié un rapport détaillé sur les coûts de production, mais il n'a pas mentionné l'ancienne usine. "
              "Le coût moyen comprend les dépenses fixes (comme les bâtiments et les machines) tandis que le coût marginal les ignore. "
              "Les économistes utilisent souvent ce concept lorsqu'ils comparent les décisions de longue durée avec les décisions de courte durée.",
        "de": "Die Grenzkosten sind die Änderung der Gesamtkosten, die entsteht, wenn die produzierte Menge um eine Einheit steigt. "
              "Im Jahr 1998 veröffentlichte das Komitee in Berlin einen ausführlichen Bericht über die Produktionskosten, aber es erwähnte die ältere Fabrik nicht. "
              "Die Durchschnittskosten enthalten feste Ausgaben (wie Gebäude und Maschinen), während die Grenzkosten diese ignorieren. "
              "Ökonomen verwenden dieses Konzept häufig, wenn sie langfristige Entscheidungen mit kurzfristigen Entscheidungen vergleichen.",
        "pt": "O custo marginal é a variação do custo total que resulta de um aumento de uma unidade na produção. "
              "Em 1998, o comitê de Lisboa publicou um relatório detalhado sobre os custos de produção, mas não mencionou a fábrica antiga. "
              "O custo médio inclui despesas fixas (como edifícios e máquinas), enquanto o custo marginal as ignora. "
              "Os economistas usam frequentemente este conceito quando comparam decisões de longo prazo com decisões de curto prazo.",
        "es": "El coste marginal es la variación del coste total que resulta de un aumento de una unidad en la producción. "
              "En 1998, el comité de Madrid publicó un informe detallado sobre los costes de producción, pero no mencionó la fábrica antigua. "
              "El coste medio incluye gastos fijos (como edificios y máquinas), mientras que el coste marginal los ignora. "
              "Los economistas utilizan a menudo este concepto cuando comparan decisiones de largo plazo con decisiones de corto plazo.",
        "zh": "边际成本是总成本随产量增加一个单位而发生的变化。"
              "1998年，牛津委员会发布了一份关于生产成本的详细报告，但没有提到那座旧工厂。"
              "平均成本包括固定支出（例如建筑物和机器），而边际成本则忽略这些支出。"
              "经济学家经常使用这个概念来比较长期决策与短期决策。",
        "ja": "限界費用とは、生産量が一単位増加したときに総費用が変化する分のことである。"
              "1998年、オックスフォード委員会は生産費用に関する詳細な報告書を発表したが、古い工場については言及しなかった。"
              "平均費用には建物や機械などの固定費が含まれるが、限界費用はそれらを無視する。"
              "経済学者は長期の意思決定と短期の意思決定を比較するとき、この概念をよく使う。",
        "ru": "Предельные издержки — это изменение общих издержек при увеличении объёма производства на одну единицу. "
              "В 1998 году комитет в Москве опубликовал подробный отчёт о затратах на производство, но не упомянул старый завод. "
              "Средние издержки включают постоянные расходы (например, здания и оборудование), тогда как предельные издержки их игнорируют. "
              "Экономисты часто используют эту концепцию, когда сравнивают долгосрочные решения с краткосрочными решениями.",
    },
    "Second Article": {
        "en": "The Danube committee later published a long report about river transport, and it described several new bridges. "
              "In 2005 the Alpine Railway company spent 420 million euros on modern equipment and station repairs. "
              "Researchers from Vienna (including two well-known engineers) explained the results during a public lecture. "
              "The final summary appeared in the journal Frontiers of Transport.",
        "fr": "Le comité Danube a publié plus tard un long rapport sur le transport fluvial, et il a décrit plusieurs nouveaux ponts. "
              "En 2005, la société Alpine Railway a dépensé 420 millions d'euros pour des équipements modernes et des réparations de gares. "
              "Des chercheurs de Vienne (y compris deux ingénieurs renommés) ont expliqué les résultats lors d'une conférence publique. "
              "Le résumé final est paru dans la revue Frontiers of Transport.",
        "de": "Das Komitee Danube veröffentlichte später einen langen Bericht über den Flussverkehr, und es beschrieb mehrere neue Brücken. "
              "Im Jahr 2005 gab die Gesellschaft Alpine Railway 420 Millionen Euro für moderne Ausrüstung und Reparaturen der Stationen aus. "
              "Forscher aus Wien (darunter zwei bekannte Ingenieure) erklärten die Ergebnisse während einer öffentlichen Vorlesung. "
              "Die abschließende Zusammenfassung erschien in der Zeitschrift Frontiers of Transport.",
        "pt": "O comitê Danube publicou mais tarde um longo relatório sobre o transporte fluvial, e descreveu várias pontes novas. "
              "Em 2005, a empresa Alpine Railway gastou 420 milhões de euros em equipamentos modernos e reparações de estações. "
              "Investigadores de Viena (incluindo dois engenheiros conhecidos) explicaram os resultados durante uma palestra pública. "
              "O resumo final apareceu na revista Frontiers of Transport.",
        "es": "El comité Danube publicó más tarde un largo informe sobre el transporte fluvial, y describió varios puentes nuevos. "
              "En 2005, la empresa Alpine Railway gastó 420 millones de euros en equipos modernos y reparaciones de estaciones. "
              "Investigadores de Viena (incluidos dos ingenieros conocidos) explicaron los resultados durante una conferencia pública. "
              "El resumen final apareció en la revista Frontiers of Transport.",
        "zh": "多瑙河委员会后来发布了一份关于内河运输的长篇报告，并描述了若干座新桥。"
              "2005年，阿尔卑斯铁路公司花费了4.2亿欧元购买现代设备和维修车站。"
              "来自维也纳的研究人员（包括两位知名工程师）在一次公开讲座上解释了这些结果。"
              "最终的总结文章发表在《运输前沿》杂志上。",
        "ja": "ドナウ委員会は後になって内陸水運に関する長い報告書を発表し、いくつかの新しい橋について述べた。"
              "2005年、アルパイン鉄道会社は近代的な設備と駅の修理に4億2000万ユーロを費やした。"
              "ウィーン出身の研究者たち（著名な技術者2人を含む）は公開講義でその結果を説明した。"
              "最終的な要約は『運輸の最前線』という雑誌に掲載された。",
        "ru": "Комитет Дуная позже опубликовал длинный отчёт о речном транспорте, и в нём описал несколько новых мостов. "
              "В 2005 году компания Альпийская железная дорога потратила 420 миллионов евро на современное оборудование и ремонт станций. "
              "Исследователи из Вены (включая двух известных инженеров) объяснили результаты во время публичной лекции. "
              "Итоговое резюме появилось в журнале Frontiers of Transport.",
    },
    "Third Article": {
        "en": "Public libraries preserve books and newspapers for future readers in many countries. "
              "In 2011 the city council of Bristol opened a new central library, and it offered free internet access to residents. "
              "The building contains a large reading room (with more than two hundred seats) and several study areas. "
              "Local historians often visit the archives when they research family records or old maps.",
        "fr": "Les bibliothèques publiques conservent des livres et des journaux pour les lecteurs futurs dans de nombreux pays. "
              "En 2011, le conseil municipal de Bristol a ouvert une nouvelle bibliothèque centrale, et il a offert un accès gratuit à internet aux habitants. "
              "Le bâtiment comprend une grande salle de lecture (avec plus de deux cents places) et plusieurs espaces d'étude. "
              "Les historiens locaux visitent souvent les archives lorsqu'ils recherchent des registres familiaux ou d'anciennes cartes.",
        "de": "Öffentliche Bibliotheken bewahren Bücher und Zeitungen für künftige Leser in vielen Ländern auf. "
              "Im Jahr 2011 eröffnete der Stadtrat von Bristol eine neue Zentralbibliothek, und er bot den Einwohnern kostenlosen Internetzugang an. "
              "Das Gebäude enthält einen großen Lesesaal (mit mehr als zweihundert Plätzen) und mehrere Arbeitsbereiche. "
              "Einheimische Historiker besuchen oft die Archive, wenn sie Familienunterlagen oder alte Karten erforschen.",
        "pt": "As bibliotecas públicas preservam livros e jornais para leitores futuros em muitos países. "
              "Em 2011, a câmara municipal de Bristol abriu uma nova biblioteca central, e ofereceu acesso gratuito à internet aos moradores. "
              "O edifício contém uma grande sala de leitura (com mais de duzentos lugares) e várias áreas de estudo. "
              "Historiadores locais visitam frequentemente os arquivos quando pesquisam registos familiares ou mapas antigos.",
        "es": "Las bibliotecas públicas conservan libros y periódicos para lectores futuros en muchos países. "
              "En 2011, el ayuntamiento de Bristol abrió una nueva biblioteca central, y ofreció acceso gratuito a internet a los residentes. "
              "El edificio contiene una gran sala de lectura (con más de doscientos asientos) y varias zonas de estudio. "
              "Los historiadores locales visitan a menudo los archivos cuando investigan registros familiares o mapas antiguos.",
        "zh": "公共图书馆为许多国家的未来读者保存书籍和报纸。"
              "2011年，布里斯托尔市议会开设了一座新的中央图书馆，并向居民提供免费互联网服务。"
              "这座建筑设有一个大型阅览室（内有二百多个座位）和几个学习区。"
              "当地历史学家经常访问档案馆，查阅家族记录或旧地图。",
        "ja": "公共図書館は多くの国で将来の読者のために本や新聞を保存している。"
              "2011年、ブリストル市議会は新しい中央図書館を開設し、住民に無料のインターネット接続を提供した。"
              "この建物には大きな閲覧室（二百席以上）といくつかの学習スペースがある。"
              "地元の歴史家は家系の記録や古い地図を調べるとき、よく文書館を訪れる。",
        "ru": "Публичные библиотеки сохраняют книги и газеты для будущих читателей во многих странах. "
              "В 2011 году городской совет Бристоля открыл новую центральную библиотеку, и она предложила жителям бесплатный доступ в интернет. "
              "В здании есть большой читальный зал (более двухсот мест) и несколько учебных зон. "
              "Местные историки часто посещают архивы, когда изучают семейные записи или старые карты.",
    },
}
TOPICS = {"Test Article": "Business & economics", "Second Article": "Geography & environment", "Third Article": "Culture"}
REJECTED_LANG = "ja"
IMPROVE_REQUEST_IDS: list[str] = []
FAKE_CALLS: list[dict] = []


def _fake_api_json(session, url, params, **kwargs):
    """Fake MediaWiki API backing the raw cache tests (records every HTTP-level call)."""
    FAKE_CALLS.append({"url": url, "params": dict(params)})
    prop = params.get("prop") or ""
    title = params.get("titles")
    if prop == "langlinks":
        return {"query": {"pages": [{
            "title": title, "pageid": 100, "missing": False,
            "langlinks": [{"lang": lg, "title": f"{title} ({lg})"} for lg in LANGS if lg != "en"],
        }]}}
    if "extracts" in prop:
        lang = url.split("//", 1)[1].split(".", 1)[0]
        base = str(title).rsplit(" (", 1)[0]
        text = TEXTS[base][lang]
        return {"query": {"pages": [{
            "title": title, "pageid": 200, "missing": False, "extract": text,
            "revisions": [{"revid": 5000 + LANGS.index(lang), "timestamp": "2026-12-16T12:00:00Z"}],
        }]}}
    raise AssertionError(f"unexpected API call: {url} {params}")


def _fake_get_json(session, url, params, **kwargs):
    return _fake_api_json(session, url, params, **kwargs)


def _toy_config(tmp_path: Path, *, fixture: Path | None = None, titles: list[str] | None = None, backend: str | None = None,
                anchors_n: int = 3, patch: dict | None = None, **llm_extra) -> Path:
    titles = titles or ANCHOR_TITLES[:anchors_n]
    cfg = {
        "name": "triplets-toy",
        "languages": list(LANGS),
        "seed": 13,
        "acquisition": {
            "source": "wikipedia_pages",
            "titles": titles,
            "topics": TOPICS,
            "fallback_titles": [],
            "fetch_missing": True,
            "min_interval_sec": 0.0,
            "min_words": 8,
            "max_words": 500,
        },
        "triplets": {
            "source_roles": ["human", "better"],
            "positive_tiers": ["human", "better"],
            "pairs_per_anchor": 4,
            "negatives_per_positive": 2,
            "negative_ops": list(triplets.DEFAULT_NEGATIVE_OPS),
        },
        "llm": {
            "backend": backend or ("replay" if fixture else "openai"),
            "model": "gpt-6-luna",
            "reasoning_effort": "low",
            "concurrency": 1,
            "replay_file": str(fixture) if fixture else None,
            "replay_provider": "replay",
            "replay_model": "replay-test",
            "improve_max_output_tokens": 8000,
            "max_semantic_retries": 2,
            **llm_extra,
        },
        "output": {"out_dir": None},
    }
    for pk, pv in (patch or {}).items():
        if isinstance(pv, dict) and isinstance(cfg.get(pk), dict):
            cfg[pk].update(pv)
        else:
            cfg[pk] = pv
    p = tmp_path / "triplets.json"
    p.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    return p


def _write_replay_fixture(tmp_path: Path, anchors_n: int = 3, reject: set[str] | None = None) -> Path:
    reject = {REJECTED_LANG} if reject is None else reject
    entries = []
    IMPROVE_REQUEST_IDS.clear()
    for title in ANCHOR_TITLES[:anchors_n]:
        slug = title.lower().replace(" ", "-")
        aid = f"en:{slug}"
        for lg in LANGS:
            if lg == "en":
                continue
            doc_id = f"{aid}:{lg}"
            rid = f"improve:en2{lg}:{doc_id}:{IMPROVE_PROMPT_VERSION}"
            IMPROVE_REQUEST_IDS.append(rid)
            target = TEXTS[title][lg]
            if lg in reject:
                payload = {"doc_id": doc_id, "edits": [{
                    "original": "zzzz-not-present-zzzz", "improved": "x", "category": "fluency/grammar",
                    "severity": "minor", "reason": "test rejection",
                }]}
            else:
                original = target[:12]
                payload = {"doc_id": doc_id, "edits": [{
                    "original": original, "improved": original + " ", "category": "fluency/grammar",
                    "severity": "minor", "reason": "test minimal edit",
                }]}
            entries.append({"request_id": rid, "response": payload})
    fixture = tmp_path / "replay.jsonl"
    fixture.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n", encoding="utf-8")
    return fixture


def _build_toy(tmp_path: Path, monkeypatch, *, anchors_n: int = 3, fixture: Path | None = None, no_llm: bool = False,
               build_dir: str = "out", patch: dict | None = None):
    """Exercise legacy format helpers against fake pages and replay, without a production builder."""
    t_start = time.time()
    monkeypatch.setattr(wikipages, "_get_json", _fake_get_json)
    data_dir = tmp_path / "data"
    out = tmp_path / build_dir
    cfg_path = _toy_config(tmp_path, fixture=fixture, anchors_n=anchors_n, patch=patch)
    cfg = triplets.load_triplets_config(cfg_path)
    langs, seed = cfg["languages"], cfg["seed"]
    ckpt_root = data_dir / "cache" / "v4_build"
    key = compute_build_key(cfg, seed, backend="replay", model=cfg["llm"]["model"],
                            reasoning_effort=cfg["llm"]["reasoning_effort"], no_llm=no_llm, code_root=REPO)
    progress = BuildProgress(data_dir / "cache" / "v4_build_progress.jsonl", echo=False)
    acq = wikipages.acquire_wikipedia_pages(cfg, data_dir, quiet=True)
    anchors = acq["anchors"]
    human = triplets.build_human_rows(anchors)
    calls, failures, better = [], [], []
    if no_llm:
        backend = _NoLLMBackend()
    else:
        assert fixture is not None
        backend = ReplayBackend.from_file(fixture, model="replay-test")
        better = triplets.run_triplet_improvements(
            backend, anchors, cfg, max_output_tokens=8000, calls=calls, failures=failures, concurrency=1,
        )
    bases = triplets._eligible_base_rows([*human, *better])
    pools = triplets._triplet_pools(anchors, langs, seed)
    if triplets.is_counts_mode(cfg):
        det, info = triplets.build_counts_negative_rows(anchors, bases, langs, cfg, seed, pools_by_lang=pools)
    elif triplets.is_strength_tiers_mode(cfg):
        det_ckpt = StageCheckpoint(ckpt_root, key, "deterministic", deps_hash=hash_payload(bases), progress=progress)
        progress.emit("deterministic", "stage_start")
        det, info = triplets.build_strength_tier_negative_rows(
            anchors, bases, langs, cfg, seed, pools_by_lang=pools, progress=progress, checkpoint=det_ckpt,
        )
        progress.emit("deterministic", "stage_done")
    else:
        single, info = triplets.build_negative_rows(anchors, bases, langs, cfg, seed, pools_by_lang=pools)
        multi, multi_info = triplets.build_multi_negative_rows(
            anchors, bases, langs, cfg, seed, pools_by_lang=pools, existing_single_rows=single,
        )
        info.update(multi_perturbation=multi_info, multi_pool_sizes=multi_info["pool_sizes"])
        det = [*single, *multi]
    for policy in ("ne_swap_policy", "text_policy"):
        if policy in cfg["multi_perturbation"]:
            info[policy] = cfg["multi_perturbation"][policy]
    llm_ckpt = StageCheckpoint(
        ckpt_root, key, "llm_strength", deps_hash=hash_payload({"base_rows": bases, "deterministic_rows": det}),
        progress=progress,
    )
    progress.emit("llm_strength", "stage_start")
    llm, info["llm_perturbation"] = triplets.build_llm_perturb_rows(
        None if no_llm else backend, anchors, bases, langs, cfg, seed, deterministic_neg_rows=det,
        calls=calls, failures=failures, concurrency=1, no_llm=no_llm, max_output_tokens=1024,
        progress=progress, checkpoint=llm_ckpt,
    )
    progress.emit("llm_strength", "stage_done")
    rtt, info["rtt_perturbation"] = build_rtt_rows(
        anchors, bases, langs, cfg, seed, deterministic_neg_rows=det, llm_neg_rows=llm,
        cache_dir=data_dir / "cache" / "rtt", argos_packages_dir=data_dir / "cache" / "argos" / "packages",
        progress=progress,
    )
    negatives = [*det, *llm, *rtt]
    pairs = triplets.sample_pairs(anchors, langs, cfg["triplets"]["pairs_per_anchor"], seed)
    rows, pairs_meta, skipped = triplets.build_triplets(
        anchors, langs, pairs, {r["record_id"]: r for r in human},
        {r["record_id"]: r for r in better if triplets.is_eligible_better_row(r)}, negatives, cfg, seed,
    )
    rows = triplets.order_triplets_for_output(rows, pairs_meta, cfg)
    sampling = triplets.build_sampling_manifest(anchors, langs, pairs_meta, skipped, rows, cfg, seed)
    progress.emit("sampling", "done")
    triplets._write_triplet_outputs(
        out, out, cfg=cfg, cfg_path=str(cfg_path), anchors=anchors, acq_res=acq,
        human_rows=human, better_rows=better, neg_rows=negatives, rows=[*human, *better, *negatives],
        triplets=rows, sampling_info=sampling, negatives_info=info, calls=calls, failures=failures,
        backend=backend, seed=seed, data_dir=data_dir, no_llm=no_llm, overrides={}, concurrency=1, t_start=t_start,
    )
    progress.emit("build", "done")
    progress.close()
    return out


def _load_validator():
    path = REPO / "scripts" / "validate_triplets.py"
    spec = importlib.util.spec_from_file_location("validate_triplets_mod", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _load_exporter():
    path = REPO / "scripts" / "export_dataset.py"
    spec = importlib.util.spec_from_file_location("export_dataset_mod", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------------------------------------
# Config
# ------------------------------------------------------------------------------------------------


def test_triplets_config_file_and_validation(tmp_path):
    cfg = triplets.load_triplets_config(LEGACY_CONFIGS / "triplets-8lang.json")
    assert cfg["name"] == "triplets-8lang-5docs-v2"
    assert cfg["languages"] == LANGS
    assert cfg["seed"] == 13
    assert cfg["acquisition"]["source"] == "wikipedia_pages"
    assert cfg["acquisition"]["titles"] == ["Marginal cost", "Timothy Snyder", "Mount Everest", "Poetry", "Vaccine"]
    assert len(cfg["acquisition"]["titles"]) == 5
    for t in cfg["acquisition"]["titles"]:
        assert cfg["acquisition"]["topics"].get(t)
    assert cfg["acquisition"]["fetch_missing"] is True
    assert cfg["acquisition"]["fallback_titles"] == ["Coffee", "Marie Curie", "William Shakespeare", "Malaria", "Association football", "World War II"]
    assert cfg["triplets"]["source_roles"] == ["human", "better"]
    assert cfg["triplets"]["positive_tiers"] == ["human", "better"]
    assert cfg["triplets"]["pairs_per_anchor"] == 4
    assert cfg["triplets"]["negatives_per_positive"] == 3
    assert cfg["triplets"]["multi_negatives_per_positive"] == 1
    assert cfg["triplets"]["rtt_negatives_per_positive"] == 1
    assert "untranslated_insert" not in cfg["triplets"]["negative_ops"]
    assert set(cfg["triplets"]["negative_ops"]) <= set(triplets.PERTURBATIONS)
    assert cfg["llm"]["backend"] == "openai"
    assert cfg["llm"]["model"] == "gpt-6-luna"
    assert cfg["llm"]["reasoning_effort"] == "low"
    assert cfg["llm"]["improve_max_output_tokens"] == 8000
    assert cfg["llm"]["max_semantic_retries"] == 2
    assert cfg["output"]["out_dir"] is None
    assert cfg["llm_perturbation"]["enabled"] is True
    assert cfg["llm_perturbation"]["counts"] == {"1": 140, "2": 70}
    assert cfg["llm_perturbation"]["base_tier"] == "better"
    assert cfg["llm_perturbation"]["verify"] is True
    assert len(cfg["llm_perturbation"]["ops"]) == 21
    assert cfg["rtt_perturbation"] == {
        "enabled": True, "base_tier": "better", "provider": "argos",
        "types": {
            "single": {
                "enabled": True, "type": "single_round", "pivots": ["en", "fr"],
                "count": 2, "hops": [1],
            },
            "multi_hop": {
                "enabled": True, "type": "multi_hop",
                "pivots": ["en", "fr", "de", "pt", "es", "zh", "ja", "ru"],
                "count": 3, "hops": {"2": 1, "3": 1, "4": 1},
            },
            "low_resource": {
                "enabled": True, "type": "low_resource",
                "pivots": ["hi", "sw", "bn", "id"], "count": 2, "hops": [1],
            },
        },
        "max_attempts_per_row": 24,
        "min_levenshtein_ratio": 0.01, "max_levenshtein_ratio": 0.35,
        "min_word_length_ratio": 0.6, "max_word_length_ratio": 1.7, "seed": 13,
    }
    # The pre-v2 config is preserved as a legacy (top-level count/pivots) config snapshot.
    cfg_v1 = triplets.load_triplets_config(LEGACY_CONFIGS / "triplets-8lang-5docs-v1.json")
    assert cfg_v1["name"] == "triplets-8lang-5docs-v1"
    assert cfg_v1["rtt_perturbation"] == {
        "enabled": True, "count": 2, "base_tier": "better", "provider": "argos",
        "pivots": ["en", "fr"], "min_levenshtein_ratio": 0.01, "max_levenshtein_ratio": 0.35,
        "min_word_length_ratio": 0.6, "max_word_length_ratio": 1.7, "seed": 13,
    }

    def _bad(**mut):
        base = {
            "name": "bad", "languages": list(LANGS), "seed": 13,
            "acquisition": {"source": "wikipedia_pages", "titles": ["X"], "topics": {}},
            "triplets": {"source_roles": ["human", "better"], "positive_tiers": ["human", "better"],
                         "pairs_per_anchor": 4, "negatives_per_positive": 2,
                         "negative_ops": ["char_typo", "word_drop", "num_swap"]},
            "llm": {"backend": "openai", "model": "gpt-6-luna", "reasoning_effort": "low"},
        }
        for k, v in mut.items():
            parts = k.split(".")
            d = base
            for p in parts[:-1]:
                d = d.setdefault(p, {})
            d[parts[-1]] = v
        p = tmp_path / f"bad-{len(list(tmp_path.glob('bad-*.json')))}.json"
        p.write_text(json.dumps(base), encoding="utf-8")
        return p

    # a valid minimal baseline first
    ok = triplets.load_triplets_config(_bad())
    assert ok["languages"] == LANGS

    with pytest.raises(ValueError, match="include 'en'"):
        triplets.load_triplets_config(_bad(languages=["fr", "de"]))
    with pytest.raises(ValueError, match="unsupported language"):
        triplets.load_triplets_config(_bad(languages=["en", "xx"]))
    with pytest.raises(ValueError, match="untranslated_insert"):
        triplets.load_triplets_config(_bad(**{"triplets.negative_ops": ["char_typo", "untranslated_insert"]}))
    with pytest.raises(ValueError, match="unknown negative_ops"):
        triplets.load_triplets_config(_bad(**{"triplets.negative_ops": ["char_typo", "bogus_op"]}))
    with pytest.raises(ValueError, match="pairs_per_anchor"):
        triplets.load_triplets_config(_bad(**{"triplets.pairs_per_anchor": 57}))
    with pytest.raises(ValueError, match="negatives_per_positive"):
        triplets.load_triplets_config(_bad(**{"triplets.negatives_per_positive": 4}))
    with pytest.raises(ValueError, match="source_roles"):
        triplets.load_triplets_config(_bad(**{"triplets.source_roles": ["anchor"]}))
    with pytest.raises(ValueError, match="positive_tiers"):
        triplets.load_triplets_config(_bad(**{"triplets.positive_tiers": []}))
    with pytest.raises(ValueError, match="openai-batch"):
        triplets.load_triplets_config(_bad(**{"llm.backend": "openai-batch"}))
    with pytest.raises(ValueError, match="acquisition.titles"):
        triplets.load_triplets_config(_bad(**{"acquisition.titles": []}))
    with pytest.raises(ValueError, match="max_semantic_retries"):
        triplets.load_triplets_config(_bad(**{"llm.max_semantic_retries": -1}))
    with pytest.raises(ValueError, match="improve_max_output_tokens"):
        triplets.load_triplets_config(_bad(**{"llm.improve_max_output_tokens": 0}))
    with pytest.raises(ValueError, match="max_words"):
        triplets.load_triplets_config(_bad(**{"acquisition.min_words": 500, "acquisition.max_words": 100}))
    # RTT config + quota validation
    default_rtt = triplets.load_triplets_config(_bad())["rtt_perturbation"]
    assert default_rtt["enabled"] is False and default_rtt["count"] == 0
    assert default_rtt["base_tier"] == "better" and default_rtt["provider"] == "argos"
    assert default_rtt["pivots"] == ["en", "fr"]
    assert triplets.load_triplets_config(_bad())["triplets"]["rtt_negatives_per_positive"] == 0
    rtt_bad = [
        ({"bogus": 1}, "unknown rtt_perturbation config key"),
        ({"enabled": "yes"}, "enabled must be a boolean"),
        ({"count": -1}, "count must be an integer >= 0"),
        ({"count": True}, "count must be an integer >= 0"),
        ({"base_tier": "all"}, "base_tier must be one of"),
        ({"provider": "google"}, "provider must be 'argos'"),
        ({"pivots": []}, "pivots must be a non-empty list"),
        ({"pivots": ["en", "en"]}, "pivots contains duplicates"),
        ({"pivots": ["en", "xx"]}, "unknown rtt_perturbation pivot"),
        ({"min_levenshtein_ratio": -0.1}, "min_levenshtein_ratio must be a number in \\[0, 1\\]"),
        ({"max_levenshtein_ratio": 1.2}, "max_levenshtein_ratio must be a number in \\[0, 1\\]"),
        ({"min_levenshtein_ratio": 0.5, "max_levenshtein_ratio": 0.4}, "min_levenshtein_ratio must be <= max_levenshtein_ratio"),
        ({"min_word_length_ratio": 0}, "min_word_length_ratio must be a positive number"),
        ({"max_word_length_ratio": -1}, "max_word_length_ratio must be a positive number"),
        ({"min_word_length_ratio": 2.0, "max_word_length_ratio": 1.0}, "min_word_length_ratio must be <= max_word_length_ratio"),
        ({"seed": "13"}, "seed must be an integer or null"),
    ]
    for patch, match in rtt_bad:
        with pytest.raises(ValueError, match=match):
            triplets.load_triplets_config(_bad(rtt_perturbation=patch))
    with pytest.raises(ValueError, match="rtt_negatives_per_positive"):
        triplets.load_triplets_config(_bad(**{"triplets.rtt_negatives_per_positive": -1}))
    with pytest.raises(ValueError, match="cannot exceed negatives_per_positive"):
        triplets.load_triplets_config(_bad(**{
            "triplets.negatives_per_positive": 2, "triplets.multi_negatives_per_positive": 2,
            "triplets.rtt_negatives_per_positive": 1,
        }))

    # improve system prompts carry the language names for all 8 languages
    for code, name in (("fr", "French"), ("de", "German"), ("pt", "Portuguese"), ("es", "Spanish"),
                       ("zh", "Chinese"), ("ja", "Japanese"), ("ru", "Russian")):
        assert _lang_name(code) == name
        prompt = build_improve_system_prompt("en", code)
        assert f"English->{name}" in prompt


# ------------------------------------------------------------------------------------------------
# Sampling
# ------------------------------------------------------------------------------------------------


def test_sampling_determinism_roles_and_balance():
    anchors = [{"anchor_id": f"en:a{i}"} for i in range(5)]
    p1 = triplets.sample_pairs(anchors, LANGS, 4, 13)
    p2 = triplets.sample_pairs(anchors, LANGS, 4, 13)
    p3 = triplets.sample_pairs(anchors, LANGS, 4, 14)
    assert p1 == p2
    assert p1 != p3
    assert len(p1) == 20
    keys = [(p["anchor_id"], p["source_lang"], p["target_lang"]) for p in p1]
    assert len(set(keys)) == 20
    for p in p1:
        assert p["source_lang"] != p["target_lang"]
        assert p["source_lang"] in LANGS and p["target_lang"] in LANGS
    for aid in {p["anchor_id"] for p in p1}:
        pairs = [(p["source_lang"], p["target_lang"]) for p in p1 if p["anchor_id"] == aid]
        assert len(pairs) == 4
        assert len(set(s for s, _ in pairs)) == 4  # distinct sources within an anchor
        assert len(set(t for _, t in pairs)) == 4  # distinct targets within an anchor
    src_counts = {lg: sum(1 for p in p1 if p["source_lang"] == lg) for lg in LANGS}
    tgt_counts = {lg: sum(1 for p in p1 if p["target_lang"] == lg) for lg in LANGS}
    assert all(v >= 1 for v in src_counts.values()) and all(v >= 1 for v in tgt_counts.values())
    assert max(src_counts.values()) - min(src_counts.values()) <= 1
    assert max(tgt_counts.values()) - min(tgt_counts.values()) <= 1
    # 2-anchor probe: every language is source and target exactly once
    p2a = triplets.sample_pairs(anchors[:2], LANGS, 4, 13)
    assert sorted(p["source_lang"] for p in p2a) == sorted(LANGS)
    assert sorted(p["target_lang"] for p in p2a) == sorted(LANGS)
    assert triplets.sample_pairs(anchors, LANGS, 56, 13).__len__() == 5 * 56


# ------------------------------------------------------------------------------------------------
# CJK-aware perturbations
# ------------------------------------------------------------------------------------------------


def test_cjk_and_russian_perturbation_support():
    zh = TEXTS["Test Article"]["zh"]
    ja = TEXTS["Test Article"]["ja"]
    ru = TEXTS["Test Article"]["ru"]
    assert word_count(zh) > len(zh.split())
    assert len(split_sentences(zh)) >= 4
    assert len(split_sentences(ja)) >= 4
    # num_swap works on CJK and Russian with exact spans
    for text in (zh, ja, ru):
        res = apply_perturbation(text, "num_swap", random.Random("t"), {})
        assert res is not None, text[:20]
        err = res["error"]
        assert res["text"][err["span_start"]:err["span_end"]] == err["span_text"]
        assert "1998" in err["original_span_text"]
    res = apply_perturbation(zh, "sentence_delete", random.Random("t"), {})
    assert res is not None and res["error"]["removed_text"]
    res = apply_perturbation(zh, "punct_delete", random.Random("t"), {})
    assert res is not None and res["error"]["removed_text"] == "。"
    # Latin-only ops fail gracefully (None) on CJK instead of raising
    assert apply_perturbation(zh, "case_error", random.Random("t"), {}) is None
    assert apply_perturbation(zh, "ne_swap", random.Random("t"), {}) is None
    # Russian supports case_error and Latin-clause truncation with the extended starters
    res_ru = apply_perturbation(ru, "case_error", random.Random("t"), {})
    assert res_ru is not None
    res_tr = apply_perturbation(ru, "sentence_truncate", random.Random("t"), {})
    assert res_tr is not None and res_tr["error"]["removed_text"]


# ------------------------------------------------------------------------------------------------
# Acquisition (mocked HTTP, raw cache, retry)
# ------------------------------------------------------------------------------------------------

def test_mocked_acquisition_cache_reuse_and_rate_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(wikipages, "_get_json", _fake_get_json)
    FAKE_CALLS.clear()
    cfg = triplets.load_triplets_config(_toy_config(tmp_path, anchors_n=2))
    data_dir = tmp_path / "data"
    out = wikipages.acquire_wikipedia_pages(cfg, data_dir, quiet=True)
    assert out["selected_titles"] == ANCHOR_TITLES[:2]
    assert out["substitutions"] == []
    # 2 langlinks + 2 anchors * 8 languages pages
    assert len(FAKE_CALLS) == 2 + 2 * 8
    assert sum(1 for c in FAKE_CALLS if c["params"].get("prop") == "langlinks") == 2
    assert out["stats"]["langlinks_fetched"] == 2 and out["stats"]["pages_fetched"] == 16
    raw_root = data_dir / "raw" / "wikipedia_pages"
    assert raw_root.exists()
    for a in out["anchors"]:
        assert a["anchor_id"].startswith("en:")
        assert set(a["docs"]) == set(LANGS)
        for lg, d in a["docs"].items():
            assert d["doc_id"] == f"{a['anchor_id']}:{lg}"
            assert d["url"].startswith(f"https://{lg}.wikipedia.org/wiki/")
            assert d["revision_id"] is not None and d["timestamp"] == "2026-12-16T12:00:00Z"
            assert d["text"] == TEXTS[a["source_title"]][lg]
            assert d["stats"]["words"] == word_count(d["text"]) and d["stats"]["chars"] == len(d["text"])
            assert d["is_anchor_lang"] is (lg == "en")
            cached = raw_root / lg / wikipages._safe_filename(d["title"])
            assert cached.exists()
            obj = json.loads(cached.read_text(encoding="utf-8"))
            for key in ("retrieved_at", "resolved_title", "url", "revision_id", "revision_timestamp", "extract"):
                assert key in obj
    # rerun: every langlink and page comes from cache -> zero API calls
    calls_before = len(FAKE_CALLS)
    out2 = wikipages.acquire_wikipedia_pages(cfg, data_dir, quiet=True)
    assert len(FAKE_CALLS) == calls_before
    assert out2["stats"]["pages_fetched"] == 0 and out2["stats"]["pages_cache_hits"] == 16
    assert out2["stats"]["langlinks_cache_hits"] == 2
    assert [a["anchor_id"] for a in out2["anchors"]] == [a["anchor_id"] for a in out["anchors"]]
    # refresh forces refetch
    wikipages.acquire_wikipedia_pages(cfg, data_dir, quiet=True, refresh=True)
    assert len(FAKE_CALLS) == calls_before + 2 + 16


def test_acquisition_substitution_and_missing_cache(tmp_path, monkeypatch):
    texts = {k: dict(v) for k, v in TEXTS.items()}
    texts["Test Article"]["ru"] = "Короткая статья."  # below min_words

    def fake(session, url, params, **kwargs):
        FAKE_CALLS.append({"url": url, "params": dict(params)})
        prop = params.get("prop") or ""
        title = params.get("titles")
        if prop == "langlinks":
            return {"query": {"pages": [{"title": title, "pageid": 100, "missing": False,
                                         "langlinks": [{"lang": lg, "title": f"{title} ({lg})"} for lg in LANGS if lg != "en"]}]}}
        lang = url.split("//", 1)[1].split(".", 1)[0]
        base = str(title).rsplit(" (", 1)[0]
        return {"query": {"pages": [{"title": title, "pageid": 200, "missing": False, "extract": texts[base][lang],
                                     "revisions": [{"revid": 7000 + LANGS.index(lang), "timestamp": "2026-12-16T12:00:00Z"}]}]}}

    monkeypatch.setattr(wikipages, "_get_json", fake)
    cfg = triplets.load_triplets_config(_toy_config(tmp_path, titles=["Test Article"], anchors_n=1))
    cfg["acquisition"]["fallback_titles"] = ["Second Article"]
    out = wikipages.acquire_wikipedia_pages(cfg, tmp_path / "data", quiet=True)
    assert out["selected_titles"] == ["Second Article"]
    assert out["substitutions"] == [{"slot": 1, "requested_title": "Test Article", "selected_title": "Second Article", "topic": TOPICS["Second Article"]}]
    assert out["rejected"][0]["title"] == "Test Article"
    assert "too_short" in out["rejected"][0]["reasons"]["ru"]
    assert out["anchors"][0]["anchor_id"] == "en:second-article"

    # fetch_missing=False + empty raw cache fails with a clear error
    cfg2 = triplets.load_triplets_config(_toy_config(tmp_path, titles=["Second Article"], anchors_n=1))
    cfg2["acquisition"]["fetch_missing"] = False
    with pytest.raises(wikipages.WikipediaAcquisitionError, match="not in cache"):
        wikipages.acquire_wikipedia_pages(cfg2, tmp_path / "empty_data", quiet=True)


def test_rate_limit_retry_respects_retry_after_and_backoff(monkeypatch):
    class Resp:
        def __init__(self, status, headers=None, payload=None):
            self.status_code = status
            self.headers = headers or {}
            self._payload = payload or {}

        def json(self):
            return self._payload

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    class Session:
        def __init__(self, seq):
            self.seq = list(seq)

        def get(self, url, params=None, timeout=None):
            return self.seq.pop(0)

    sleeps: list[float] = []
    monkeypatch.setattr(wikipages, "_sleep", lambda s: sleeps.append(float(s)))
    seq = [
        Resp(429, {"Retry-After": "3"}),          # 429 with Retry-After (max(3, backoff 2) = 3)
        Resp(429, {}),                            # 429 without Retry-After (backoff 2 * 2^1 = 4 > 2)
        Resp(503),                                # 5xx retry (backoff 2 * 2^2 = 8)
        Resp(200, {}, {"query": {"pages": [{"title": "x"}]}}),
    ]
    stats: dict[str, int] = {}
    data = wikipages._get_json(Session(seq), "https://en.wikipedia.org/w/api.php", {"titles": "x"}, limiter=None,
                               retries=4, backoff_base=2.0, stats=stats)
    assert data["query"]["pages"][0]["title"] == "x"
    assert sleeps == [3.0, 4.0, 8.0]
    assert stats["rate_limit_429"] == 2 and stats["http_errors"] == 1 and stats["http_requests"] == 4
    # exhausted retries raise a clear acquisition error
    sleeps.clear()
    with pytest.raises(wikipages.WikipediaAcquisitionError, match="failed after 2"):
        wikipages._get_json(Session([Resp(429, {"Retry-After": "1"}), Resp(429, {"Retry-After": "1"})]),
                            "https://en.wikipedia.org/w/api.php", {"titles": "x"}, limiter=None, retries=2, backoff_base=2.0)
    assert sleeps == [2.0]


# ------------------------------------------------------------------------------------------------
# End-to-end replay build + validator positive
# ------------------------------------------------------------------------------------------------

def test_triplets_build_e2e_replay_and_validator(tmp_path, monkeypatch):
    fixture = _write_replay_fixture(tmp_path, anchors_n=3)
    assert len(IMPROVE_REQUEST_IDS) == 21
    out = _build_toy(tmp_path, monkeypatch, anchors_n=3, fixture=fixture)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset_type"] == "triplets"
    assert manifest["languages"] == LANGS
    assert manifest["anchor_lang"] == "en" and manifest["source_lang"] == "en"
    assert manifest["config"]["backend"] == "replay" and manifest["config"]["no_llm"] is False
    assert manifest["llm"]["batch"] is False and manifest["llm"]["batch_ids"] == []
    assert manifest["prompt_versions"]["improve"] == IMPROVE_PROMPT_VERSION
    assert manifest["prompt_versions"]["judge"] is None

    docs = _jsonl(out / "documents.jsonl")
    anchors = _jsonl(out / "anchors.jsonl")
    rows = _jsonl(out / "candidates.jsonl")
    trips = _jsonl(out / "triplets.jsonl")
    assert len(anchors) == 3 and len(docs) == 3 * 8 == 24
    assert {a["anchor_id"] for a in anchors} == {"en:test-article", "en:second-article", "en:third-article"}
    anchor_title = {"en:test-article": "Test Article", "en:second-article": "Second Article", "en:third-article": "Third Article"}
    for d in docs:
        assert d["topic"] and d["title"] and d["url"] and d["revision_id"] and d["timestamp"]
        assert d["text"] == TEXTS[anchor_title[d["anchor_id"]]][d["lang"]]

    # better: only non-en, ja rejected and omitted
    better = [r for r in rows if r["candidate_kind"] == "better"]
    assert len(better) == 18
    assert all(r["lang"] != "en" for r in better)
    assert all(r["lang"] != REJECTED_LANG for r in better)
    assert sorted({r["lang"] for r in better}) == sorted(lg for lg in LANGS if lg not in ("en", REJECTED_LANG))
    assert manifest["better"]["expected"] == 21 and manifest["better"]["accepted"] == 18
    assert manifest["better"]["rejected"] == 3 and manifest["better"]["rejected_by_lang"] == {"ja": 3}
    failures = _jsonl(out / "failures.jsonl")
    assert len(failures) == 3 and all(f["lang"] == "ja" and f["status"] == "rejected" for f in failures)
    # no better for en anywhere
    assert not any(r["candidate_kind"] == "better" and r["lang"] == "en" for r in rows)
    assert not any(r["record_id"].startswith("en:") and ":en:better" in r["record_id"] for r in rows)
    # human rows: 24; anchor en rows are anchor_reference / role anchor
    human = [r for r in rows if r["candidate_kind"] == "human"]
    assert len(human) == 24
    for r in human:
        if r["lang"] == "en":
            assert r["role"] == "anchor" and r["annotations"]["label_status"] == "anchor_reference"
        else:
            assert r["role"] == "human" and r["annotations"]["label_status"] == "clean_seed_assumed"
        # positives carry NO constructed gold MQM annotations/scores
        assert r["annotations"]["errors"] == [] and r["annotations"]["scores"] is None
        assert "NO constructed gold MQM score" in r["annotations"]["note"]
    for r in better:
        assert r["annotations"]["label_status"] == "agent_claimed_improvement"
        assert r["annotations"]["errors"] == [] and r["annotations"]["scores"] is None
        assert "NO constructed gold MQM score" in r["annotations"]["note"]
        assert r["provenance"]["request_id"] in IMPROVE_REQUEST_IDS
        assert r["provenance"]["prompt_version"] == IMPROVE_PROMPT_VERSION
        assert r["validation"]["reconstructs_improved_text"] is True and not r["validation"]["problems"]
        assert r["candidate_text"] == r["default_text"].replace(r["default_text"][:12], r["default_text"][:12] + " ", 1)
        assert r["improve_source"]["lang"] == "en"
    # negatives: every base (24 human + 18 better) has >= 2 valid negatives; CJK/Russian draw on fewer ops
    pert = [r for r in rows if r["candidate_kind"] == "perturbed"]
    assert pert and all(r["annotations"]["label_status"] == "gold_by_construction" for r in pert)
    assert all(r["annotations"]["errors"] and isinstance(r["annotations"]["scores"], dict) for r in pert)
    assert all("penalty_total" in r["annotations"]["scores"] for r in pert)
    assert all(r["base_tier"] in ("human", "better") for r in pert)
    assert all(r["perturbation"] != "untranslated_insert" for r in pert)
    # gold MQM annotations/scores live on perturbed negatives only; never a gold_positive field
    assert all("gold_positive" not in r for r in rows)
    assert not any("gold_positive" in json.dumps(r, ensure_ascii=False) for r in rows)
    for lg in LANGS:
        for tier in ("human", "better"):
            if tier not in manifest["negatives"]["pool_sizes"][lg]:
                # better pool is absent for en (never improved) and for ja (all BETTER responses rejected)
                assert tier == "better" and lg in ("en", REJECTED_LANG)
                continue
            ps = manifest["negatives"]["pool_sizes"][lg][tier]
            assert ps["min"] >= 2, (lg, tier, ps)
            assert ps["base_rows"] == 3
    assert not any(r["lang"] == "en" and r["base_tier"] == "better" for r in pert)
    # CJK skips: ne_swap/case_error unavailable for zh/ja
    zh_neg_ops = {r["perturbation"] for r in pert if r["lang"] == "zh" and r["base_tier"] == "human"}
    assert "ne_swap" not in zh_neg_ops and "case_error" not in zh_neg_ops
    assert {"num_swap", "sentence_delete", "sentence_duplicate"} <= zh_neg_ops
    ja_human_ops = manifest["negatives"]["by_lang"]["ja"]["human"]
    assert ja_human_ops["case_error"]["skipped_unavailable"] == 3
    assert ja_human_ops["case_error"]["applied"] == 0
    ru_ops = {r["perturbation"] for r in pert if r["lang"] == "ru" and r["base_tier"] == "human"}
    assert {"case_error", "ne_swap", "sentence_truncate"} <= ru_ops

    # triplets: 78 for 3 anchors x 4 pairs with ja better missing
    assert len(trips) == 78
    assert manifest["sampling"]["n_pairs_sampled"] == 12
    assert manifest["counts"]["by_source_role"] == {"anchor": 4, "human": 38, "better": 36}
    assert manifest["counts"]["by_positive_tier"] == {"human": 44, "better": 34}
    assert manifest["sampling"]["source_pair_counts"] == {"en": 1, "fr": 2, "de": 2, "pt": 2, "es": 1, "zh": 1, "ja": 1, "ru": 2}
    assert manifest["sampling"]["target_pair_counts"] == {"en": 2, "fr": 2, "de": 1, "pt": 2, "es": 2, "zh": 1, "ja": 1, "ru": 1}
    row_by_id = {r["record_id"]: r for r in rows}
    for t in trips:
        assert t["source_lang"] != t["target_lang"]
        if t["source_lang"] == "en":
            assert t["source_role"] == "anchor"
            assert row_by_id[t["source_record_id"]]["role"] == "anchor"
        if t["target_lang"] == "en":
            assert t["positive_tier"] == "human"
            assert row_by_id[t["positive_record_id"]]["candidate_kind"] == "human"
        if t["positive_tier"] == "better":
            assert t["target_lang"] != "en"
            assert row_by_id[t["positive_record_id"]]["candidate_kind"] == "better"
        if t["source_role"] == "better":
            assert t["source_lang"] != "en"
            assert row_by_id[t["source_record_id"]]["candidate_kind"] == "better"
        neg_row = row_by_id[t["negative_record_id"]]
        assert neg_row["base_tier"] == t["positive_tier"]
        assert neg_row["perturbation"] == t["negative_op"]
        assert t["source_text"] == row_by_id[t["source_record_id"]]["candidate_text"]
        assert t["positive_text"] == row_by_id[t["positive_record_id"]]["candidate_text"]
        assert t["negative_text"] == neg_row["candidate_text"]
        assert t["gold_negative"]["errors"] == neg_row["annotations"]["errors"]
        assert t["gold_negative"]["scores"] == neg_row["annotations"]["scores"]
        assert t["gold_negative"]["penalty_total"] == neg_row["annotations"]["scores"]["penalty_total"]
        assert "gold_positive" not in t and "gold_positive" not in json.dumps(t, ensure_ascii=False)
        assert t["source_url"].startswith(f"https://{t['source_lang']}.wikipedia.org/")
        assert t["target_url"].startswith(f"https://{t['target_lang']}.wikipedia.org/")
        assert t["source_revision_id"] and t["target_revision_id"]
    # a non-English source used as `better`, an English source with a `better` positive, and better->en exist
    assert any(t["source_role"] == "better" and t["positive_tier"] == "human" for t in trips)
    assert any(t["source_role"] == "anchor" and t["positive_tier"] == "better" for t in trips)
    assert any(t["target_lang"] == "en" and t["source_lang"] != "en" for t in trips)
    # ja never appears with better role/tier
    assert not any(t["source_role"] == "better" and t["source_lang"] == "ja" for t in trips)
    assert not any(t["positive_tier"] == "better" and t["target_lang"] == "ja" for t in trips)
    # ja has no better row: ja as source only human role; ja as target only human positive tier
    # (pt->ja still allows source_role 'better' because pt has a better row)
    ja_as_source = [t for t in trips if t["source_lang"] == "ja"]
    ja_as_target = [t for t in trips if t["target_lang"] == "ja"]
    assert ja_as_source and all(t["source_role"] == "human" and t["positive_tier"] == "human" for t in ja_as_source)
    assert ja_as_target and all(t["positive_tier"] == "human" for t in ja_as_target)
    assert any(t["source_role"] == "better" for t in ja_as_target)  # pt better source -> ja human target
    # usage: 21 improve calls (18 accepted, 3 rejected)
    usage = json.loads((out / "usage.json").read_text(encoding="utf-8"))
    assert usage["summary"]["requests"] == 21 and usage["summary"]["accepted"] == 18 and usage["summary"]["rejected"] == 3
    assert usage["summary"]["batch_requests"] == 0 and usage["summary"]["cost_complete"] is True
    assert manifest["llm"]["requests"] == 21 and manifest["llm"]["accepted"] == 18 and manifest["llm"]["rejected"] == 3
    assert manifest["llm"]["cost_usd"] == usage["summary"]["cost_usd"] == 0.0
    # files hashed
    for fname in ("documents.jsonl", "anchors.jsonl", "candidates.jsonl", "triplets.jsonl"):
        info = manifest["files"][fname]
        assert info["rows"] == len(_jsonl(out / fname)) and info["bytes"] == (out / fname).stat().st_size
        assert len(info["sha256"]) == 64
    # reader/report exist and mention key facts
    html_text = (out / "reader.html").read_text(encoding="utf-8")
    assert "triplets-toy" in html_text and "anchor" in html_text and "better" in html_text
    assert "no constructed gold MQM score" in html_text and "Gold MQM annotations/scores exist only on negatives" in html_text
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    assert "Wikipedia article revisions" in report and ("No BETTER" in report or "no BETTER" in report)
    assert "Gold MQM annotations/scores exist ONLY on perturbed negatives" in report
    assert "gold_positive" in report  # states there is no gold_positive field
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert "NO constructed gold MQM score" in manifest["label_trust"]["clean_seed_assumed"]
    assert "NO constructed gold MQM score" in manifest["label_trust"]["agent_claimed_improvement"]
    assert "no constructed gold MQM score" in manifest["label_trust"]["anchor_reference"]
    assert "negatives only" in manifest["label_trust"]["gold_by_construction"]

    validator = _load_validator()
    assert validator.validate(out) == []


# ------------------------------------------------------------------------------------------------
# --no-llm
# ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("config_args", [[], ["--config", "unused.json"]])
def test_legacy_triplet_training_cli_is_retired(tmp_path, capsys, config_args):
    out = tmp_path / "out"
    assert cli.main(["build-triplets", *config_args, "--out-dir", str(out)]) == 2
    error = capsys.readouterr().err
    assert "linked articles are not parallel training inputs" in error
    assert "tests/fixtures/legacy_configs/triplets-cx-2000.json" in error
    assert not out.exists()


@pytest.mark.parametrize("source", ["wikipedia_pages", "wikimedia_cx"])
def test_legacy_triplet_training_python_api_is_retired(tmp_path, monkeypatch, source):
    config = _toy_config(tmp_path, patch={"acquisition": {"source": source}})
    out = tmp_path / "out"
    monkeypatch.setattr(wikipages, "acquire_wikipedia_pages", lambda *a, **kw: pytest.fail("linked-page acquisition"))
    with pytest.raises(ValueError, match="main.py"):
        triplets.build_triplets_dataset(config, overrides={"out_dir": str(out), "fetch_missing": True})
    assert not out.exists()


def test_triplets_no_llm(tmp_path, monkeypatch):
    out = _build_toy(tmp_path, monkeypatch, anchors_n=2, no_llm=True)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"]["no_llm"] is True and manifest["config"]["backend"] == "none"
    assert manifest["better"]["accepted"] == 0 and manifest["better"]["expected"] == 14
    rows = _jsonl(out / "candidates.jsonl")
    trips = _jsonl(out / "triplets.jsonl")
    assert not any(r["candidate_kind"] == "better" for r in rows)
    assert not any(r["base_tier"] == "better" for r in rows if r["candidate_kind"] == "perturbed")
    assert all(t["positive_tier"] == "human" and t["source_role"] in ("anchor", "human") for t in trips)
    # 2 anchors: 8 pairs, all with human source role (or anchor for en) and human positive tier only
    expected = 0
    for p in manifest["sampling"]["pairs"]:
        roles = 1 if p["source_lang"] == "en" else 1  # only human available
        expected += roles * 1 * 2
    assert len(trips) == expected == 16
    usage = json.loads((out / "usage.json").read_text(encoding="utf-8"))
    assert usage["summary"]["requests"] == 0 and usage["calls"] == [] and usage["failures"] == []
    assert (out / "failures.jsonl").read_text(encoding="utf-8") == ""
    validator = _load_validator()
    assert validator.validate(out) == []


# ------------------------------------------------------------------------------------------------
# Validator negative cases
# ------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def valid_toy_dataset(tmp_path_factory):
    """Build one valid replay dataset (with fake acquisition) shared by tamper tests."""
    base = tmp_path_factory.mktemp("triplets_valid_base")
    fixture = _write_replay_fixture(base, anchors_n=2)
    with pytest.MonkeyPatch.context() as monkeypatch:
        return _build_toy(base, monkeypatch, fixture=fixture, anchors_n=2)


def _copy_dataset(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


def test_validator_positive_on_valid_replay_dataset(valid_toy_dataset):
    validator = _load_validator()
    assert validator.validate(valid_toy_dataset) == []
    # delegation from validate_dataset.py works for triplets datasets
    code = (
        "import sys; sys.path.insert(0, r'" + str(REPO / "scripts") + "'); "
        "import validate_dataset as vd; errs = vd.validate(__import__('pathlib').Path(r'" + str(valid_toy_dataset) + "')); "
        "print('OK' if not errs else errs[:3])"
    )
    import subprocess

    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "OK"


def test_validator_negative_cases(valid_toy_dataset, tmp_path, monkeypatch):
    validator = _load_validator()

    # 1. bad reference + tampered text in a triplet
    d = _copy_dataset(valid_toy_dataset, tmp_path / "bad_ref")
    trips = _jsonl(d / "triplets.jsonl")
    trips[0]["source_record_id"] = "en:nope:fr:human"
    trips[1]["positive_text"] = trips[1]["positive_text"] + " TAMPER"
    _write_jsonl(d / "triplets.jsonl", trips)
    errs = validator.validate(d)
    assert any("source_record_id 'en:nope:fr:human' not found" in e for e in errs)
    assert any("positive_text does not match" in e for e in errs)
    assert any("sha256 mismatch for triplets.jsonl" in e for e in errs)

    # 2. better row for English must be rejected
    d = _copy_dataset(valid_toy_dataset, tmp_path / "en_better")
    rows = _jsonl(d / "candidates.jsonl")
    tmpl = next(r for r in rows if r["candidate_kind"] == "better")
    aid = tmpl["anchor_id"]
    fake = dict(tmpl)
    doc = next(x for x in _jsonl(d / "documents.jsonl") if x["doc_id"] == f"{aid}:en")
    fake.update({"record_id": f"{aid}:en:better", "anchor_id": aid, "lang": "en", "doc_id": f"{aid}:en",
                 "title": doc["title"], "url": doc["url"], "revision_id": doc["revision_id"], "timestamp": doc["timestamp"],
                 "default_text": doc["text"], "base_text": doc["text"], "candidate_text": doc["text"]})
    rows.append(fake)
    _write_jsonl(d / "candidates.jsonl", rows)
    errs = validator.validate(d)
    assert any("BETTER row must NOT exist for English" in e for e in errs)

    # 3. s == t triplet
    d = _copy_dataset(valid_toy_dataset, tmp_path / "s_eq_t")
    trips = _jsonl(d / "triplets.jsonl")
    trips[0]["target_lang"] = trips[0]["source_lang"]
    _write_jsonl(d / "triplets.jsonl", trips)
    errs = validator.validate(d)
    assert any("source_lang == target_lang" in e for e in errs)

    # 4. wrong base_tier on a negative row referenced by a human-positive triplet
    d = _copy_dataset(valid_toy_dataset, tmp_path / "bad_tier")
    rows = _jsonl(d / "candidates.jsonl")
    trips = _jsonl(d / "triplets.jsonl")
    ref_neg = next(t["negative_record_id"] for t in trips if t["positive_tier"] == "human")
    neg = next(r for r in rows if r["record_id"] == ref_neg)
    assert neg["base_tier"] == "human"
    neg["base_tier"] = "better"
    _write_jsonl(d / "candidates.jsonl", rows)
    errs = validator.validate(d)
    assert any("negative base_tier 'better' != positive_tier 'human'" in e for e in errs)
    assert any("base row" in e and "does not match base_tier" in e for e in errs)

    # 5. tampered hash only (whitespace appended to a jsonl file)
    d = _copy_dataset(valid_toy_dataset, tmp_path / "tampered_hash")
    with (d / "anchors.jsonl").open("a", encoding="utf-8") as fh:
        fh.write("\n")
    errs = validator.validate(d)
    assert any("sha256 mismatch for anchors.jsonl" in e for e in errs)
    assert any("manifest rows mismatch for anchors.jsonl" in e or "manifest bytes mismatch for anchors.jsonl" in e for e in errs)

    # 6. tampered gold negative scores
    d = _copy_dataset(valid_toy_dataset, tmp_path / "bad_gold")
    trips = _jsonl(d / "triplets.jsonl")
    trips[0]["gold_negative"]["scores"]["penalty_total"] = 999.0
    trips[0]["gold_negative"]["penalty_total"] = 777.0
    _write_jsonl(d / "triplets.jsonl", trips)
    errs = validator.validate(d)
    assert any("gold_negative.scores != negative row annotations.scores" in e for e in errs)
    assert any("gold_negative.penalty_total mismatch" in e for e in errs)

    # 7. tampered negative span / scores in candidates
    d = _copy_dataset(valid_toy_dataset, tmp_path / "bad_neg")
    rows = _jsonl(d / "candidates.jsonl")
    neg = next(r for r in rows if r["candidate_kind"] == "perturbed" and r["annotations"]["errors"][0]["span_text"])
    e0 = neg["annotations"]["errors"][0]
    e0["span_end"] = e0["span_start"]  # breaks span text match
    _write_jsonl(d / "candidates.jsonl", rows)
    errs = validator.validate(d)
    assert any("span text mismatch" in e for e in errs)

    # 8. missing human row
    d = _copy_dataset(valid_toy_dataset, tmp_path / "missing_human")
    rows = _jsonl(d / "candidates.jsonl")
    victim = next(x["record_id"] for x in rows if x["candidate_kind"] == "human" and x["lang"] == "fr")
    rows = [r for r in rows if r["record_id"] != victim]
    _write_jsonl(d / "candidates.jsonl", rows)
    errs = validator.validate(d)
    assert any("missing human candidate row" in e for e in errs)

    # 9. secret leak scan (dummy key in env + written into REPORT.md)
    d = _copy_dataset(valid_toy_dataset, tmp_path / "leak")
    dummy = "sk-test-DUMMY-key-not-real-1234567890"
    monkeypatch.setenv("OPENAI_API_KEY", dummy)
    with (d / "REPORT.md").open("a", encoding="utf-8") as fh:
        fh.write(f"\nleaked: {dummy}\n")
    errs = validator.validate(d)
    assert any("API key value found in output file REPORT.md" in e for e in errs)

    # 10. unsampled pair triplet / wrong sampling count
    d = _copy_dataset(valid_toy_dataset, tmp_path / "bad_sampling")
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    manifest["sampling"]["n_pairs_sampled"] = 999
    (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    errs = validator.validate(d)
    assert any("sampling.n_pairs_sampled" in e for e in errs)

    # 11. positive human row carrying a constructed gold/zero score must be rejected
    d = _copy_dataset(valid_toy_dataset, tmp_path / "human_scores")
    rows = _jsonl(d / "candidates.jsonl")
    hrow = next(r for r in rows if r["candidate_kind"] == "human" and r["lang"] == "fr")
    hrow["annotations"]["scores"] = {"error_count": 0, "penalty_total": 0.0, "words": 3}
    hrow["annotations"]["errors"] = [{"type": "accuracy/omission", "severity": "minor", "weight": 1.0,
                                      "span_start": 0, "span_end": 0, "span_text": "", "note": "x"}]
    _write_jsonl(d / "candidates.jsonl", rows)
    errs = validator.validate(d)
    assert any("human row must have annotations.scores == None (positives have no gold MQM score)" in e for e in errs)
    assert any("human row must have annotations.errors == []" in e for e in errs)

    # 12. positive better row carrying a constructed gold/zero score must be rejected
    d = _copy_dataset(valid_toy_dataset, tmp_path / "better_scores")
    rows = _jsonl(d / "candidates.jsonl")
    brow = next(r for r in rows if r["candidate_kind"] == "better")
    brow["annotations"]["scores"] = {"error_count": 0, "penalty_total": 0.0, "words": 3}
    _write_jsonl(d / "candidates.jsonl", rows)
    errs = validator.validate(d)
    assert any("better row must have annotations.scores == None (positives have no gold MQM score)" in e for e in errs)

    # 13. forbidden gold_positive field on a triplet (and nested) must be rejected
    d = _copy_dataset(valid_toy_dataset, tmp_path / "gold_positive")
    trips = _jsonl(d / "triplets.jsonl")
    trips[0]["gold_positive"] = {"penalty_total": 0.0, "error_count": 0, "errors": [], "scores": {"penalty_total": 0.0}}
    _write_jsonl(d / "triplets.jsonl", trips)
    errs = validator.validate(d)
    assert any("forbidden field 'gold_positive' present" in e for e in errs)
    assert any("triplet must not contain gold_positive" in e for e in errs)
    # nested gold_positive (e.g. under manifest or candidates) is caught too
    d = _copy_dataset(valid_toy_dataset, tmp_path / "gold_positive_nested")
    rows = _jsonl(d / "candidates.jsonl")
    next(r for r in rows if r["candidate_kind"] == "human")["annotations"]["gold_positive"] = {"scores": None}
    _write_jsonl(d / "candidates.jsonl", rows)
    errs = validator.validate(d)
    assert any("candidates.jsonl: forbidden field 'gold_positive' present" in e for e in errs)

    # 14. triplet missing gold_negative must be rejected
    d = _copy_dataset(valid_toy_dataset, tmp_path / "missing_gold_negative")
    trips = _jsonl(d / "triplets.jsonl")
    del trips[0]["gold_negative"]
    _write_jsonl(d / "triplets.jsonl", trips)
    errs = validator.validate(d)
    assert any("triplet missing gold_negative" in e for e in errs)


# ------------------------------------------------------------------------------------------------
# Export
# ------------------------------------------------------------------------------------------------

def test_export_triplets_dataset_deterministic_and_verified(valid_toy_dataset, tmp_path):
    exporter = _load_exporter()
    out_dir = tmp_path / "exports"
    zip_path, sha = exporter.export_zip(valid_toy_dataset, out_dir=out_dir)
    assert zip_path.name == "out.zip" or zip_path.name == f"{valid_toy_dataset.name}.zip"
    assert len(sha) == 64
    sidecar = zip_path.with_name(zip_path.name + ".sha256")
    assert sidecar.read_text(encoding="ascii") == f"{sha}  {zip_path.name}\n"
    assert exporter.verify_zip(valid_toy_dataset, zip_path) == []
    # deterministic: exporting again yields identical bytes/sha
    zip_path2, sha2 = exporter.export_zip(valid_toy_dataset, out_dir=out_dir, name="again")
    assert sha2 == sha and zip_path2.read_bytes() == zip_path.read_bytes()
    assert exporter.verify_zip(valid_toy_dataset, zip_path2) == []
    # nested dataset files (e.g. subsets/*.jsonl) are included and verified; tamper/missing/extra detected
    import zipfile
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        assert {"subsets/positive.jsonl", "subsets/better.jsonl", "subsets/negative_rule_based.jsonl",
                "subsets/document_groups.jsonl"} <= names
        assert all((valid_toy_dataset / rel).read_bytes() == zf.read(rel)
                   for rel in names if rel.startswith("subsets/"))
    (valid_toy_dataset / "subsets" / "positive.jsonl").write_text("{}\n", encoding="utf-8")
    assert any("subsets/positive.jsonl" in p for p in exporter.verify_zip(valid_toy_dataset, zip_path))
    (valid_toy_dataset / "subsets" / "extra.jsonl").write_text("{}\n", encoding="utf-8")
    assert any("extra.jsonl" in p for p in exporter.verify_zip(valid_toy_dataset, zip_path))


# ------------------------------------------------------------------------------------------------
# Multi-error negatives + evaluation sampling config
# ------------------------------------------------------------------------------------------------


def test_triplets_multi_and_evaluation_config_validation(tmp_path):
    cfg = triplets.load_triplets_config(LEGACY_CONFIGS / "triplets-8lang.json")
    mp = cfg["multi_perturbation"]
    assert mp["enabled"] is True
    assert mp["counts"] == {"1": "all", "2": 1000, "3": 500, "4": 250}
    assert "count" not in mp and "min_errors" not in mp and "max_errors" not in mp
    assert mp["seed"] == 13
    assert len(mp["ops"]) == 14 and "punct_add" in mp["ops"] and "untranslated_insert" not in mp["ops"]
    assert cfg["triplets"]["negative_ops"] == mp["ops"]  # unified ops in counts mode
    assert cfg["triplets"]["multi_negatives_per_positive"] == 1
    ev = cfg["evaluation"]
    assert ev["sample_triplets"] == 60 and ev["sample_direct_pairs"] == 20 and ev["sample_seed"] == 13
    assert ev["stratify_by"] == ["source_role", "positive_tier", "negative_complexity", "target_lang"]

    def _bad(**mut):
        base = {
            "name": "bad", "languages": list(LANGS), "seed": 13,
            "acquisition": {"source": "wikipedia_pages", "titles": ["X"], "topics": {}},
            "triplets": {"source_roles": ["human", "better"], "positive_tiers": ["human", "better"],
                         "pairs_per_anchor": 4, "negatives_per_positive": 2,
                         "negative_ops": ["char_typo", "word_drop", "num_swap"]},
            "llm": {"backend": "openai", "model": "gpt-6-luna", "reasoning_effort": "low"},
        }
        for k, v in mut.items():
            parts = k.split(".")
            d = base
            for part in parts[:-1]:
                d = d.setdefault(part, {})
            d[parts[-1]] = v
        p = tmp_path / f"bad-ev-{len(list(tmp_path.glob('bad-ev-*.json')))}.json"
        p.write_text(json.dumps(base), encoding="utf-8")
        return p

    # backward-compatible legacy defaults when new blocks are omitted (no counts key)
    default_cfg = triplets.load_triplets_config(_bad())
    dmp = default_cfg["multi_perturbation"]
    assert dmp["enabled"] is False and dmp["count"] == 0 and dmp["min_errors"] == 2 and dmp["max_errors"] == 3
    assert dmp["seed"] == 13 and set(dmp["ops"]) == set(triplets.DEFAULT_NEGATIVE_OPS)
    assert "counts" not in dmp
    assert default_cfg["triplets"]["multi_negatives_per_positive"] == 0
    dev = default_cfg["evaluation"]
    assert dev["sample_triplets"] is None and dev["sample_direct_pairs"] is None
    assert dev["sample_seed"] == 13 and "negative_complexity" in dev["stratify_by"]
    # <=0 sample sizes normalize to None (evaluate all)
    ev0 = triplets.load_triplets_config(_bad(evaluation={"sample_triplets": 0, "sample_direct_pairs": -3}))
    assert ev0["evaluation"]["sample_triplets"] is None and ev0["evaluation"]["sample_direct_pairs"] is None

    # minimal valid legacy enabled multi config (count/min/max) still works
    ok_multi = triplets.load_triplets_config(_bad(**{
        "multi_perturbation": {"enabled": True, "count": 5, "min_errors": 2, "max_errors": 3,
                               "ops": ["char_typo", "word_drop", "punct_add"], "seed": 99},
        "triplets.multi_negatives_per_positive": 1,
    }))
    assert ok_multi["multi_perturbation"]["enabled"] is True and ok_multi["triplets"]["multi_negatives_per_positive"] == 1
    assert ok_multi["multi_perturbation"]["count"] == 5 and ok_multi["multi_perturbation"]["min_errors"] == 2

    # minimal valid counts config; triplets.negative_ops auto-unifies when omitted from raw
    counts_ops = ["char_typo", "word_drop", "punct_add"]
    cfg_path = tmp_path / "counts-raw.json"
    raw_counts = {
        "name": "counts", "languages": list(LANGS), "seed": 13,
        "acquisition": {"source": "wikipedia_pages", "titles": ["X"], "topics": {}},
        "triplets": {"source_roles": ["human", "better"], "positive_tiers": ["human", "better"],
                     "pairs_per_anchor": 4, "negatives_per_positive": 2, "multi_negatives_per_positive": 1},
        "multi_perturbation": {"enabled": True, "counts": {"1": "all", "2": 0, "3": 12}, "ops": counts_ops, "seed": 7},
        "llm": {"backend": "openai", "model": "gpt-6-luna", "reasoning_effort": "low"},
    }
    cfg_path.write_text(json.dumps(raw_counts), encoding="utf-8")
    ok_counts = triplets.load_triplets_config(cfg_path)
    assert ok_counts["multi_perturbation"] == {
        "enabled": True, "counts": {"1": "all", "2": 0, "3": 12}, "ops": counts_ops, "seed": 7,
    }
    assert ok_counts["triplets"]["negative_ops"] == counts_ops
    assert triplets.is_counts_mode(ok_counts) is True

    # duplicate JSON keys are rejected (json.loads object_pairs_hook)
    dup_path = tmp_path / "dup-counts.json"
    dup_path.write_text(
        '{"name":"dup","languages":[' + ",".join(f'"{x}"' for x in LANGS) + '],"seed":13,'
        '"acquisition":{"source":"wikipedia_pages","titles":["X"],"topics":{}},'
        '"triplets":{"source_roles":["human"],"positive_tiers":["human"],"pairs_per_anchor":4,'
        '"negatives_per_positive":2,"negative_ops":["char_typo","word_drop"]},'
        '"multi_perturbation":{"enabled":true,"counts":{"2":1,"2":2},"ops":["char_typo","word_drop"],"seed":13},'
        '"llm":{"backend":"openai","model":"gpt-6-luna","reasoning_effort":"low"}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate JSON key"):
        triplets.load_triplets_config(dup_path)

    bad_cases = [
        ({"multi_perturbation": []}, "multi_perturbation must be a JSON object"),
        ({"multi_perturbation": {"enabled": "yes"}}, "multi_perturbation.enabled must be a boolean"),
        ({"multi_perturbation": {"count": -1}}, "multi_perturbation.count"),
        ({"multi_perturbation": {"min_errors": 1}}, "min_errors must be an integer >= 2"),
        ({"multi_perturbation": {"min_errors": 4, "max_errors": 3}}, "max_errors"),
        ({"multi_perturbation": {"ops": ["char_typo", "char_typo", "word_drop"]}}, "duplicates"),
        ({"multi_perturbation": {"ops": ["char_typo", "bogus"]}}, "unknown multi_perturbation.ops"),
        ({"multi_perturbation": {"ops": ["char_typo", "untranslated_insert", "word_drop"]}}, "untranslated_insert"),
        ({"multi_perturbation": {"ops": ["char_typo", "word_drop"]}}, "fewer than max_errors"),
        ({"multi_perturbation": {"seed": "x"}}, "multi_perturbation.seed"),
        ({"triplets.multi_negatives_per_positive": -1}, "multi_negatives_per_positive"),
        ({"triplets.multi_negatives_per_positive": 3}, "cannot exceed negatives_per_positive"),
        ({"evaluation": []}, "evaluation must be a JSON object"),
        ({"evaluation": {"sample_triplets": "5"}}, "sample_triplets must be null or an integer"),
        ({"evaluation": {"sample_triplets": True}}, "sample_triplets must be null or an integer"),
        ({"evaluation": {"sample_seed": "x"}}, "sample_seed must be an integer"),
        ({"evaluation": {"stratify_by": "source_role"}}, "stratify_by must be a list"),
        ({"evaluation": {"stratify_by": ["source_role", "source_role"]}}, "stratify_by contains duplicates"),
        ({"evaluation": {"stratify_by": ["bogus"]}}, "stratify_by unknown key"),
        ({"evaluation": {"bogus": 1}}, "unknown evaluation config key"),
    ]
    for mut, pat in bad_cases:
        with pytest.raises(ValueError, match=pat):
            triplets.load_triplets_config(_bad(**mut))

    # counts-specific validation errors
    def _bad_counts(counts=None, ops=None, **extra):
        raw = {
            "name": "badc", "languages": list(LANGS), "seed": 13,
            "acquisition": {"source": "wikipedia_pages", "titles": ["X"], "topics": {}},
            "triplets": {"source_roles": ["human", "better"], "positive_tiers": ["human", "better"],
                         "pairs_per_anchor": 4, "negatives_per_positive": 2,
                         "negative_ops": list(ops) if ops is not None else list(counts_ops)},
            "multi_perturbation": {"enabled": True, "counts": counts, "ops": list(ops) if ops is not None else list(counts_ops), "seed": 13},
            "llm": {"backend": "openai", "model": "gpt-6-luna", "reasoning_effort": "low"},
        }
        raw["multi_perturbation"].update(extra)
        p = tmp_path / f"badc-{len(list(tmp_path.glob('badc-*.json')))}.json"
        p.write_text(json.dumps(raw), encoding="utf-8")
        return triplets.load_triplets_config(p)

    cbad = [
        ({"counts": None}, {}, "must be a non-empty JSON object"),
        ({"counts": []}, {}, "must be a non-empty JSON object"),
        ({"counts": {}}, {}, "must be a non-empty JSON object"),
        ({"counts": {"0": 1}}, {}, "key .* invalid"),
        ({"counts": {"01": 1}}, {}, "key .* invalid"),
        ({"counts": {"1.0": 1}}, {}, "key .* invalid"),
        ({"counts": {"x": 1}}, {}, "key .* invalid"),
        ({"counts": {"-1": 1}}, {}, "key .* invalid"),
        ({"counts": {"4": 1}}, {}, "exceeds len\\(multi_perturbation.ops\\)"),
        ({"counts": {"1": "all", "2": -1}}, {}, "must be 'all' or a non-negative integer"),
        ({"counts": {"2": 1.5}}, {}, "must be 'all' or a non-negative integer"),
        ({"counts": {"2": True}}, {}, "must be 'all' or a non-negative integer"),
        ({"counts": {"2": "ALL"}}, {}, "must be 'all' or a non-negative integer"),
        ({"counts": {"2": None}}, {}, "must be 'all' or a non-negative integer"),
        ({"counts": {"1": "all"}, "count": 3}, {}, "cannot be combined with legacy"),
        ({"counts": {"1": "all"}, "min_errors": 2}, {}, "cannot be combined with legacy"),
        ({"counts": {"1": "all"}, "max_errors": 3}, {}, "cannot be combined with legacy"),
        ({"counts": {"1": "all"}, "bogus": 1}, {}, "unknown multi_perturbation config key"),
        ({"counts": {"1": "all"}, "seed": "x"}, {}, "multi_perturbation.seed must be an integer"),
        ({"counts": {"1": "all"}}, {"ops": ["char_typo", "char_typo", "word_drop"]}, "duplicates"),
        ({"counts": {"1": "all"}}, {"ops": ["char_typo", "bogus"]}, "unknown (negative_ops|multi_perturbation.ops)"),
        ({"counts": {"1": "all"}}, {"ops": ["char_typo", "untranslated_insert"]}, "untranslated_insert"),
    ]
    for mut, extra_ops, pat in cbad:
        counts = mut.get("counts")
        ops = extra_ops.get("ops") if extra_ops else None
        rest = {k: v for k, v in mut.items() if k != "counts" and k != "ops"}
        with pytest.raises(ValueError, match=pat):
            _bad_counts(counts, ops, **rest)
    # explicit legacy keys in raw multi_perturbation with counts are rejected (raw key check)
    raw_legacy_counts = {
        "name": "badleg", "languages": list(LANGS), "seed": 13,
        "acquisition": {"source": "wikipedia_pages", "titles": ["X"], "topics": {}},
        "triplets": {"source_roles": ["human", "better"], "positive_tiers": ["human", "better"],
                     "pairs_per_anchor": 4, "negatives_per_positive": 2, "negative_ops": counts_ops},
        "multi_perturbation": {"enabled": True, "counts": {"1": "all"}, "count": 5,
                               "ops": counts_ops, "seed": 13},
        "llm": {"backend": "openai", "model": "gpt-6-luna", "reasoning_effort": "low"},
    }
    p_leg = tmp_path / "badleg.json"
    p_leg.write_text(json.dumps(raw_legacy_counts), encoding="utf-8")
    with pytest.raises(ValueError, match="cannot be combined with legacy"):
        triplets.load_triplets_config(p_leg)
    # mismatched explicit triplets.negative_ops in counts mode is rejected
    raw_mismatch = json.loads(p_leg.read_text(encoding="utf-8"))
    raw_mismatch["multi_perturbation"] = {"enabled": True, "counts": {"1": "all"}, "ops": counts_ops, "seed": 13}
    raw_mismatch["triplets"]["negative_ops"] = ["char_typo", "word_drop"]
    p_mm = tmp_path / "badmismatch.json"
    p_mm.write_text(json.dumps(raw_mismatch), encoding="utf-8")
    with pytest.raises(ValueError, match="negative_ops must equal multi_perturbation.ops"):
        triplets.load_triplets_config(p_mm)
    # enabled must be boolean in counts mode
    raw_bool = json.loads(p_mm.read_text(encoding="utf-8"))
    raw_bool["triplets"]["negative_ops"] = counts_ops
    raw_bool["multi_perturbation"]["enabled"] = "yes"
    p_bool = tmp_path / "badbool.json"
    p_bool.write_text(json.dumps(raw_bool), encoding="utf-8")
    with pytest.raises(ValueError, match="multi_perturbation.enabled must be a boolean"):
        triplets.load_triplets_config(p_bool)


def _mini_multi_fixture():
    langs = ["en", "fr", "de"]
    anchors = []
    base_rows = []
    for title, aid in (("Test Article", "en:test-article"), ("Second Article", "en:second-article")):
        docs = {}
        for lg in langs:
            docs[lg] = {"doc_id": f"{aid}:{lg}", "text": TEXTS[title][lg], "title": title,
                        "url": f"https://{lg}.wikipedia.org/wiki/{title}", "revision_id": 1,
                        "timestamp": "2026-12-16T12:00:00Z"}
        anchors.append({"anchor_id": aid, "topic": "t", "docs": docs})
        for lg in langs:
            base_rows.append({
                "record_id": f"{aid}:{lg}:human", "anchor_id": aid, "lang": lg, "base_tier": "human",
                "doc_id": f"{aid}:{lg}", "topic": "t", "title": title,
                "url": f"https://{lg}.wikipedia.org/wiki/{title}", "revision_id": 1,
                "timestamp": "2026-12-16T12:00:00Z", "candidate_text": TEXTS[title][lg],
            })
    cfg = {
        "triplets": {"multi_negatives_per_positive": 0},
        "multi_perturbation": {"enabled": True, "count": 4, "min_errors": 2, "max_errors": 3,
                               "ops": list(triplets.DEFAULT_NEGATIVE_OPS) + ["punct_add"], "seed": 13},
    }
    return anchors, base_rows, langs, cfg


def test_multi_negatives_determinism_schema_and_stats():
    anchors, base_rows, langs, cfg = _mini_multi_fixture()
    rows1, info1 = triplets.build_multi_negative_rows(anchors, base_rows, langs, cfg, 13)
    rows2, info2 = triplets.build_multi_negative_rows(anchors, base_rows, langs, cfg, 13)
    assert rows1 == rows2 and info1 == info2
    assert len(rows1) == 4 and info1["requested"] == 4 and info1["generated"] == 4 and info1["shortfall"] == 0
    assert info1["enabled"] is True and info1["config"]["enabled"] is True
    assert info1["attempts_total"] >= 4
    assert sum(info1["skip_counts"].values()) + info1["generated"] == info1["attempts_total"]
    assert sum(info1["per_base_counts"].values()) == 4
    assert sum(info1["per_base_attempts"].values()) == info1["attempts_total"]
    assert sum(int(v) for v in info1["k_distribution"].values()) == 4
    assert sum(info1["ops_distribution"].values()) == sum(int(k) * v for k, v in info1["k_distribution"].items())
    assert sum(info1["ops_combo_counts"].values()) == 4
    base_ids = {b["record_id"] for b in base_rows}
    assert set(info1["per_base_counts"]) == base_ids
    covered = {k for k, v in info1["per_base_counts"].items() if v > 0}
    assert info1["bases_covered"] == len(covered)
    seen_texts = set()
    for r in rows1:
        assert r["candidate_kind"] == "perturbed" and r["complexity"] == "multi"
        ops = r["perturbation_ops"]
        k = r["n_injected_errors"]
        assert 2 <= len(ops) <= 3 and len(set(ops)) == len(ops) == k
        assert r["perturbation"] == "+".join(ops)
        assert r["record_id"].startswith(f"{r['anchor_id']}:{r['lang']}:{r['base_tier']}:multi_")
        seq, rest = r["record_id"].rsplit(":multi_", 1)[1].split("_", 1)
        assert seq.isdigit() and int(seq) >= 1
        assert rest == "+".join(ops)
        assert r["base_record_id"] in base_ids and r["base_tier"] == "human"
        base = next(b for b in base_rows if b["record_id"] == r["base_record_id"])
        assert r["base_text"] == base["candidate_text"]
        assert r["candidate_text"] != r["base_text"]
        assert r["candidate_text"] not in seen_texts
        seen_texts.add(r["candidate_text"])
        errs = r["annotations"]["errors"]
        assert len(errs) == k and r["annotations"]["scores"]["error_count"] == k
        assert [e["perturbation"] for e in errs] == ops
        assert abs(r["annotations"]["scores"]["penalty_total"] - sum(e["weight"] for e in errs)) < 1e-9
        spans = sorted((e["span_start"], e["span_end"]) for e in errs)
        for (s1, e1), (s2, e2) in zip(spans, spans[1:], strict=False):
            assert not triplets.spans_conflict(s1, e1, s2, e2)
        for e in errs:
            assert e["type"] == f"{e['category']}/{e['subcategory']}"
            assert e["weight"] == error_weight(e["category"], e["subcategory"], e["severity"])
            s, en = e["span_start"], e["span_end"]
            assert 0 <= s <= en <= len(r["candidate_text"])
            assert r["candidate_text"][s:en] == e["span_text"]
            if en == s:
                assert e["span_text"] == "" and e["removed_text"]
            else:
                assert e["span_text"] and not e["removed_text"]
    # disabled -> no rows, zero stats, clean shortfall
    cfg_off = {**cfg, "multi_perturbation": {**cfg["multi_perturbation"], "enabled": False}}
    off_rows, off_info = triplets.build_multi_negative_rows(anchors, base_rows, langs, cfg_off, 13)
    assert off_rows == [] and off_info["generated"] == 0 and off_info["requested"] == 0 and off_info["shortfall"] == 0
    # spans_conflict rule: adjacent non-empty spans allowed; zero-length point touching a span conflicts
    assert triplets.spans_conflict(0, 3, 3, 5) is False
    assert triplets.spans_conflict(0, 2, 2, 4) is False
    assert triplets.spans_conflict(2, 2, 1, 3) is True
    assert triplets.spans_conflict(3, 3, 1, 3) is True
    assert triplets.spans_conflict(2, 3, 2, 3) is True


def _neg_row(aid, lang, tier, suffix, complexity, ops):
    op = "+".join(ops) if complexity == "multi" else ops[0]
    k = len(ops)
    errs = []
    for i, o in enumerate(ops):
        errs.append({"perturbation": o, "category": "fluency", "subcategory": "spelling", "type": "fluency/spelling",
                     "severity": "minor", "weight": 1.0, "span_start": i, "span_end": i, "span_text": "",
                     "original_span_text": None, "removed_text": "x", "note": "t"})
    return {
        "record_id": f"{aid}:{lang}:{tier}:{suffix}", "anchor_id": aid, "lang": lang, "base_tier": tier,
        "candidate_kind": "perturbed", "perturbation": op, "perturbation_ops": list(ops),
        "n_injected_errors": k, "complexity": complexity, "candidate_text": f"text-{suffix}-{aid}-{lang}-{tier}",
        "annotations": {"errors": errs, "scores": {"penalty_total": float(k), "error_count": k, "words": 3}},
    }


def test_triplet_negative_quota_and_fallbacks():
    langs = ["en", "fr", "de"]
    def _doc(aid, lg):
        return {"doc_id": f"{aid}:{lg}", "title": f"{lg}-title", "url": f"https://{lg}.wikipedia.org/wiki/{aid}",
                "revision_id": 1, "timestamp": "2026-01-01T00:00:00Z"}
    anchors = [{"anchor_id": "a1", "topic": "t", "docs": {lg: _doc("a1", lg) for lg in langs}}]
    def _row(rid, kind, text):
        return {"record_id": rid, "candidate_text": text}
    human_by_id = {"a1:en:human": _row("a1:en:human", "human", "EN"), "a1:fr:human": _row("a1:fr:human", "human", "HFR"),
                   "a1:de:human": _row("a1:de:human", "human", "HDE")}
    better_by_id = {"a1:fr:better": _row("a1:fr:better", "better", "BFR")}
    negs = []
    # fr/human: 3 multi + 3 single -> quota 1 multi + 1 single, no fallback
    for i, ops in enumerate([["char_typo", "word_drop"], ["punct_add", "num_swap"], ["span_repeat", "case_error"]], 1):
        negs.append(_neg_row("a1", "fr", "human", f"multi_{i}_{'+'.join(ops)}", "multi", ops))
    for op in ("char_typo", "word_drop", "num_swap"):
        negs.append(_neg_row("a1", "fr", "human", f"neg_{op}", "single", [op]))
    # fr/better: 2 multi + 0 single -> quota 1 multi + 1 single, multi fills single quota
    for i, ops in enumerate([["char_typo", "word_drop"], ["punct_add", "num_swap"]], 1):
        negs.append(_neg_row("a1", "fr", "better", f"multi_{i}_{'+'.join(ops)}", "multi", ops))
    # de/human only 1 single -> insufficient pool -> skipped combo
    negs.append(_neg_row("a1", "de", "human", "neg_char_typo", "single", ["char_typo"]))
    # de/better: 0 multi + 3 single -> quota 1 multi + 1 single, single fills multi quota
    for op in ("char_typo", "word_drop", "num_swap"):
        negs.append(_neg_row("a1", "de", "better", f"neg_{op}", "single", [op]))
    cfg = {"triplets": {
        "source_roles": ["human", "better"], "positive_tiers": ["human", "better"],
        "pairs_per_anchor": 4, "negatives_per_positive": 2, "multi_negatives_per_positive": 1,
        "negative_ops": ["char_typo", "word_drop", "num_swap", "punct_add", "span_repeat", "case_error"],
    }}
    pairs = [{"anchor_id": "a1", "source_lang": "en", "target_lang": "fr"},
             {"anchor_id": "a1", "source_lang": "en", "target_lang": "de"}]
    trips, pairs_meta, skipped = triplets.build_triplets(anchors, langs, pairs, human_by_id, better_by_id, negs, cfg, 13)
    fr_pair = next(pm for pm in pairs_meta if pm["target_lang"] == "fr")
    human_combo = next(c for c in fr_pair["combos"] if c["positive_tier"] == "human")
    better_combo = next(c for c in fr_pair["combos"] if c["positive_tier"] == "better")
    assert human_combo["quota"] == {"multi": 1, "single": 1, "rtt": 0}
    assert human_combo["available"] == {"multi": 3, "single": 3, "rtt": 0}
    assert human_combo["selected"] == {"multi": 1, "single": 1, "rtt": 0}
    assert human_combo["fallback_single_for_multi"] == 0 and human_combo["fallback_multi_for_single"] == 0
    assert human_combo["fallback_rtt_for_multi"] == 0 and human_combo["fallback_rtt_for_single"] == 0
    assert sorted(human_combo["negative_complexities"]) == ["multi", "single"]
    assert better_combo["available"] == {"multi": 2, "single": 0, "rtt": 0}
    assert better_combo["selected"] == {"multi": 2, "single": 0, "rtt": 0}
    assert better_combo["fallback_multi_for_single"] == 1 and better_combo["fallback_single_for_multi"] == 0
    de_pair = next(pm for pm in pairs_meta if pm["target_lang"] == "de")
    # en->de: no better positive tier (no better row for de), human combo skipped due to <2 negatives
    de_human = next(c for c in de_pair["combos"] if c["positive_tier"] == "human")
    assert de_human["skipped"] is True and de_human["n_triplets"] == 0
    assert any(sc["target_lang"] == "de" for sc in skipped)
    # every emitted triplet has negative_ops/negative_complexity and unique id suffix
    for t in trips:
        assert t["negative_complexity"] in ("single", "multi")
        assert isinstance(t["negative_ops"], list) and t["negative_ops"]
        if t["negative_complexity"] == "multi":
            assert t["negative_op"] == "+".join(t["negative_ops"])
        else:
            assert t["negative_op"] == t["negative_ops"][0]
        assert t["triplet_id"].endswith(":" + t["negative_record_id"].rsplit(":", 1)[-1])
    multi_trips = [t for t in trips if t["negative_complexity"] == "multi"]
    single_trips = [t for t in trips if t["negative_complexity"] == "single"]
    assert len(multi_trips) == 3 and len(single_trips) == 1  # fr human 1, fr better 2, de better? de better has no positive tier; total 3 multi + 1 single
    # de/better combo exists when better_by_id has de better? not present, so only fr pair combos above; check total
    assert fr_pair["n_triplets"] == 4
    # single fallback case: build a second config with only single negatives in fr/human
    negs2 = [n for n in negs if not (n["lang"] == "fr" and n["base_tier"] == "human" and n["complexity"] == "multi")]
    trips2, pairs_meta2, _ = triplets.build_triplets(anchors, langs, [pairs[0]], human_by_id, better_by_id, negs2, cfg, 13)
    hc2 = next(c for c in pairs_meta2[0]["combos"] if c["positive_tier"] == "human")
    assert hc2["selected"] == {"multi": 0, "single": 2, "rtt": 0}
    assert hc2["fallback_single_for_multi"] == 1 and hc2["fallback_multi_for_single"] == 0


def test_triplets_build_e2e_multi_and_validator(tmp_path, monkeypatch):
    fixture = _write_replay_fixture(tmp_path, anchors_n=2)
    patch = {
        "multi_perturbation": {"enabled": True, "count": 24, "min_errors": 2, "max_errors": 3,
                               "ops": list(triplets.DEFAULT_NEGATIVE_OPS) + ["punct_add"], "seed": 13},
        "triplets": {"multi_negatives_per_positive": 1},
        "evaluation": {"sample_triplets": 6, "sample_direct_pairs": 2, "sample_seed": 13,
                       "stratify_by": ["source_role", "positive_tier", "negative_complexity", "target_lang"]},
    }
    out = _build_toy(tmp_path, monkeypatch, anchors_n=2, fixture=fixture, patch=patch)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    rows = _jsonl(out / "candidates.jsonl")
    trips = _jsonl(out / "triplets.jsonl")
    mp = manifest["config"]["multi_perturbation"]
    assert mp["enabled"] is True and mp["count"] == 24 and mp["seed"] == 13
    assert manifest["config"]["multi_negatives_per_positive"] == 1
    assert manifest["config"]["evaluation"]["sample_triplets"] == 6
    assert manifest["config"]["evaluation"]["sample_direct_pairs"] == 2
    pert = [r for r in rows if r["candidate_kind"] == "perturbed"]
    single = [r for r in pert if r["complexity"] == "single"]
    multi = [r for r in pert if r["complexity"] == "multi"]
    assert len(multi) == 24 and len(single) == manifest["counts"]["by_complexity"]["single"]
    assert manifest["counts"]["by_complexity"] == {"single": len(single), "multi": 24}
    assert manifest["counts"]["by_error_count"]["2"] + manifest["counts"]["by_error_count"]["3"] == 24
    assert manifest["counts"]["by_error_count"]["1"] == len(single)
    minfo = manifest["negatives"]["multi_perturbation"]
    assert minfo["enabled"] is True and minfo["requested"] == 24 and minfo["generated"] == 24 and minfo["shortfall"] == 0
    assert minfo["bases_covered"] >= 1 and minfo["attempts_total"] >= 24
    assert manifest["negatives"]["multi_pool_sizes"] == minfo["pool_sizes"]
    for r in pert:
        assert r["complexity"] in ("single", "multi")
        assert isinstance(r["perturbation_ops"], list) and r["n_injected_errors"] == len(r["annotations"]["errors"])
        assert len(r["perturbation_ops"]) == r["n_injected_errors"]
        if r["complexity"] == "single":
            assert r["perturbation_ops"] == [r["perturbation"]] and r["n_injected_errors"] == 1
        else:
            assert r["perturbation"] == "+".join(r["perturbation_ops"])
            assert r["record_id"].split(":")[-1].startswith("multi_")
    for t in trips:
        assert t["negative_ops"] and t["negative_complexity"] in ("multi", "single")
        neg_row = next(r for r in rows if r["record_id"] == t["negative_record_id"])
        assert t["negative_ops"] == neg_row["perturbation_ops"]
        assert t["negative_complexity"] == neg_row["complexity"]
    assert any(t["negative_complexity"] == "multi" for t in trips)
    assert manifest["sampling"]["multi_negatives_per_positive"] == 1
    assert "quota_fallbacks" in manifest["sampling"]
    assert manifest["counts"]["by_triplet_negative_complexity"].get("multi", 0) >= 1
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    assert "Multi-error negatives (legacy count/range mode)" in report
    assert "multi negatives" in (out / "reader.html").read_text(encoding="utf-8").lower() or "multi negatives" in (out / "reader.html").read_text(encoding="utf-8")
    validator = _load_validator()
    errs = validator.validate(out)
    assert errs == [], errs[:10]


def test_validator_multi_negative_tamper_cases(tmp_path, monkeypatch):
    fixture = _write_replay_fixture(tmp_path, anchors_n=2)
    patch = {
        "multi_perturbation": {"enabled": True, "count": 12, "min_errors": 2, "max_errors": 3,
                               "ops": list(triplets.DEFAULT_NEGATIVE_OPS) + ["punct_add"], "seed": 13},
        "triplets": {"multi_negatives_per_positive": 1},
    }
    out = _build_toy(tmp_path, monkeypatch, anchors_n=2, fixture=fixture, patch=patch)
    validator = _load_validator()
    assert validator.validate(out) == []

    def _copy(name: str) -> Path:
        dst = tmp_path / name
        shutil.copytree(out, dst)
        return dst

    # 1. overlapping spans on a multi negative row
    d = _copy("multi_overlap")
    rows = _jsonl(d / "candidates.jsonl")
    mrow = next(r for r in rows if r.get("complexity") == "multi")
    errs = mrow["annotations"]["errors"]
    errs[1]["span_start"] = errs[0]["span_start"]
    errs[1]["span_end"] = max(errs[1]["span_start"], errs[0]["span_end"])
    errs[1]["span_text"] = mrow["candidate_text"][errs[1]["span_start"]:errs[1]["span_end"]]
    _write_jsonl(d / "candidates.jsonl", rows)
    verrs = validator.validate(d)
    assert any("overlapping gold error spans" in e for e in verrs), verrs[:10]

    # 2. multi row field inconsistencies: n_injected_errors + wrong perturbation_ops/record_id
    d = _copy("multi_schema")
    rows = _jsonl(d / "candidates.jsonl")
    mrow = next(r for r in rows if r.get("complexity") == "multi")
    mrow["n_injected_errors"] = 99
    _write_jsonl(d / "candidates.jsonl", rows)
    verrs = validator.validate(d)
    assert any("n_injected_errors 99 != len(perturbation_ops)" in e for e in verrs)

    d = _copy("multi_ops")
    rows = _jsonl(d / "candidates.jsonl")
    mrow = next(r for r in rows if r.get("complexity") == "multi")
    mrow["perturbation_ops"] = [mrow["perturbation_ops"][0]] * 2
    _write_jsonl(d / "candidates.jsonl", rows)
    verrs = validator.validate(d)
    assert any("perturbation_ops contains duplicates" in e for e in verrs)

    # 3. error type/severity/weight tampering
    d = _copy("multi_err_semantics")
    rows = _jsonl(d / "candidates.jsonl")
    mrow = next(r for r in rows if r.get("complexity") == "multi")
    mrow["annotations"]["errors"][0]["severity"] = "critical"
    _write_jsonl(d / "candidates.jsonl", rows)
    verrs = validator.validate(d)
    assert any("error severity" in e for e in verrs)

    # 4. triplet negative_ops/complexity/gold mismatch
    d = _copy("multi_triplet_fields")
    trips = _jsonl(d / "triplets.jsonl")
    trow = next(t for t in trips if t.get("negative_complexity") == "multi")
    trow["negative_complexity"] = "single"
    trow["negative_ops"] = [trow["negative_op"]]
    _write_jsonl(d / "triplets.jsonl", trips)
    verrs = validator.validate(d)
    assert any("negative_complexity != negative row complexity" in e for e in verrs)
    assert any("negative_ops != negative row perturbation_ops" in e for e in verrs)

    d = _copy("multi_triplet_gold")
    trips = _jsonl(d / "triplets.jsonl")
    trow = next(t for t in trips if t.get("negative_complexity") == "multi")
    trow["gold_negative"]["error_count"] = 1
    trow["gold_negative"]["penalty_total"] = 0.0
    _write_jsonl(d / "triplets.jsonl", trips)
    verrs = validator.validate(d)
    assert any("gold_negative.error_count mismatch" in e for e in verrs) or any("gold_negative.penalty_total mismatch" in e for e in verrs)

    # 5. manifest multi stats tampered (generated/shortfall/k_distribution)
    d = _copy("multi_manifest_stats")
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    manifest["negatives"]["multi_perturbation"]["generated"] = 999
    manifest["negatives"]["multi_perturbation"]["k_distribution"] = {"9": 1}
    (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    verrs = validator.validate(d)
    assert any("multi_perturbation.generated" in e for e in verrs)
    assert any("multi_perturbation.k_distribution" in e for e in verrs)

    # 6. multi disabled config but multi rows present / shortfall etc.
    d = _copy("multi_disabled_stats")
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    manifest["config"]["multi_perturbation"]["enabled"] = False
    (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    verrs = validator.validate(d)
    assert any("multi_perturbation.enabled != config.multi_perturbation.enabled" in e for e in verrs)


# ------------------------------------------------------------------------------------------------
# Per-error-count negatives (counts mode): all / numeric / no repetition / shortfall / legacy
# ------------------------------------------------------------------------------------------------


COUNTS_TEST_OPS = ["punct_delete", "sentence_delete", "sentence_duplicate", "num_swap"]


def _counts_cfg(ops, counts, *, seed=13):
    return {"multi_perturbation": {"enabled": True, "counts": dict(counts), "ops": list(ops), "seed": seed}}


def test_counts_negative_generation_all_numeric_and_shortfall():
    anchors, base_rows, langs, _ = _mini_multi_fixture()
    ops = list(COUNTS_TEST_OPS)
    cfg_all = _counts_cfg(ops, {"1": "all", "2": "all"})
    rows, info = triplets.build_counts_negative_rows(anchors, base_rows, langs, cfg_all, 13)
    rows_b, info_b = triplets.build_counts_negative_rows(anchors, base_rows, langs, cfg_all, 13)
    assert rows == rows_b and info == info_b
    per = info["multi_perturbation"]["per_n"]
    assert info["per_n"] is per and info["multi_perturbation"]["counts"] == {"1": "all", "2": "all"}
    assert info["mode"] == "counts" and info["ops_config"] == ops
    for n_key in ("1", "2"):
        st = per[n_key]
        assert st["mode"] == "all" and st["value"] == "all" and st["requested"] == "all"
        assert st["shortfall"] == 0 and st["exhausted"] is True and st["discarded_unselected"] == 0
        assert st["base_rows_total"] == len(base_rows)
        assert st["total_possible_combinations"] == len(base_rows) * math.comb(len(ops), int(n_key))
        assert st["combinations_attempted"] == st["total_possible_combinations"]
        assert st["attempts_total"] == st["generated"] + st["discarded_unselected"] + sum(st["skip_counts"].values())
        assert st["valid_pool_size"] == st["generated"]
        assert sum(st["per_base_counts"].values()) == st["generated"]
        assert sum(st["per_base_attempts"].values()) == st["attempts_total"]
        assert sum(st["per_base_combinations_attempted"].values()) == st["combinations_attempted"]
        assert st["ops_combo_counts"] and sum(st["ops_combo_counts"].values()) == st["generated"]
        assert st["k_distribution"] == ({str(n_key): st["generated"]} if st["generated"] else {})
        assert st["bases_covered"] == sum(1 for v in st["per_base_counts"].values() if v > 0)
    # n=1 "all" enumerates every single op on every base (our 4 test ops all apply on the mini fixture)
    assert per["1"]["generated"] == len(base_rows) * len(ops) == 24
    assert per["2"]["generated"] > 0 and per["2"]["generated"] <= per["2"]["total_possible_combinations"]
    # No repetition: unique record id, unique (base, canonical op-subset), unique text per base
    rows_single = [r for r in rows if r["complexity"] == "single"]
    rows_multi = [r for r in rows if r["complexity"] == "multi"]
    assert len(rows_single) == per["1"]["generated"] and len(rows_multi) == per["2"]["generated"]
    assert len({r["record_id"] for r in rows}) == len(rows)
    seen_subsets = set()
    seen_texts: dict[str, set[str]] = {}
    base_text = {b["record_id"]: b["candidate_text"] for b in base_rows}
    for r in rows:
        n = r["n_injected_errors"]
        assert len(r["perturbation_ops"]) == n and len(r["annotations"]["errors"]) == n
        assert r["perturbation_ops"] == sorted(r["perturbation_ops"], key=ops.index)  # canonical order
        assert r["perturbation"] == "+".join(r["perturbation_ops"]) if n >= 2 else r["perturbation"] == r["perturbation_ops"][0]
        key = (r["base_record_id"], tuple(r["perturbation_ops"]))
        assert key not in seen_subsets
        seen_subsets.add(key)
        texts = seen_texts.setdefault(r["base_record_id"], set())
        assert r["candidate_text"] not in texts
        texts.add(r["candidate_text"])
        assert r["candidate_text"] != base_text[r["base_record_id"]]
        assert abs(r["annotations"]["scores"]["penalty_total"] - sum(e["weight"] for e in r["annotations"]["errors"])) < 1e-9
        spans = sorted((e["span_start"], e["span_end"]) for e in r["annotations"]["errors"])
        for (s1, e1), (s2, e2) in zip(spans, spans[1:], strict=False):
            assert not triplets.spans_conflict(s1, e1, s2, e2)
    # n=1 schema is single; n=2 schema is multi with canonical ordered ops
    assert all(r["complexity"] == "single" and r["record_id"].endswith(":neg_" + r["perturbation"]) for r in rows_single)
    assert all(r["complexity"] == "multi" and r["record_id"].split(":")[-1].startswith("multi_") for r in rows_multi)

    # Numeric counts: seeded without replacement; n=1 builds valid pool then samples N
    cfg_num = _counts_cfg(ops, {"1": 3, "2": 4, "3": 999})
    nrows, ninfo = triplets.build_counts_negative_rows(anchors, base_rows, langs, cfg_num, 13)
    nrows_b, ninfo_b = triplets.build_counts_negative_rows(anchors, base_rows, langs, cfg_num, 13)
    assert nrows == nrows_b and ninfo == ninfo_b
    nper = ninfo["multi_perturbation"]["per_n"]
    s1 = nper["1"]
    assert s1["mode"] == "numeric" and s1["value"] == 3 and s1["requested"] == 3
    assert s1["generated"] == 3 and s1["shortfall"] == 0 and s1["exhausted"] is False
    assert s1["total_possible_combinations"] == len(base_rows) * len(ops)
    assert s1["combinations_attempted"] == s1["total_possible_combinations"]
    assert s1["valid_pool_size"] == s1["generated"] + s1["discarded_unselected"] == 24
    assert s1["discarded_unselected"] == 21
    assert s1["attempts_total"] == s1["generated"] + s1["discarded_unselected"] + sum(s1["skip_counts"].values())
    assert 1 <= s1["bases_covered"] <= 3
    s2 = nper["2"]
    assert s2["mode"] == "numeric" and s2["generated"] == 4 and s2["requested"] == 4
    assert s2["shortfall"] == 0 and s2["exhausted"] is False
    assert s2["discarded_unselected"] == 0 and s2["valid_pool_size"] == 4
    assert s2["attempts_total"] == s2["generated"] + sum(s2["skip_counts"].values())
    assert 1 <= s2["bases_covered"] <= 4
    assert s2["combinations_attempted"] <= s2["total_possible_combinations"]
    # shortfall/exhausted honest: n=3 has at most 4*6=24 combinations, request 999 impossible
    s3 = nper["3"]
    assert s3["mode"] == "numeric" and s3["requested"] == 999
    assert s3["total_possible_combinations"] == len(base_rows) * math.comb(len(ops), 3) == 24
    assert s3["combinations_attempted"] == 24
    assert s3["generated"] < 999 and s3["shortfall"] == 999 - s3["generated"] and s3["exhausted"] is True
    assert s3["attempts_total"] == s3["generated"] + s3["discarded_unselected"] + sum(s3["skip_counts"].values())
    assert len([r for r in nrows if r["n_injected_errors"] == 3]) == s3["generated"]
    # uniqueness/no repetition for numeric rows too
    seen_subsets2 = set()
    texts2: dict[str, set[str]] = {}
    for r in nrows:
        assert len(r["perturbation_ops"]) == r["n_injected_errors"] == len(r["annotations"]["errors"])
        assert r["perturbation_ops"] == sorted(r["perturbation_ops"], key=ops.index)
        key = (r["base_record_id"], tuple(r["perturbation_ops"]))
        assert key not in seen_subsets2
        seen_subsets2.add(key)
        ts = texts2.setdefault(r["base_record_id"], set())
        assert r["candidate_text"] not in ts
        ts.add(r["candidate_text"])
    # Different seed is deterministic per seed and changes the n>=2 sample
    cfg_seed2 = _counts_cfg(ops, {"1": 3, "2": 4, "3": 999}, seed=99)
    nrows2, _ = triplets.build_counts_negative_rows(anchors, base_rows, langs, cfg_seed2, 13)
    assert nrows2 != nrows
    # N=0 generates nothing for that n; disabled counts mode generates nothing at all
    zrows, zinfo = triplets.build_counts_negative_rows(anchors, base_rows, langs, _counts_cfg(ops, {"1": 0, "2": 0}), 13)
    assert zrows == []
    for st in zinfo["multi_perturbation"]["per_n"].values():
        assert st["generated"] == 0 and st["shortfall"] == 0 and st["attempts_total"] == 0 and st["combinations_attempted"] == 0
        assert st["exhausted"] is False
    off_cfg = _counts_cfg(ops, {"1": "all", "2": 5})
    off_cfg["multi_perturbation"]["enabled"] = False
    orows, oinfo = triplets.build_counts_negative_rows(anchors, base_rows, langs, off_cfg, 13)
    assert orows == []
    assert oinfo["multi_perturbation"]["enabled"] is False and oinfo["multi_perturbation"]["total_generated"] == 0
    assert all(st["generated"] == 0 and st.get("disabled") is True for st in oinfo["multi_perturbation"]["per_n"].values())


def test_triplets_build_e2e_counts_mode_and_validator(tmp_path, monkeypatch):
    fixture = _write_replay_fixture(tmp_path, anchors_n=2)
    ops = list(COUNTS_TEST_OPS)
    patch = {
        "multi_perturbation": {"enabled": True, "counts": {"1": "all", "2": "all"}, "ops": ops, "seed": 13},
        "triplets": {"multi_negatives_per_positive": 1, "negative_ops": ops},
        "evaluation": {"sample_triplets": 6, "sample_direct_pairs": 2, "sample_seed": 13,
                       "stratify_by": ["source_role", "positive_tier", "negative_complexity", "target_lang"]},
    }
    out = _build_toy(tmp_path, monkeypatch, anchors_n=2, fixture=fixture, patch=patch)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    rows = _jsonl(out / "candidates.jsonl")
    trips = _jsonl(out / "triplets.jsonl")
    mp = manifest["config"]["multi_perturbation"]
    assert mp == {"enabled": True, "counts": {"1": "all", "2": "all"}, "ops": ops, "seed": 13}
    assert manifest["config"]["negative_ops"] == ops
    assert manifest["negatives"]["mode"] == "counts"
    mneg = manifest["negatives"]["multi_perturbation"]
    assert mneg["mode"] == "counts" and mneg["enabled"] is True and mneg["counts"] == {"1": "all", "2": "all"}
    assert mneg["per_n"] == manifest["negatives"]["per_n"]
    per = mneg["per_n"]
    assert set(per) == {"1", "2"}
    assert mneg["total_generated_single"] == per["1"]["generated"]
    assert mneg["total_generated_multi"] == per["2"]["generated"]
    assert mneg["total_generated"] == len(rows) - 28  # 2 anchors x (7 non-EN better): 16 human + 12 better base rows = 28
    assert mneg["base_rows_total"] == 28
    assert manifest["counts"]["by_complexity"] == {"single": per["1"]["generated"], "multi": per["2"]["generated"]}
    assert manifest["counts"]["by_error_count"] == {"1": per["1"]["generated"], "2": per["2"]["generated"]}
    assert manifest["counts"]["total_candidates"] == 28 + per["1"]["generated"] + per["2"]["generated"]
    pert = [r for r in rows if r["candidate_kind"] == "perturbed"]
    assert len(pert) == per["1"]["generated"] + per["2"]["generated"]
    assert all(r["perturbation_ops"][0] in ops for r in pert)
    assert all(r["n_injected_errors"] == len(r["perturbation_ops"]) == len(r["annotations"]["errors"]) for r in pert)
    # triplet quota: 1 multi (n=2 pool) + 1 single per combo; no fallbacks needed here
    assert len(trips) == 50
    assert manifest["sampling"]["counts"]["by_negative_complexity"] == {"multi": 25, "single": 25}
    assert manifest["sampling"]["counts"]["by_negative_error_count"] == {"1": 25, "2": 25}
    assert manifest["sampling"]["quota_fallbacks"] == {
        "single_filling_multi_quota": 0, "multi_filling_single_quota": 0,
        "rtt_filling_multi_quota": 0, "rtt_filling_single_quota": 0,
        "single_filling_rtt_quota": 0, "multi_filling_rtt_quota": 0,
    }
    for t in trips:
        assert t["negative_ops"] and t["negative_op"] == "+".join(t["negative_ops"]) if t["negative_complexity"] == "multi" else t["negative_op"] == t["negative_ops"][0]
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    assert "Per-error-count negatives (`multi_perturbation.counts`)" in report
    assert "Multi-error negatives (per-error-count config)" in report
    assert "no repetition" in report.lower()
    html_text = (out / "reader.html").read_text(encoding="utf-8")
    assert "Per-error-count negatives (counts mode; no op repetition)" in html_text
    assert "multi negatives" in html_text
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert "negatives only" in manifest["label_trust"]["gold_by_construction"]
    validator = _load_validator()
    errs = validator.validate(out)
    assert errs == [], errs[:10]


def test_validator_counts_mode_tamper_cases(tmp_path, monkeypatch):
    fixture = _write_replay_fixture(tmp_path, anchors_n=2)
    ops = list(COUNTS_TEST_OPS)
    patch = {
        "multi_perturbation": {"enabled": True, "counts": {"1": "all", "2": "all"}, "ops": ops, "seed": 13},
        "triplets": {"multi_negatives_per_positive": 1, "negative_ops": ops},
    }
    out = _build_toy(tmp_path, monkeypatch, anchors_n=2, fixture=fixture, patch=patch)
    validator = _load_validator()
    assert validator.validate(out) == []

    def _copy(name: str) -> Path:
        dst = tmp_path / name
        shutil.copytree(out, dst)
        return dst

    # 1. duplicate (base, op-subset) combination (mutate a second multi row on the same base)
    d = _copy("counts_dup_subset")
    rows = _jsonl(d / "candidates.jsonl")
    by_base: dict[str, list[dict]] = {}
    for r in rows:
        if r.get("candidate_kind") == "perturbed" and r.get("complexity") == "multi":
            by_base.setdefault(r["base_record_id"], []).append(r)
    base_with_two = next(v for v in by_base.values() if len(v) >= 2)
    r1, r2 = base_with_two[0], base_with_two[1]
    r2["perturbation_ops"] = list(r1["perturbation_ops"])
    r2["perturbation"] = r1["perturbation"]
    _write_jsonl(d / "candidates.jsonl", rows)
    verrs = validator.validate(d)
    assert any("duplicate (base, op-subset)" in e for e in verrs), verrs[:10]

    # 2. duplicate candidate_text for a base
    d = _copy("counts_dup_text")
    rows = _jsonl(d / "candidates.jsonl")
    by_base = {}
    for r in rows:
        if r.get("candidate_kind") == "perturbed":
            by_base.setdefault(r["base_record_id"], []).append(r)
    two = next(v for v in by_base.values() if len(v) >= 2)
    two[1]["candidate_text"] = two[0]["candidate_text"]
    _write_jsonl(d / "candidates.jsonl", rows)
    verrs = validator.validate(d)
    assert any("duplicate candidate_text for base" in e for e in verrs), verrs[:10]

    # 3. multi ops not in canonical ops order
    d = _copy("counts_noncanonical")
    rows = _jsonl(d / "candidates.jsonl")
    mrow = next(r for r in rows if r.get("complexity") == "multi")
    mrow["perturbation_ops"] = list(reversed(mrow["perturbation_ops"]))
    mrow["perturbation"] = "+".join(mrow["perturbation_ops"])
    _write_jsonl(d / "candidates.jsonl", rows)
    verrs = validator.validate(d)
    assert any("canonical multi_perturbation.ops order" in e for e in verrs), verrs[:10]

    # 4. per-n manifest stats tampering (+ alias)
    d = _copy("counts_stats")
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    st2 = manifest["negatives"]["multi_perturbation"]["per_n"]["2"]
    st2["generated"] = 999
    st2["shortfall"] = 123
    st2["ops_distribution"] = {}
    st2["attempts_total"] = 1
    manifest["negatives"]["multi_perturbation"]["per_n"]["1"]["shortfall"] = 5
    (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    verrs = validator.validate(d)
    assert any("per_n[2].generated" in e for e in verrs)
    assert any("per_n[2].shortfall" in e for e in verrs)
    assert any("per_n[2].ops_distribution" in e for e in verrs)
    assert any("per_n[2].attempts_total" in e or "per_n[2]: attempts_total" in e for e in verrs)
    assert any("manifest negatives.per_n != multi_perturbation.per_n" in e for e in verrs)
    assert any("per_n[1].shortfall" in e for e in verrs)

    # 5. counts config tampering
    d = _copy("counts_cfg_bad")
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    manifest["config"]["multi_perturbation"]["counts"]["2"] = "bogus"
    (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    verrs = validator.validate(d)
    assert any("counts['2']" in e or "counts[\\'2\\']" in e or "multi_perturbation.counts" in e for e in verrs)

    # 6. triplet negative/gold tamper on a multi triplet
    d = _copy("counts_triplet_tamper")
    trips = _jsonl(d / "triplets.jsonl")
    trow = next(t for t in trips if t.get("negative_complexity") == "multi")
    trow["negative_ops"] = [trow["negative_ops"][0]]
    trow["gold_negative"]["error_count"] = 1
    _write_jsonl(d / "triplets.jsonl", trips)
    verrs = validator.validate(d)
    assert any("negative_ops != negative row perturbation_ops" in e for e in verrs)
    assert any("gold_negative.error_count mismatch" in e for e in verrs)

    # 7. counts-mode summary mirrors (totals / single+multi splits / base rows)
    d = _copy("counts_summary_mirrors")
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    mneg = manifest["negatives"]["multi_perturbation"]
    mneg["total_generated"] = 999
    mneg["total_generated_single"] = 998
    mneg["total_generated_multi"] = 997
    mneg["base_rows_total"] = 123
    (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    verrs = validator.validate(d)
    assert any("multi_perturbation.total_generated != sum(per_n.generated)" in e for e in verrs)
    assert any("multi_perturbation.total_generated != actual perturbed rows" in e for e in verrs)
    assert any("multi_perturbation.total_generated_single != sum(per_n[n=1].generated)" in e for e in verrs)
    assert any("multi_perturbation.total_generated_single != actual single rows" in e for e in verrs)
    assert any("multi_perturbation.total_generated_multi != sum(per_n[n>=2].generated)" in e for e in verrs)
    assert any("multi_perturbation.total_generated_multi != actual multi rows" in e for e in verrs)
    assert any("multi_perturbation.base_rows_total != base rows count" in e for e in verrs)

    # 8. counts/counts_config/mode/per_n alias mirrors
    d = _copy("counts_alias_mirrors")
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    manifest["negatives"]["multi_perturbation"]["counts"]["2"] = 99
    manifest["negatives"]["counts_config"]["3"] = 99
    manifest["negatives"]["mode"] = "legacy"
    manifest["negatives"]["per_n"] = {"1": {"generated": 0}}
    (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    verrs = validator.validate(d)
    assert any("multi_perturbation.counts != config.multi_perturbation.counts" in e for e in verrs)
    assert any("negatives.counts_config != config.multi_perturbation.counts" in e for e in verrs)
    assert any("negatives.mode must be 'counts'" in e for e in verrs)
    assert any("manifest negatives.per_n != multi_perturbation.per_n" in e for e in verrs)
