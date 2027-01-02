"""Summarize text-free paired metric scores for the paper."""

import csv
from statistics import fmean

from .analyze import METHODS, TIERS

LABELS = {
    "bleu_distance": "BLEU",
    "chrfpp_distance": "chrF++",
    "metricx_qe_delta": "MetricX QE",
    "sentalign_doc_comet": r"\shortstack{SentAlign +\\doc-COMET}",
    "segale_comet_qe": r"\shortstack{SEGALE\\COMETKiwi}",
    "segale_metricx_qe": r"\shortstack{SEGALE\\MetricX QE}",
    "doc_comet": "doc-COMET",
    "mqm": "Auto MQM",
}
LEXICAL = {"bleu_distance", "chrfpp_distance"}
METHOD_LABELS = dict(zip(METHODS, ("Rule sparse", "Rule medium", "Rule heavy", "RTT multi-hop", "RTT low-res."), strict=True))


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def breakdown(cases, names):
    groups = [("", ""), *((tier, "") for tier in TIERS), *(("", method) for method in METHODS),
              *((tier, method) for tier in TIERS for method in METHODS)]
    for tier, method in groups:
        for name in names:
            group = [r for r in cases if r["metric"] == name and (not tier or r["tier"] == tier)
                     and (not method or r["method"] == method)]
            scored = [r for r in group if r["delta"] is not None]
            means = {field: fmean(r[field] for r in scored) if scored else None
                     for field in ("original", "perturbed", "delta")}
            yield {"tier": tier, "method": method, "metric": name, "n": len(group),
                   "scored": len(scored), **means}


def latex_table(rows, names):
    cells = {(r["tier"], r["method"], r["metric"]): r for r in rows}

    def cell(r):
        if not r["scored"]:
            return rf"-- ({r['scored']}/{r['n']})"
        precision = 3 if r["metric"] in {"sentalign_doc_comet", "segale_comet_qe", "doc_comet"} else 2
        change = rf"{r['delta']:+.{precision}f}" + (r"\%" if r["metric"] in LEXICAL else "")
        return (r"\shortstack{"
                rf"{r['original']:.{precision}f} to {r['perturbed']:.{precision}f}"
                rf"\\({change}); {r['scored']}/{r['n']}" + "}")

    lines = [r"\begin{table*}[t]\centering\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{l" + "c" * len(names) + "}", r"\toprule",
             "Group & " + " & ".join(LABELS[name] for name in names) + r"\\", r"\midrule"]
    for tier, method, label in [*((t, "", t.title()) for t in TIERS),
                                *(("", m, METHOD_LABELS[m]) for m in METHODS)]:
        if not tier and method == METHODS[0]:
            lines.append(r"\midrule")
        lines.append(label + " & " + " & ".join(cell(cells[tier, method, name]) for name in names) + r"\\")
    lines.extend([r"\bottomrule\end{tabular}",
                  r"\caption{Original to perturbed mean scores on paired support, with signed change and scored/total counts. "
                  r"Lower is better for MetricX and MQM; higher is better for COMET. BLEU and chrF++ use self-similarity at 100 "
                  r"and measure edit footprint; their point changes equal percentage changes. MQM is per 1,000 original target tokens. "
                  r"Cells need not share support across metrics.}",
                  r"\label{tab:metric-response}\end{table*}"])
    return "\n".join(lines) + "\n"


def export(stage, cases, names, formats):
    write_csv(stage / "paired-scores.csv",
              ("original_key", "variant_key", "tier", "method", "pair", "metric", "original", "perturbed", "delta"),
              cases)
    rows = list(breakdown(cases, names))
    write_csv(stage / "metric-response.csv",
              ("tier", "method", "metric", "n", "scored", "original", "perturbed", "delta"), rows)
    if "tex" in formats:
        (stage / "metric-response.tex").write_text(latex_table(rows, names), encoding="ascii")
