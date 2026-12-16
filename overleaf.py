#!/usr/bin/env python3
from __future__ import annotations
import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "output" / "classification_results_fttransformer" / "ckd"
OUTPUT_DIR = PROJECT_ROOT / "output" / "overleaf_fttransformer" / "ckd"
OUTPUT_TEX = OUTPUT_DIR / "tabela_resultados_fttransformer.tex"
OUTPUT_CSV = OUTPUT_DIR / "tabela_resultados_fttransformer_auditoria.csv"
LABEL_PERCENTAGES = (10, 30, 50, 70, 100)
METHODS = (("pseudo_labeling", "Pseudo-Labeling"), ("fixmatch", "FixMatch"), ("flexmatch", "FlexMatch"), ("c3_match", "C3-Match"))
DATASETS = ("Real", "Sintético", "Semi-Sintético")
METRICS = (("f1", "F1-score"), ("auc", "AUC"))

def pct(value: str) -> int:
    return int(str(value).strip().rstrip("%"))

def number(row: dict[str, str], key: str) -> float:
    value = row.get(key, "").strip()
    if not value:
        raise ValueError(f"Campo ausente: {key}")
    return float(value)

def load_rows(method: str, label_pct: int) -> list[dict[str, str]]:
    path = RESULTS_DIR / method / f"resultados_{label_pct}.csv"
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))

def select_row(method: str, label_pct: int, dataset: str) -> dict[str, str]:
    rows = load_rows(method, label_pct)
    if dataset == "Real":
        candidates = [r for r in rows if r.get("Cenário") == f"{label_pct}% Real (Baseline)"]
    elif dataset == "Sintético":
        candidates = [r for r in rows if r.get("Cenário") == "0% Real + 100% Sintético"]
    else:
        prefix = f"{label_pct}% Real +"
        candidates = [r for r in rows if r.get("Cenário", "").startswith(prefix) and 10 <= pct(r.get("% Sintético", "0")) <= 100]
        candidates.sort(key=lambda r: (number(r, "F1 Validação"), number(r, "AUC Validação"), -pct(r["% Sintético"])), reverse=True)
    if not candidates:
        raise ValueError(f"Cenário ausente: {method}, {label_pct}%, {dataset}")
    return candidates[0]

def collect() -> list[dict[str, object]]:
    results = []
    for label_pct in LABEL_PERCENTAGES:
        entry: dict[str, object] = {"label_pct": label_pct, "datasets": {}}
        for dataset in DATASETS:
            entry["datasets"][dataset] = {}
            for method, _ in METHODS:
                row = select_row(method, label_pct, dataset)
                entry["datasets"][dataset][method] = {"synthetic_pct": pct(row["% Sintético"]), "f1": number(row, "F1"), "auc": number(row, "AUC"), "runs": int(row.get("Execuções") or 1)}
        results.append(entry)
    return results

def metric(value: float, bold: bool = False) -> str:
    text = f"{100 * value:.2f}".replace(".", ",") + r"\%"
    return rf"\textbf{{{text}}}" if bold else text

def write_audit(results: list[dict[str, object]]) -> None:
    fields = ["Rótulos (%)", "Cenário", "Método", "Sintético selecionado (%)", "F1", "AUC", "Execuções"]
    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for entry in results:
            for dataset in DATASETS:
                for method, display in METHODS:
                    value = entry["datasets"][dataset][method]
                    writer.writerow({"Rótulos (%)": entry["label_pct"], "Cenário": dataset, "Método": display, "Sintético selecionado (%)": value["synthetic_pct"], "F1": value["f1"], "AUC": value["auc"], "Execuções": value["runs"]})

def write_latex(results: list[dict[str, object]]) -> None:
    column_count = 3 + len(LABEL_PERCENTAGES)
    labels = " & ".join(rf"\textbf{{{item}}}" for item in LABEL_PERCENTAGES)
    lines = [
        "% Requer: \\usepackage{booktabs,multirow,graphicx}",
        r"\begin{table*}[!t]", r"\centering", r"\scriptsize",
        r"\caption{Desempenho do FT-Transformer no conjunto Heart Disease. Para os cenários Semi-Sintéticos, a proporção de dados sintéticos foi selecionada no conjunto de validação pelo maior F1-score (desempate por AUC e menor proporção sintética). Valores em negrito são os melhores por cenário, métrica e percentual de rótulos.}",
        r"\label{tab:ckd-fttransformer}", r"\resizebox{\textwidth}{!}{%",
        rf"\begin{{tabular}}{{{'c' * column_count}}}", r"\toprule",
        r"\multirow{2}{*}{\textbf{Cenário}} & \multirow{2}{*}{\textbf{Método}} & \multirow{2}{*}{\textbf{Métrica}} & " + rf"\multicolumn{{{len(LABEL_PERCENTAGES)}}}{{c}}{{\textbf{{\% Rótulos}}}} \\",
        rf"\cmidrule(lr){{4-{column_count}}}", " & & & " + labels + r" \\", r"\midrule",
    ]
    for dataset_idx, dataset in enumerate(DATASETS):
        methods = ((None, ""),) if dataset == "Real" else METHODS
        span = 2 if dataset == "Real" else 2 * len(METHODS)
        for method_idx, (method, display) in enumerate(methods):
            for metric_key, metric_label in METRICS:
                cells = [rf"\multirow{{{span}}}{{*}}{{{dataset}}}" if method_idx == 0 and metric_key == "f1" else "", "" if dataset == "Real" else (rf"\multirow{{2}}{{*}}{{{display}}}" if metric_key == "f1" else ""), metric_label]
                for entry in results:
                    values = entry["datasets"][dataset]
                    picked = "pseudo_labeling" if dataset == "Real" else method
                    value = values[picked][metric_key]
                    best = max(values[name][metric_key] for name, _ in METHODS)
                    cells.append(metric(value, dataset != "Real" and abs(value - best) < 1e-12))
                lines.append(" & ".join(cells) + r" \\")
        if dataset_idx < len(DATASETS) - 1:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}", ""])
    OUTPUT_TEX.write_text("\n".join(lines), encoding="utf-8")

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = collect()
    write_audit(results)
    write_latex(results)
    print(f"Tabela LaTeX: {OUTPUT_TEX}")
    print(f"Auditoria: {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
