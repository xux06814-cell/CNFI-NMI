"""Display the article's reported values, without training or reading any rerun."""
import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("accuracy", "precision", "recall", "f1", "auc")


def records(name):
    with (ROOT / "paper" / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def table(headers, rows):
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(row) + " |" for row in lines)


def main_results():
    rows = []
    for item in records("main_results.csv"):
        value = item["value"]
        if item["reported_deviation"]:
            value += " ± " + item["reported_deviation"]
        rows.append([item["dataset"], item["method"], item["metric"], value,
                     f'§{item["section"]}, p. {item["page"]}'])
    return table(["Dataset", "Method", "Metric", "Reported value", "Source"], rows)


def table5():
    rows = []
    for item in records("table5.csv"):
        rows.append([item["method"]] + [item[m] + " ± " + item[m + "_sd"] for m in METRICS])
    return table(["Method", "Accuracy", "Precision", "Recall", "F1-score", "AUC"], rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", choices=["main", "5", "all"], default="all")
    option = parser.parse_args().table
    if option in ("main", "all"):
        print("## Main comparisons reported in the article\n")
        print(main_results())
    if option in ("5", "all"):
        print("\n## Table 5 as reported: Sydney Traffic, top 4, five-fold mean ± SD\n")
        print(table5())
