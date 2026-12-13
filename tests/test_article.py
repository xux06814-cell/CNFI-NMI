"""Cross-check reported aggregates, separately from any model training."""
from pathlib import Path
import csv
import sys

from cnfi_nmi.selector import ARTICLE_DOI, MANUSCRIPT_SHA256

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from paper_results import METRICS, main_results, records, table5


def test_reference_identity_and_rendered_tables():
    paper = (ROOT / "paper/README.md").read_text(encoding="utf-8")
    assert MANUSCRIPT_SHA256 in paper and ARTICLE_DOI in paper
    assert ARTICLE_DOI in (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert main_results() in paper and table5() in paper


def test_main_comparisons_are_attributed_to_the_right_methods():
    items = records("main_results.csv")
    values = {(r["dataset"], r["method"], r["metric"]): r["value"] for r in items}
    assert len(values) == len(items) == 12
    assert values["Sydney Traffic", "CNFI", "AUC"] == "0.7192"
    assert values["CVD", "MFS-DLPSO-XGBoost", "AUC"] == "0.808"
    assert ("CVD", "CNFI-NMI", "AUC") not in values
    for name in ("README.md", "README_zh-CN.md"):
        page = (ROOT / name).read_text(encoding="utf-8")
        assert ARTICLE_DOI in page
        for row in items:
            if row["method"] == "CNFI-NMI":
                assert row["value"] in page


def test_article_profiles_do_not_use_reconstructed_row_counts():
    traffic, cvd, bank = records("datasets.csv")
    assert traffic["inputs"] == "86" and traffic["rows"] == ""
    assert cvd["rows"] == "68205" and bank["rows"] == "45211"
    for row in (cvd, bank):
        assert int(row["numerical"]) + int(row["categorical"]) == int(row["inputs"])
        assert int(row["class0_count"]) + int(row["class1_count"]) == int(row["rows"])


def test_table5_matches_all_previously_transcribed_means_and_sds():
    # Only use the paper columns, never the rerun columns, as the cross-check.
    archive = ROOT / "reproduction/public-data-20261116/ablation_paper_comparison.csv"
    with archive.open(encoding="utf-8", newline="") as f:
        old = list(csv.DictReader(f))
    current = records("table5.csv")
    assert len(current) == 7 and len(old) == 35
    assert current[4]["method"] == "CNFI (full)" and current[4]["auc"] == "0.7185"
    for index, row in enumerate(current):
        for offset, metric in enumerate(METRICS):
            entry = old[index * len(METRICS) + offset]
            assert entry["metric"] == metric
            assert float(entry["paper_mean"]) == float(row[metric])
            assert float(entry["paper_sd"]) == float(row[metric + "_sd"])
