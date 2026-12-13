# Results reported in the article

**CNFI-NMI: A robust feature selection framework integrating complex network interactions and normalized mutual information**

Xiaoming Li · Nuoyan Xu · Li Shen · Yao Huang · Xincheng Wang · Yingjie Xu · Wanghao Wu · Guangquan Xu · Liangchen Liu

*Big Data Mining and Analytics* · [DOI: 10.26599/BDMA.2026.9020021](https://doi.org/10.26599/BDMA.2026.9020021) · [Citation metadata](../CITATION.cff)

Corresponding authors: Nuoyan Xu and Guangquan Xu. Received 6 January 2026;
revised 9 March 2026; accepted 22 April 2026.

## Main comparisons (Figs. 2–4)

| Dataset | Method | Metric | Reported value | Source |
| --- | --- | --- | --- | --- |
| Sydney Traffic | CNFI-NMI | AUC | 0.8383 ± 0.0011 | §4.1.3, p. 8 |
| Sydney Traffic | CNFI-NMI | F1 | 0.7363 | §4.1.3, p. 8 |
| Sydney Traffic | PGI-SDMI | AUC | 0.8120 ± 0.0040 | §4.1.3, p. 8 |
| Sydney Traffic | PGI-SDMI | F1 | 0.7155 | §4.1.3, p. 8 |
| Sydney Traffic | CNFI | AUC | 0.7192 | §4.1.3, p. 8 |
| CVD | CNFI-NMI | Recall | 0.698 | §4.1.4, p. 8 |
| CVD | MFS-DLPSO-XGBoost | AUC | 0.808 | §4.1.4, p. 8 |
| Bank Marketing | CNFI-NMI | F1 | 0.525 | §4.1.5, p. 9 |
| Bank Marketing | PGI-SDMI | F1 | 0.3368 | §4.1.5, p. 9 |
| Bank Marketing | CNFI-NMI | Accuracy | 0.9054 | §4.1.5, p. 10 |
| Bank Marketing | SA-SLnO-RB | Accuracy | 0.877 | §4.1.5, p. 10 |
| Bank Marketing | SA-SLnO-RB | Precision | 0.500 | §4.1.5, p. 10 |

[Download the values as CSV](main_results.csv). These are the numerical
comparisons stated in the text, not estimates from plotted bars or curves.
A blank deviation means that no ± value accompanies that result in the text,
not that the variance is zero. In particular, the CVD AUC of 0.808 is for
**MFS-DLPSO-XGBoost**, not CNFI-NMI. For data definitions and class counts,
see [Tables 2–4, dataset profiles](datasets.csv).

## Table 5 · Sydney Traffic · Top 4 features

Five-fold mean ± standard deviation, p. 11. [Download the full table](table5.csv).

| Method | Accuracy | Precision | Recall | F1-score | AUC |
| --- | --- | --- | --- | --- | --- |
| PGI (baseline) | 0.6426 ± 0.012 | 0.6357 ± 0.015 | 0.5534 ± 0.018 | 0.5917 ± 0.016 | 0.6922 ± 0.011 |
| PGI + multi weight | 0.6495 ± 0.014 | 0.6410 ± 0.012 | 0.5680 ± 0.021 | 0.6023 ± 0.015 | 0.7015 ± 0.013 |
| PGI + dynamic thresholding | 0.6455 ± 0.016 | 0.6380 ± 0.014 | 0.5562 ± 0.019 | 0.5943 ± 0.017 | 0.6958 ± 0.014 |
| PGI + Eigen-Rank | 0.6448 ± 0.013 | 0.6375 ± 0.016 | 0.5550 ± 0.015 | 0.5934 ± 0.014 | 0.6941 ± 0.015 |
| CNFI (full) | 0.6582 ± 0.015 | 0.6490 ± 0.013 | 0.5835 ± 0.022 | 0.6145 ± 0.016 | 0.7185 ± 0.012 |
| SDMI | 0.7306 ± 0.021 | 0.7173 ± 0.019 | 0.7001 ± 0.028 | 0.7086 ± 0.023 | 0.7554 ± 0.018 |
| NMI | 0.7351 ± 0.019 | 0.7210 ± 0.018 | 0.7077 ± 0.024 | 0.7143 ± 0.020 | 0.7834 ± 0.015 |

CNFI (full) combines multi-weighting, dynamic thresholding and Eigen-Rank.
It is the **interaction branch alone**, not the fused CNFI-NMI model.
The article compares it with PGI and its partial variants; SDMI and NMI
are separate baselines. The main comparison reports 0.7192 for CNFI AUC;
the four-feature experiment reports 0.7185. These are different settings.

## Source and reuse

Page references follow the 16-page BDMA-2026-0010 proof. Its SHA-256 is
`6812197fb5d162be0774cde008c7453bd03b8cc751c17148b684c54c918799f4`.
This repository does not redistribute the proof PDF. Use the DOI above for
the article. The proof identifies the article as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/);
the numerical tables here are transcribed and reformatted. This is not a software license.

From the repository root, run `python scripts/paper_results.py` to print both
tables without training. For Table 5 only, add `--table 5`. The CSVs are
for reference, **not** model inputs. No original fold assignments or
unreported sensitivity points are inferred from these aggregates.

[Independent public-data run](../reproduction/public-data-20261116/README.md)
· [Experimental protocol](../docs/REPRODUCIBILITY.md)
· [Method and equations](../docs/METHODOLOGY.md)
