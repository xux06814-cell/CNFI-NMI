<div align="center">

# CNFI-NMI

**融合复杂网络交互与归一化互信息的稳健特征选择框架**

Xiaoming Li · Nuoyan Xu · Li Shen · Yao Huang · Xincheng Wang · Yingjie Xu · Wanghao Wu · Guangquan Xu · Liangchen Liu

*Big Data Mining and Analytics* · [DOI: 10.26599/BDMA.2026.9020021](https://doi.org/10.26599/BDMA.2026.9020021)

[原文结果与表 5](paper/README.md) · [方法与代码对应关系](docs/METHODOLOGY.md) · [复现实验规范](docs/REPRODUCIBILITY.md) · [English](README.md)

</div>

![CNFI-NMI 总体框架，来源于录用稿图 1](docs/assets/framework.png)

## 论文报告结果

| 数据集 | CNFI-NMI | 正文中的对比方法 | 来源 |
|---|---|---|---|
| 悉尼交通 | AUC **0.8383 ± 0.0011** · F1 **0.7363** | PGI-SDMI：AUC 0.8120 ± 0.0040，F1 0.7155 | §4.1.3 |
| 心血管疾病（CVD） | 召回率 **0.698** | 正文将其与 MFS-DLPSO-XGBoost 的敏感性进行比较 | §4.1.4 |
| 银行营销 | F1 **0.525** · 准确率 **0.9054** | PGI-SDMI：F1 0.3368；SA-SLnO-RB：准确率 0.877 | §4.1.5 |

[数据集统计](paper/datasets.csv) · [主实验数值](paper/main_results.csv) · [表 5 完整数据](paper/table5.csv)

表 5 是悉尼交通数据的 **Top‑4 消融实验**，其中 CNFI (full) 指完整交互分支，不含 NMI 融合。
在仓库根目录运行 `python scripts/paper_results.py` 即可查看原文数值，无需安装模型依赖或训练。

## 方法概述

CNFI-NMI 将两类互补信息融合为统一的特征排序：

1. **CNFI 阶段**：原文采用 FP-Growth，代码用等价的稀疏计数获取单项和二项支持度。通过动态阈值
   Logistic 机制融合置信度、提升度、支持度、确信度和杠杆率，构建加权
   有向特征网络，再使用 Eigen-Rank 计算交互重要性。
2. **NMI 阶段**：独立地对全部输入特征计算其与目标变量的归一化
   互信息，衡量非线性相关性。
3. **秩融合阶段**：CNFI 和 NMI 都给出全部输入特征的排序；先将两份
   排名按特征名称对应，再以 `alpha=0.5` 为默认权重融合秩得分，最后
   按 `n_features_to_select` 保留所需数量的特征。

## 安装与测试（Python 3.10 及以上）

```bash
git clone https://github.com/xux06814-cell/CNFI-NMI.git
cd CNFI-NMI
python -m pip install -e ".[test]"
pytest
python examples/quickstart.py --csv path/to/processed.csv --target target --features 12
```

## 与原文保持一致的关键点

- CNFI 连续变量采用 5 档等频离散化；NMI 使用未经 CNFI 离散化的原始列。
- PMI 代理严格使用 `log2(Lift)`，与原文统一以 bit 为单位。
- NMI 使用几何均值归一化，对应公式（26）。
- 秩得分采用原文的 `(d-rank)/d`，排名从 1 开始；单特征得分为 0。
- 默认参数 `min_support=0.01`、`min_confidence=0.1`、`alpha=0.5`、
  `kappa=1.0`、`theta=0.0` 以及两组先验权重均对应原文。
- “动态阈值”指现有 Logistic 过渡机制：`theta` 是过渡中心，`kappa`
  控制陡峭度，逐规则的 `lambda` 随 Lift 平滑变化，不引入新的阈值变量；
  FP-Growth 的支持度和置信度筛选阈值保持固定。消融项 “Dynamic thres.”
  即指该机制。
- 关联规则、网络、阶段得分和最终排序均作为拟合后属性公开，方便审计。

默认 `graph_mode="paper"` 使用原文的原始规则指标、直接增广矩阵 Q 和 L2 幂迭代。
旧版归一化实现保留为显式选项 `graph_mode="normalized"`。
详见[方法映射](docs/METHODOLOGY.md)。
经验 NMI 对高基数特征可能偏高。

## 公开数据独立重跑

原文 §4.1.3 以 12 个特征为例，算法 1 中的截断数量可选。公开数据重跑固定使用
Top‑12 做敏感性分析，交通消融使用 Top‑4。公开处理流程得到 85 个交通输入特征和
68,613 条医疗样本，原文分别为 86 个和 68,205 条，重跑记录不能替代论文结果。

仓库提供特征选择器、五折 LightGBM 实验和 α 敏感性扫描。使用者传入处理后数据，并显式指定 `--positive-label`，保存本次运行的结果文件。输入定义见[数据说明](data/README.md)，验证流程和参数见[实验设置](docs/REPRODUCIBILITY.md)。

用公开数据重新训练，生成与图 5、图 6 和交通消融实验对应的绘图输入：

```bash
python -m pip install -e ".[experiments,test]"
python scripts/download_public_data.py --output data/raw
python scripts/prepare_public_data.py --raw-dir data/raw --output data/processed
python scripts/run_paper_reproduction.py traffic --data-dir data/processed --output results/my-run
python scripts/run_paper_reproduction.py bank --data-dir data/processed --output results/my-run
python scripts/run_paper_reproduction.py cardio --data-dir data/processed --output results/my-run
```

上述命令读取下载、处理后的数据重新训练。已有结果需要明确加 `--resume`，且输入、
代码和环境哈希必须一致。[公开数据实跑记录](reproduction/public-data-20261116/README.md)
提供全部逐折指标、绘图 CSV、PNG/PDF，以及与论文数据口径和结果的对照。

## 参数敏感性与 MATLAB 绘图

[使用说明](docs/FIGURES_AND_SENSITIVITY.md)包含 α 扫描、逐折指标、均值与样本标准差导出，以及 MATLAB 图 5、图 6 的运行方法。绘图脚本读取使用者明确指定的结果目录。

## 目录结构

```text
src/cnfi_nmi/       维护中的论文算法实现
tests/              公式与接口回归测试
scripts/            五折 LightGBM 实验及探索性 α 扫描
matlab/             读取实算 CSV 的论文图表脚本
examples/           读取使用者 CSV 的运行示例
docs/               方法映射与实验规范
paper/              原文结果、数据集统计和来源说明
data/               数据集定义、来源与校验要求
reproduction/       公开数据实跑记录与执行源码快照
```

## 许可说明

软件许可证尚待作者确定；论文引用信息见 [CITATION.cff](CITATION.cff)。
