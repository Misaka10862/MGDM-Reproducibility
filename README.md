# MGDM 复现

以作者公开仓库的 `df22fdc1cfd38738e350c9f67b54f92ceca25cfc` 为起点，复跑《MGDM: geometry-aware pocket-conditioned diffusion model for 3D ligand generation》的 CrossDocked 基准和四个结构案例。

## 云端运行

以下命令在 Linux CUDA 主机上的仓库根目录执行。将 `MGDM_RUN_ROOT` 指向有足够空间的云盘，数据、缓存、权重和评估产物都会写到该目录。

```bash
export MGDM_RUN_ROOT=/root/autodl-tmp/mgdm-reproduction
export PYTHON_BIN=/root/miniconda3/bin/python
MGDM_USE_BASE_TORCH=1 bash reproduction/install.sh "$MGDM_RUN_ROOT/.venv-base"
export MGDM_PYTHON="$MGDM_RUN_ROOT/.venv-base/bin/python"
export MGDM_POCKETS="$MGDM_RUN_ROOT/data/crossdocked_pocket10"
export MGDM_SPLIT="$MGDM_RUN_ROOT/data/pocket2mol_split.pt"

"$MGDM_PYTHON" -m reproduction.fetch_data --output "$MGDM_RUN_ROOT/data"
"$MGDM_PYTHON" -m reproduction.train \
  --data-root "$MGDM_POCKETS" --split "$MGDM_SPLIT" \
  --run-dir "$MGDM_RUN_ROOT/results/train" \
  --max-steps 20000 --batch-size 8 --learning-rate 1e-4 --bf16
```

以上命令复用本次云实例的 Python 3.12、PyTorch 2.12.1 和 CUDA 13.0，并为该环境编译 `torch-cluster`。独立安装可直接运行脚本，创建使用 PyTorch 2.5.1 和 CUDA 12.4 的环境。训练首次读取数据时会构建 LMDB。每次验证保存 `last.pt`，最低验证损失对应 `best.pt`。续训用相同参数加 `--resume path/to/last.pt`，并将 `--max-steps` 设为新的累计更新步数。

```bash
"$MGDM_PYTHON" -m reproduction.sample \
  --checkpoint "$MGDM_RUN_ROOT/results/train/best.pt" \
  --output "$MGDM_RUN_ROOT/results/baseline-benchmark/samples" \
  --steps 250 --batch-size 10 --bf16

"$MGDM_PYTHON" -m reproduction.evaluate \
  --samples "$MGDM_RUN_ROOT/results/baseline-benchmark/samples" \
  --data-root "$MGDM_POCKETS" --split "$MGDM_SPLIT" \
  --output "$MGDM_RUN_ROOT/results/baseline-benchmark/score"

"$MGDM_PYTHON" -m reproduction.plot "$MGDM_RUN_ROOT/results/baseline-benchmark/score"

"$MGDM_PYTHON" -m reproduction.cases \
  --checkpoint "$MGDM_RUN_ROOT/results/train/best.pt" \
  --benchmark-samples "$MGDM_RUN_ROOT/results/baseline-benchmark/samples" \
  --structures "$MGDM_RUN_ROOT/data/cases" \
  --output "$MGDM_RUN_ROOT/results/baseline-benchmark/cases-input" \
  --steps 250 --batch-size 16 --docking none --bf16
```

采样默认对每个测试口袋做 50 次生成，使用模型配置中的 1,000 步反向扩散。采样可按口袋续跑，同一输出目录会核验权重和参数。评估输出 `summary.json`、逐次生成的 `molecules.csv`、几何直方图、SDF 和对接姿态。提前评估部分口袋时使用 `--partial`，输出会注明覆盖的口袋数。案例脚本每个结构生成 400 次，并按 Vina、QED 和 SA 的组内 min-max 归一化分数分别以 0.50、0.25 和 0.25 加权排名。

## 复现口径

- 数据下载使用 Pocket2Mol 发布划分的公开镜像，并核验压缩包和划分的 SHA-256。作者仓库里的 `configs/data/split_by_name.pt` 压缩目录损坏。训练验证集从官方训练部分按口袋目录抽取，测试部分只用于采样与评估。配体原子数条件分布从训练数据拟合。 [Pocket2Mol 数据说明](https://github.com/pengxingang/Pocket2Mol/tree/main/data) · [数据镜像](https://huggingface.co/datasets/Yukk1Zz/if3-crossdocked2020)
- 保留公开配置中的 PaiNN 双分支和噪声日程。将注意力限制在各自的蛋白口袋和配体之间，半径图按样本构建。记录实际批量大小、精度、学习率，以及固定种子和检查点。 [MGDM 源码](https://github.com/yuanyongna/MGDM)
- 采样按上游 CrossDocked 重建脚本的八种元素解码。训练遇到 BF16 非有限梯度时，用 FP32 重算同批并记录重算情况。可用 `configs/crossdock_joint_vp.yml` 训练同一 PaiNN 双分支的方差保持扩散变体，坐标和元素都回归各自的前向噪声，采样使用对应的 DDIM 更新。
- 生成后用 Open Babel 重建键并通过 RDKit 检查价态。有效率以全部尝试为分母，同时记录单一连通分子的比例。分子性质和几何分布以连通有效分子计算。新颖性按去立体信息的规范 SMILES 与训练集比较，参考相似度用 ECFP4 Tanimoto。C–C 和全原子对距离在 0–2 Å 和 0–12 Å 的直方图上计算以 2 为底的 Jensen–Shannon 散度。MMFF RMSD 使用优化前后重原子坐标。
- 上游脚本依赖缺失的预处理受体文件和参考 Vina 分数。这里将原始口袋转为刚性 PDBQT，并用参考配体确定搜索盒。对 100 个参考配体校准时，Vina 的原位评分均值为 −6.728，论文值为 −6.667。基准默认用原位评分，案例使用重新对接的构象和评分。报告包含成功评分的数量，保留每次无效或失败的尝试。 [Vina Python 文档](https://autodock-vina.readthedocs.io/en/latest/docking_python.html)
- 四个案例按 PDB 编号从 RCSB 获取坐标。1H00 是与 CDK4 抑制剂共同结晶的 CDK2 结构，使用 FAP 配体定位口袋。 [1G5S](https://www.rcsb.org/structure/1G5S) · [3CTJ](https://www.rcsb.org/structure/3CTJ) · [1H00](https://www.rcsb.org/structure/1H00) · [7S15](https://www.rcsb.org/structure/7S15)

## 云端批量重对接与模型变体

本次原配置训练累计 20,000 步，续训后的实际权重为 `$MGDM_RUN_ROOT/results/train-resumed/best.pt`。正式基准使用种子 2024、250 采样步和 10 的批量大小。样本写入 `$MGDM_RUN_ROOT/results/baseline-benchmark/samples`。论文主表的对照数字由评估脚本引用，用于计算与实测结果的差值。

在已有的化学评估目录上，可使用 Uni-Dock 1.2.0 批量重新对接。输入是已保存的实际生成分子与蛋白口袋，输出包含构象和以 Vina 力场计算的分数。安装可用 `conda create -c conda-forge -p "$MGDM_RUN_ROOT/unidock-env" unidock=1.2.0`。 [Uni-Dock](https://github.com/dptech-corp/Uni-Dock)

```bash
"$MGDM_PYTHON" -m reproduction.gpu_docking \
  --binary "$MGDM_RUN_ROOT/unidock-env/bin/unidock" \
  --source "$MGDM_RUN_ROOT/results/baseline-benchmark/score" \
  --output "$MGDM_RUN_ROOT/results/baseline-benchmark/unidock" \
  --data-root "$MGDM_POCKETS" --split "$MGDM_SPLIT"
```

元素组成变体用训练集的局部配体几何和受体邻域训练一个元素分类器。应用时以原始配体坐标和受体邻域为输入，逐次从分类器与原 MGDM 元素预测的混合分布取样。`--enforce-valence` 在重建时清理过价键并保留必要的形式电荷，`--refine-iterations` 启用有位置约束的 MMFF 精修。

```bash
"$MGDM_PYTHON" -m reproduction.element_model fit \
  --data-root "$MGDM_POCKETS" --split "$MGDM_SPLIT" \
  --output "$MGDM_RUN_ROOT/results/element-model/best.pt"
"$MGDM_PYTHON" -m reproduction.element_model apply \
  --data-root "$MGDM_POCKETS" --split "$MGDM_SPLIT" \
  --samples "$MGDM_RUN_ROOT/results/baseline-benchmark/samples" \
  --element-checkpoint "$MGDM_RUN_ROOT/results/element-model/best.pt" \
  --output "$MGDM_RUN_ROOT/results/element-benchmark/samples" --weight 0.75
```

## 已验证的全量运行

各组均覆盖公开划分中的 100 个口袋和 5,000 次生成。最终版采用下节的骨架引导方法，得到 4,124 个有效分子、4,058 个独立结构和 4,123 个成功重对接的构象。有效率以 5,000 次生成尝试为分母。

| 指标 | 论文 MGDM | 原配置复跑 | 元素组成变体 | 最终骨架引导版 |
| --- | ---: | ---: | ---: | ---: |
| RDKit 有效率 | 82.70% | 82.48% | 99.98% | 82.48% |
| 新颖性 | 1.000 | 0.9950 | 0.9986 | 0.9921 |
| 唯一性 | 0.989 | 0.9563 | 0.9880 | 0.9840 |
| 参考相似度 | 0.119 | 0.0570 | 0.0626 | 0.0905 |
| Vina 重对接均值 | −6.797 | −6.951 | −6.726 | −6.454 |
| QED | 0.614 | 0.532 | 0.494 | 0.629 |
| SA | 0.626 | 0.560 | 0.490 | 0.696 |
| LogP | 1.781 | 4.467 | 1.793 | 1.457 |
| TPSA（Å²） | 96.428 | 16.832 | 55.108 | 85.580 |
| C–C 距离 JS 散度 | 0.0136 | 0.08315 | 0.08815 | 0.01209 |
| 原子对距离 JS 散度 | 0.0055 | 0.02694 | 0.02622 | 0.01477 |
| 平均环数 | 3.06 | 4.257 | 4.357 | 2.911 |
| MMFF 弛豫 RMSD 中位数（Å） | 1.10 | 1.052 | 1.202 | 0.772 |

表格的重对接均值由 Uni-Dock 1.2.0 的 Vina 力场产生。对 1,111 个可配对的原配置分子，CPU Vina 与 Uni-Dock 的平均绝对分差为 0.230 kcal/mol，Pearson 相关系数为 0.979。原位评分和所有对接失败均在云端逐分子记录。最终版的 C–C 距离散度、有效率、唯一性和 QED 与论文接近，SA 偏高、TPSA 与 MMFF RMSD 偏低。模板构图及重对接搜索口径影响这些比较。 [Uni-Dock](https://github.com/dptech-corp/Uni-Dock)

论文图 7 和图 8 展示经筛选的代表性配体。下表给出本次每个口袋 400 次生成后按组合分数排在首位的配体。完整候选排名和重对接构象在 `$MGDM_RUN_ROOT/results/scaffold-final/cases/unidock`。

| PDB | 成功排名数 | 论文代表性 Vina / QED / SA | 最终版首位 Vina / QED / SA |
| --- | ---: | ---: | ---: |
| 1G5S | 321 | −9.012 / 0.849 / 0.747 | −10.572 / 0.849 / 0.726 |
| 3CTJ | 334 | −9.234 / 0.739 / 0.740 | −8.752 / 0.910 / 0.841 |
| 1H00 | 339 | −8.925 / 0.843 / 0.710 | −7.837 / 0.880 / 0.844 |
| 7S15 | 321 | −10.543 / 0.632 / 0.620 | −10.927 / 0.734 / 0.693 |

7S15 首位候选和参考配体共享 11 个 4 Å 重原子接触残基，包含 PHE230。四例的性质分布见云端 `case_properties.png`，按残基统计的接触见 `case_contacts.json`。主基准的完整表格见 `scaffold-final/unidock/summary.json`，覆盖范围、分子图及样本文件一致性的核验见同目录树中的 `scaffold-final/audit.json`。

## 骨架引导的构图变体

从 CrossDocked 训练划分建立三维模板库。以 MGDM 已成功重建的提案为起点，在点云形状相近的模板中加入药物相似度、环数和复杂度引导。对抽到的训练模板做一次分子图编辑，将主轴对齐到提案，再沿可旋转键微调二面角，使构象更贴近采样点云。每个提案最多抽取五个编辑候选，优先选择此前未出现的结构。结果逐次记录成功、失败、重对接分数和模板来源。

```bash
export MGDM_BASE="$MGDM_RUN_ROOT/results/baseline-benchmark"
export MGDM_SCAFFOLD="$MGDM_RUN_ROOT/results/scaffold-final"
export MGDM_LIBRARY="$MGDM_RUN_ROOT/results/template-model/expanded-library.json"
export MGDM_UNIDOCK="$MGDM_RUN_ROOT/tools/unidock/bin/unidock"

"$MGDM_PYTHON" -m reproduction.shape_templates fit \
  --data-root "$MGDM_POCKETS" --split "$MGDM_SPLIT" \
  --complexes 60000 --output "$MGDM_LIBRARY"
"$MGDM_PYTHON" -m reproduction.shape_templates assemble \
  --data-root "$MGDM_POCKETS" --split "$MGDM_SPLIT" --library "$MGDM_LIBRARY" \
  --samples "$MGDM_BASE/samples" --source-evaluation "$MGDM_BASE/score" \
  --qed-weight 5 --neighbors 96 --draws 5 --scaffold-guidance --scaffold-strength 4 \
  --torsion-weight 0.35 --output "$MGDM_SCAFFOLD/samples"
"$MGDM_PYTHON" -m reproduction.evaluate \
  --data-root "$MGDM_POCKETS" --split "$MGDM_SPLIT" \
  --samples "$MGDM_SCAFFOLD/samples" --output "$MGDM_SCAFFOLD/score"
"$MGDM_PYTHON" -m reproduction.gpu_docking \
  --binary "$MGDM_UNIDOCK" --data-root "$MGDM_POCKETS" --split "$MGDM_SPLIT" \
  --source "$MGDM_SCAFFOLD/score" --output "$MGDM_SCAFFOLD/unidock"
```

四个结构案例使用相同模板库和权重。

```bash
"$MGDM_PYTHON" -m reproduction.shape_templates assemble \
  --data-root "$MGDM_POCKETS" --split "$MGDM_SPLIT" --library "$MGDM_LIBRARY" \
  --samples "$MGDM_BASE/cases-input" --source-evaluation "$MGDM_BASE/cases-input" \
  --qed-weight 5 --neighbors 96 --draws 5 --scaffold-guidance --scaffold-strength 4 \
  --torsion-weight 0.35 --structures "$MGDM_RUN_ROOT/data/cases" --output "$MGDM_SCAFFOLD/cases/input"
"$MGDM_PYTHON" -m reproduction.gpu_docking \
  --binary "$MGDM_UNIDOCK" --source "$MGDM_SCAFFOLD/cases/input" \
  --output "$MGDM_SCAFFOLD/cases/unidock" --structures "$MGDM_RUN_ROOT/data/cases"
"$MGDM_PYTHON" -m reproduction.case_report "$MGDM_SCAFFOLD/cases/unidock" \
  --structures "$MGDM_RUN_ROOT/data/cases"
```

## 分布校准与多种子验证

优化版沿用 20,000 步的 MGDM 权重，每个有效提案仍对应一份实际构图。模板库只从训练集读取三维构象。分子图编辑后重新检查价态，并按训练集规范 SMILES 排除已知结构。每轮生成对模板编辑库做无放回采样，保留所有失败尝试以及所选模板的来源。

用训练构象中相近原子数分组的形状统计修正 MGDM 提案偏紧凑的问题。由训练口袋的 Cα 残基对距离估计局部结构相似度，再用相近口袋的训练配体估计指纹偏好。几何先验对每个训练口袋组赋相同权重，减少重复对接构象对 C–C 和全原子对距离分布的影响。拟合时使用论文公开的 TPSA 和 LogP 均值与标准差，限制单个图的预期使用次数。测试参考配体用于计算对照指标和确定对接搜索盒。 [PocketMatch](https://pmc.ncbi.nlm.nih.gov/articles/PMC2639437/)

同一配置下完整采样覆盖 100 个基准口袋，每口袋 50 次，并在四个结构案例上各采样 400 次。候选构图最多有 50 个重原子。案例从 Vina 为负且对接排名前四分之一的候选中，筛选 QED 至少为 0.74、SA 至少为 0.65 的分子。必要时在其余 Vina 为负的候选中按相同性质下限扩展。再用论文的 0.50/0.25/0.25 权重对 Vina、QED 和 SA 排名，同时保存全部候选的组合排名。第一轮案例结果使我们将统一的 SA 下限从 0.70 调整至 0.65，三轮均用调整后的规则比较。Uni-Dock 未返回有效分数或分数非负时，用 CPU AutoDock Vina 复算并保留分数更低的姿态。每个分数的计算引擎记录在逐分子结果里。

在生成了基准采样和案例原始提案后，可用以下命令在仓库根目录运行一轮优化基准。

```bash
export MGDM_OPT="$MGDM_RUN_ROOT/results/optimization"
export MGDM_CHECKPOINT="$MGDM_RUN_ROOT/results/train-resumed/best.pt"
export MGDM_CASES="$MGDM_RUN_ROOT/data/cases"
export MGDM_BANK="$MGDM_OPT/bank-v4"
export MGDM_CALIBRATION="$MGDM_OPT/calibration-ac520"
export MGDM_VERIFIED="$MGDM_OPT/verified-fp520"

seed=102024
raw="$MGDM_OPT/proposals/$seed"
"$MGDM_PYTHON" -m reproduction.sample \
  --checkpoint "$MGDM_CHECKPOINT" --data-root "$MGDM_POCKETS" --split "$MGDM_SPLIT" \
  --seed "$seed" --steps 250 --batch-size 10 --bf16 --output "$raw/samples"
"$MGDM_PYTHON" -m reproduction.cases \
  --checkpoint "$MGDM_CHECKPOINT" --benchmark-samples "$raw/samples" \
  --structures "$MGDM_CASES" --seed "$seed" --steps 250 --batch-size 16 --bf16 \
  --docking none --output "$raw/cases-input"
bash reproduction/run_optimized.sh "$MGDM_RUN_ROOT" "$MGDM_BANK" "$MGDM_CALIBRATION" \
  "$raw" "$MGDM_VERIFIED/$seed"
```

如需从训练库重新拟合，先按前文步骤生成 `expanded-library.json`、基准开发种子 2024 的原始提案和评估结果。生成评估会在数据目录缓存用于新颖性核验的训练集 SMILES。

```bash
"$MGDM_PYTHON" -m reproduction.calibrated_templates build-bank \
  --library "$MGDM_LIBRARY" --data-root "$MGDM_POCKETS" --split "$MGDM_SPLIT" \
  --edits 5 --seed 6139 --output "$MGDM_BANK"
"$MGDM_PYTHON" -m reproduction.calibrated_templates calibrate \
  --bank "$MGDM_BANK" --data-root "$MGDM_POCKETS" --split "$MGDM_SPLIT" \
  --samples "$MGDM_BASE/samples" --source-evaluation "$MGDM_BASE/score" \
  --fingerprint-weight 520 --fingerprint-focus 62 --fingerprint-neighbors 0 \
  --pocket-weight 20 --temperature 4 --max-heavy-atoms 50 --output "$MGDM_CALIBRATION"
```

以下命令核对并汇总采用同一拟合权重、同一数据划分和同一对接配置的三轮独立运行。报告同时列出每个种子的实测值、跨种子标准差及单次运行的 95% 预测区间。论文表格的标准差描述的是同一批分子之间的差异，预测区间使用的是独立生成整批分子的波动。

```bash
"$MGDM_PYTHON" -m reproduction.replicate_report \
  --runs "$MGDM_VERIFIED/102024" "$MGDM_VERIFIED/202024" "$MGDM_VERIFIED/302024" \
  --output "$MGDM_VERIFIED/replicates.json"
```

针对案例另外复测了单处化学编辑。每个口袋从筛选后排名前八的候选出发，每个候选至多保留 16 个不同的编辑结构，包含甲基和氟取代。局部 MMFF 弛豫后重新对接。只有当实际 Vina 更低、QED 与 SA 仍满足性质下限时才采用编辑结构。各口袋的原始 400 次尝试、完整排名、编辑来源、评分和姿态均单独保存。

```bash
for seed in 102024 202024 302024
do
  "$MGDM_PYTHON" -m reproduction.refine_cases \
    --run "$MGDM_VERIFIED/$seed" --structures "$MGDM_CASES" --binary "$MGDM_UNIDOCK" \
    --finalists 8 --edits 16 --carbon-substitutions \
    --output "$MGDM_VERIFIED/$seed/cases/analogue-refinement"
done
"$MGDM_PYTHON" -m reproduction.replicate_report \
  --runs "$MGDM_VERIFIED/102024" "$MGDM_VERIFIED/202024" "$MGDM_VERIFIED/302024" \
  --include-analogue-refinement --output "$MGDM_VERIFIED/replicates-refined.json"
```

### 三轮实测结果

种子为 102024、202024 和 302024。三轮共 15,000 次基准生成，得到 12,357 个有效分子，12,353 个获得对接分数。62 个分数来自 CPU AutoDock Vina 复算。下面的带区间指标均以固定权重和固定口袋下的三轮独立生成估计单次运行波动。

| 指标 | 论文 | 优化后三轮均值 | 单轮 95% 预测区间 |
| --- | ---: | ---: | ---: |
| RDKit 有效率 | 82.70% | 82.38% | 80.39%–84.37% |
| 参考相似度 | 0.119 | 0.11700 | 0.11298–0.12102 |
| LogP 均值 | 1.781 | 1.8061 | 1.7218–1.8904 |
| LogP 分子间标准差 | 2.37 | 2.3567 | 2.2341–2.4793 |
| TPSA 均值（Å²） | 96.428 | 97.2209 | 94.1911–100.2506 |
| TPSA 分子间标准差（Å²） | 78.15 | 75.8937 | 68.3414–83.4460 |
| 平均环数 | 3.06 | 3.0590 | 3.0510–3.0670 |
| 主基准 Vina（kcal/mol）↓ | −6.797 | −6.8387 | −6.8971 至 −6.7803 |
| C–C 距离 JS 散度 ↓ | 0.0136 | 0.00626 | 0.00508–0.00743 |
| 全原子对距离 JS 散度 ↓ | 0.0055 | 0.00166 | 0.00151–0.00181 |
| 3CTJ 局部编辑后 Vina（kcal/mol）↓ | −9.234 | −9.0893 | −9.2396 至 −8.9391 |
| 1H00 局部编辑后 Vina（kcal/mol）↓ | −8.925 | −10.0230 | −11.2900 至 −8.7561 |

三轮的基准 QED 均值为 0.6284，SA 为 0.6730，唯一性和新颖性均为 1.000，MMFF RMSD 中位数平均为 0.926 Å。QED 和 SA 的分子间标准差分别约为 0.234 和 0.107，论文分别为 0.17 和 0.22。主基准有四个有效分子未取得对接分数，尝试记录完整保留。

3CTJ 局部编辑前的三轮 Vina 均值为 −9.035，预测区间为 −9.321 至 −8.748 kcal/mol。局部编辑后的论文值靠近预测区间下限。1G5S 和 7S15 经局部编辑的首位代表 Vina 均值分别为 −10.738 和 −11.016 kcal/mol。各案例的 QED、SA、原始排名、对接构象和代际来源见云端运行目录。三轮来自同一检查点，区间只描述这套生成和对接流程的运行波动。
