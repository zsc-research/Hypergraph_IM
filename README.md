# 超图单目标影响力最大化

Targeted influence maximization on hypergraphs. This repository contains the CSG-GA experiment, a five-variant ablation, and comparison algorithms, including three literature-adapted baselines.

本仓库是超图上的单目标影响力最大化实验代码。主入口比较 CSG-GA 与一组基线；消融入口只比较 CSG-GA 的五个变体。三种文献方法是按公开公式改写的目标适应版本，来源和修改写在对应 Python 文件开头，并摘要在下文「文献适应算法」一节。

仓库不包含数据集、示例超图、单元测试或已经跑完的结果。运行前需要自行准备 `.txt` 或 `.csv` 超图。

建议使用 Python 3.12。根目录 `requirements.txt` 是 Python 3.12.14 环境下记录的完整版本清单。脚本直接使用的科学计算库是 NumPy、SciPy、scikit-learn、NetworkX 和 Matplotlib。

## 目录

```text
HyperGraph_IM_ImprovedGA.py          主实验：2%–10% 预算扫描，再做指定 k 的单预算对比
Ablation_HyperGraph_IM_IGA.py        五个 GA 变体的消融，只跑一个预算
experiment_support.py                重复实验校验、失败诊断、结果目录
requirements.txt                     已记录环境的完整依赖
targeted_hyperim_baselines/
  targeted_hyperim_baselines/        HEDV-Greedy-T、HyperIM-SS-T、TCI-Projection
```

基线包内的文件是：

| 路径 | 作用 |
|---|---|
| `hedv_targeted.py`、`hyperim_targeted.py`、`tci_projection.py` | 三种文献适应算法 |
| `baseline_common.py` | 共用的数据检查和双阈值评价 |
| `run_benchmark.py` | 三种文献算法与 CSG-GA 的独立对照入口 |
| `HyperGraph_IM_ImprovedGA.py`、`experiment_support.py` | 与仓库根目录同名文件一致的副本，供上面的对照入口在该目录独立运行 |

主实验会自己找到上面的基线目录。需要改位置时设置 `HG_IM_BASELINE_DIR`，该目录必须同时包含 `baseline_common.py`、`hedv_targeted.py`、`hyperim_targeted.py` 和 `tci_projection.py`。论文实验的正式入口仍是仓库根目录的两个脚本。

## 安装

在仓库根目录：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Linux 或 macOS 把解释器换成 `.venv/bin/python`。下文的 `python` 均指这个虚拟环境。

## 数据格式

主实验的相对路径在**脚本所在目录**下查找，绝对路径可以指向任意位置。支持 UTF-8 的 TXT、长表 CSV 和宽表 CSV。

TXT 每行一条超边，第一项是超边 ID，后面是节点 ID。以 `#` 开头的行会被跳过：

```text
e1 n1 n2 n3
e2 n2 n4
```

长表 CSV 为两列 `edge_id,node_id`，可以有这组表头，也可以没有。宽表 CSV 每行一条超边，第一列是边 ID，后面各列是成员。

规范整数字面量（如 `12`、`-3`）解析为整数；`001`、`1.0` 保留为文本。数值 `1` 和文本 `"1"` 是不同节点。内部计算使用按出现顺序分配的连续整数 ID，导出的种子和目标节点仍是原始 ID。`node_id_mapping.json` 用 `records` 保存 `original_id`、`original_id_type` 和 `internal_id`。

重复超边 ID、超边内重复成员、长表重复关联和空超边会直接报错。超边权重只接受 1。

## 主实验

一次主实验先做全图节点 2%、4%、6%、8%、10% 的多预算扫描，再做命令行给出的单个 \(k\) 的对比。扫描预算为

\[
k=\max\bigl(1,\operatorname{round}(p\,|V|/100)\bigr).
\]

扫描使用换算后的请求预算，不按目标集大小截断。种子可以从全图选取。默认阈值为 \(T_{r1}=T_{r2}=0.5\)，适应度中的 \(\lambda=1\)。随机算法默认重复 30 次，CSG-GA 与 PSO 的种群或粒子数为 128、迭代 200 代。主实验始终使用这一完整规模。

```powershell
$env:HG_IM_TR1 = "0.5"
$env:HG_IM_TR2 = "0.5"
$env:HG_IM_MAX_WORKERS = "4"
python HyperGraph_IM_ImprovedGA.py --data path\to\hypergraph.txt --budget 20 --target-method 2 --budget-overflow keep
```

不带参数且当前是交互终端时，程序会逐项询问。没有交互终端时必须写全 `--data` 和 `--budget`。

| 参数或环境变量 | 作用 |
|---|---|
| `--data` | `.txt` 或 `.csv`。相对路径相对于主脚本所在目录 |
| `--budget` | 单预算对比的正整数 \(k\)，且不能超过 \(\|V\|\) |
| `--target-method 1` | 谱聚类目标，省略时使用 |
| `--target-method 2` | 超度最高的 \(\lceil 0.5\|V\|\rceil\) 个节点 |
| `--budget-overflow keep` | 仅当 \(\|T\|<k\)：保持 \(k\)，不足的种子从非目标节点补入 |
| `--budget-overflow shrink` | 仅当 \(\|T\|<k\)：把单预算改为 \(\|T\|\)。不改变前面的百分比扫描 |
| `HG_IM_TR1`、`HG_IM_TR2` | 超边阈值和节点阈值比例，缺省都是 `0.5` |
| `HG_IM_MAX_WORKERS` | 并行进程上限，程序本身最多 30 个。无效值会被忽略 |
| `HG_IM_OUTPUT_ROOT` | 结果根目录，缺省为当前工作目录下的 `exp_results` |
| `HG_IM_BASELINE_DIR` | 可选，指向包含四份基线文件的目录 |

进程内 BLAS 线程被设为 1，避免和外层进程池重复占用 CPU。

## 消融实验

`Ablation_HyperGraph_IM_IGA.py` 调用主脚本中的同一个 GA 引擎，比较五个变体。它固定 \(T_{r1}=T_{r2}=0.5\)、\(\lambda=1\)、种群 128、代数 200、每组 30 次，不读取 `HG_IM_TR1` 和 `HG_IM_TR2`，也不运行启发式或三种文献基线。

```powershell
python Ablation_HyperGraph_IM_IGA.py path\to\hypergraph.txt 20 2
```

三个位置参数依次是数据文件、正整数 \(k\)、目标方式 `1` 或 `2`。目标方式可省略，省略时为谱聚类。这条命令里的相对路径相对于**当前工作目录**。不带参数时进入交互询问；交互模式下还可以按全图节点百分比确定预算，百分比换算与主扫描相同。

五个变体共用锦标赛、两点交叉和 \(\lceil 0.05P\rceil\) 个精英。后一档只增加表中这一项：

| 变体 | 相对前一档增加的内容 |
|---|---|
| GA | 均匀初始化，固定交叉和变异概率，均匀变异 |
| GA-Init | 三分混合初始化 |
| GA-Init-Adaptive | 自适应交叉概率和变异概率 |
| CSG-GA | 目标邻居感知变异；交叉留下的空位从全图未使用节点补足 |
| CSG-GA-TargetNode | 交叉留下的空位只从尚未入选的目标节点补足 |

同一预算、同一次重复共用种子 `42 + k×100 + run_index`。因为包含 TargetNode 变体，请求的 \(k>|T|\) 时程序报错并退出，不会缩小预算，也不会改从非目标节点补齐。`HG_IM_MAX_WORKERS` 必须是正整数，缺省按 30 解释，实际进程数不超过 30。

## 传播模型与适应度

节点阈值和超边阈值分别为

\[
\theta_v=\lceil d(v)\cdot T_{r2}\rceil,\qquad \theta_e=\lceil |e|\cdot T_{r1}\rceil.
\]

\(d(v)\) 是节点超度，\(|e|\) 是超边所含节点数，两个比例都在 \([0,1]\)。代码按参数的十进制表示转换成精确有理数后再向上取整。阈值为 0 的节点或超边在传播开始时即激活。

传播是确定性的单调阈值闭包：激活种子以及阈值为 0 的节点和超边；节点激活后累计其关联超边的已激活端点，达到阈值则激活超边；超边激活后累计其节点的已激活关联超边，达到阈值则激活节点。两个队列都空时停止，最终集合与队列内部顺序无关。

目标集为 \(T\)，其余节点为 \(\overline T\)。种子集 \(S\) 的适应度为

\[
f(S)=\frac{|A(S)\cap T|}{|T|}-\lambda\frac{|A(S)\cap\overline T|}{|\overline T|}.
\]

\(A(S)\) 是最终激活节点集。主实验和消融都取 \(\lambda=1\)。\(|T|=0\) 或 \(|\overline T|=0\) 时适应度返回 0。三种文献基线要求目标集是节点集的非空真子集。

同时报告的指标：

| 指标 | 定义 |
|---|---|
| 目标覆盖率 | \(\|A\cap T\|/\|T\|\) |
| 非目标激活率 | \(\|A\cap\overline T\|/\|\overline T\|\) |
| 非目标抑制率 | \(1-\) 非目标激活率 |
| 总传播比例 | \(\|A\|/\|V\|\) |
| 新激活目标比例 | 目标覆盖率 \(-\|S\cap T\|/\|T\|\) |

主实验和消融的标准差是 NumPy 默认的总体标准差，分母为 \(n\)。基线包 `run_benchmark.py` 的汇总使用样本标准差；只运行 1 次时该标准差留空。

## 目标节点与 CSG-GA

| 选项 | 规则 |
|---|---|
| 方式 1 | 归一化超图谱聚类，最多 8 个社区，用特征间隙选择社区数且不少于 2。取节点数不超过 \(0.3\|V\|\) 的最大社区；若都超过，取最接近该上限的社区 |
| 方式 2 | 超度降序取前 \(\lceil 0.5\|V\|\rceil\) 个节点。超度相同时按内部 ID 的字符串降序，字符串比较不是数值比较 |

谱聚类使用关联矩阵。小图走稠密对称分解，较大图用固定初始向量的稀疏特征求解。求解失败会中止。

CSG-GA 的个体是从全图取的 \(k\) 个互异节点，不要求全部属于 \(T\)。默认种群 \(P=128\)，代数 200，锦标赛规模 3，精英比例 \(0.05\)。每代保留 \(\lceil 0.05P\rceil\) 个精英并沿用其适应度；128 个个体时保留 7 个，其余位置由新后代填满，每个新后代只评价一次。

初始化把种群分成均匀随机、超度偏好和目标邻居偏好三份。后两份用 softmax 无放回抽样，每个个体的温度在 \([0.1,1]\) 上均匀抽取。同一节点通过多条超边连到同一个目标节点时，目标邻居只计一次。

交叉是两点交叉，两个切点可以取到 \(k\)，因此最后一个基因位可以被交换。交叉后保留不重复的合法节点，不足 \(k\) 时从尚未使用的全图节点均匀补足。种群收敛度是个体集合两两 Jaccard 相似度的均值。自适应概率为

\[
p_c=0.5+0.4(1-c),\qquad p_m=0.1+0.4c,
\]

其中 \(c\in[0,1]\) 是收敛度。智能变异先按 \(1/(n_T(v)+1)\) 选择被替换基因，再按目标邻居数对候选节点做温度为 0.5 的 softmax 抽样。候选优先来自尚未入选的目标节点；目标节点用完后改为全图剩余节点。

原始 GA 使用同一引擎，只关闭三项改进：全图均匀初始化、固定 \(p_c=0.9\)、\(p_m=0.1\)、均匀随机替换一个基因。

GA 第 \(i\) 次（从 0 计）的随机种子是 `base_seed + k×100 + i`。单预算对比的 `base_seed` 为 42。表中的适应度、覆盖率和抑制率是全部成功重复的算术平均；单独导出的代表种子是其中适应度最高的一次。一组重复里只要有一次失败、缺失、种子重复或出现非有限数值，该组就中止，不把失败记为 0，也不剔除后继续平均。诊断 JSON 写到该次结果目录的 `errors/`。

## 对比算法

单预算对比和多预算扫描使用同一组算法、同一传播模型和同一适应度。三种文献算法由当前实验脚本加载，并使用该脚本自己的双阈值传播计算最终 \(f(S)\)。选种可以使用各自的代理分数；代理分数单独保存，不写入结果表的适应度。

| 名称 | 重复次数 | 选种规则 |
|---|---|---|
| CSG-GA | 30 | 上一节的完整 GA |
| GA | 30 | 均匀初始化、固定概率、均匀变异 |
| RA | 30 | 打乱全图节点后取前 \(k\) 个；每次重复只抽一套 |
| HD | 1 | 超度降序取前 \(k\) 个；超度相同保持节点加入超图的顺序 |
| NC | 1 | 全图不同邻居数降序取前 \(k\) 个 |
| PR | 1 | 每条超边展开成团，在投影图上计算 \(\alpha=0.85\) 的 PageRank |
| AHD、ANC、APR | 1 | 每选一个节点就做一次阈值传播，再在尚未激活的节点和超边上重算超度、邻居数或 PageRank。全图已经激活时，从剩余合法节点确定性补齐至恰好 \(k\) 个种子 |
| PSO | 30 | 离散集合粒子群。128 个粒子、200 轮，\(w=0.8\)、\(c_1=c_2=2\)。速度保存“删一个节点、加一个节点”的替换；只有该替换在当前种子集中仍可执行时，才以概率 \(w\) 留到下一轮。认知项和社会项各以 \(c/(1+c)\) 的概率提出一次替换 |
| HEDV-Greedy-T | 1 | 一跳期望贪心，恰好 \(k\) 个节点。\(\beta=0.01\)，候选范围为全图 |
| HyperIM-SS-T | 30 | 分层反向可达采样。每组 2000 条，概率模式 `paper_ln_capped` |
| TCI-Projection | 1 | 二部投影上的静态集体影响。\(L=7\)，\(\ell=2\)，候选范围为全图 |

HEDV 的一跳期望使用目标权重 \(1/|T|\) 和非目标权重 \(-\lambda/|\overline T|\)。HyperIM-SS-T 保留分层与反向可达集，默认概率超过 1 时截断为 1，并分别从目标和非目标采样；它使用固定样本数。TCI 先做无权 2-section 投影，分数为两个诱导子图上的集体影响之差。引用时使用 HEDV-Greedy-T、HyperIM-SS-T、TCI-Projection 这三个名称，并写明上述适应。

## 文献适应算法

这三个实现都不是原作者源码。选种代理与双阈值传播不同；主实验表格中的适应度是代理选出种子之后，再用双阈值传播计算的 \(f(S)\)。

| 代码中的名称 | 代码中写明的来源 | 代码中写明的适应 |
|---|---|---|
| HEDV-Greedy-T | Wang、Pan、Tang，*Mathematics* 12(7):1041，2024，[DOI 10.3390/math12071041](https://doi.org/10.3390/math12071041) 的式 (2) 与 Algorithm 2 | 保留一跳接触概率和贪心。总影响改为目标覆盖减去 \(\lambda\) 倍非目标激活。\(\beta\) 与 \(T_{r1},T_{r2}\) 相互独立。每轮重算全部剩余候选，不使用 CELF |
| HyperIM-SS-T | Zhang 等，arXiv:[2406.01911v1](https://arxiv.org/html/2406.01911v1) | 按该预印本的分层反向可达思想独立实现。概率超过 1 时截断，每一层使用精确二项抽样，目标和目标外各抽固定数量的根，带符号覆盖并逐轮比较全部候选。它不使用自适应停止规则，也不是 2025 年期刊版本或 HyperIM_BRR 的逐项复现，更不是双阈值传播的无偏估计 |
| TCI-Projection | Zhang、Wang、Pei，*Physica D* 446:133677，2023，[DOI 10.1016/j.physd.2023.133677](https://doi.org/10.1016/j.physd.2023.133677)，公开全文见 [arXiv:2202.05499v1](https://arxiv.org/html/2202.05499v1) 式 (17)–(18) | 在无权 2-section 投影上做静态集体影响。默认候选是全图节点；不在对应诱导子图中的节点，其集体影响项取 0。底层另有 `paper_non_targets` 候选规则，主实验不使用它 |

## 独立对照入口

`targeted_hyperim_baselines/targeted_hyperim_baselines/run_benchmark.py` 用独立子进程串行运行 HEDV-Greedy-T、HyperIM-SS-T、TCI-Projection 和 CSG-GA。它不代替根目录主实验。数据文件由调用者提供：

```powershell
Push-Location targeted_hyperim_baselines\targeted_hyperim_baselines
python run_benchmark.py --data D:\data\hypergraph.txt --targets-json D:\data\targets.json --budgets 10 20 --repeats 30 --tr1 0.5 --tr2 0.5 --lam 1 --beta 0.01 --rr-per-group 2000 --ga-population 128 --ga-generations 200
Pop-Location
```

目标 JSON 可以是原始节点 ID 列表，也可以是 `{"original_ids": [...]}`。不传 `--targets-json` 时，默认用超度前 50% 构造目标，也可改为 `--target-method spectral`。加入 `Exact-Target-Greedy` 时，该算法直接用双阈值传播逐轮选种。含 CSG-GA 时 `--lam` 必须为 1。

默认把结果写到该目录下新的 `benchmark_results/<时间戳>/`。`--out` 指定的目录必须尚不存在。一次失败会写 `INCOMPLETE.json` 并停止，不为未完成的重复发布均值。正常结束写 `COMPLETE.json`、`runs.jsonl`、`summary.csv`、`summary.json` 和 `operation_counts.csv`。汇总里的标准差是样本标准差；只运行 1 次时留空。算法时间包含该方法自己的预处理、选种和统一最终评价，不包含读文件、导入、启动进程、定义目标和绘图。

## 结果文件

结果默认写到当前工作目录的 `exp_results/<实验名>/<数据集名>/<时间戳>_<随机后缀>/`。主实验的实验名是脚本名，消融的实验名是 `Ablation`。设置 `HG_IM_OUTPUT_ROOT` 可改根目录。每次运行使用新目录。这些结果目录由运行时生成，仓库里没有预置结果。

主实验正常结束时主要包括：

| 文件 | 内容 |
|---|---|
| `COMPLETE.json` | 成功标记。失败时写 `INCOMPLETE.json` 并继续抛出异常 |
| `experiment_config.json` | \(k\)、目标定义、阈值、\(\lambda\)、GA/PSO 参数、文献基线参数和扫描比例 |
| `hypergraph_stats.json`、`target_nodes.json`、`node_id_mapping.json` | 超图规模、原始目标 ID、内外 ID 对照 |
| `metrics_definition.json` | 指标公式 |
| `comparative_summary.csv`、`comparative_summary.json` | 单预算对比 |
| `budget_sweep.csv`、`budget_sweep_all_runs.csv` | 扫描均值和逐次结果 |
| `seeds/` | 代表种子及逐次种子，均为原始节点 ID |
| `figures/` | 多预算折线图、单预算柱状图、CSG-GA 收敛曲线 |
| `console_log.txt` | 本次终端输出 |

目录中出现早期文件并不表示运行成功。主实验以 `COMPLETE.json`、汇总表和配置为准。已完成的预算点会先保存逐次记录。

消融结果使用同一套目录规则，另外写有 `ablation_summary.csv`、`ablation_summary.json`、`ablation_all_runs.csv`、`improvement_over_original.csv`、五个变体各自的逐次 CSV、`convergence_mean.csv`、`convergence_runs/`、`seeds/` 和 `figures/`。消融不以 `COMPLETE.json` 作为完成标记，以正常退出和完整汇总为准。

## 代码位置

| 内容 | 代码 |
|---|---|
| 超图、阈值 | `Hypergraph.add_edge`、`compute_thresholds` |
| 谱聚类与目标集 | `spectral_clustering`、`define_target_simple`、`define_target_top_hyperdegree` |
| 双阈值传播 | `activation_rule`、`evaluate_influence` |
| 适应度 | `compute_fitness` |
| CSG-GA | `run_genetic_algorithm`、`initialize_population`、`adaptive_probabilities`、`crossover`、`intelligent_mutation` |
| 重复均值与失败中止 | `run_improved_ga_with_repeats`、`experiment_support.require_successful_runs` |
| 预算换算 | `experiment_support.percentage_seed_budget` |
| 消融差异 | `Ablation_HyperGraph_IM_IGA.py` 中五个变体的初始化、自适应开关、变异和交叉补位 |
| 三种文献基线 | `hedv_targeted.py`、`hyperim_targeted.py`、`tci_projection.py` |

## 公开说明

本仓库目前没有 `LICENSE` 文件。把代码放到公开的 GitHub 仓库，并不由此授予他人使用、修改或再分发的许可。若希望采用某种开源许可，需要另行加入许可证文件。
