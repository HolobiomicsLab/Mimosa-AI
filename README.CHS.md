<div align="center">
<br>

<img src="./docs/images/logo_mimosa.png" width="22%" style="border-radius: 8px;" alt="Mimosa-AI logo — self-evolving multi-agent AI framework for autonomous scientific research (Holobiomics Lab, CNRS)">

</div>

<h1 align="center">Mimosa-AI — 面向自主科学研究的自进化多智能体框架</h1>


<p align="center">
  <a href="./README.md">English</a> &nbsp;|&nbsp;
  <a href="./README.CHS.md">简体中文</a> &nbsp;|&nbsp;
  <a href="./README.CHT.md">繁體中文</a> &nbsp;|&nbsp;
  <a href="./README.JPN.md">日本語</a> &nbsp;|&nbsp;
  <a href="./README.KOR.md">한국어</a>
</p>

<p align="center">
    <em>面向自主科学研究的自进化多智能体框架 —— LLM 驱动的工作流合成、质量-多样性进化搜索、MCP 工具自动发现。</em>
</p>

<p align="center">
    <a href="https://arxiv.org/abs/2603.28986"><img src="https://img.shields.io/badge/arXiv-2603.28986-b31b1b.svg?logo=arxiv&style=flat-square&logoColor=white" alt="arXiv Preprint"></a>
    <a href="https://doi.org/10.48550/arXiv.2603.28986"><img src="https://img.shields.io/badge/DOI-10.48550%2FarXiv.2603.28986-blue?style=flat-square" alt="DOI"></a>
    <a href="https://holobiomicslab.cnrs.fr/"><img src="https://img.shields.io/badge/website-holobiomicslab.cnrs.fr-4caf82?style=flat-square&logo=globe&logoColor=white" alt="website"></a>
</p>

<p align="center">
    <a href="https://github.com/HolobiomicsLab/Mimosa-AI/stargazers"><img src="https://img.shields.io/github/stars/HolobiomicsLab/Mimosa-AI?style=social" alt="GitHub Stars"></a>&nbsp;
    <a href="https://opensource.org/licenses/Apache-2.0"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg?style=flat-square" alt="License: Apache 2.0"></a>
</p>

---


https://github.com/user-attachments/assets/744d2c34-4ac3-415c-bd8c-3454cd502271


---

## TL;DR

Mimosa-AI 是一个**面向自主科学研究的开源 Python 框架**:它为**每个任务编写定制的多智能体工作流**,在沙箱中运行它,并对照多个独立视角核查智能体的实际行为;并且当你要求它学习时,它会以**质量-多样性 (Quality-Diversity)** 搜索跨代进化工作流,以找到该任务的最优工作流。

工作流以纯 Python 形式输出 —— 无 DSL、无 YAML —— 因此任何一代都可以被检视、对比或独立重新执行。Policy/BT 验证器将每次运行的工作空间产物与之前所有世代进行比较:必需的复现脚本须能重新生成输出,一个缓存的确定性 Python 比较策略裁决每一对(目标相关的图像可化解平局),累积的成对判定汇入正则化 Bradley–Terry 锦标赛,使所有世代的奖励保持最新。每一代都连同其谱系和生成它的精确 LLM 提示一并落盘。

## 自动安装

在终端中运行:

```bash
curl https://raw.githubusercontent.com/HolobiomicsLab/Mimosa-AI/refs/heads/mimosa_v2/auto-install.sh | bash
```

注意: 这将自动安装并启动我们的配套项目 `Toolomics` 和 `Perspicacité`。

手动安装请参见: [手动安装](##手动安装)

## Web 界面

安装完成后,在浏览器中打开 `http://localhost:5173/` 即可访问 Web 界面。

<p align="center">
  <img src="./docs/images/interface.png" alt="Mimosa web interface" width="80%">
</p>


---

## 在代谢组学上的演示 (V1)

此演示使用 V1 版本完成，即将更新。

<p align="center">
    <em>Mimosa-AI 自主重建了 <a href="https://www.researchgate.net/publication/323525305_Bioactivity-Based_Molecular_Networking_for_the_Discovery_of_Drug_Leads_in_Natural_Product_Bioassay-Guided_Fractionation">Nothias et al. (2018)</a> 的 LC-MS/MS 分子网络流水线 —— 对 <code>.mzML</code> 文件进行特征检测(MZmine / OpenMS / matchms 类工具栈 —— 由智能体自行选择)、对齐与经典分子网络构建(GNPS 风格的余弦聚类)。</em>
</p>

https://github.com/user-attachments/assets/dcd04ade-9c43-44a8-b3e3-a999d3dc895d

复现得到的网络在聚类层面与论文所报告的拓扑相吻合,输出为可在 Cytoscape 中加载的 `.graphml` 文件,以及对应的特征定量表。范围说明:此处仅复现**分子网络**阶段 —— 原研究中的生物活性导向分离、人工注释审核以及库匹配(GNPS / SIRIUS / CSI:FingerID)不在本次自主运行的范围内。

<p align="center">
  <img src="./docs/images/network.png" alt="LC-MS/MS molecular network autonomously reproduced by Mimosa-AI — GNPS-style cosine clustering exported as Cytoscape GraphML" width="80%">
</p>

---


## 工作原理

五层架构,通过小型 dataclass 模式串联 —— 完整细节见 [`docs/concepts/architecture.md`](./docs/concepts/architecture.md)。

<p align="center">
  <img src="./docs/images/mimosa_overall.jpg" alt="Mimosa-AI architecture: planner, MCP tool manager, evolution engine, sandboxed SmolAgents workflow runner, policy-BT verifier" width="90%">
</p>

| 层级 | 组件 | 作用 |
|-------|-----------|--------------|
| 0 | **Planner** *(可选,仅 `--goal` 使用)* | 将高层目标分解为离散任务。 |
| 1 | **ToolManager + Perspicacité** | 在配置的地址/端口范围内发现 MCP 工具;可选地拉取文献片段。 |
| 2 | **EvolutionEngine** | 合成工作流并跨代进化它(见下文)。 |
| 3 | **WorkflowRunner** | 在沙箱中运行所合成的 Python 工作流,使用 Hugging Face [SmolAgents](https://github.com/huggingface/smolagents)(`LocalPythonExecutor` 配合 AST 白名单),并共享 LangGraph 状态。 |
| 4 | **PolicyBTVerifierEvaluator** | Policy/BT 验证器:复现门控 → LLM 侦察与模式适配器 → 单一缓存确定性比较策略(视觉平局裁决)→ 正则化 Bradley–Terry 奖励。驱动下一次变异。 |

### 进化循环 —— 真正在进化的是什么

工作流是**完整的 Python 程序**,作为源代码被变异。**代码即基因型 (code-as-genotype)** 是工作流文件;表现型是它在工作空间中产生的任何东西。

- **选择:质量-多样性归档** —— **非结构化归档**(单一名单,而非离散网格),种群规模上限 20,以单一标量化目标 `qd_score = (1−w)·quality + w·novelty`(`w = novelty_weight = 0.25`)评分;满员时淘汰 `qd_score` 最低的成员。**新颖性搜索 (novelty search)** 使用**基因型嵌入 (genotype embedding)** 行为描述符——对工作流生成源代码做 L2 归一化的嵌入(默认使用本地 `all-MiniLM-L6-v2`,可选 OpenAI `text-embedding-3-small`)——上的余弦距离 k-NN(`k=15`)。父代通过子代数量倒数轮盘抽取,使归档分布开来(`MAX_CHILDREN_PER_PARENT = 8`)。
- **交叉** —— 默认约 40% 的代次以强者优先的方式组合两个父代,子代智能体数量上限取最高父代的智能体数。
- **冷启动** —— 当归档为空时,会基于相似度过滤,从磁盘上过往运行进行扫描(MiniLM 余弦相似度 ≥ 0.8)以种子化搜索。有用的工作流可在任务之间迁移。

完整机制:[`docs/concepts/evolution-engine.md`](./docs/concepts/evolution-engine.md)。

### 验证器 —— 分数究竟意味着什么

每次运行后,**Policy/BT 验证器**(`sources/evaluators/policy_bt_verifier/`,`verifier_kind = "policy_bt"`)评估工作空间:

1. **复现契约** —— 每个世代必须提供能重新生成其输出的 shell 脚本(并安装依赖)。脚本缺失或无效的世代不合格:奖励为 0,反馈会指出所需的修正。默认开启的重新执行会在验证器持有的副本上、在无 API 密钥的全新虚拟环境中重跑该脚本,并先把旧输出移开。
2. **侦察与适配器** —— 一次 LLM 侦察盘点产物,并仅依据目标确定比较判据及其阶段顺序;逐模式适配器把每个工作空间归一化为共同表示(未知 → `null`,绝不伪造失败)。
3. **成对比较策略** —— 一个缓存的确定性 Python 策略在受限解释器中比较每对世代,并进行逆序、自比较与确定性检查;最早的决胜判据阶段获胜。平局时,若两侧都有目标相关图像,则交由视觉模型裁决——仅当两种呈现顺序一致时才采纳,否则维持平局。
4. **Bradley–Terry 奖励** —— 全部成对判定汇入整个任务会话的正则化 Bradley–Terry 拟合;奖励是当前击败中立强度对手的概率,**每次评估后所有世代的评分都会刷新**。首个合格世代从 0.5 起步。

变异器由**基于证据的文本梯度**驱动——失败优先,按本世代最早落后的阶段排序,附实测证据,不含分数或策略代码。此前的混合时序阶梯通道(`verifier_kind = "hybrid"`)与已弃用的多源逐声明验证器(`"legacy"`)仍可通过配置选择,但运行默认使用 `policy_bt`。

完整流水线:[`docs/concepts/evaluation-pipeline.md`](./docs/concepts/evaluation-pipeline.md)。

## 基准测试 (V2)

**ScienceAgentBench**（102 个任务）上的主要对比结果。SOLO 和 ONESHOT / DRAFT 的结果为三次运行的平均值。

| 模式 | 成功率 | CBS | 单任务成本 |
| --- | ---: | ---: | ---: |
| SOLO（三次运行平均） | 29.4 % | 0.921 | $0.12 |
| ONESHOT / DRAFT（三次运行平均） | 34.3 % | 0.874 | $0.28 |
| **DARWIN** | **47.1 %** | **0.940** | **$3.49** |
| REDRAW | 42.2 % | 0.883 | $5.11 |
| GREEDY | 40.2 % | 0.908 | $3.95 |

## 基准测试 (V1)

在 **ScienceAgentBench**(102 个任务,`task` 模式 —— 规划层被绕过,因此工作流合成与精化以隔离方式进行评估)上进行评估:

| 模式                                    | 成功率       | CBS | 单任务成本   |
| --------------------------------------- | ------------ | --------- | ----------- |
| DeepSeek-V3.2 single-agent              | 38.2 %       | 0.898     | $0.05       |
| DeepSeek-V3.2 one-shot multi-agent      | 32.4 %       | 0.794     | $0.38       |
| **DeepSeek-V3.2 iterative-learning**    | **43.1 %**   | **0.921** | **$1.70**   |

> **在 ScienceAgentBench 上,DeepSeek-V3.2 迭代学习取得 43.1% 成功率 —— 相较单智能体基线提升 +4.9 个百分点,单任务成本 $1.70。**

> 在 ScienceAgentBench 上使用 DeepSeek-V3.2 时,迭代学习提升了 GPT-4o 的表现,但在 Claude Haiku 4.5 上出现了边际退化 —— 与模型相关的行为在[手稿](https://arxiv.org/abs/2603.28986)中有详细分析。PaperBench 结果见 [`docs/papers_bench_evaluation.md`](./docs/papers_bench_evaluation.md)。

---

## 手动安装

### 1. 暴露 MCP 工具

Mimosa 会发现配置中地址/端口范围内可达的任意 MCP 服务器(默认 `0.0.0.0:5000–5100`)。

- **最简路径:**安装我们的配套平台 **[Toolomics](https://github.com/HolobiomicsLab/toolomics)** —— 每个工作空间一个 MCP shell 沙箱,智能体按需安装科研依赖(同一工作空间的后续运行可复用已安装的工具);此外提供预构建的 MCP 服务以暴露常见科研工具栈,并附带共享工作空间管理与规范化的注册流程。
- **自带方案:**将 `discovery_addresses` 指向任意可达的 MCP 服务器 —— `fastmcp` 脚本、ToolHive、第三方 MCP 容器。Toolomics 并非必需;参见 [`docs/concepts/tools-and-mcp.md`](./docs/concepts/tools-and-mcp.md#operating-without-toolomics)。

### 2. 安装 Mimosa

```bash
pip install uv
git clone https://github.com/HolobiomicsLab/Mimosa-AI.git
cd Mimosa-AI
uv sync
# 然后运行:
uv run main.py
```

**或安装为独立的 `mimosa` 命令**,可从任意目录使用:

```bash
uv tool install git+https://github.com/HolobiomicsLab/Mimosa-AI.git   # 或: uv tool install /path/to/Mimosa-AI
mimosa
```

以此方式安装时,设置保存至 `~/.config/mimosa/config.json`(由引导向导写入,每次运行自动加载),API 密钥可存放在 `~/.config/mimosa/.env`,运行时状态(记忆、工作流、运行胶囊)存放于 `~/.local/share/mimosa/`。仓库检出保留历史布局:`config_default.json` 和状态目录位于检出目录内。

完整快速开始:[`docs/getting-started/quickstart.md`](./docs/getting-started/quickstart.md)。

### 3. (可选)通过 Perspicacité 进行科学接地

[Perspicacité](https://github.com/HolobiomicsLab/Perspicacite-AI) 将工作流合成和 Source A 声明接地到文献中。当它在运行时,Mimosa 会自动接入。

```bash
git clone https://github.com/HolobiomicsLab/Perspicacite-AI.git && cd Perspicacite-AI
export DEEPSEEK_API_KEY="xxxxx" # 导出你的 API 密钥;也支持 anthropic 和 openrouter
uv run perspicacite -c config.yml serve
```

---

## Web 界面(Observatory)

Mimosa 本身仅提供 CLI;**Observatory** 是一个可选的本地 Web 界面
(FastAPI + React),用于呈现一次运行产生的内容——演化谱系树、回放、
工作区,以及一个配置/启动流程——让你可以直观查看和检视演化过程,
而不必翻阅日志。它是一个单人使用、仅限本地(localhost)的工具,
不含身份验证;请勿将其暴露在共享或公共网络上。

```bash
cd webui && ./deploy.sh    # 安装依赖,启动后端 + 前端; 打开 http://localhost:5173
```

详细说明、环境变量与完整 API 列表参见:
[`webui/README.md`](./webui/README.md)。

---

## 审计追踪与回放

参见:[`docs/usage/transparency.md`](./docs/usage/transparency.md)、[`docs/usage/workspace.md`](./docs/usage/workspace.md)。

---

## 配置

参见:[`docs/reference/configuration.md`](./docs/reference/configuration.md)。

---

## 评估

每个基准的配置细节:[`docs/science_agent_bench_evaluation.md`](./docs/science_agent_bench_evaluation.md)、[`docs/papers_bench_evaluation.md`](./docs/papers_bench_evaluation.md)。

---

## 通知与遥测

- **Pushover** —— 将实时进度推送到你的手机。设置 `PUSHOVER_USER` 与 `PUSHOVER_TOKEN`。详情:[`docs/usage/notifications.md`](./docs/usage/notifications.md)。
- **Langfuse** —— 对每次 LLM 调用进行 span 级别的追踪。在 Langfuse 仓库中执行 `docker compose up -d`,然后将 `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_PRIVATE_KEY` 添加到 `.env`。仪表盘位于 `http://localhost:3000`。详情:[`docs/usage/telemetry.md`](./docs/usage/telemetry.md)。

---

## 相关工作

Mimosa-AI 处于一条规模虽小但活跃的 LLM 驱动程序搜索与自主研究系统的脉络中。我们并不声称取代其中任何一个 —— 它们回答的是不同的问题:

| 项目 | 作用 | Mimosa 的差异 |
|---------|--------------|--------------------|
| [Sakana AI Scientist](https://github.com/SakanaAI/AI-Scientist) | 机器学习领域的端到端论文生成 | Mimosa 以 QD + 验证器对**每任务的工作流合成**进行优化,而非完整论文生成 |
| [DiscoPOP](https://github.com/SakanaAI/DiscoPOP) (Lange et al. 2024) | LLM 驱动的偏好优化算法发现 | 同样的"LLM 作为代码变异算子"范式;Mimosa 将其应用于多智能体工作流代码,而非损失函数 |
| [FunSearch](https://github.com/google-deepmind/funsearch) (Romera-Paredes et al. 2024) | 在 LLM 指导下对 Python 函数进行的进化搜索 | Mimosa 进化的是完整的多智能体程序,并以可审计的确定性验证器(Policy/BT 锦标赛)替代单一适应度函数 |
| [ELM](https://github.com/CarperAI/OpenELM) (Lehman et al. 2022) | 由 LLM 中介的代码质量-多样性 | 最接近的 QD 祖先;Mimosa 的行为描述符是工作流代码的领域无关嵌入,而非手工设计的领域特定描述符 |
| AIDE | 在类 Kaggle 任务上的自动化 ML 流水线 | Mimosa 面向更广泛的科学复现(ScienceAgentBench、PaperBench、实验室数据),并提供可审计的确定性验证器 |

若你在发表对比性工作,[手稿](https://arxiv.org/abs/2603.28986)中包含详细的定位说明。

---

## 完整文档

```bash
uvx --with mkdocs-material mkdocs serve   # 实时预览,访问 http://localhost:8000
uvx --with mkdocs-material mkdocs build   # 生成静态 HTML 至 ./site
```

站点配置:[`mkdocs.yml`](./mkdocs.yml)。索引:[`docs/index.md`](./docs/index.md)。

---

## 贡献

欢迎补丁、MCP 工具、评估器以及新的声明源。请从 [`CONTRIBUTING.md`](./CONTRIBUTING.md)、[Developer guide](./docs/DEVELOPER_GUIDE.md) 以及 [`CLA/`](./CLA/) 中的贡献条款开始。

---

## 许可证

Apache 2.0。请参见 [`NOTICE`](./NOTICE)、[`docs/licensing-notes.md`](./docs/licensing-notes.md) 以及 [`CLA/`](./CLA/) 文件夹中的贡献条款。

---

## 引用本工作

<p align="center">
<em><a href="https://arxiv.org/abs/2603.28986">Mimosa Framework: Toward Evolving Multi-Agent Systems for Scientific Research</a></em><br>
M. Legrand, T. Jiang, M. Feraud, B. Navet, Y. Taghzouti, F. Gandon, E. Dumont, L.-F. Nothias — <em>arXiv:2603.28986, 2026</em> — <a href="https://doi.org/10.48550/arXiv.2603.28986">DOI</a>
</p>

```bibtex
@article{legrand2026mimosa,
  title         = {Mimosa Framework: Toward Evolving Multi-Agent Systems for Scientific Research},
  author        = {Legrand, Martin and Jiang, Tao and Feraud, Matthieu and Navet, Benjamin
                   and Taghzouti, Yousouf and Gandon, Fabien and Dumont, Elise and Nothias, Louis-F{\'e}lix},
  journal       = {arXiv preprint arXiv:2603.28986},
  year          = {2026},
  eprint        = {2603.28986},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI}
}
```
