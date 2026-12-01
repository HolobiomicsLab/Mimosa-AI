<div align="center">
<br>

<img src="./docs/images/logo_mimosa.png" width="22%" style="border-radius: 8px;" alt="Mimosa-AI logo — self-evolving multi-agent AI framework for autonomous scientific research (Holobiomics Lab, CNRS)">

</div>

<h1 align="center">Mimosa-AI — 자율 과학 연구를 위한 진화형 멀티에이전트 프레임워크</h1>

<p align="center">
  <a href="./README.md">English</a> &nbsp;|&nbsp;
  <a href="./README.CHS.md">简体中文</a> &nbsp;|&nbsp;
  <a href="./README.CHT.md">繁體中文</a> &nbsp;|&nbsp;
  <a href="./README.JPN.md">日本語</a> &nbsp;|&nbsp;
  <a href="./README.KOR.md">한국어</a>
</p>

<p align="center">
    <em>자율 과학 연구를 위한 자기 진화형 멀티에이전트 프레임워크 — LLM 기반 워크플로우 합성, Quality-Diversity 진화 탐색, MCP 도구 자동 탐색.</em>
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

Mimosa-AI는 **자율 과학 연구를 위한 오픈소스 Python 프레임워크**입니다. **태스크마다 맞춤형 멀티에이전트 워크플로우를 작성**하고 이를 샌드박스에서 실행한 뒤, 에이전트가 실제로 수행한 작업을 독립적인 관점들에 비추어 검증하고, **Quality-Diversity** 기반 탐색을 통해 세대를 거쳐 워크플로우를 진화시켜 해당 태스크에 최적인 워크플로우를 찾아냅니다.

워크플로우는 순수 Python으로 출력됩니다 — DSL 없이, YAML 없이 — 그래서 어떤 세대든 검사하거나 비교하거나 단독으로 다시 실행할 수 있습니다. Policy/BT 검증기는 각 실행의 워크스페이스 산출물을 이전의 모든 세대와 비교합니다. 필수 재현 스크립트가 출력을 재생성하고, 캐시된 단일 결정론적 Python 비교 정책이 각 쌍을 판정하며(목표 관련 이미지가 동점을 가리기도 함), 누적된 쌍 판정은 정규화된 Bradley–Terry 토너먼트에 피팅되어 모든 세대의 보상을 항상 최신으로 유지합니다. 모든 세대는 그 계보와 해당 코드를 생성한 정확한 LLM 프롬프트와 함께 디스크에 저장됩니다.

## 자동 설치

터미널에서 실행하세요:

```bash
curl https://raw.githubusercontent.com/HolobiomicsLab/Mimosa-AI/refs/heads/mimosa_v2/auto-install.sh | bash
```

참고: 이 명령은 동반 프로젝트인 `Toolomics`와 `Perspicacité`를 자동으로 설치하고 구동합니다.

수동 설치는 [수동 설치](##수동-설치)를 참조하세요.

---

## 웹 인터페이스

브라우저에서 `http://localhost:5173/`을 열어 웹 인터페이스에 접속하세요.

<p align="center">
  <img src="./docs/images/interface.png" alt="Mimosa web interface" width="80%">
</p>


---

## 대사체학 데모 (V1)

이 데모는 V1으로 수행되었으며 곧 업데이트될 예정입니다.

<p align="center">
    <em>Mimosa-AI는 <a href="https://www.researchgate.net/publication/323525305_Bioactivity-Based_Molecular_Networking_for_the_Discovery_of_Drug_Leads_in_Natural_Product_Bioassay-Guided_Fractionation">Nothias et al. (2018)</a>의 LC-MS/MS 분자 네트워킹 파이프라인 — <code>.mzML</code> 파일에 대한 피처 검출(MZmine / OpenMS / matchms 계열 도구 스택 — 에이전트가 직접 선택), 정렬, 그리고 고전적 분자 네트워킹(GNPS 스타일 코사인 클러스터링) — 을 자율적으로 재생성했습니다.</em>
</p>

https://github.com/user-attachments/assets/dcd04ade-9c43-44a8-b3e3-a999d3dc895d

재현된 네트워크는 논문에서 보고된 토폴로지와 클러스터 수준에서 일치하며, Cytoscape에서 바로 불러올 수 있는 `.graphml` 파일과 그에 대응하는 피처 정량 테이블로 출력됩니다. 범위 참고: 이 재현은 **분자 네트워킹** 단계만을 대상으로 하며, 원 연구에서 다룬 생리활성 기반 분획, 수동 어노테이션 검토, 라이브러리 매칭(GNPS / SIRIUS / CSI:FingerID)은 자율 실행 범위 밖입니다.

<p align="center">
  <img src="./docs/images/network.png" alt="LC-MS/MS molecular network autonomously reproduced by Mimosa-AI — GNPS-style cosine clustering exported as Cytoscape GraphML" width="80%">
</p>

---


## 작동 원리

다섯 개의 레이어가 작은 dataclass 스키마로 연결됩니다 — 전체 세부 사항은 [`docs/concepts/architecture.md`](./docs/concepts/architecture.md)를 참조하세요.

<p align="center">
  <img src="./docs/images/mimosa_overall.jpg" alt="Mimosa-AI architecture: planner, MCP tool manager, evolution engine, sandboxed SmolAgents workflow runner, policy-BT verifier" width="90%">
</p>

| 레이어 | 컴포넌트 | 역할 |
|-------|-----------|--------------|
| 0 | **Planner** *(선택, `--goal` 전용)* | 고수준 목표를 개별 태스크로 분해합니다. |
| 1 | **ToolManager + Perspicacité** | 설정된 주소/포트 범위에서 MCP 도구를 탐색하고, 선택적으로 문헌 스니펫을 가져옵니다. |
| 2 | **EvolutionEngine** | 워크플로우를 합성하고 세대를 거쳐 진화시킵니다(아래 참조). |
| 3 | **WorkflowRunner** | 합성된 Python 워크플로우를 Hugging Face [SmolAgents](https://github.com/huggingface/smolagents)(`LocalPythonExecutor` + AST 허용 리스트 방식) 샌드박스에서 실행하며, LangGraph 상태를 공유합니다. |
| 4 | **PolicyBTVerifierEvaluator** | Policy/BT 검증기: 재현 게이트 → LLM 정찰 및 스키마 어댑터 → 캐시된 단일 결정론적 비교 정책(시각 동점 결정) → 정규화된 Bradley–Terry 보상. 다음 변이를 추동합니다. |

### 진화 루프 — 실제로 무엇이 진화하는가

워크플로우는 **완전한 Python 프로그램**이며, 소스 코드 수준에서 변이됩니다. **코드를 유전자형으로 다루는 방식 (code-as-genotype)** 으로, 유전자형(genotype)은 워크플로우 파일이고 표현형(phenotype)은 워크스페이스에서 그것이 산출하는 모든 것입니다.

- **선택: Quality-Diversity 아카이브** — **비구조 아카이브**(이산 그리드가 아니라 단일 목록), 인구 상한 20, 단일 스칼라화 점수 `qd_score = (1−w)·quality + w·novelty` (`w = novelty_weight = 0.25`)로 평가하며, 가득 차면 가장 낮은 `qd_score` 멤버를 퇴출합니다. **참신성 탐색 (novelty search)** 은 **유전자형 임베딩 (genotype-embedding)** 행동 기술자 — 워크플로우의 생성 소스 코드를 L2 정규화한 임베딩(기본값은 로컬 `all-MiniLM-L6-v2`, 선택적으로 OpenAI `text-embedding-3-small`) — 상의 코사인 거리 k-NN(`k=15`)을 사용합니다. 부모는 자식 수의 역수에 비례하는 룰렛으로 선택되어 아카이브가 고르게 퍼지도록 합니다 (`MAX_CHILDREN_PER_PARENT = 8`).
- **교차** — 기본적으로 약 40%의 세대에서 두 부모를 결합하며, 강한 쪽이 먼저 적용되고, 자식은 가장 높은 부모의 에이전트 수로 상한이 정해집니다.
- **콜드 스타트** — 아카이브가 비어 있으면, 디스크의 과거 실행을 유사도 필터링(MiniLM 코사인 ≥ 0.8)으로 스캔하여 탐색을 시드합니다. 유용한 워크플로우는 태스크 간에 전이됩니다.

전체 메커니즘: [`docs/concepts/evolution-engine.md`](./docs/concepts/evolution-engine.md).

### 검증기 — 점수가 실제로 의미하는 것

각 실행 후, **Policy/BT 검증기**(`sources/evaluators/policy_bt_verifier/`, `verifier_kind = "policy_bt"`)가 워크스페이스를 평가합니다:

1. **재현 계약** — 각 세대는 출력을 재생성하는 셸 스크립트(의존성 설치 포함)를 반드시 제공해야 합니다. 스크립트가 없거나 유효하지 않은 세대는 부적격이며 보상은 0이고 피드백에 필요한 수정이 명시됩니다. 기본값으로 켜져 있는 재실행은 검증기가 소유한 복사본에서 API 키 없는 새 venv 안에서 스크립트를 다시 실행합니다(기존 출력은 사전에 치워둠).
2. **정찰과 어댑터** — 한 번의 LLM 정찰이 산출물을 목록화하고 목표만으로 비교 기준과 단계 순서를 고정합니다. 스키마별 어댑터가 각 워크스페이스를 공통 표현으로 정규화합니다(알 수 없음은 `null`. 조작된 패배가 아님).
3. **쌍별 비교 정책** — 캐시된 단일 결정론적 Python 정책이 제한된 인터프리터에서 각 쌍을 비교하며, 역순·자기 비교·결정론성 검사를 수행합니다. 가장 이른 결정적 기준 단계가 승리합니다. 동점일 때 양쪽에 목표 관련 이미지가 있으면 시각 모델이 판정합니다. 두 제시 순서가 일치할 때만 채택하고, 그렇지 않으면 동점이 유지됩니다.
4. **Bradley–Terry 보상** — 모든 쌍 판정이 태스크 세션 전체의 정규화된 Bradley–Terry 피팅에 들어가고, 보상은 중립 강도 상대를 이길 현재 확률입니다. **평가할 때마다 모든 세대의 평점이 갱신됩니다.** 첫 적격 세대는 0.5에서 시작합니다.

변이기는 **증거 기반 텍스트 그래디언트**에 의해 조종됩니다 — 패배를 먼저, 이 세대가 가장 이르게 뒤처진 단계 순으로 정렬하고, 실측 증거를 붙이며, 점수나 정책 코드는 담지 않습니다. 이전의 하이브리드 시간 사다리 방식(`verifier_kind = "hybrid"`)과 폐기된 다중 소스 클레임별 검증기(`"legacy"`)도 여전히 선택할 수 있지만, 실행 기본값은 `policy_bt`입니다.

전체 파이프라인: [`docs/concepts/evaluation-pipeline.md`](./docs/concepts/evaluation-pipeline.md).

## 벤치마크 (V2)

**ScienceAgentBench**(102개 태스크)의 주요 비교 결과입니다. 단일 에이전트와 멀티에이전트 단일 실행의 결과는 3회 실행의 평균입니다.

| 모드 | 성공률 | CBS | 태스크당 비용 |
| --- | ---: | ---: | ---: |
| 단일 에이전트(3회 평균) | 29.4 % | 0.921 | $0.12 |
| 멀티에이전트 단일 실행(3회 평균) | 34.3 % | 0.874 | $0.28 |
| **멀티에이전트 진화** | **47.1 %** | **0.940** | **$3.49** |
| 멀티에이전트 재샘플링 | 42.2 % | 0.883 | $5.11 |
| 멀티에이전트 탐욕적 진화 | 40.2 % | 0.908 | $3.95 |

## 벤치마크 (V1)

**ScienceAgentBench**(102개 태스크, `task` 모드 — 플래닝 레이어를 건너뛰어 워크플로우 합성 및 정제만을 독립적으로 평가)에서 평가했습니다:

| 모드                                    | 성공률 | CBS | 태스크당 비용 |
| --------------------------------------- | ------------ | --------- | ----------- |
| DeepSeek-V3.2 단일 에이전트              | 38.2 %       | 0.898     | $0.05       |
| DeepSeek-V3.2 원샷 멀티에이전트      | 32.4 %       | 0.794     | $0.38       |
| **DeepSeek-V3.2 반복 학습**    | **43.1 %**   | **0.921** | **$1.70**   |

> **ScienceAgentBench에서 DeepSeek-V3.2 반복 학습으로 43.1% 성공률 — 단일 에이전트 베이스라인 대비 +4.9 포인트, 태스크당 비용 $1.70.**

> ScienceAgentBench에서 DeepSeek-V3.2를 사용했을 때, 반복 학습은 GPT-4o에서는 성능을 향상시키지만 Claude Haiku 4.5에서는 미세한 성능 저하를 보입니다 — 모델 의존적 동작은 [논문](https://arxiv.org/abs/2603.28986)에서 분석합니다. PaperBench 결과는 [`docs/papers_bench_evaluation.md`](./docs/papers_bench_evaluation.md)를 참조하세요.

---

## 수동 설치

### 1. MCP 도구 노출

Mimosa는 설정의 주소/포트 범위(기본값 `0.0.0.0:5000–5100`)에서 도달 가능한 모든 MCP 서버를 탐색합니다.

- **가장 쉬운 경로:** 동반 플랫폼 **[Toolomics](https://github.com/HolobiomicsLab/toolomics)** 설치 — 워크스페이스별 MCP 셸 샌드박스로 에이전트가 필요할 때 과학 패키지를 설치할 수 있고, 일반적인 과학 도구 스택을 노출하는 사전 빌드된 MCP 서버, 공유 워크스페이스 관리, 그리고 새로운 MCP 등록을 위한 쉬운 흐름을 함께 제공합니다.
- **자체 도구 사용:** `discovery_addresses`를 도달 가능한 임의의 MCP 서버 — `fastmcp` 스크립트, ToolHive, 서드파티 MCP 컨테이너 — 로 지정하세요. Toolomics는 필수가 아닙니다. [`docs/concepts/tools-and-mcp.md`](./docs/concepts/tools-and-mcp.md#operating-without-toolomics)를 참조하세요.

### 2. Mimosa 설치

```bash
pip install uv
git clone https://github.com/HolobiomicsLab/Mimosa-AI.git
cd Mimosa-AI
uv sync
# 그런 다음 실행:
uv run main.py
```

**또는 독립형 `mimosa` 명령으로 설치**하여 어떤 디렉토리에서든 사용할 수 있습니다:

```bash
uv tool install git+https://github.com/HolobiomicsLab/Mimosa-AI.git   # 또는: uv tool install /path/to/Mimosa-AI
mimosa
```

이 방식으로 설치하면 설정은 `~/.config/mimosa/config.json`에 저장되고(온보딩 마법사가 작성, 매 실행 시 자동 로드), API 키는 `~/.config/mimosa/.env`에, 런타임 상태(메모리, 워크플로우, 실행 캡슐)는 `~/.local/share/mimosa/`에 저장됩니다. 저장소 체크아웃은 기존 레이아웃을 유지합니다: `config_default.json`과 상태 디렉토리가 체크아웃 내에 위치합니다.

전체 빠른 시작: [`docs/getting-started/quickstart.md`](./docs/getting-started/quickstart.md).

### 3. (선택) Perspicacité를 통한 과학적 그라운딩

[Perspicacité](https://github.com/HolobiomicsLab/Perspicacite-AI)는 워크플로우 합성과 Source A 클레임을 문헌에 그라운딩합니다. 실행 중이면 Mimosa가 자동으로 인식합니다.

```bash
git clone https://github.com/HolobiomicsLab/Perspicacite-AI.git && cd Perspicacite-AI
export DEEPSEEK_API_KEY="xxxxx" # API 키를 내보내세요; anthropic 및 openrouter도 지원됩니다
uv run perspicacite -c config.yml serve
```

---

## 웹 인터페이스(Observatory)

Mimosa 자체는 CLI 전용이지만, **Observatory**는 선택적으로 사용할 수 있는 로컬 웹 UI(FastAPI + React)로, 실행 결과물——계보 트리, 리플레이, 워크스페이스, 설정/실행 흐름——을 시각화하여 로그를 일일이 읽는 대신 진화 과정을 직접 관찰하고 살펴볼 수 있게 해줍니다. 이는 단일 운영자용 로컬호스트 전용 도구이며 인증 기능이 없습니다. 공유 네트워크나 공개 네트워크에는 노출하지 마십시오.

```bash
cd webui && ./deploy.sh    # 의존성 설치, 백엔드 + 프론트엔드 실행; http://localhost:5173 열기
```

자세한 내용, 환경 변수, 전체 API 목록은 다음을 참고하십시오:
[`webui/README.md`](./webui/README.md).

---

## 감사 추적 및 재생

참조: [`docs/usage/transparency.md`](./docs/usage/transparency.md), [`docs/usage/workspace.md`](./docs/usage/workspace.md).

---

## 설정

참조: [`docs/reference/configuration.md`](./docs/reference/configuration.md).

---

## 평가

각 벤치마크에 대한 설정 세부 사항: [`docs/science_agent_bench_evaluation.md`](./docs/science_agent_bench_evaluation.md), [`docs/papers_bench_evaluation.md`](./docs/papers_bench_evaluation.md).

---

## 알림 및 텔레메트리

- **Pushover** — 휴대폰으로의 실시간 진행 상황 알림. `PUSHOVER_USER`와 `PUSHOVER_TOKEN`을 설정하세요. 세부 사항: [`docs/usage/notifications.md`](./docs/usage/notifications.md).
- **Langfuse** — 모든 LLM 호출의 스팬 수준 추적. Langfuse 저장소에서 `docker compose up -d`를 실행한 후, `.env`에 `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_PRIVATE_KEY`를 추가하세요. 대시보드는 `http://localhost:3000`에서 확인 가능합니다. 세부 사항: [`docs/usage/telemetry.md`](./docs/usage/telemetry.md).

---

## 관련 연구

Mimosa-AI는 LLM 기반 프로그램 탐색 및 자율 연구 시스템의 작지만 활발한 계보에 위치합니다. 우리는 이들 중 어느 것도 포섭한다고 주장하지 않습니다 — 각 시스템은 서로 다른 질문에 답합니다:

| 프로젝트 | 역할 | Mimosa와의 차이 |
|---------|--------------|--------------------|
| [Sakana AI Scientist](https://github.com/SakanaAI/AI-Scientist) | ML 분야의 종단 간 논문 생성 | Mimosa는 전체 논문 생성이 아니라 QD+검증기를 사용한 **태스크별 워크플로우 합성**을 최적화합니다 |
| [DiscoPOP](https://github.com/SakanaAI/DiscoPOP) (Lange et al. 2024) | LLM 기반 선호 최적화 알고리즘의 발견 | 동일한 "코드에 대한 변이 연산자로서의 LLM" 패러다임. Mimosa는 이를 손실 함수가 아니라 멀티에이전트 워크플로우 코드에 적용합니다 |
| [FunSearch](https://github.com/google-deepmind/funsearch) (Romera-Paredes et al. 2024) | LLM이 안내하는 Python 함수에 대한 진화적 탐색 | Mimosa는 멀티에이전트 프로그램 전체를 진화시키며, 단일 적합도 함수 대신 감사 가능한 결정론적 검증기(Policy/BT 토너먼트)를 추가합니다 |
| [ELM](https://github.com/CarperAI/OpenELM) (Lehman et al. 2022) | LLM 매개 코드에 대한 quality-diversity | 가장 가까운 QD 조상. Mimosa의 행동 기술자는 도메인 특화 핸드디자인 대신 워크플로우 코드 자체의 도메인 독립적 임베딩입니다 |
| AIDE | Kaggle 유사 태스크에 대한 자동화된 ML 파이프라인 | Mimosa는 더 광범위한 과학적 재현(ScienceAgentBench, PaperBench, 실험실 데이터)을 대상으로 하며, 감사 가능한 결정론적 검증기를 함께 제공합니다 |

비교 연구를 출판하는 경우, [논문](https://arxiv.org/abs/2603.28986)에 상세한 포지셔닝이 있습니다.

---

## 전체 문서

```bash
uvx --with mkdocs-material mkdocs serve   # http://localhost:8000에서 실시간 미리보기
uvx --with mkdocs-material mkdocs build   # ./site에 정적 HTML 생성
```

사이트 설정: [`mkdocs.yml`](./mkdocs.yml). 인덱스: [`docs/index.md`](./docs/index.md).

---

## 기여

패치, MCP 도구, 평가기, 새로운 클레임 소스 기여를 환영합니다. [`CONTRIBUTING.md`](./CONTRIBUTING.md), [Developer guide](./docs/DEVELOPER_GUIDE.md), 그리고 [`CLA/`](./CLA/)의 기여 조항부터 시작하세요.

---

## 라이선스

Apache 2.0. [`NOTICE`](./NOTICE), [`docs/licensing-notes.md`](./docs/licensing-notes.md), 그리고 기여 조항에 대해서는 [`CLA/`](./CLA/) 폴더를 참조하세요.

---

## 본 연구 인용하기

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
