# 📡 PsyAgent

**社会事件舆情研判工作台 · 微博数据接入 / 证据检索 / 多 Agent 报告**

![Python](https://img.shields.io/badge/Python-后端-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Vue](https://img.shields.io/badge/Vue-3-4FC08D?logo=vuedotjs&logoColor=white)
![MySQL](https://img.shields.io/badge/MySQL-存储-4479A1?logo=mysql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)

[核心功能](#features) · [快速启动](#quickstart) · [系统设计](docs/ARCHITECTURE.md) · [评测记录](docs/EVALUATION.md) · [样例数据](examples/README.md)

<a id="features"></a>

## 🧭 核心功能

| 模块 | 能力 |
|---|---|
| 📥 数据接入 | 事件登记、证据导入、微博关键词采集、增量数据入库 |
| 📊 评论分析 | 统计讨论量和时间趋势，生成主题聚类与词云，使用本地中文词典分析新增评论的情感倾向 |
| 🔎 证据检索 | BM25 与 BGE 双路召回，RRF 融合，保留原文与来源 |
| 🧩 研判流程 | ReAct 工具调用、LangGraph 流程编排，支持节点检查点及执行追溯 |
| 📑 工作台 | 浏览事件、发起分析、查看报告和证据、导出 HTML、PDF 和词频 CSV |

<a id="quickstart"></a>

## 🚀 快速启动

将 `.env.compose.example` 复制为 `.env.compose`，填写数据库密码，然后运行：

```sh
docker compose --env-file .env.compose up --build
```

启动后可在自己的设备上访问端口 `8770`。先登记事件，再导入证据或配置采集。历史报告需准备相应的分析快照，BGE 检索需准备本地模型，选择真实模型生成时需配置模型接口。原始微博评论 Excel 不随仓库分发，样例见 [examples](examples/README.md)。

## 🖥️ 工作台预览

演示包含研判概览、情感样本和证据详情，采用虚构案例。页面可通过 GitHub Pages 发布，源码见 [演示页面](docs/index.html)。

## 🏗️ 从输入到交付

```mermaid
flowchart LR
    A["选择事件与数据范围"] --> B["历史或增量评论"]
    A --> C["公开报道与官方通报"]
    B --> D["趋势、主题与样本情感"]
    C --> E["BM25 / BGE / RRF"]
    D --> F["报告撰写"]
    E --> F
    F --> G["结论与引用核查"]
    G --> H["工作台预览与导出"]
```

1. **接入数据。** 登记事件后，可导入证据或使用 MediaCrawler 采集微博帖子和评论。采集批次写入 MySQL，原始评论 ID 用于幂等去重。
2. **分析评论。** 从历史分析快照或新增批次计算讨论量、时间峰值、词频和主题。增量评论通过本地情感模块分析。统计由程序计算，报告流程负责解释。
3. **补充背景。** RAG 在已收录的通报和报道中查找事件经过、官方回应与关键时间点。检索证据与评论统计一起进入报告上下文，正文引用保留证据 ID 和来源。
4. **生成报告。** 工作台提供本地描述模式和模型研究路径。协作报告图按分析、资料研究、撰写、核查的顺序执行。用户可查看正文、图表和证据，也可预览与导出。

## ⚙️ 工程设计

| 设计 | 如何实现 |
|---|---|
| 后台执行 | FastAPI 提交任务后返回任务 ID，单线程执行池处理报告任务，SSE 推送进度。 |
| 角色与工具 | 原生 ReAct 和 LangGraph 是两种执行入口。角色按任务配置启用，各自使用分配的工具。 |
| 断点恢复 | 支持恢复的证据工具图使用 SQLite Checkpoint 保存状态，MySQL 记录任务 ID 和运行状态。 |
| 修订记录 | 独立 Harness 按节点记录输入指纹、执行状态和输出。修订流程复用已完成且输入一致的节点，状态不明的外部请求需核实后处理。 |
| 证据核查 | 规则检查引用 ID 和报告结构。独立的 LoRA 核查实验判断结论是否得到证据支持，并验证定向修订与再次核查流程。 |

## 📈 实验与验收

| 验证项 | 规模 | 观察结果 |
|---|---|---|
| Agent 配置消融 | 20 项任务 × 5 种配置 | 单 Agent 任务回答正确率 80%，辩论配置 85%。 |
| 混合检索探索 | 113 个片段、16 道测试题 | 融合组 Recall@3 87.50%、MRR@3 81.25%，与 BM25 持平。 |
| 冻结检索对照 | 124 个片段、30 道测试题 | BM25 与融合组 MRR@3 分别为 79.44% 和 93.33%。两组 Recall@3 均为 100%。 |
| LoRA 证据核查 | 311 条训练样本、184 条测试样本 | 同基座准确率 61.96% → 85.87%，Macro-F1 0.594 → 0.847。 |
| 报告链路 | 25,241 条去重历史评论、223 条真实增量评论 | 分别验证历史报告生成，以及增量数据从 MySQL 到报告导出。 |

结果适用于各自的评测集和任务口径。详见 [评测记录](docs/EVALUATION.md)。

## 🗂️ 代码导航

| 想了解 | 从这里开始 |
|---|---|
| 微博采集和入库 | [采集入口](scripts/58_collect_weibo.py) · [存储层](psyagent/storage.py) |
| 评论与情感分析 | [统计模块](psyagent/opinion_analysis.py) · [情感模块](psyagent/sentiment.py) |
| RAG 检索 | [混合索引](psyagent/hybrid_rag.py) · [检索评测](evals/run_retrieval_eval.py) |
| 报告与执行恢复 | [报告入口](psyagent/opinion_case.py) · [Harness](psyagent/execution_harness.py) |
| 工作台 | [FastAPI](psyagent/platform_api.py) · [Vue](webapp/src/App.vue) |

## 🎬 抖音与快手实时评论

工作台的「按事件搜索短视频」支持接入 TikHub 实时数据。服务端配置后可以按事件搜索作品、按日期和主题筛选、获取匹配作品评论并分平台分析。浏览者无需登录个人短视频账号。

按事件采集的入口、数据源选择和队列恢复步骤见 [运行指南](docs/VIDEO_COMMENT_IMPORT.md)。公开静态演示使用虚构案例。

### 🔬 已验收的采集与入库

| 验收项 | 观察结果 |
| --- | --- |
| 微博真实搜索 | 同样各两页，主查询找到 6 条明确相关原帖，扩展查询额外找到 4 条。 |
| 历史采集批次重筛 | 按父帖日期和事件范围核对 223 条评论，保留 158 条分析样本。 |
| 抖音与快手事件流程 | 用模拟平台响应验证候选去重、父作品筛选和跨平台评论入队。 |
| MySQL 重放 | 2,000 条样例在真实 MySQL 临时表验证提交后中断及重放，最终保留 2,000 条。 |

[查看验证口径与代码导航](docs/VIDEO_COLLECTION_VALIDATION.md) · [事件采集入口](scripts/collect_event_video_comments.py) · [评论导入与队列重放](scripts/import_video_comments.py)
