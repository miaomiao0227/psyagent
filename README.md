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

打开 [本地工作台](http://127.0.0.1:8770/)。先登记事件，再导入证据或配置采集。历史报告需准备相应的分析快照，BGE 检索需准备本地模型，选择真实模型生成时需配置模型接口。原始微博评论 Excel 不随仓库分发，样例见 [examples](examples/README.md)。
