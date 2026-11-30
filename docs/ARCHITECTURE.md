# 系统设计

**事件与数据范围 → 评论统计及证据检索 → 报告生成 → 引用复核 → 工作台交付**

| 层 | 入口与职责 |
|---|---|
| 数据 | [storage.py](../psyagent/storage.py) 存储事件、评论、证据和任务。采集转换由 [58_collect_weibo.py](../scripts/58_collect_weibo.py) 完成。 |
| 分析 | [opinion_analysis.py](../psyagent/opinion_analysis.py) 计算趋势、词频和主题。[sentiment.py](../psyagent/sentiment.py) 提供本地中文情感规则。 |
| 检索 | [hybrid_rag.py](../psyagent/hybrid_rag.py) 使用 BM25 与本地 BGE 双路召回，再用 RRF 融合。 |
| 执行 | 固定协作报告图依次研究、撰写和核查。[execution_harness.py](../psyagent/execution_harness.py) 用 SQLite 保存修订节点输入指纹、状态和输出。 |
| 接口 | [platform_api.py](../psyagent/platform_api.py) 提交后台任务并提供进度、预览和下载接口。业务任务记录保存在 MySQL。 |

评论统计回答网友在讨论什么。公开报道和通报为事件经过、日期和官方回应提供可核对的依据。报告引用通过证据 ID 关联至来源。
