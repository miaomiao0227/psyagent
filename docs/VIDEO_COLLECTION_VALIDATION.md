# 实时舆情与评论入库：验证记录

## 真实微博采集

在「日本核污染水排海正式开始」案例中，单查询采两页，两个扩展查询各采一页。固定 2023-08-23 至 2023-08-24 的原帖发布日期窗口，按原帖 ID 去重后逐条核看窗口内正文。

| 方案 | 去重原帖 | 日期内原帖 | 正文明确相关 |
| --- | ---: | ---: | ---: |
| 单查询 | 26 | 7 | 6 |
| 两条扩展查询 | 32 | 4 | 4 |

扩展查询提供 4 条单查询未返回的明确相关帖。两组并集有 10 条明确相关帖，另有 1 条仅靠正文无法判定的短视频帖。该轮评价搜索覆盖，仅采原帖。另一次独立的真实采集批次在 MySQL 中重筛，223 条评论中保留 158 条，规则排除 65 条。

## 短视频事件链路

使用模拟抖音与快手响应验证按事件搜索、候选去重、父作品过滤和待写队列。测试输入两个平台，每平台两条检索语句，合并出 4 个候选作品。规则保留 2 个相关作品，仅请求其评论。两个平台使用相同原始评论 ID，最终为两条记录。

## MySQL 重放

使用真实 MySQL 临时表，模拟导入 2,000 条抖音、快手样例评论。首批 500 条提交后中断，恢复至 2,000 条，再整批重复导入仍为 2,000 条。按平台读取各 1,000 条。此试验验证批量写入、去重与重放。

## 源码导览

| 能力 | 入口 |
| --- | --- |
| 事件检索与筛选 | [采集入口](../scripts/collect_event_video_comments.py) · [流程](../psyagent/event_video_collection.py) · [范围规则](../psyagent/event_scope.py) |
| 数据源适配器 | [TikHub](../psyagent/tikhub_video.py) · [MediaCrawler](../psyagent/mediacrawler_video.py) |
| 评论清洗和映射 | [字段转换](../psyagent/video_comments.py) |
| 队列与数据库 | [导入入口](../scripts/import_video_comments.py) · [SQLite 队列、MySQL 批量写入](../psyagent/comment_spool.py) |
| 工作台与报告 | [Vue](../webapp/src/App.vue) · [API](../psyagent/platform_api.py) · [按平台读取](../psyagent/incremental_report.py) · [报告](../psyagent/opinion_case.py) |

