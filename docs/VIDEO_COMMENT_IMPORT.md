# 抖音与快手评论导入

采集由有权限的操作者使用 MediaCrawler 的指定作品模式完成。建议先确定视频归属，再导出该作品的评论 JSONL。导入工具接受完整视频 URL 或平台加作品 ID。分享短链接可在官方页面打开后复制完整作品地址。导入时校验每条评论的父作品 ID，保留平台来源。

```sh
python scripts/import_video_comments.py --input comments.jsonl --share "https://www.douyin.com/video/1234567890" --topic "已登记的事件" --spool pending.sqlite --drain
```

快手输入形如 `https://www.kuaishou.com/short-video/作品ID`，或者传 `--platform kuaishou --video-id 作品ID`。示例 ID 为占位。评论导出字段为 `comment_id`、`content`、抖音的 `aweme_id` 或快手的 `video_id`，日期可选。

SQLite 队列默认容纳 100,000 条待写记录，写入器每批最多 500 条，使用 MySQL 多行 UPSERT。数据库提交后才从队列移除记录。进程中断后使用同一队列文件，单独执行 `--drain`。重复 ID 保留首次入库的数据。当前模块提供命令行导入和重放。

工作台也提供相同的导入流程：在「数据接入」选择已登记事件，粘贴完整视频链接，上传评论 JSONL。为事件导入公开背景证据后，可在报告生成页切换到「抖音导入评论」或「快手导入评论」。不同平台单独汇总。

如果工作台提示批次待写，记录仍在服务任务目录的 `video-comments.sqlite` 中。修复数据库连接或数据配置后，可用 CLI 对同一个队列文件执行 `--drain`，无需重新上传。

## 按事件采集

`scripts/collect_event_video_comments.py` 接受事件、平台、时间窗口及可选查询扩展，调用受授权的搜索和评论数据源。候选视频先去重并核对日期与事件识别词，随后才拉取匹配视频的评论。整批进入同一个待写队列，再由导入脚本的 `--drain` 处理。不需要逐个提交作品链接。

提供本地可信的 `--provider 模块:工厂`，实现 `psyagent.event_video_collection.VideoProvider` 的 `search` 和 `comments`，并为供应商调用配置超时和限额。仓库没有预置抖音或快手企业授权凭据。项目本机使用的 MediaCrawler 版本只允许非商业学习用途。

## 工作台入口与数据库应急

在「数据接入 → 按事件搜索短视频」选择已登记事件和平台，填写起止日期、事件识别词，并可输入扩展查询。服务端通过 `PSYAGENT_VIDEO_PROVIDER=模块:工厂` 接入获授权的数据源。未配置时接口返回明确错误。离线验证使用模拟数据源，真实平台采集依赖已获授权的接口或供应商。

MySQL 无法写入时，已进入 SQLite 待写队列的评论继续保留。可通过 `PSYAGENT_VIDEO_SPOOL` 指定独立持久卷上的队列文件。修复 MySQL 连接后，在工作台点击「恢复后重放待写队列」，也可以在服务停机时用 CLI 对同一文件执行 `--drain`。重放前确认涉及的事件已恢复；数据库提交成功后队列才确认。超过队列容量时拒收，避免无限积压。

如果 MySQL 的磁盘损坏，先恢复最近可用的 MySQL 备份和二进制日志，再重放待写队列。队列只保留尚未确认的数据，已确认数据的恢复依赖数据库备份。队列卷也需要备份。采集任务状态目前在服务进程内，待写评论持久化在队列文件中。

## 本地学习版：MediaCrawler 数据源

在启动工作台的终端中设置：

```powershell
$env:PSYAGENT_VIDEO_PROVIDER = 'psyagent.mediacrawler_video:create_provider'
$env:PSYAGENT_MEDIACRAWLER_ROOT = 'D:\work try\psyagent\tools\MediaCrawler-main'
$env:PSYAGENT_MEDIACRAWLER_PYTHON = 'D:\work try\psyagent\.venv-crawler\Scripts\python.exe'
```

随后从同一终端启动工作台。按事件搜索时，每条查询采集至多一页，先读取作品信息，筛选后才对保留作品读取评论。需要登录时按平台页面扫码。该适配器是本地非商业学习入口，依赖现有 MediaCrawler 环境及浏览器。源码仓库不分发第三方采集器或会话凭据。

## 实时 API：TikHub

配置 `PSYAGENT_VIDEO_PROVIDER=psyagent.tikhub_video:create_provider`，通过服务端环境变量 `TIKHUB_API_KEY` 提供密钥。从同一环境启动工作台。在「按事件搜索短视频」填写日期与识别词，Demo 每平台最多一次搜索，筛选通过后最多读取一条作品的首批评论。单个任务最多四次 API 请求，无自动重试。真实 API 验收需要服务商账号和有效密钥；没有密钥时不会以离线数据替代。

### 在工作台配置 API Key

服务端先设置独立的 `PSYAGENT_VIDEO_ADMIN_TOKEN`（至少 24 字符）。管理员打开「数据接入 → 按事件搜索短视频 → 管理员配置 TikHub」，输入管理员令牌和 TikHub Key 并保存。普通访客只看到配置状态。服务端拒绝未经授权的配置提交和计费采集请求。

填写的密钥只存在当前后端进程内，重启后需重新配置。需要跨重启使用时，从部署平台的密钥管理注入 `TIKHUB_API_KEY`。公开部署应使用 HTTPS，并限制管理员访问；不要把管理员令牌和 API Key 写入配置样例或前端构建。公开静态演示无需也不能配置 API Key。


