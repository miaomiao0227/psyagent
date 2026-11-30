"""脚本：环境自检（舆情版）。

    python scripts/00_smoke_check.py

检查：
  1. .env 是否就绪、LLM 是否配置
  2. 事件总表 / 日时序 / 地域表是否已生成、结构是否正确
  3. （有 key 时）LLM 连通性
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from psyagent import config  # noqa: E402

OK, WARN, FAIL = "[OK]", "[!!]", "[XX]"


def check_config() -> bool:
    print(config.summary())
    if config.LLMConfig.is_ready():
        print(f"{OK} LLM 配置完整")
        return True
    print(f"{WARN} LLM 未配置 —— 只影响 Agent 层，数据与工具层仍可用")
    print(f"     解决：复制 .env.example 为 .env，填 LLM_API_KEY")
    return False


def check_tables() -> bool:
    import pandas as pd

    ok = True
    specs = [
        ("事件总表", config.DataConfig.events_master(), ["topic", "n_comments"]),
        ("日时序", config.DataConfig.daily_series(), ["topic", "date", "n"]),
        ("地域表", config.DataConfig.geo_series(), ["topic", "province", "n"]),
    ]
    for label, path, must_cols in specs:
        p = Path(path)
        if not p.is_file():
            print(f"{FAIL} {label} 不存在: {p}")
            if label == "事件总表":
                print(f"     请先运行: python scripts/05_aggregate_full.py")
            ok = False
            continue
        df = pd.read_csv(p, nrows=5)
        missing = [c for c in must_cols if c not in df.columns]
        if missing:
            print(f"{FAIL} {label} 缺少列 {missing}")
            print(f"     实际列: {list(df.columns)[:15]}")
            ok = False
            continue
        size_mb = p.stat().st_size / 1024 / 1024
        print(f"{OK} {label}: {p.name} ({size_mb:.1f} MB) 列数={df.shape[1]}")

    # 事件总表的关键指标
    p = config.DataConfig.events_master()
    if p.is_file():
        df = pd.read_csv(p)
        print(f"\n  事件数            : {len(df):,}")
        print(f"  评论总数          : {int(df['n_comments'].sum()):,}")
        if "neg_ratio" in df.columns:
            print(f"  neg_ratio 均值    : {df['neg_ratio'].mean():.4f}")
            print(f"  可靠样本(≥30条)   : {int((df['n_comments'] >= 30).sum()):,} "
                  f"({(df['n_comments'] >= 30).mean():.1%})")
    return ok


def check_llm_live() -> bool:
    if not config.LLMConfig.is_ready():
        print(f"{WARN} 跳过 LLM 连通性测试（无 key）")
        return False
    try:
        from psyagent.llm import LLMClient

        print("\n正在发送最小测试请求 ...")
        client = LLMClient()
        ans = client.chat_json(
            [
                {"role": "system", "content": "你是一个只输出 JSON 的助手。"},
                {"role": "user", "content": '返回 {"status": "ok", "echo": "psyagent"}'},
            ],
            tag="smoke_check",
        )
        print(f"{OK} LLM 返回: {ans}")
        print(f"{OK} {client.usage.brief()}")
        return True
    except Exception as exc:
        print(f"{FAIL} LLM 调用失败: {type(exc).__name__}: {exc}")
        print("     常见原因: key 错误 / base_url 少写 /v1 / 余额不足 / 需要代理")
        return False


if __name__ == "__main__":
    print("\n########## psyagent 环境自检（舆情版） ##########\n")
    cfg_ok = check_config()
    print()
    data_ok = check_tables()
    print()
    llm_ok = check_llm_live()
    print("\n########## 结果 ##########")
    print(f"配置: {OK if cfg_ok else WARN}   数据: {OK if data_ok else FAIL}   LLM: {OK if llm_ok else WARN}")
    sys.exit(0 if data_ok else 1)
