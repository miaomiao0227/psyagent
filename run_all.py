"""脚本：一键跑完全部自检。在 PyCharm 里右键运行本文件即可。

    python run_all.py

依次执行：
    00 环境自检     -> 配置 / 数据表 / LLM 连通性
    01 工具层测试   -> 8 个工具 + 数据泄漏检测

数据生成脚本（耗时较长，不放进一键流程）：
    scripts/03_raw_profile.py    45 片原始数据摸底（约 21 分钟）
    scripts/04_build_labels.py   从评论测度总表构建标签（约 30 秒）
    scripts/05_aggregate_full.py 全量重算事件级标签+时空特征（约 22 分钟）
"""

from __future__ import annotations

import io
import runpy
import sys
import traceback
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

SCRIPTS = [
    ("00 环境自检", "scripts/00_smoke_check.py"),
    ("01 工具层测试", "scripts/01_tools_smoke_test.py"),
    ("07 Agent 离线测试", "scripts/07_agent_offline_test.py"),
]


def run_one(title: str, rel_path: str) -> tuple[bool, str]:
    path = ROOT / rel_path
    print(f"\n{'#' * 72}\n# {title}  ({rel_path})\n{'#' * 72}\n")
    if not path.is_file():
        print(f"[XX] 脚本不存在: {path}")
        return False, "脚本缺失"

    buf = io.StringIO()
    ok = True
    try:
        with redirect_stdout(buf):
            runpy.run_path(str(path), run_name="__main__")
    except SystemExit as exc:
        ok = (exc.code or 0) == 0
    except Exception:
        ok = False
        buf.write("\n[XX] 脚本抛出异常:\n" + traceback.format_exc())

    out = buf.getvalue()
    print(out, end="")
    if not ok:
        bad = [ln.strip() for ln in out.splitlines() if ln.strip().startswith(("[XX]", "- "))]
        if bad:
            print("\n失败项:")
            for ln in bad[:8]:
                print(f"   {ln}")
    return ok, out


def main() -> int:
    results = []
    for title, rel in SCRIPTS:
        ok, out = run_one(title, rel)
        results.append((title, ok, out))

    print(f"\n{'=' * 72}\n汇总\n{'=' * 72}")
    for title, ok, out in results:
        note = ""
        if title.startswith("00") and ok and "LLM 未配置" in out:
            note = "（LLM 未配置，填 .env 后重跑）"
        print(f"{'[OK]' if ok else '[XX]'} {title}{note}")

    env_out = next((o for t, _, o in results if t.startswith("00")), "")
    keys = ["事件数", "评论总数", "neg_ratio 均值", "可靠样本", "LLM 返回"]
    hits = [ln.strip() for ln in env_out.splitlines() if any(k in ln for k in keys)]
    if hits:
        print("\n数据概览:")
        for ln in hits:
            print(f"   {ln}")

    print(
        "\n下一步（详见 docs/运行指南_PyCharm.md）：\n"
        "   1. python scripts/06_baseline_model.py        # 基线建模（需 sklearn）\n"
        "   2. python scripts/08_run_agent.py --topic \"事件名\"   # 多智能体分析\n"
        "   3. python scripts/11_run_ablation.py --smoke  # 消融实验（先冒烟）\n"
        "   4. python scripts/11_run_ablation.py          # 完整消融（20任务×5配置）"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
