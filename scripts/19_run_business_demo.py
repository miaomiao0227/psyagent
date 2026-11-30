"""Zero-API business demo; does not change 08_run_agent.py."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from psyagent.demo import run_workflow, save_run


def main():
    ap = argparse.ArgumentParser(description='真实数据与本地模型业务演示；不调用API')
    ap.add_argument('--topic', default='河南媒体评杨丞琳道歉')
    ap.add_argument('--task', choices=['auto', 'facts', 'predict', 'report'], default='report')
    ap.add_argument('--question', default='')
    ap.add_argument('--out-dir', type=Path, default=Path(__file__).resolve().parent.parent/'runs/business_demo/latest')
    args = ap.parse_args()
    try:
        result = run_workflow(args.topic, args.task, args.question)
        save_run(result, args.out_dir)
    except Exception as exc:
        print(f'[失败] {type(exc).__name__}: {exc}')
        return 1
    print(f"[完成] {result['topic']} | {result['task']} | {result['status']} | API=0")
    print(f"展示页面：{args.out_dir.resolve() / 'index.html'}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
