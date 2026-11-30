"""One event, <=4 real requests. No full benchmark or implicit FakeProvider fallback."""
import argparse
import dataclasses
import json
import sys
import uuid
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.agentic_rag import RagWorkflow,CappedClient,initial_state,save_artifacts
from psyagent.agents.providers import NativeToolProvider
from psyagent.config import PROJECT_ROOT


def main():
    ap=argparse.ArgumentParser(description='LangGraph多智能体Agentic RAG小规模验证')
    ap.add_argument('--topic',default='河南媒体评杨丞琳道歉')
    ap.add_argument('--question',default='结合公开报道、媒体评论与事件统计，分析这一事件的舆情背景；区分事实、模型预测和媒体观点，给出可核验引用及局限。')
    ap.add_argument('--as-of',default='')
    ap.add_argument('--corpus',type=Path,default=PROJECT_ROOT/'data/evidence/evidence_seed.json')
    ap.add_argument('--retriever',choices=['bm25','embedding','hybrid'],default='bm25')
    ap.add_argument('--allow-api',action='store_true',help='明确允许使用现有真实LLM，最多4次请求，不自动重试')
    ap.add_argument('--out-dir',type=Path,default=PROJECT_ROOT/'runs/agentic_rag/smoke_20261017')
    args=ap.parse_args()
    if not args.allow_api:
        ap.error('真实运行必须显式--allow-api；离线验证请用22_agentic_rag_test.py')
    args.out_dir.mkdir(parents=True,exist_ok=True)
    if (args.out_dir/'result.json').exists():
        ap.error('输出目录已有结果；请选择新目录，避免覆盖既有验证或误追加调用')
    client=None
    state=None
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
        state=initial_state(args.topic,args.question,args.as_of)
        client=CappedClient(args.out_dir/'api_responses')
        if args.retriever=='bm25':
            from psyagent.rag import EvidenceIndex
            index=EvidenceIndex(args.corpus)
        else:
            from psyagent.hybrid_rag import HybridIndex
            index=HybridIndex(args.corpus,method=args.retriever)
        workflow=RagWorkflow(NativeToolProvider(client),index=index)
        (args.out_dir/'corpus_manifest.json').write_text(json.dumps(workflow.index.manifest(),ensure_ascii=False,indent=2),encoding='utf-8')
        thread_id='rag-'+uuid.uuid4().hex[:12]
        with SqliteSaver.from_conn_string(str(args.out_dir/'checkpoints.sqlite')) as saver:
            graph=workflow.graph(saver)
            config={'configurable':{'thread_id':thread_id},'recursion_limit':12}
            try:
                final=graph.invoke(state,config)
            except Exception:
                snapshot=graph.get_state(config)
                if snapshot.values:
                    state=dict(snapshot.values)
                raise
            snapshot=graph.get_state(config)
            (args.out_dir/'checkpoint_verification.json').write_text(json.dumps({
                'thread_id':thread_id,'persisted':bool(snapshot.values),'status':snapshot.values.get('status'),
                'next_nodes':list(snapshot.next)},ensure_ascii=False,indent=2),encoding='utf-8')
        usage=dataclasses.asdict(client.usage)
        usage['request_attempts']=client.attempts
        save_artifacts(final,args.out_dir,usage)
        print(json.dumps({'status':final['status'],'provider':'native','model':client.model,
              'requests':client.attempts,'tokens':client.usage.total_tokens,'evidence_chunks':len(final['evidence']),
              'validation':final['validation'],'review':final['review'],'out_dir':str(args.out_dir)},ensure_ascii=False))
        return 0 if final['status'] in ('completed','completed_with_revision') else 1
    except Exception as exc:
        state=state or {'topic':args.topic}
        state.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        usage=dataclasses.asdict(client.usage) if client else {}
        usage['request_attempts']=client.attempts if client else 0
        save_artifacts(state,args.out_dir,usage)
        print('[未完成] '+state['error'])
        return 1


if __name__=='__main__':
    raise SystemExit(main())
