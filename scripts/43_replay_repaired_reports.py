"""Explicit recorded-real-response replay plus at most ONE live critic request.

Not a fresh paired inference run. Existing responses 8/9/10 remain immutable;
only protocol projection changes. No model predictions or explanations invented.
"""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.config import PROJECT_ROOT
from psyagent.evidence_workbench import PaidSession, run_case, load, dump, compact_packet


def main():
    root=PROJECT_ROOT/'runs/workbench'; api=root/'paired_v1/api'; out=root/'paired_replayed_v3'
    if out.exists(): raise ValueError('replay already exists; no implicit extra critic request')
    out.mkdir()
    session=PaidSession(api,continue_ledger=True)
    class Replay:
        def __init__(self,strategy):
            self.strategy=strategy; self.used=[]
            self.mode='recorded_real_llm_replay'+('_with_live_critic' if strategy=='collaborative' else '')
        def ask(self,role,packet):
            if role=='独立核查员':
                # Typed measurements are independently checked by the program.
                # Only interpretations and summary enter this semantic critic.
                packet={**packet,'claims':[c for c in packet['claims'] if c['kind']=='interpretation']}
                cited={i for c in packet['claims'] for i in c['evidence_ids']}
                # Include statistical sources for numerical assertions in summary as well.
                cited.update(['get_event_profile','analyze_temporal','analyze_geography','predict_sentiment'])
                packet['evidence']=[e for e in packet['evidence'] if e['id'] in cited]
                self.used.append({'role':role,'kind':'live_critic','response':session.attempts+1})
                return session.ask(role,packet)
            expected={'single':{'报告撰写员':8},'collaborative':{'资料研究员':9,'报告撰写员':10}}
            if role not in expected[self.strategy]:
                raise RuntimeError('No cached response for this stage; no automatic live revision')
            n=expected[self.strategy][role]
            response=load(api/f'response_{n:02d}.json')
            if response['choices'][0]['finish_reason']!='stop': raise ValueError('cached response incomplete')
            self.used.append({'role':role,'kind':'recorded_real_response','response':n})
            return json.loads(response['choices'][0]['message']['content'])
    rows=[]
    for strategy in ['single','collaborative']:
        replay=Replay(strategy); dest=out/('case_0_'+strategy)
        try:
            result=run_case('河南媒体评杨丞琳道歉',dest,strategy=strategy,session=replay)
            result['response_provenance']=replay.used
            result['evaluation_scope']='parser-normalized replay of real model outputs; not fresh paired inference or accuracy evidence'
            dump(dest/'result.json',result)
            rows.append({'topic':result['topic'],'strategy':strategy,'status':result['status'],
                'validation':result['validation'],'out':str(dest),'response_provenance':replay.used})
        except Exception as exc:
            dump(dest/'failure.json',{'error_type':type(exc).__name__,'message':str(exc),'response_provenance':replay.used})
            rows.append({'topic':'河南媒体评杨丞琳道歉','strategy':strategy,'status':'failed','out':str(dest),'response_provenance':replay.used})
        dump(out/'summary.json',{'runs':rows,'api':load(api/'api_ledger.json'),
            'scope':'recorded real response replay + at most one live critic; not fresh paired accuracy experiment'})
    print(json.dumps(rows,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
