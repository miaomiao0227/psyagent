"""Offline numeric-to-tier projection of recorded responses; not a new LLM experiment."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.config import PROJECT_ROOT
from psyagent.data import MeasurementView
from psyagent.tools import registry
from psyagent.collaboration import canonical_prediction


def main():
    root=PROJECT_ROOT/'runs/evaluation/collaboration_v2_20261017'
    tasks=json.loads((root/'tasks_local_gold.json').read_text(encoding='utf-8'))
    prior=registry.call('get_label_reference',MeasurementView(),{'field':'neg_ratio'}).data['quantiles']
    rows=[]
    for task_id,task in tasks.items():
        for strategy in ['single','single_self_review','collaborative']:
            folder=root/(task_id+'__'+strategy)
            name='revision.json' if (folder/'revision.json').exists() else 'draft.json'
            obj=json.loads((folder/name).read_text(encoding='utf-8'))
            normalized=canonical_prediction(obj,prior)
            p=normalized['prediction']
            rows.append({'task_id':task_id,'strategy':strategy,'source':name,
              'prediction':p['neg_ratio'],'tier':p['tier'],'absolute_error':abs(p['neg_ratio']-task['true_value']),
              'tier_correct':p['tier']==task['tier'],'normalization':normalized.get('protocol_normalization'),
              'api_calls_this_replay':0})
    report={'mode':'offline_protocol_projection_of_existing_responses','api_calls':0,'rows':rows,'summaries':[]}
    for strategy in ['single','single_self_review','collaborative']:
        subset=[r for r in rows if r['strategy']==strategy]
        report['summaries'].append({'strategy':strategy,'n':len(subset),'coverage':1,
          'accuracy':sum(r['tier_correct'] for r in subset)/len(subset),
          'mae':sum(r['absolute_error'] for r in subset)/len(subset)})
    (root/'offline_projection.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'mode':report['mode'],'api_calls':0,'summaries':report['summaries']},ensure_ascii=False))


if __name__=='__main__':
    main()
