import multiprocessing,os
from psyagent.execution_harness import Harness,AmbiguousExecution
import pytest
IDENTITY={'task':'recovery-fixture','config':'test','repeat':0,'version':'1'}
def crash_after_side_effect(path,marker):
    h=Harness(path,IDENTITY)
    def effect():
        with open(marker,'a') as f:f.write('called\n')
        os._exit(7)
    h.step('external_call',{},effect)
def test_process_crash_not_silently_reissued(tmp_path):
    ctx=multiprocessing.get_context('spawn');db=str(tmp_path/'journal.sqlite');marker=str(tmp_path/'effects.txt')
    p=ctx.Process(target=crash_after_side_effect,args=(db,marker));p.start();p.join(timeout=20)
    if p.is_alive():p.terminate();p.join();pytest.fail('child did not finish')
    assert p.exitcode==7
    h=Harness(db,IDENTITY)
    with pytest.raises(AmbiguousExecution):h.step('external_call',{},lambda:pytest.fail('repeated charge'))
    assert (tmp_path/'effects.txt').read_text().splitlines()==['called']
    h.reconcile('external_call',{}, {'saved_response':'verified'})
    assert h.step('external_call',{},lambda:pytest.fail('reissued after recovery'))=={'saved_response':'verified'}
def test_changed_repeat_does_not_share_results(tmp_path):
    first=Harness(tmp_path/'journal.sqlite',IDENTITY);first.step('n',{},lambda:{'repeat':0})
    second=Harness(tmp_path/'journal.sqlite',{**IDENTITY,'repeat':1})
    assert second.step('n',{},lambda:{'repeat':1})=={'repeat':1}
