import json
from fastapi.testclient import TestClient
from psyagent.platform_api import create_app
def test_validation_demo_fixed_routes(monkeypatch,tmp_path):
    import psyagent.platform_api as module
    monkeypatch.setattr(module,'PROJECT_ROOT',tmp_path)
    path=tmp_path/'HR_DEMO/13_多Agent_Harness与微调';path.mkdir(parents=True)
    (path/'index.html').write_text('<h1>validation fixture</h1>',encoding='utf-8')
    (path/'summary.json').write_text(json.dumps({'fixture':True}),encoding='utf-8')
    client=TestClient(create_app())
    assert client.get('/research-validation').status_code==200
    assert client.get('/api/research-validation').json()=={'fixture':True}
    assert client.get('/research-validation-assets/summary.json').status_code==200
    assert client.get('/research-validation-assets/.env').status_code==404
def test_missing_validation_artifact_is_not_fabricated(monkeypatch,tmp_path):
    import psyagent.platform_api as module
    monkeypatch.setattr(module,'PROJECT_ROOT',tmp_path)
    client=TestClient(create_app())
    assert client.get('/api/research-validation').status_code==404
