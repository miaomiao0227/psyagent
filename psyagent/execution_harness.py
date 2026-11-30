"""Durable execution journal. Ambiguous external side effects require reconciliation."""
import hashlib,json,sqlite3,time
from pathlib import Path

def canonical(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def digest(value):return hashlib.sha256(canonical(value).encode()).hexdigest()

class AmbiguousExecution(RuntimeError):pass
class Harness:
    def __init__(self,path,identity):
        if not all(k in identity for k in ('task','config','repeat','version')):raise ValueError('explicit task/config/repeat/version required')
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        self.identity=identity;self.thread_id=digest(identity)
        with self.connect() as c:
            c.execute('CREATE TABLE IF NOT EXISTS steps(thread TEXT,node TEXT,input_hash TEXT,status TEXT,output TEXT,error TEXT,PRIMARY KEY(thread,node))')
    def connect(self):
        c=sqlite3.connect(self.path,timeout=30);c.execute('PRAGMA journal_mode=WAL');return c
    def step(self,node,inputs,fn,*,retry_failed=False):
        fingerprint=digest(inputs)
        with self.connect() as c:
            c.execute('BEGIN IMMEDIATE')
            row=c.execute('SELECT input_hash,status,output FROM steps WHERE thread=? AND node=?',(self.thread_id,node)).fetchone()
            if row:
                if row[0]!=fingerprint:raise ValueError('node input changed: '+node)
                if row[1]=='completed':return json.loads(row[2])
                if row[1]=='running' or not retry_failed:raise AmbiguousExecution('reconcile before retry: '+node)
                c.execute("UPDATE steps SET status='running',error=NULL WHERE thread=? AND node=?",(self.thread_id,node))
            else:c.execute('INSERT INTO steps VALUES(?,?,?,?,?,?)',(self.thread_id,node,fingerprint,'running',None,None))
        try:
            result=fn();encoded=canonical(result)
        except Exception as exc:
            with self.connect() as c:c.execute("UPDATE steps SET status='failed',error=? WHERE thread=? AND node=?",(type(exc).__name__,self.thread_id,node))
            raise
        with self.connect() as c:c.execute("UPDATE steps SET status='completed',output=? WHERE thread=? AND node=?",(encoded,self.thread_id,node))
        return result
    def reconcile(self,node,inputs,verified_response):
        """Operator supplies a verified saved response; never automatically reissues API."""
        with self.connect() as c:
            cur=c.execute("UPDATE steps SET status='completed',output=?,error=NULL WHERE thread=? AND node=? AND input_hash=? AND status IN ('running','failed')",(canonical(verified_response),self.thread_id,node,digest(inputs)))
            if cur.rowcount!=1:raise ValueError('no matching unresolved request')
    def snapshot(self):
        with self.connect() as c:return [{'node':n,'status':s,'input_hash':h,'output_hash':digest(json.loads(o)) if o else None} for n,s,h,o in c.execute('SELECT node,status,input_hash,output FROM steps WHERE thread=? ORDER BY node',(self.thread_id,))]
