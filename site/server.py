"""手寫數字試寫站，本機試用版：py site/server.py → http://127.0.0.1:8793
只聽本機；預設會存，使用者按「我不願意」後網頁就不送資料。存 site/data/samples.db。
每位書寫者第一次存字時隨機分到 train 或 exam；exam 是封存的考題，匯出練習資料時不會帶出。"""
import json,math,re,secrets,sqlite3,sys
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
D=Path(__file__).parent;CONSENT='2026-12-29-web3';MAX=200_000
FILES={'/':('index.html','text/html'),'/core.js':('core.js','text/javascript'),'/models.js':('models.js','text/javascript'),'/font.woff2':('font.woff2','font/woff2')}
UID=re.compile(r'[0-9a-f]{32}');IDS=set(re.findall(r'"id": "([^"]+)"',(D/'models.js').read_text(encoding='utf8')))
SCHEMA='''CREATE TABLE IF NOT EXISTS writers(id TEXT PRIMARY KEY,split TEXT NOT NULL CHECK(split IN('train','exam')));
CREATE TABLE IF NOT EXISTS samples(id TEXT PRIMARY KEY,writer TEXT NOT NULL REFERENCES writers(id),day TEXT NOT NULL,consent TEXT NOT NULL,
label INTEGER NOT NULL,answer INTEGER NOT NULL,model TEXT NOT NULL,pointer TEXT NOT NULL,strokes TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS gone(id TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS counts(day TEXT NOT NULL,what TEXT NOT NULL,n INTEGER NOT NULL,PRIMARY KEY(day,what));'''   # gone：刪除後作廢的隨機編號，擋住遲到的存檔
class Bad(ValueError):pass
def connect(path):
    c=sqlite3.connect(path,timeout=4);c.executescript(SCHEMA);c.execute('PRAGMA secure_delete=ON');return c
def need(ok,msg):
    if not ok:raise Bad(msg)
def digit(v):return type(v) is int and 0<=v<=9
def check(d):
    need(isinstance(d,dict),'格式不對');need(d.get('consent')==CONSENT,'說明版本不對，不儲存')
    for k in('id','writer'):need(isinstance(d.get(k),str) and UID.fullmatch(d[k]),k+' 不對')
    for k in('label','answer'):need(digit(d.get(k)),k+' 不對')
    need(d.get('pointer') in('mouse','pen','touch'),'輸入方式不對')
    need(isinstance(d.get('model'),str) and d['model'] in IDS,'模型版本不對')
    s=d.get('strokes');need(isinstance(s,list) and 1<=len(s)<=40,'筆畫數不對')
    for t in s:
        need(isinstance(t,list) and 1<=len(t)<=3000,'筆畫太長或是空的')
        for p in t:need(isinstance(p,list) and len(p)==2 and all(type(v) in(int,float) and math.isfinite(v) and -50<=v<=490 for v in p),'座標不對')
def save(db,d,day):
    check(d);c=connect(db)
    try:
        with c:
            c.execute('BEGIN IMMEDIATE');need(not c.execute('SELECT 1 FROM gone WHERE id IN(?,?)',(d['id'],d['writer'])).fetchone(),'這個編號已經刪除')
            c.execute('INSERT OR IGNORE INTO writers VALUES(?,?)',(d['writer'],secrets.choice(('train','exam'))))
            c.execute('INSERT INTO samples VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET label=excluded.label,answer=excluded.answer,model=excluded.model,pointer=excluded.pointer,strokes=excluded.strokes WHERE writer=excluded.writer',(d['id'],d['writer'],day,CONSENT,d['label'],d['answer'],d['model'],d['pointer'],json.dumps(d['strokes'],separators=(',',':'))))
            need(c.execute('SELECT writer FROM samples WHERE id=?',(d['id'],)).fetchone()[0]==d['writer'],'編號重複')
        return c.execute('SELECT COUNT(*) FROM samples WHERE writer=?',(d['writer'],)).fetchone()[0]
    finally:c.close()
def discard(db,d):   # 存檔結果不明、使用者又放棄的那一個字
    need(isinstance(d,dict) and all(isinstance(d.get(k),str) and UID.fullmatch(d[k]) for k in('id','writer')),'編號不對');c=connect(db)
    try:
        with c:
            c.execute('BEGIN IMMEDIATE');r=c.execute('SELECT writer FROM samples WHERE id=?',(d['id'],)).fetchone()
            if r and r[0]!=d['writer']:return 0
            c.execute('INSERT OR IGNORE INTO gone VALUES(?)',(d['id'],));return c.execute('DELETE FROM samples WHERE id=?',(d['id'],)).rowcount
    finally:c.close()
def forget(db,d):
    need(isinstance(d,dict) and isinstance(d.get('writer'),str) and UID.fullmatch(d['writer']),'writer 不對');c=connect(db)
    try:
        with c:
            c.execute('BEGIN IMMEDIATE');c.execute('INSERT OR IGNORE INTO gone VALUES(?)',(d['writer'],));n=c.execute('DELETE FROM samples WHERE writer=?',(d['writer'],)).rowcount;c.execute('DELETE FROM writers WHERE id=?',(d['writer'],))
        return n
    finally:c.close()
def count(db,d,day):   # 每日總次數，不帶編號
    need(d.get('what') in('open','write','tap'),'沒有這個計數');c=connect(db)
    try:
        with c:c.execute('INSERT INTO counts VALUES(?,?,1) ON CONFLICT(day,what) DO UPDATE SET n=n+1',(day,d['what']))
        return True
    finally:c.close()
class H(BaseHTTPRequestHandler):
    timeout=15
    def reply(s,code,body,kind='application/json'):
        b=body if isinstance(body,bytes) else json.dumps(body,ensure_ascii=False).encode()
        s.send_response(code);s.send_header('Content-Type',kind+'; charset=utf-8');s.send_header('Content-Length',str(len(b)));s.send_header('Cache-Control','no-store');s.send_header('X-Content-Type-Options','nosniff')
        s.send_header('Content-Security-Policy',"default-src 'none'; script-src 'self' 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; font-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'self'");s.end_headers();s.wfile.write(b)
    def local(s):   # 擋掉別的網站借瀏覽器送資料進來
        p=s.server.server_address[1];h=s.headers.get('Host','');return h==f'127.0.0.1:{p}' and s.headers.get('Origin','http://'+h)=='http://'+h
    def do_GET(s):
        p=s.server.server_address[1]
        if s.headers.get('Host')==f'localhost:{p}':   # 統一網址，避免同一人變成兩個編號
            s.send_response(302);s.send_header('Location',f'http://127.0.0.1:{p}/');s.send_header('Content-Length','0');return s.end_headers()
        if not s.local():return s.reply(403,{'error':'只限本機'})
        f=FILES.get(s.path.split('?')[0])
        s.reply(200,(D/f[0]).read_bytes(),f[1]) if f else s.reply(404,{'error':'沒有這一頁'})
    def do_POST(s):
        from datetime import date
        s.close_connection=True
        if not s.local() or s.headers.get('Content-Type','').split(';')[0]!='application/json':return s.reply(403,{'error':'來源不對'})
        try:
            n=s.headers.get('Content-Length','');need(n.isdigit() and 0<int(n)<=MAX,'資料太大或是空的')
            try:d=json.loads(s.rfile.read(int(n)))
            except (ValueError,RecursionError):raise Bad('格式不對')
            if s.path.split('?')[0]!='/api/digits':return s.reply(404,{'error':'沒有這個功能'})
            op=d.get('op') if isinstance(d,dict) else None
            if op=='save':s.reply(200,{'saved':save(s.server.db,d,date.today().isoformat())})
            elif op=='discard':s.reply(200,{'deleted':discard(s.server.db,d)})
            elif op=='forget':s.reply(200,{'deleted':forget(s.server.db,d)})
            elif op=='count':s.reply(200,{'counted':count(s.server.db,d,date.today().isoformat())})
            else:raise Bad('沒有這個功能')
        except Bad as e:s.reply(400,{'error':str(e)})
        except sqlite3.Error as e:print('資料庫錯誤：',e,file=sys.stderr);s.reply(500,{'error':'存檔失敗'})
    def log_message(s,f,*a):print(f%a)   # 不記 IP
def serve(port=8793,db=None):
    v=ThreadingHTTPServer(('127.0.0.1',port),H);v.db=str(db or D/'data'/'samples.db');connect(v.db).close();return v
if __name__=='__main__':
    v=serve(int(sys.argv[1]) if len(sys.argv)>1 else 8793);print(f'http://127.0.0.1:{v.server_address[1]}',flush=True)
    try:v.serve_forever()
    except KeyboardInterrupt:pass
