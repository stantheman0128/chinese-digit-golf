"""把網站收到的筆跡抓下來：py -X utf8 site/pull.py → site/data/web-train.jsonl（只有練習用的人）
加 --exam 才會抓封存考題；同一批考題只考一次，考前先把模型定下來。加 --count 只看數量。
用這台電腦已登入的 wrangler 讀 Cloudflare D1「chinese-digits」，網站上沒有公開的讀取網址。"""
import json,os,subprocess,sys
from pathlib import Path
D=Path(__file__).parent/'data';WEB=Path(os.environ.get('SITE_REPO') or Path(__file__).resolve().parents[3]/'stan-portfolio')   # 放 wrangler.toml 的網站資料夾
def q(sql):
    r=subprocess.run(['npx.cmd','wrangler','d1','execute','chinese-digits','--remote','--json','--command',sql],cwd=WEB,capture_output=True,text=True,encoding='utf8')
    if r.returncode:sys.exit('讀取失敗：'+(r.stdout+r.stderr)[-600:])
    return json.loads(r.stdout[r.stdout.index('['):])[0]['results']
if '--count' in sys.argv:
    for r in q('SELECT w.split,COUNT(*) AS n,COUNT(DISTINCT s.writer) AS people,SUM(s.answer=s.label) AS ok FROM samples s JOIN writers w ON w.id=s.writer GROUP BY w.split'):print(r['split'],r['n'],'張',r['people'],'人，認對',r['ok'])
    for r in q("SELECT day,SUM(n*(what='open')) AS o,SUM(n*(what='write')) AS w,SUM(n*(what='tap')) AS t FROM counts GROUP BY day ORDER BY day"):print(r['day'],'開啟',r['o'],'次，寫字',r['w'],'個，點答案',r['t'],'次')
else:
    k='exam' if '--exam' in sys.argv else 'train';R=[];last=0
    while b:=q(f"SELECT s.rowid AS r,s.id,s.writer,s.label,s.answer,s.model,s.strokes FROM samples s JOIN writers w ON w.id=s.writer WHERE w.split='{k}' AND s.rowid>{last} ORDER BY s.rowid LIMIT 1000"):
        last=b[-1]['r'];R+=[{**{a:x[a] for a in('id','writer','label','answer','model')},'strokes':json.loads(x['strokes'])} for x in b]
    D.mkdir(exist_ok=True);f=D/f'web-{k}.jsonl';f.write_text(''.join(json.dumps(r)+'\n' for r in R),encoding='utf8');print(f,len(R),'張',len({r['writer'] for r in R}),'人')
