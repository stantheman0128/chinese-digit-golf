"""匯出收到的筆跡：py -X utf8 site/export.py → site/data/train.jsonl（只有練習用的人）
加 --exam 才會匯出封存考題；同一批考題只考一次，考前先把模型定下來。
「人」是以瀏覽器編號計算：換瀏覽器或清掉資料會變成新的人，所以不能保證 exam 的人完全沒出現在 train。"""
import json,sys
from server import D,connect
def rows(db,split):
    c=connect(db)
    try:return [dict(zip(('id','writer','label','answer','model','strokes'),(*r[:5],json.loads(r[5])))) for r in c.execute('SELECT s.id,writer,label,answer,model,strokes FROM samples s JOIN writers w ON w.id=s.writer WHERE split=? ORDER BY s.rowid',(split,))]
    finally:c.close()
if __name__=='__main__':
    k='exam' if '--exam' in sys.argv else 'train';R=rows(D/'data'/'samples.db',k);f=D/'data'/(k+'.jsonl')
    f.write_text(''.join(json.dumps(r)+'\n' for r in R),encoding='utf8');print(f,len(R),'張',len({r['writer'] for r in R}),'人；認錯的',sum(r['answer']!=r['label'] for r in R),'張')
