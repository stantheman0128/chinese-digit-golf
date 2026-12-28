"""py site/test_site.py：用暫存資料庫測儲存、同意、刪除、封存考題"""
import copy,json,sys,tempfile,threading,unittest,urllib.error,urllib.request
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import server,export
G=dict(consent=server.CONSENT,id='a'*32,writer='b'*32,label=6,answer=9,model='scr137-8273e38f',pointer='touch',strokes=[[[1.5,2],[30,40]]])
def server_busy(s):
    r=urllib.request.Request(s.u+'/api/digits',json.dumps({'op':'save',**G}).encode(),{'Content-Type':'application/json'})
    try:urllib.request.urlopen(r,timeout=30);return 200
    except urllib.error.HTTPError as e:
        with e:return e.code
class T(unittest.TestCase):
    def setUp(s):
        s.t=tempfile.TemporaryDirectory();s.db=Path(s.t.name)/'t.db';s.v=server.serve(0,s.db);s.u=f'http://127.0.0.1:{s.v.server_address[1]}';threading.Thread(target=s.v.serve_forever,daemon=True).start()
    def tearDown(s):s.v.shutdown();s.v.server_close();s.t.cleanup()
    def post(s,path,d,**h):
        if isinstance(d,dict):d={'op':dict(samples='save').get(path[5:],path[5:]),**d}
        r=urllib.request.Request(s.u+'/api/digits',d if isinstance(d,bytes) else json.dumps(d).encode(),{'Content-Type':'application/json',**h})
        try:
            with urllib.request.urlopen(r,timeout=5) as q:return q.status,json.load(q)
        except urllib.error.HTTPError as e:
            with e:return e.code,json.load(e)
    def all(s):return export.rows(s.db,'train')+export.rows(s.db,'exam')
    def test_save_retry_forget(s):
        s.assertEqual(s.post('/api/samples',G),(200,{'saved':1}));s.assertEqual(s.post('/api/samples',G),(200,{'saved':1}))
        r=s.all();s.assertEqual(len(r),1);s.assertEqual((r[0]['label'],r[0]['answer'],r[0]['strokes']),(6,9,G['strokes']))
        s.post('/api/samples',{**G,'id':'c'*32,'writer':'d'*32});s.assertEqual(s.post('/api/forget',{'writer':'b'*32}),(200,{'deleted':1}));s.assertEqual([x['writer'] for x in s.all()],['d'*32])
    def test_resend_updates_and_discard(s):
        s.post('/api/samples',G);s.assertEqual(s.post('/api/samples',{**G,'label':7,'strokes':[[[9,9]]]}),(200,{'saved':1}))
        r=s.all();s.assertEqual([(x['label'],x['strokes']) for x in r],[(7,[[[9,9]]])])
        s.assertEqual(s.post('/api/samples',{**G,'writer':'e'*32,'label':1})[0],400);s.assertEqual(s.all(),r)
        s.assertEqual(s.post('/api/discard',{'id':G['id'],'writer':'e'*32}),(200,{'deleted':0}));s.assertEqual(s.post('/api/discard',{'id':G['id'],'writer':G['writer']}),(200,{'deleted':1}));s.assertEqual(s.all(),[])
    def test_late_save_after_delete(s):   # 刪除時還在排隊的存檔，晚到也不能寫進去
        import sqlite3
        for path,extra in(('/api/forget',{}),('/api/discard',{'id':'f'*32})):
            w=('1' if extra else '2')*32;g={**G,'id':'f'*32 if extra else '9'*32,'writer':w}
            s.assertEqual(s.post(path,{'writer':w,**extra})[0],200);s.assertEqual(s.post('/api/samples',g)[0],400);s.assertEqual(s.all(),[])
        k=sqlite3.connect(s.db,isolation_level=None);s.addCleanup(k.close)
        try:k.execute('BEGIN IMMEDIATE');s.assertEqual(server_busy(s),500)   # 只看會回錯誤、不會卡死；遲到的存檔靠 gone 擋
        finally:k.close()
    def test_deleted_bytes_gone(s):
        s.post('/api/samples',{**G,'strokes':[[[123.4,321.9]]*50]});s.assertIn(b'123.4,321.9',s.db.read_bytes());s.post('/api/forget',{'writer':G['writer']});s.assertNotIn(b'123.4,321.9',s.db.read_bytes())
    def test_one_address(s):
        import http.client
        c=http.client.HTTPConnection('127.0.0.1',s.v.server_address[1]);c.request('GET','/',headers={'Host':f'localhost:{s.v.server_address[1]}'});r=c.getresponse();s.assertEqual((r.status,r.getheader('Location')),(302,s.u+'/'));c.close()
    def test_rejects(s):
        for k,v in dict(consent=None,id='x',writer="' OR 1=1",label=True,answer=-1,model='x',pointer='x',strokes=[]).items():
            s.assertEqual(s.post('/api/samples',{**G,k:v})[0],400,k)
        for t in([[]],[[[1]]],[[[1,'2']]],[[[1,9999]]],[[[1,2]]]*41):s.assertEqual(s.post('/api/samples',{**G,'strokes':t})[0],400)
        for raw in(b'[]',b'{',b'"\xff"',b'['*50000,json.dumps({'op':'save',**G}).replace('1.5','NaN').encode()):s.assertEqual(s.post('/api/samples',raw)[0],400)
        d=copy.deepcopy(G);del d['consent'];s.assertEqual(s.post('/api/samples',d)[0],400);s.assertEqual(s.all(),[])
    def test_origin(s):
        s.assertEqual(s.post('/api/samples',G,Origin='https://evil.example')[0],403);s.assertEqual(s.post('/api/samples',G,Host='evil.example')[0],403);s.assertEqual(s.post('/api/samples',G,**{'Content-Type':'text/plain'})[0],403);s.assertEqual(s.all(),[])
    def test_files(s):
        for p in('/','/core.js','/models.js','/font.woff2'):
            with urllib.request.urlopen(s.u+p) as q:s.assertEqual(q.status,200)
        for p in('/server.py','/data/samples.db','/../NOTES.md'):
            with s.assertRaises(urllib.error.HTTPError) as c:urllib.request.urlopen(s.u+p)
            s.assertEqual(c.exception.code,404);c.exception.close()
    def test_split_by_writer(s):
        for w in range(40):
            for i in range(2):s.assertEqual(s.post('/api/samples',{**G,'writer':f'{w:032x}','id':f'{w*2+i:032x}'})[0],200)
        a,b=[{r['writer'] for r in export.rows(s.db,k)} for k in('train','exam')];s.assertFalse(a&b);s.assertEqual(len(a|b),40);s.assertTrue(a and b);s.assertEqual(len(s.all()),80)
if __name__=='__main__':unittest.main()
