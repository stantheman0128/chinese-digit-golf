"""臺灣樣本：南臺科技大學電子系「中文 MNIST」（CC BY-NC 4.0，李博明），只抓零～九，保留書寫者編號 → data/tw.npz"""
import sys;sys.path.insert(0,'src')
import urllib.request,urllib.parse,json,base64,io,time,numpy as np
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import prep
N='零一二三四五六七八九'
def get(a):
    s,i=a;o=[]
    for off in (0,100):
        q=urllib.parse.urlencode(dict(dataset='AlienKevin/STUSTEECS_Chinese_MNIST',config='default',split=s,where=f'"character"=\'{N[i]}\'',offset=off,length=100))
        for t in range(6):
            try:d=json.load(urllib.request.urlopen('https://datasets-server.huggingface.co/filter?'+q,timeout=90));break
            except Exception as e:err=e;time.sleep(5*(t+1))
        else:raise err
        o+=[(i,r['row']['writer_id'],r['row']['image'],s) for r in d['rows']]
        if d['num_rows_total']<=off+100:break
    return o
if __name__=='__main__':
    with ThreadPoolExecutor(2) as P:R=sum(P.map(get,[(s,i) for i in range(10) for s in('train','test')]),[])
    I=[np.asarray(Image.open(io.BytesIO(base64.b64decode(r[2]))).convert('L')) for r in R];print(I[0].shape,I[0].min(),I[0].max(),np.median(I[0]))
    if np.median(I[0])>127:I=[255-a for a in I]
    X=np.stack([prep.mnistify(a) for a in I]);y=np.array([r[0] for r in R]);w=np.array([r[1] for r in R]);sp=np.array([r[3] for r in R])
    np.savez_compressed('data/tw.npz',R=np.stack([a if a.shape==I[0].shape else np.asarray(Image.fromarray(a).resize(I[0].shape[::-1])) for a in I]),X=X,y=y,w=w,sp=sp);print(X.shape,np.bincount(y),'書寫者',len(np.unique(w)),{s:(len(np.unique(w[sp==s])),int((sp==s).sum())) for s in('train','test')},'兩邊重疊的書寫者',len(set(w[sp=='train'])&set(w[sp=='test'])))
    Image.fromarray(np.vstack([np.hstack(X[np.where(y==c)[0][:24]]) for c in range(10)])).resize((1344,560),0).save('out/view_tw.png')
