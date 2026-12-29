"""第一版定案重考（不碰中國資料）：直接 exec 程式原文，不用 golf.run → out/recheck.json"""
import sys,json,glob,os,hashlib,numpy as np;sys.path.insert(0,'src');from normset import apply
from multiprocessing import Pool
L=lambda f:dict(np.load('data/'+f+'.npz'));t,z,q=L('tw'),L('zh28'),L('padtest');e=t['w']%2==0;k=(z['y']<10)&z['te'];s=q['tag']=='synth';u=q['tag']=='user';hd=q['tag']=='hand'
wk=next((n for n in('w','writer') if n in z),None)
T=dict(tw=(t['X'][e],t['y'][e],t['w'][e]),uk=(z['X'][k],z['y'][k],z[wk][k] if wk else None),synth=(q['X'][s],q['y'][s],None),hand=(q['X'][hd],q['y'][hd],None),user=(q['X'][u],q['y'][u],None))
def one(f):
    r=json.load(open(f));c=compile(r['prog'],'p','exec');a=dict(ds=r['ds'],bytes=len(r['prog'].encode()),ascii=all(32<=ord(x)<127 or x=='\n' for x in r['prog']),train=r['train'],saved=r['test'],expr=r['expr'])
    for n,(X,y,w) in T.items():
        p=[]
        for x in (apply(r['ds'][2],X) if r['ds'][:2]=='vn' else X):
            g={'X':x};exec(c,g);p.append(int(g['p']))
        h=np.array(p)==y;a[n]=round(float(h.mean()),4);a[n+'_n']=len(y)
        if n in('tw','uk'):a[n+'_digit']=[round(float(h[y==d].mean()),2) for d in range(10)]
        if w is not None:
            W=np.unique(w);R=np.random.default_rng(0);c1=np.array([h[w==i].sum() for i in W]);c2=np.array([(w==i).sum() for i in W]);j=R.integers(0,len(W),(5000,len(W)));a[n+'_ci']=[round(float(v),4) for v in np.percentile(c1[j].sum(1)/c2[j].sum(1),[2.5,97.5])];a[n+'_writers']=len(W)
    return os.path.basename(f),a
if __name__=='__main__':
    F=sys.argv[1:] or sorted(glob.glob('out/evo_vn2f_final_*.json')+glob.glob('out/evo_scr_final_*.json')+glob.glob('out/evo_mix_final_*.json')+glob.glob('out/evo_zh28_final_138_*.json'))
    H=lambda A:{hashlib.md5(x.tobytes()).digest() for x in A}
    tr=H(L('scr')['X']);print('numpy',np.__version__,'訓練與考題完全相同的圖',{n:len(H(v[0])&tr) for n,v in T.items()});print('臺灣奇偶書寫者重疊',len(set(t['w'][e])&set(t['w'][~e])),'同圖重複',len(H(t['R'][e])&H(t['R'][~e])))
    with Pool(4) as P:o=dict(P.map(one,F,chunksize=1))
    json.dump(o,open('out/recheck.json','w'),indent=1)
    for f,a in o.items():print(f,a)
