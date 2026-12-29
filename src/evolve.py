import os;os.environ['OPENBLAS_NUM_THREADS']='1'
import sys;sys.path.insert(0,'src')
from lns import *;from multiprocessing import Pool;import json,hashlib
import anneal
D='d=gradient\n'
def load(ds,mode):
    """回傳 Xt,yt,Xv,yv（dev：訓練書寫者再切出 20 人當驗證；final：訓練全集 vs 測試集）"""
    if ds=='mnist':
        d=np.load('data/mnist.npz')
        return (d['X'][:50000],d['y'][:50000].astype(int),d['X'][50000:],d['y'][50000:].astype(int)) if mode=='dev' else (d['X'],d['y'].astype(int),d['Xt'],d['yt'].astype(int))
    if ds=='zy':    # 注音 37 類：練生成的字；dev 驗證＝另一批生成字＋三種字型，final 考題＝另外三種字型（都不是真人）
        g=dict(np.load('data/zy.npz'));f=dict(np.load('data/zyfont.npz'));o=np.isin(f['t'],['kaiu.ttf','msjhl.ttc','mingliu.ttc'])
        return (g['X'],g['y'],np.r_[g['Xv'],f['X'][~o]],np.r_[g['yv'],f['y'][~o]]) if mode=='dev' else (g['X'],g['y'],f['X'][o],f['y'][o])
    if ds=='all':   # 中國 576 人＋臺灣＋英國＋生成；final 的考題＝中國官方測試書寫者 204 人（tw、uk 另計）
        g=dict(np.load('data/all.npz'));v=g['v'];c=dict(np.load('data/casia_te.npz'))
        return (g['X'][~v],g['y'][~v].astype(int),g['X'][v],g['y'][v].astype(int)) if mode=='dev' else (g['X'],g['y'].astype(int),c['X'],c['y'].astype(int))
    if ds=='bal':   # 四種來源各 6,000 張；考題同 all
        g=dict(np.load('data/bal.npz'));c=dict(np.load('data/casia_te.npz'));return g['X'],g['y'].astype(int),c['X'],c['y'].astype(int)
    if ds=='scr':   # 以螢幕手寫為主：生成筆跡＋臺灣人（奇數編號）變形＋少量英國紙本；驗證＝沒看過的臺灣人（偶數編號）
        g=np.load('data/scr.npz');t=np.load('data/tw.npz');e=t['w']%2==0
        return g['X'],g['y'].astype(int),t['X'][e],t['y'][e].astype(int)
    if ds[:1]=='v':   # vary.py 產生的練習字，驗證／考題放在同一個檔
        g=np.load(f'data/{ds}.npz');return g['X'],g['y'].astype(int),g['Xv'],g['yv'].astype(int)
    if ds=='fuse':  # 類別 0~9 是中文數字、10~19 是阿拉伯數字，輸出再 %10 變成數值
        a=load('mix',mode);b=load('mnist',mode);p=np.random.default_rng(6).permutation(len(b[1]))[:20000]
        return np.r_[a[0],b[0][p]],np.r_[a[1],b[1][p]+10],np.r_[a[2],b[2]],np.r_[a[3],b[3]+10]
    if ds=='mix':   # 紙本字＋拉寬變形＋螢幕筆畫合成，三份混合
        d=np.load('data/zh28.npz');g=np.load('data/pad_aug.npz');k=(d['y']<10)&~d['te'];v=d['w']%5==4;tr=k&~v if mode=='dev' else k;va=k&v if mode=='dev' else (d['y']<10)&d['te'];t=g['Tw']%5!=4 if mode=='dev' else np.ones(len(g['Ty']),bool)
        ns=int(float(os.environ.get('SYN','6000')));p=np.random.default_rng(5).permutation(len(g['Sy']))[:ns]
        return np.r_[d['X'][tr],g['T'][t],g['S'][p]],np.r_[d['y'][tr],g['Ty'][t],g['Sy'][p]].astype(int),d['X'][va],d['y'][va].astype(int)
    d=np.load('data/zh28.npz');n=15 if ds=='zh28x15' else 10;k=d['y']<n;AUG=os.environ.get('AUG');a=np.load('data/zh28_aug.npz') if AUG else dict(y=d['y'],w=d['w']);ka=a['y']<n
    if mode=='dev':tr=k&~d['te']&(d['w']%5!=4);va=k&~d['te']&(d['w']%5==4);ka&=a['w']%5!=4
    else:tr=k&~d['te'];va=k&d['te']
    if not AUG:return d['X'][tr],d['y'][tr].astype(int),d['X'][va],d['y'][va].astype(int)
    return np.r_[d['X'][tr],d['X'][tr],a['X'][ka]],np.r_[d['y'][tr],d['y'][tr],a['y'][ka]].astype(int),d['X'][va],d['y'][va].astype(int)
def _f(a):e,pre,X=a;return feats(e,X,pre).astype(np.float32)
def init(p,s,n):
    global F_,y_,B_;F_=np.load(p+'F.npy',mmap_mode='r');y_=np.load(p+'y.npy');B_=book(s,n)
def child(a):
    seed,idx,al,b,nsub,kw=a;rng=np.random.default_rng(seed);p=np.sort(rng.choice(len(y_),min(nsub,len(y_)),replace=False))
    r=lns(np.array(F_[p]),y_[p],B_,budget=b,a=al,seed=seed,idx=idx,order=['rand','hard'][seed%2],**kw)
    q=np.sort(np.random.default_rng(12345).choice(len(y_),min(16000,len(y_)),replace=False))  # 共同的適應度樣本
    P=Prob(np.array(F_[q]),y_[q],B_);g,c=P.refit_a(r['idx'],r['a']);return c,r['idx'],g
def polish(a):
    seed,idx,q=a;W=''.join(chr(CH[i]) for i in idx);big=B_.shape[1]>20;p=np.sort(np.random.default_rng(seed).choice(len(y_),min(9000 if big else 20000,len(y_)),replace=False))
    r=anneal.solve(np.array(F_[p]),y_[p],B_,seed=seed,init=W,sweeps=4 if big else 25,t0=.0006,t1=.0002,q=q,polish=2 if big else 6);W=r['W'];S=F_@B_[[CH.index(ord(c)) for c in W]];return float((S.argmax(1)==y_).mean()),W
def evolve(ds,e,s,budget,mode,pop=16,tc=float(os.environ.get('TC','12')),nsub=int(os.environ.get('NSUB','4000')),seed=0,procs=int(os.environ.get('PROCS','8')),verbose=True):
    pre=D if 'd(' in e else '';n={'zh28x15':15,'fuse':20,'zy':37}.get(ds,10);Xt,yt,Xv,yv=load(ds,mode);t0=time.time()
    tag=hashlib.md5(f'{ds}{e}{s}{mode}{seed}'.encode()).hexdigest()[:8];p=f'out/_{tag}_'
    with Pool(procs) as P:F=np.concatenate(P.map(_f,[(e,pre,x) for x in np.array_split(Xt,64)]));V=np.concatenate(P.map(_f,[(e,pre,x) for x in np.array_split(Xv,16)]))
    sc=np.sqrt((F.astype(float)**2).mean());np.save(p+'F.npy',F/np.float32(sc));np.save(p+'y.npy',yt);K=F.shape[1];rng=np.random.default_rng(seed+99);sd=seed*100000;t0=time.time()
    with Pool(procs,init,(p,s,n)) as P:
        pp=P.map(child,[(sd+i,None,2.,tc,nsub,dict(T0=.001*(i%3))) for i in range(pop)],chunksize=1);sd+=pop;g=0
        while time.time()-t0<budget*.88:
            J=[]
            for _ in range(procs):
                a,b=rng.choice(len(pp),2,replace=False);a,b=sorted((a,b),key=lambda i:pp[i][0]) if rng.random()<.6 else (a,b);m=np.zeros(K,bool)
                for _ in range(rng.integers(1,4)):u=rng.integers(0,K);m[u:u+rng.integers(2,max(3,K//2))]=1
                J.append((sd,np.where(m,pp[b][1],pp[a][1]),pp[a][2],tc,nsub,dict(T0=float(rng.choice([0,.001])))));sd+=1
            for r in P.map(child,J,chunksize=1):
                h=[(r[1]!=x[1]).sum() for x in pp];i=int(np.argmin(h))
                if h[i]>K*.4:i=max(range(len(pp)),key=lambda j:pp[j][0])
                if r[0]<pp[i][0]:pp[i]=r
            g+=1
            if verbose and g%4==0:v=sorted(x[0] for x in pp);print(f'   {time.time()-t0:.0f}s gen{g} best={v[0]:.4f} med={v[len(v)//2]:.4f}',flush=True)
        pp.sort(key=lambda x:x[0]);R=P.map(polish,[(i*10+j,pp[i][1],q) for i in range(4) for j,q in enumerate((.1,.3,1.,3.))],chunksize=1)
    B=book(s,n);R.sort(key=lambda r:-r[0]);tr,W=R[0];va=float(((V@B[[CH.index(ord(c)) for c in W]]).argmax(1)==yv).mean())
    pg=program(W,e,s,n,pre)+('%10' if n==20 else '');out=dict(ds=ds,mode=mode,expr=e,s=s,K=K,bytes=len(pg),ce=pp[0][0],train=tr,W=W,prog=pg,**{'test' if mode=='final' else 'val':va})
    if n==20:g=(V@B[[CH.index(ord(c)) for c in W]]).argmax(1)%10==yv%10;out['zh'],out['arab']=float(g[yv<10].mean()),float(g[yv>9].mean())
    if mode=='final':
        from golf import run;out['test_exec']=float((run(out['prog'],Xv)==(yv%10 if n==20 else yv)).mean())
    if ds=='zy':
        from golf import run;g=dict(np.load('data/zy.npz'));out['gen']=float((run(out['prog'],g['Xv'])==g['yv']).mean())
    if ds in('scr','all','bal') or ds[:1]=='v':
        from golf import run;d=np.load('data/zh28.npz');k=(d['y']<10)&d['te'];out['uk']=float((run(out['prog'],d['X'][k])==d['y'][k]).mean());t=np.load('data/tw.npz');e=t['w']%2==0;out['tw']=float((run(out['prog'],t['X'][e])==t['y'][e]).mean())
    if n in(10,20) and os.path.exists('data/padtest.npz'):
        from golf import run;q=np.load('data/padtest.npz');h=run(out['prog'],q['X'])==q['y'];out['pad']={str(t):round(float(h[q['tag']==t].mean()),3) for t in np.unique(q['tag'])}
    os.remove(p+'F.npy');os.remove(p+'y.npy');json.dump(out,open(f'out/evo_{ds}_{mode}_{out["bytes"]}_{tag}.json','w'));return out
if __name__=='__main__':
    ds,e,s,b,mode=sys.argv[1:6];o=evolve(ds,e,int(s),float(b),mode,seed=int(sys.argv[6]) if len(sys.argv)>6 else 0);print({k:(round(v,4) if isinstance(v,float) else v) for k,v in o.items() if k not in('prog',)},flush=True)
