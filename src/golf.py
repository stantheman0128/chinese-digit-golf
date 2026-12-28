"""把「一行 numpy 運算式」當成搜尋單位：特徵一律真的逐張執行該運算式，權重是字串裡的每個字元。"""
import os
os.environ.setdefault('NUMBA_NUM_THREADS','8')
import numpy as np,hashlib,numba as nb
from numba import njit,prange
CH=[c for c in range(32,127) if chr(c) not in '"\\']          # 可直接寫進 b"..." 的可列印 ASCII
def program(W,expr,s=11,n=10,pre='',arg='argmin'):
    r=f'c_[{s}:{s+n}]' if s else f'c_[:{n}]'
    return f'from numpy import*\n{pre}p={arg}([*b"{W}"]**{r}@{expr})'
def book(s=11,n=10,arg='argmin'):
    with np.errstate(all='ignore'):
        B=(np.array(CH,np.int64)[None]**np.arange(s,s+n,dtype=np.int64)[:,None]).astype(np.float64)
    B/=2.**63
    return (B if arg=='argmax' else -B).T.astype(np.float32)   # (字元, 類別)，越大越好
def feats(expr,X,pre='',scale=False):
    ns={};exec('from numpy import*\n'+pre,ns);f=eval('lambda X:'+expr,ns)
    if scale:X=X/255.
    out=[]
    for x in X:
        a=np.asarray(f(x));out.append(a.real.astype(np.float64).ravel())
    return np.array(out)
@njit(parallel=True,fastmath=True,cache=True)
def sweep(F,y,B,idx,S,T,order,w_acc):
    N,K=F.shape;C,n=B.shape;ch=0;nt=nb.get_num_threads();blk=(N+nt-1)//nt
    for k in order:
        cur=idx[k];L=np.zeros((nt,C),np.float64)
        for t in prange(nt):
            for i in range(t*blk,min(N,(t+1)*blk)):
                f=F[i,k];yi=y[i];b=np.empty(n,np.float32)
                for j in range(n):b[j]=S[i,j]-f*B[cur,j]
                for c in range(C):
                    sy=b[yi]+f*B[c,yi];tot=np.float32(0);mx=np.float32(-1e30)
                    for j in range(n):
                        z=b[j]+f*B[c,j]-sy
                        tot+=np.exp(min(T*z,np.float32(60)))
                        if j!=yi and z>mx:mx=z
                    L[t,c]+=np.log(tot)+(w_acc if mx>=0 else 0.)
        l=L.sum(0);c=np.argmin(l)
        if l[c]<l[cur]-1e-9:
            ch+=1;idx[k]=c
            for i in prange(N):
                for j in range(n):S[i,j]+=F[i,k]*(B[c,j]-B[cur,j])
    return ch
@njit(parallel=True,fastmath=True,cache=True)
def loss(S,y,T):
    l=0.
    for i in prange(S.shape[0]):
        t=0.
        for j in range(S.shape[1]):t+=np.exp(min(T*(S[i,j]-S[i,y[i]]),60.))
        l+=np.log(t)
    return l
def search(F,y,B,seed=0,restarts=1,sweeps=12,w_acc=0.,init=None,kicks=0,Fv=None,yv=None):
    """座標下降：一次換一個字元，看交叉熵有沒有變小；kicks 是局部打亂再重爬（iterated local search）。"""
    rng=np.random.default_rng(seed);sc=np.sqrt((F**2).mean());F=(F/sc).astype(np.float32);y=y.astype(np.int64)
    K=F.shape[1];best=None
    def bestT(S,T):
        g=[T*q for q in(.5,.7,.85,1,1.2,1.5,2)];return g[int(np.argmin([loss(S,y,t) for t in g]))]
    def climb(idx,T):
        S=(F@B[idx]).astype(np.float32)
        for it in range(sweeps):
            for _ in range(2):T=bestT(S,T)
            ch=sweep(F,y,B,idx,S,np.float32(T),rng.permutation(K),w_acc)
            if ch==0:break
        S=(F@B[idx]).astype(np.float32);T=bestT(S,T)
        acc=(S.argmax(1)==y).mean();return loss(S,y,T)+w_acc*(1-acc)*len(y),acc,idx,T
    for r in range(restarts):
        idx=(np.array([CH.index(ord(c)) for c in init]) if init and r==0 else rng.integers(0,len(CH),K)).astype(np.int64)
        cand=climb(idx,2.)
        for q in range(kicks):
            i2=cand[2].copy();m=rng.choice(K,min(K,rng.integers(2,6)),replace=False);i2[m]=rng.integers(0,len(CH),len(m))
            c2=climb(i2,cand[3])
            if c2[0]<cand[0]:cand=c2
        if best is None or cand[0]<best[0]:best=cand
    W=''.join(chr(CH[i]) for i in best[2])
    r=dict(W=W,loss=best[0]/len(y),train=best[1])
    if Fv is not None:r['val']=float(((Fv/sc@B[best[2]]).argmax(1)==yv).mean())
    return r
def run(prog,X,scale=False):
    """最終驗收只走這裡：原封不動 exec 整支程式，一次一張圖。"""
    c=compile(prog,'golf','exec');o=[]
    for x in X:
        g={'X':x/255. if scale else x};exec(c,g);o.append(int(g['p']))
    return np.array(o)
