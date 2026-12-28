"""字元搜尋核心：heat-bath（Gibbs）退火。每一步固定其他字元，把第 k 個字元的 93 種選擇全部算一次損失，再依溫度抽樣。
損失 s_i=Σ_j max(0,1+T·margin)^2，再做 s/(1+q·s) 飽和（q>0 時貼近「錯誤率」，對髒樣本不敏感）。"""
import numpy as np
from numba import njit
from golf import CH,book,program,feats
@njit(fastmath=True,cache=True,nogil=True)
def candloss(f,D,B,cur,T,q,off,L):
    C,n=B.shape;tmp=np.empty(D.shape[1],np.float32);one=np.float32(1);zero=np.float32(0)
    for c in range(C):
        tot=0.
        for y in range(n):
            a,b=off[y],off[y+1]
            t=tmp[a:b];t[:]=zero;ff=f[a:b]
            for j in range(n):
                if j==y:continue
                db=T*((B[c,j]-B[c,y])-(B[cur,j]-B[cur,y]));d=D[j,a:b]
                for i in range(b-a):
                    v=one+T*d[i]+ff[i]*db
                    v=max(v,zero);t[i]+=v*v
            s=zero
            for i in range(b-a):s+=t[i]/(one+q*t[i])
            tot+=s
        L[c]=tot
@njit(fastmath=True,cache=True,nogil=True)
def total(D,T,q,off):
    n=D.shape[0];tot=0.;err=0
    for y in range(n):
        for i in range(off[y],off[y+1]):
            t=np.float32(0);m=np.float32(-1e30)
            for j in range(n):
                if j!=y:
                    v=max(np.float32(1)+T*D[j,i],np.float32(0));t+=v*v;m=max(m,D[j,i])
            tot+=t/(1+q*t);err+=m>=0
    return tot,err
@njit(fastmath=True,cache=True,nogil=True)
def margins(F,B,idx,off):
    K,N=F.shape;n=B.shape[1];D=np.zeros((n,N),np.float32)
    for y in range(n):
        for j in range(n):
            for k in range(K):
                db=B[idx[k],j]-B[idx[k],y]
                if db!=0:
                    for i in range(off[y],off[y+1]):D[j,i]+=F[k,i]*db
    return D
@njit(fastmath=True,cache=True,nogil=True)
def anneal(F,B,off,idx,T,taus,q,seed,allowed):
    """F:(K,N) 依類別排序；taus：每一輪的溫度（以平均每樣本損失為單位）。"""
    np.random.seed(seed);K,N=F.shape;n=B.shape[1];C=B.shape[0]
    D=margins(F,B,idx,off);L=np.empty(C,np.float64);best=1e30;bi=idx.copy();bT=T;be=0
    for tau in taus:
        # 線搜尋 margin 尺度
        g=T;l0,_=total(D,T,q,off)
        for m in (.8,.9,1.1,1.25):
            l,_=total(D,np.float32(T*m),q,off)
            if l<l0:l0=l;g=T*m
        T=np.float32(g)
        for k in np.random.permutation(K):
            candloss(F[k],D,B,idx[k],T,q,off,L)
            for c in range(C):
                if not allowed[c]:L[c]=1e30
            lo=L.min()
            if tau<=0:c=int(np.argmin(L))
            else:
                p=np.exp(-(L-lo)/(tau*N));u=np.random.random()*p.sum();c=0;a=p[0]
                while a<u and c<C-1:c+=1;a+=p[c]
            if c!=idx[k] and (tau>0 or L[c]<L[idx[k]]*(1-1e-7)):
                o=idx[k];idx[k]=c
                for y in range(n):
                    for j in range(n):
                        db=(B[c,j]-B[c,y])-(B[o,j]-B[o,y])
                        for i in range(off[y],off[y+1]):D[j,i]+=F[k,i]*db
        l,e=total(D,T,q,off)
        if l<best:best=l;bi=idx.copy();bT=T;be=e
    return bi,bT,best/N,1-be/N
def prep(F,y):
    o=np.argsort(y,kind='stable');n=int(y.max())+1;off=np.r_[0,np.cumsum(np.bincount(y,minlength=n))].astype(np.int64)
    sc=np.sqrt((F**2).mean());return np.ascontiguousarray((F[o]/sc).T.astype(np.float32)),off,sc
def solve(F,y,B,seed=0,sweeps=200,t0=.03,t1=.0003,q=.3,q1=None,init=None,polish=30,allowed=None):
    G,off,sc=prep(F,y);rng=np.random.default_rng(seed);K=len(G)
    al=np.ones(len(CH),np.bool_) if allowed is None else allowed
    idx=(np.array([CH.index(ord(c)) for c in init]) if init else rng.choice(np.where(al)[0],K)).astype(np.int64)
    ta=np.geomspace(t0,t1,sweeps).astype(np.float64)
    idx,T,l,a=anneal(G,B,off,idx,np.float32(1.),ta,np.float32(q),seed,al)
    idx,T,l,a=anneal(G,B,off,idx.copy(),np.float32(T),np.zeros(polish),np.float32(q if q1 is None else q1),seed,al)
    return dict(W=''.join(chr(CH[i]) for i in idx),loss=l,train=a,T=float(T))
def acc(F,y,B,W):return float(((F@B[[CH.index(ord(c)) for c in W]]).argmax(1)==y).mean())
