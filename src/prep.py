# 中文數字 → MNIST 格式：筆畫外框縮放到 20x20（保長寬比）、以重心置中貼進 28x28（同 MNIST），再輕微高斯柔化（同 EMNIST 的做法）。
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
SIGMA=.9   # EMNIST 式柔化：讓筆畫粗細接近 MNIST；只用驗證書寫者選定
def mnistify(x,thr=.25):
    x=x.astype(np.float32);m=x>thr*x.max()
    r=np.where(m.any(1))[0];c=np.where(m.any(0))[0]
    b=x[r[0]:r[-1]+1,c[0]:c[-1]+1];h,w=b.shape;s=20/max(h,w)
    nh,nw=max(1,round(h*s)),max(1,round(w*s))
    b=np.array(Image.fromarray(b).resize((nw,nh),Image.BOX if s<1 else Image.BILINEAR))
    b=b/b.max()*255
    yy,xx=np.mgrid[:nh,:nw];t=b.sum();cy,cx=(b*yy).sum()/t,(b*xx).sum()/t
    o=np.zeros((28,28),np.float32);y0=int(np.clip(round(13.5-cy),0,28-nh));x0=int(np.clip(round(13.5-cx),0,28-nw))
    o[y0:y0+nh,x0:x0+nw]=b
    o=gaussian_filter(o,SIGMA)
    return np.round(o/o.max()*255).astype(np.uint8)
if __name__=='__main__':
    d=np.load('data/raw.npz');X,M=d['X'],d['M']
    Z=np.stack([mnistify(x) for x in X]);w=M[:,0];te=w%5==0   # 測試集＝編號 5,10,...,100 的 20 位書寫者，訓練完全看不到
    np.savez_compressed('data/zh28.npz',X=Z,y=M[:,2]-1,w=w,te=te)
    np.savez_compressed('data/zh64.npz',X=X,y=M[:,2]-1,w=w,te=te)
    im=np.vstack([np.hstack([Z[(w==a)&(M[:,2]==c)][3] for c in range(1,16)]) for a in(1,7,23,40,55,68,81,99)])
    Image.fromarray(im).resize((1260,672),0).save('out/view_28.png')
