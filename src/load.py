# 把原始 jpg / idx 轉成 npz；不做任何前處理（X 就是資料集原圖）
import re,glob,os,sys,numpy as np
from PIL import Image
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def folder(d):
    X=[];M=[]
    for f in glob.glob(glob.escape(d)+'/*.jpg'):
        a,b,c=map(int,re.search(r'\{(\d+),(\d+),(\d+)\}',f).groups())
        X.append(np.array(Image.open(f)));M.append((a,b,c))
    M=np.array(M);o=np.lexsort(M.T[::-1]);return X,M,o
if __name__=='__main__':
    for n,d in(('raw','Raw Dataset'),('lowres','Low Resolution Dataset')):
        X,M,o=folder(f'{R}/data/ncl_{n}/{d}')
        sh={x.shape for x in X};print(n,len(X),sh,X[0].dtype,'writers',len(set(M[:,0])),'samples',len(set(M[:,1])),'codes',sorted(set(M[:,2])))
        X=np.stack(X)[o];M=M[o];np.savez_compressed(f'{R}/data/{n}.npz',X=X,M=M);print(X.min(),X.max(),X.mean())
    if not os.path.isdir(f'{R}/data/mnist'):sys.exit()   # MNIST 只有對照實驗要用
    g=lambda f,k:np.frombuffer(open(f'{R}/data/mnist/{f}','rb').read(),np.uint8)[k:]
    np.savez_compressed(f'{R}/data/mnist.npz',X=g('train-images-idx3-ubyte',16).reshape(-1,28,28),y=g('train-labels-idx1-ubyte',8),Xt=g('t10k-images-idx3-ubyte',16).reshape(-1,28,28),yt=g('t10k-labels-idx1-ubyte',8))
