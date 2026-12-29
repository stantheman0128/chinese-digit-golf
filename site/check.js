// node site/check.js：網站的字形整理與模型，和 Python 逐張比對（要先有 out/t28.bin、t28n.bin 與 site_pred.json）
const fs=require('fs');eval(fs.readFileSync('site/core.js','utf8')+fs.readFileSync('site/models.js','utf8')+';globalThis.K={classify,weights,MODELS,square}');
const X=fs.readFileSync('out/t28.bin'),Y=fs.readFileSync('out/t28n.bin'),T=JSON.parse(fs.readFileSync('out/site_pred.json')),m=K.MODELS.screen;m.w=K.weights(m.W);let e=0,px=0,mx=0;
for(let i=0;i<T.y.length;i++){const s=K.square(X.subarray(i*784,i*784+784));for(let j=0;j<784;j++){const d=Math.abs(s[j]-Y[i*784+j]);px+=d>0;mx=Math.max(mx,d)}e+=K.classify(s,m).p===T.screen[i]}
console.log('答案一致',e+'/'+T.y.length,'不同的像素',px,'最大差',mx);process.exit(e===T.y.length?0:1);
