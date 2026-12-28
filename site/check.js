// node site/check.js：網站的兩支模型和 Python 在英國紙本 2,000 張上逐張比對（要先有 out/t28.bin 與 out/site_pred.json）
const fs=require('fs');eval(fs.readFileSync('site/core.js','utf8')+fs.readFileSync('site/models.js','utf8')+';globalThis.K={classify,weights,MODELS}');
const X=fs.readFileSync('out/t28.bin'),T=JSON.parse(fs.readFileSync('out/site_pred.json'));let bad=0;
for(const[k,m]of Object.entries(K.MODELS)){m.w=K.weights(m.W);let e=0,o=0;for(let i=0;i<T.y.length;i++){const p=K.classify(X.subarray(i*784,i*784+784),m).p;e+=p===T[k][i];o+=p===T.y[i]}console.log(k,'JS 與 Python 一致',e+'/'+T.y.length,'答對',o);bad+=e!==T.y.length}process.exit(bad?1:0);
