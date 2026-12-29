# 137 bytes，認出中文數字 0 到 9

一支 137 bytes 的 Python 程式，認得手寫的零到九，權重就藏在字串裡。

**線上試寫：<https://stan-shih.com/chinese-digits/>**　｜　31 秒示範影片：[中文](../demo/chinese-digits.mp4)、[English](../demo/chinese-digits-en.mp4)

```python
from numpy import*
p=argmin([*b"`kjJgD#cm1:r5<pn,K@xjL;|K4NFv6h]j{`H '?!j[+)5izY"]**c_[11:21]@fft.irfftn(abs(gradient(X))).T[:6,:4].flat)
```

`X` 是 28×28 的灰階圖（0～255，黑底白字），答案在 `p`。圖要先經過前處理：縮放、置中，再把太寬或太瘦的字拉近正方形。

靈感和做法來自 Miles Cranmer 的 [154 bytes MNIST 分類器](https://x.com/MilesCranmer/status/2137236204248764563)。規則也照他的：只用 Python、只用可列印的 ASCII、只 import numpy。

## 成績

| 程式 | 臺灣人的螢幕字（235 張） | 英國掃描紙本（2,000 張，20 人） | 模擬螢幕字（1,000 張） |
|---|---|---|---|
| **網站用的** `out/evo_vn2f_final_137_57d92b8f.json`（多一步字形整理） | **98.3%** | 90.65% | 95.2% |
| 前一版 `out/evo_scr_final_137_8273e38f.json` | 96.17% | 90.75% | 93.6% |
| 紙本版 `out/evo_zh28_final_138_6fc4534c.json`，把 `fabs` 換成 `abs` 就是 137 bytes | 82.13% | **95.70%** | — |

看這些數字時請留意：

- 臺灣那 235 張沒有拿來訓練，但**挑選訓練資料時看過它的成績**，所以 98.3% 可能略偏高（以書寫者重抽樣的 95% 區間是 96.2%～100%）。
- **斜的字是弱點**：同一批字轉 12 度，往左斜剩 84.7%、往右斜剩 91.5%，都比前一版低 1～2 個百分點；拉寬和壓窄則高約 4～5 個百分點。
- 模擬螢幕字和部分訓練資料用同一組筆順骨架產生，其中 30 張與訓練圖完全相同，偏樂觀。
- 考題和 MNIST 不同，不能直接和 154 bytes 的原作比高下。
- 長度不含前處理：筆跡要先縮放、置中、柔化成 28×28（`src/prep.py`），網站用的版本再把短邊最多放大 1.5 倍，拉近正方形（`src/norm.py`）。
- 寫零到九以外的字，它也會硬選一個。

## 怎麼運作

1. `gradient(X)` 把字拆成橫向和縱向兩張邊緣圖。
2. `fft.irfftn(abs(...)).T[:6,:4]` 濃縮成 48 個數字。
3. 字串的 48 個字元各取 11～20 次方（刻意讓 int64 溢位），變成十個字的權重。
4. 相乘後分數最小的就是答案。

## 重新訓練

需要 Python 3、numpy 2（實測 2.3.1，整數須為 int64）、scipy、numba、Pillow。`src/padtest.py` 用到 Windows 內建的標楷體。

資料要自己下載，這裡沒有附：

- 從 <https://doi.org/10.17634/137930-3> 下載 `Raw Dataset` 和 `Low Resolution Dataset`，解壓成 `data/ncl_raw/Raw Dataset/*.jpg` 和 `data/ncl_lowres/Low Resolution Dataset/*.jpg`。
- 臺灣的樣本由 `src/tw.py` 從 Hugging Face 抓取。

在專案根目錄依序執行：

```powershell
$env:PROCS=4                 # 同時跑幾個行程，記憶體不夠就調小
mkdir out -Force
py -X utf8 src/load.py       # 圖檔 → data/raw.npz
py -X utf8 src/prep.py       # → data/zh28.npz、zh64.npz
py -X utf8 src/tw.py         # → data/tw.npz
py -X utf8 src/synth.py 1500 # 生成與變形的筆跡 → data/pad_aug.npz
py -X utf8 src/scr.py        # 螢幕版訓練集 → data/scr.npz
py -X utf8 src/vary.py       # 同樣的配方，另加兩種變形實驗 → data/v*.npz
py -X utf8 src/normset.py    # 套上字形整理 → data/vn*.npz
py -X utf8 src/padtest.py    # 模擬螢幕字考題 → data/padtest.npz
py -X utf8 src/evolve.py vn2f "fft.irfftn(abs(gradient(X))).T[:6,:4].flat" 11 240 final   # 網站用的，240 秒
py -X utf8 src/evolve.py scr  "fft.irfftn(abs(gradient(X))).T[:6,:4].flat" 11 300 final   # 前一版，300 秒
py -X utf8 src/evolve.py zh28 "fft.irfftn(abs(gradient(X))).T[:6,:4].flat" 11 300 final   # 紙本版
py -X utf8 src/recheck.py    # 逐張執行程式原文重新考一次
```

搜尋有時間限制，每次找到的字串和成績不會完全相同。`evolve.py` 裡也留著其他實驗的資料選項，那些資料和腳本沒有放進來。

| 檔案 | 內容 |
|---|---|
| `src/evolve.py` | 演化搜尋：交換片段、修補、最後打磨 |
| `src/lns.py`、`src/anneal.py` | 單次搜尋：放開部分字元重新擬合，以及逐字退火 |
| `src/golf.py` | 組出程式、計算特徵、執行原文驗收 |
| `src/synth.py`、`src/scr.py` | 產生模擬筆跡和螢幕版訓練集 |
| `src/vary.py`、`src/norm.py`、`src/normset.py` | 變形練習字，以及拉近正方形的字形整理 |
| `site/` | 網頁與本機試用伺服器，`py -X utf8 site/server.py` 就能開 |
| `demo/` | 示範影片與配樂的產生程式 |

## 資料來源與授權

- Nazarpour, K. & Chen, M. (2017). *Handwritten Chinese Numbers*. Newcastle University. <https://doi.org/10.17634/137930-3>，CC BY 4.0。編號為 5 的倍數的 20 位書寫者只用於測試。圖片經過縮放、置中與柔化。
- [中文 MNIST](https://huggingface.co/datasets/AlienKevin/STUSTEECS_Chinese_MNIST)，南臺科技大學電子系，李博明，**CC BY-NC 4.0（不可商用）**。網站用的和前一版都用奇數編號的書寫者訓練，偶數編號當考題。
- `site/font.woff2` 取自 Noto Sans TC 的部分字形，[SIL Open Font License 1.1](https://openfontlicense.org/)。
- 示範影片的配樂由 `demo/music.py` 合成，沒有使用現成音樂。影片裡零到九的筆跡是程式產生的。

程式碼採用 [MIT 授權](../LICENSE)，可以自由使用、修改和散布，保留著作權聲明即可。MIT 只涵蓋這裡的程式碼，不包含上面列的資料集和字型，它們各自依原本的授權。

**商用前請注意：** 網站用的和前一版模型，訓練資料都包含南臺科大的中文 MNIST，該資料限非商用。要商用的話，請先取得資料作者同意，或改用沒有用到它的紙本版。

## 做出更強的？

更短或更準都歡迎，[私訊我的 Threads](https://www.threads.com/@stantheman_0128) 或[寫信給我](mailto:stan@stan-shih.com)。
