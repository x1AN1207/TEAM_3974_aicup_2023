# AI CUP 2023 — 隱私保護與醫學數據標準化競賽（TEAM_3974）

[![Competition](https://img.shields.io/badge/AI%20CUP-2023%20秋季賽-blue)](https://www.aicup.tw/)
[![Model](https://img.shields.io/badge/Model-Pythia--160m--deduped-orange)](https://huggingface.co/EleutherAI/pythia-160m-deduped)
[![Framework](https://img.shields.io/badge/Framework-PyTorch%20%7C%20Transformers-red)](https://huggingface.co/docs/transformers)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](#授權條款)

本專案為 **TEAM_3974** 參與教育部 **AI CUP 2023 秋季賽「隱私保護與醫學數據標準化競賽：解碼臨床病例、讓數據說故事」** 的實作程式碼與訓練資料集。

專案採用生成式語言模型微調（Generative Supervised Fine-Tuning）策略，基於開源模型 [`EleutherAI/pythia-160m-deduped`](https://huggingface.co/EleutherAI/pythia-160m-deduped) 對臨床病理與病歷文本進行微調，同時完成**受保護健康資訊（PHI）擷取**與**時間資訊正規化（Temporal Normalization）**兩項任務。

---

## 目錄

- [專案簡介與任務說明](#專案簡介與任務說明)
- [系統架構與流程](#系統架構與流程)
- [專案目錄結構](#專案目錄結構)
- [資料集說明](#資料集說明)
- [模型與實作細節](#模型與實作細節)
- [快速開始](#快速開始)
- [輸入與輸出格式](#輸入與輸出格式)
- [執行注意事項](#執行注意事項)
- [使用技術與套件](#使用技術與套件)
- [開發團隊](#開發團隊)
- [授權條款](#授權條款)

---

## 專案簡介與任務說明

電子病歷（EHR）包含大量病患與醫療人員的敏感隱私資訊。本競賽以 OpenDeID 醫療去識別化語料為基礎，要求模型針對英文臨床病歷文本完成以下兩項核心任務：

1. **病患隱私資訊偵測（PHI Detection / De-identification）**
   辨識病歷中的受保護健康資訊（Protected Health Information, PHI），包含姓名、病歷號、醫師、醫院、地址、電話等類別，並精準回報其在原始檔案中的字元起訖位置（`start` / `end` index）。
2. **時間資訊正規化（Temporal Normalization）**
   針對 `DATE`、`TIME`、`DURATION`、`SET` 等時間相關實體，將病歷中各式非標準寫法轉換為 ISO 8601 標準格式（例如 `24/8/1993` → `1993-08-24`、`28/08/2013 at 08:26` → `2013-08-28T08:26`）。

---

## 系統架構與流程

```mermaid
flowchart LR
    A["訓練資料集 (opendid_*.tsv)"] --> B["Prompt 格式化與 Bucket BatchSampler"]
    B --> C["微調 Pythia-160m-deduped (AdamW + Warmup)"]
    C --> D["儲存模型權重 (model.pth)"]

    E["原始測試病歷 (.txt 資料夾)"] --> F["資料前處理 (Data__reprocessing.ipynb)"]
    F --> G["pre_data.txt (含字元位移量)"]
    D --> H["批次生成推論與後處理 (AICUP_Pythia.ipynb)"]
    G --> H
    H --> I["輸出競賽提交檔 (answer.txt)"]
```

---

## 專案目錄結構

```text
TEAM_3974_aicup_2023/
├── AICUP_Pythia.ipynb                  # 主程式：Pythia-160m 微調訓練、權重載入、批次推論與後處理
├── 資料前處理/
│   └── Data__reprocessing.ipynb        # 將原始病歷純文字檔 (.txt) 轉換為帶字元索引的 TSV 推論檔
├── 訓練資料集/
│   ├── opendid_set1.tsv                # OpenDeID 訓練資料第一批
│   ├── opendid_set2.tsv                # OpenDeID 訓練資料第二批
│   └── opendid_all.tsv                 # 合併 set1 與 set2 的完整訓練資料集
└── README.md
```

---

## 資料集說明

本專案 `訓練資料集/` 目錄下收錄整理後的 OpenDeID 訓練資料（Tab 分隔 TSV 格式，四欄依序為 `fid`、`idx`、`content`、`label`）：

| 檔案名稱 | 資料筆數（句） | 病歷份數 | 含 PHI 句數 | 無 PHI（`PHI: NULL`）句數 |
| :--- | ---: | ---: | ---: | ---: |
| `opendid_set1.tsv` | 85,736 | 1,120 | 11,973 | 73,763 |
| `opendid_set2.tsv` | 78,759 | 614 | 13,232 | 65,527 |
| `opendid_all.tsv` | 164,495 | 1,734 | 25,205 | 139,290 |

訓練資料涵蓋 21 類實際出現的 PHI 標註（以 `DOCTOR`、`DATE`、`IDNUM`、`PATIENT`、`MEDICALRECORD`、`HOSPITAL`、`TIME`、`DEPARTMENT` 為主），推論後處理則支援比賽完整定義的 34 種 PHI 類別過濾。

---

## 模型與實作細節

### 1. 預訓練模型與特殊 Token
- **骨幹模型**：`EleutherAI/pythia-160m-deduped`（`revision="step3000"`，GPT-NeoX 架構，12 層、Hidden Size 768）
- **自訂特殊 Token**：
  - `bos_token`：`<|endoftext|>`
  - `sep_token`：`\n\n####\n\n`
  - `eos_token`：`<|END|>`
  - `pad_token`：`<|pad|>`（採 `padding_side = 'left'`，計算 Loss 時將 Padding 設為 `-100` 予以忽略）

### 2. 生成式 Prompt 設計
將每筆病歷句子與對應標註組合成單一序列進行 Causal LM 監督式微調：

```text
<|endoftext|> {病歷句子} 

####

{標註結果} <|END|>
```

**標註範例**：
- 無敏感資訊：`There is no evidence of malignancy.` → `PHI: NULL`
- 單一 PHI：`Arbor Park` → `STREET: Arbor Park`
- 多筆 PHI 與時間正規化：`(TO: RF;BL/ec 29.10.63)` →
  ```text
  DOCTOR: RF
  DOCTOR: BL
  DATE: 29.10.63=>2063-10-29
  ```

### 3. 訓練設定
- **動態長度分桶（`BatchSampler`）**：先隨機打散索引，再以每 `BATCH_SIZE * 100` 筆為一個區間依句子長度降冪排序分批，降低序列 Padding 造成的算力浪費。
- **超參數配置**：
  - `EPOCHS`: `3`
  - `BATCH_SIZE`: 訓練 `5` ／ 推論 `8`
  - Optimizer: `AdamW`（`lr = 5e-5`）
  - LR Scheduler: `get_linear_schedule_with_warmup`（前 10% steps 線性暖身）
  - 推論加速：使用 `torch.cuda.amp.autocast()` 與 `max_new_tokens = 400`

### 4. 推論後處理機制
在 `AICUP_Pythia.ipynb` 的 `sample_batch()` 中實作了多項後處理規則，以提升輸出品質與格式正確性：
- **字元位置還原**：結合前處理記錄的句首偏移量（`idx`）與原文子字串搜尋，精確還原每個 PHI 在原病歷檔中的起訖索引。
- **時間正規化拆解**：解析生成結果中的 `=>` 符號，將原始文字與 ISO 8601 正規化值分離輸出。
- **重複生成抑制**：過濾自迴歸模型偶發的「連續重複」及「奇偶交替重複（A→B→A→B）」預測區間。
- **合法性驗證**：剔除起始與結束索引相同的空區間，以及不在合法 PHI 類別集合內的標籤。

---

## 快速開始

### 環境需求
- **執行環境**：Google Colaboratory（建議開啟 GPU 執行階段，本專案於 NVIDIA T4 GPU 上開發與測試）
- **雲端儲存**：Google Drive（用於掛載資料集與保存模型權重）
- **Python 套件**：`torch`、`transformers`、`datasets`、`tqdm`（Notebook 第一格亦附帶安裝 `peft`、`pandas`、`numpy`）

### 操作步驟

#### 步驟 1：準備訓練資料
將本專案 `訓練資料集/` 中的 `.tsv` 檔案（例如 `opendid_set1.tsv` 或 `opendid_all.tsv`）上傳至自己的 Google Drive。

#### 步驟 2：訓練模型
1. 使用 Google Colab 開啟 [`AICUP_Pythia.ipynb`](AICUP_Pythia.ipynb)，並將執行階段硬體加速器設為 **GPU**。
2. 依序執行套件安裝、Tokenizer 初始化與 Google Drive 掛載（Cell 0–2）。
3. 修改 Cell 3 的 `data_files` 為你在 Google Drive 中的訓練資料集路徑，並確認 Cell 4 的資料筆數與該檔案相符。
4. 執行訓練迴圈（Cell 5–12），訓練完成後權重將儲存至指定的 Google Drive 路徑（預設 `/content/drive/MyDrive/model.pth`）。

#### 步驟 3：測試資料前處理
1. 將待預測的原始病歷 `.txt` 檔案放入 Google Drive 資料夾中。
2. 使用 Google Colab 開啟 [`資料前處理/Data__reprocessing.ipynb`](資料前處理/Data__reprocessing.ipynb)。
3. 修改 `folder_path`（原始 `.txt` 資料夾路徑）與 `output_file_path`（輸出路徑，預設 `/content/drive/MyDrive/pre_data.txt`）並執行。

#### 步驟 4：模型推論與產生提交檔
1. 回到 [`AICUP_Pythia.ipynb`](AICUP_Pythia.ipynb)，在 Cell 13 將 `model_load_path` 設為訓練好的 `.pth` 模型權重路徑。
2. 在 Cell 14 將 `data_files` 設為步驟 3 產生的 `pre_data.txt` 路徑。
3. 執行 Cell 15 開始批次推論，完成後將於 Colab 工作目錄產出最終結果檔 **`answer.txt`**。

---

## 輸入與輸出格式

### 前處理輸出（`pre_data.txt`）
以 Tab（`\t`）分隔，包含「檔名（不含副檔名）」、「該行首個非空白字元的原始索引」、「句子內容」：

```tsv
1001	0	Episode No:  88Y206206L
1001	24	8892062.BPL
1001	37	Vatterott, Jerrie CLARENCE
```

### 模型最終輸出（`answer.txt`）
以 Tab（`\t`）分隔，符合 AI CUP 2023 競賽提交規範；一般 PHI 為 5 欄，含時間正規化者為 6 欄：

```tsv
# 一般 PHI：檔名 \t PHI類別 \t 起始位置 \t 結束位置 \t 原文文字
10	IDNUM	14	24	09F016547J
10	PATIENT	37	50	SIZAR, HOWARD

# 含時間正規化：檔名 \t PHI類別 \t 起始位置 \t 結束位置 \t 原文文字 \t 正規化時間
10	DATE	122	131	24/8/1993	1993-08-24
10	TIME	151	170	28/08/2013 at 08:26	2013-08-28T08:26
```

---

## 執行注意事項

- **路徑替換**：Notebook 內的檔案路徑皆指向原作者的 Google Drive（如 `/content/drive/MyDrive/opendid_valid/...`、`/content/drive/MyDrive/160m_e3_all/model.pth`），使用前請務必更新為個人路徑。
- **切換資料集筆數**：`AICUP_Pythia.ipynb` Cell 4 預設以 `opendid_set1.tsv` 的 `85736` 筆呼叫 `random_split`；若切換為 `opendid_all.tsv`（`164495` 筆）或 `opendid_set2.tsv`（`78759` 筆），請將該數值改為對應筆數或 `len(dataset['train'])`。
- **訓練存檔區塊縮排**：`AICUP_Pythia.ipynb` Cell 12 末尾的 `save_path` 與 `torch.save(...)` 縮排為 2 格空白，與上方迴圈的 4 格縮排不一致；重新訓練時建議將其對齊後再執行，以避免 Python `IndentationError`。

---

## 使用技術與套件

- [PyTorch](https://pytorch.org/) — 深度學習框架與混合精度推論
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/index) — Pythia 預訓練模型載入、Tokenizer 與學習率排程
- [Hugging Face Datasets](https://huggingface.co/docs/datasets/index) — TSV 語料載入與欄位型別定義
- [EleutherAI Pythia (`pythia-160m-deduped`)](https://huggingface.co/EleutherAI/pythia-160m-deduped) — 預訓練因果語言模型
- [tqdm](https://github.com/tqdm/tqdm) — 訓練與推論進度條顯示

---

## 開發團隊

國立高雄科技大學（NKUST）— **TEAM_3974**
- `C110154243@nkust.edu.tw`
- `C110154254@nkust.edu.tw`

---

## 授權條款

本專案採用 **MIT License** 授權。
