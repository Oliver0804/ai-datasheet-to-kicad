
# KiCad Symbol & Footprint 自動生成系統架構文件

## 1. 專案目標
建立一套可由 Datasheet PDF 自動生成 KiCad Symbol 與 Footprint 的系統，
結合現有 KiCad 庫作為訓練與驗證資料來源，提升封裝建立效率與一致性。

---

## 2. 系統範圍
- 解析 Datasheet PDF 取得 pinout 與封裝尺寸  
- 利用 AI / 規則引擎進行空間推理與座標計算  
- 套用 IPC‑7351 / DFM 規則生成可靠 land pattern  
- 輸出 KiCad 相容格式 (`.kicad_sym` / `.kicad_mod`)  
- 建立可擴展封裝庫與自動化流程  

---

## 3. 系統架構

### 3.1 流程概覽
1. PDF 解析 → 擷取 Pinout 與尺寸  
2. 結構化資料 → 轉換為 JSON  
3. 空間推理 → 計算 Pin / Pad 座標  
4. DFM 規則 → 套用 IPC 標準  
5. KiCad 輸出 → 生成 Symbol & Footprint  

### 3.2 模組架構
- **PDF 解析模組**：抽取 pin 表與機構尺寸  
- **資料標準化模組**：轉換為結構化 JSON  
- **Symbol 生成模組**：依 pin 類型自動佈局  
- **Footprint 生成模組**：依封裝尺寸計算 pad  
- **DFM 規則引擎**：確保可製造性與間距  
- **KiCad 輸出模組**：生成庫檔與封裝  

---

## 4. 技術模組設計

### 4.1 PDF 解析
**工具：**
- pdfplumber
- layoutparser
- OpenCV

**功能：**
- 表格抽取（Pinout）
- 尺寸圖辨識
- Land pattern 擷取

---

### 4.2 資料處理
**技術：**
- Python
- Pydantic
- JSON Schema

**目的：**
- 建立標準資料格式
- 驗證封裝資料完整性

---

### 4.3 空間計算引擎
**技術：**
- NumPy
- Shapely

**功能：**
- 計算 pad XY 座標
- 封裝中心對齊
- Courtyard / Silk 計算

---

### 4.4 AI 模型（選用）
**用途：**
- Pin 類型分類（Power / IO / Analog）
- Symbol 自動佈局建議
- 封裝類型辨識

**技術：**
- PyTorch
- Graph Neural Network
- LLM 輔助分類

---

### 4.5 DFM / IPC 規則引擎
**依據：**
- IPC‑7351 land pattern
- 製造間距規範

**功能：**
- Solder mask expansion
- Pad clearance 檢查
- Courtyard margin 計算

---

### 4.6 KiCad 輸出模組
**輸出格式：**
- `.kicad_mod`（Footprint）
- `.kicad_sym`（Symbol）

**方式：**
- Python 文字生成
- 模板化輸出

---

## 5. 開發階段規劃

### Phase 1：PDF → JSON 解析流程
- 建立 pin 表抽取
- 解析封裝尺寸

### Phase 2：Footprint 自動生成（MVP 核心）
- 支援 QFN / SOP
- 計算 pad 與 courtyard

### Phase 3：Symbol 自動佈局
- Pin 分類
- 左右分配規則

### Phase 4：DFM 規則整合
- IPC 檢查
- 自動錯誤提示

### Phase 5：AI 模型訓練
- 建立 KiCad 庫資料集
- Pin 分類與佈局優化

### Phase 6：工具化與自動化
- CLI 工具
- CI/CD 封裝生成

---

## 6. MVP（最小可行產品）

### MVP 功能
- 支援 QFN datasheet
- 自動生成 KiCad footprint
- 基本 DFM 規則檢查
- CLI 指令輸出封裝檔

### MVP 輸入
- Datasheet PDF
- 或手動輸入尺寸

### MVP 輸出
- `.kicad_mod`

---

## 7. 未來擴展

### 功能擴展
- 支援 BGA / LGA / Connector
- 自動比對 SnapEDA / 官方庫驗證
- AI 品質評分系統

### 平台擴展
- Web UI 封裝生成
- 雲端 API 服務
- 團隊共享封裝庫

---

## 8. 核心資料格式（建議）

### 8.1 封裝 JSON 範例
```json
{
  "package": "QFN-32",
  "pitch": 0.5,
  "body": {"width": 5.0, "height": 5.0},
  "pads": [
    {"num": 1, "name": "VCC", "side": "left"},
    {"num": 2, "name": "GND", "side": "left"}
  ]
}
```

---

## 9. 成功關鍵

- 高品質 datasheet 解析
- IPC 規則正確實作
- 可重用資料格式
- 與現有 KiCad 庫一致性

---

## 10. 結論

此系統透過「PDF 解析 + 規則引擎 + AI 輔助」的混合架構，
可大幅降低手動建立 KiCad 元件的時間，並提升封裝一致性與可製造性，
具備高度實務價值與擴展潛力。
