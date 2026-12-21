# AI 推理案件調查室 — 月台咖啡館〈雨夜月台〉失竊案

本專案為 **TAICA 生成式 AI 期末專案**，結合 **RAG 證據檢索**、**Gemini LLM** 與 **像素風格視覺生成**，打造 3 位角色、11 筆證據、7 題（3 選 1）與**雙結局（破案成功／冤枉嫌犯）**的互動推理網站。

## 一、專案檔案結構
- `app.py`：Streamlit 網站主程式（主背景、角色立繪證詞卡、7 題 3 選 1、雙結局結算、自由提問 AI 助理）
- `rag_engine.py`：輕量 TF-IDF 餘弦相似度檢索器＋Gemini REST API＋防幻覺 System Prompt
- `case_data.json`：〈雨夜月台〉失竊案結構化資料（`T1–T3`、`L1–L5`、`E1–E3`、7 題腳本與雙結局說明）
- `images/`：6 張 Gemini 生成的像素風格圖片（含 `Gemini Generated` 標示）
  - `cafe.jepg.jpeg`：案件主背景
  - `clerk.jpeg`：周以安（兼職店員）
  - `customer.jpeg`：陳柏宇（顧客）
  - `manager.jpeg`：許美玲（店長）
  - `trueEnd.jpeg`：True Ending（抓到真兇）
  - `badEnd.jpeg`：Bad Ending（冤枉嫌犯）
- `requirements.txt`：部署所需套件

## 二、發布到 GitHub ＋ Streamlit Community Cloud（免裝 Python！）
1. 前往 [GitHub](https://github.com/) 建立一個 **Public（公開）** Repository（例如 `ai-mystery-room`）。
2. 在 Repository 頁面點選 **Add file → Upload files**：
   - 把 `app.py`、`rag_engine.py`、`case_data.json`、`requirements.txt`、`.gitignore`、`README.md` 以及整個 `images` 資料夾一起拖進去，按 **Commit changes**。
   - ⚠️ **切勿**把任何含 API Key 的檔案上傳到 GitHub。
3. 前往 [Streamlit Community Cloud](https://share.streamlit.io/)，用 GitHub 登入並點 **Create app**。
4. 選擇剛剛建立的 Repository：
   - Branch：`main`
   - Main file path：`app.py`
5. 點選 **Advanced settings → Secrets**，填入你的 Gemini API Key：
   ```toml
   GEMINI_API_KEY = "你的_GEMINI_API_KEY"
   ```
   （可在 [Google AI Studio](https://aistudio.google.com/apikey) 免費取得。）
6. 點 **Deploy!**，約 1–2 分鐘就會拿到一個永久公開網址。
7. 用**無痕視窗**測試網址，確認不用登入也能正常遊玩、圖片都能顯示、側邊欄顯示「已連線 AI 模式」。

## 三、繳交 PDF 必備檢查清單
- [ ] **首頁**：3 分鐘內 YouTube Demo 影片連結 ＋ Streamlit 公開網址（＋ GitHub 連結）
- [ ] **圖片生成佐證**：附上 6 張原圖＋**生成操作介面（本對話視窗）的小圖截圖**
- [ ] **文字生成佐證**：保留完整網頁介面截圖（問題、AI 回覆文字、引用 ID、`Top-3` 相似度）
- [ ] **雙結局展示**：分別截圖 `Bad Ending（冤枉嫌犯）` 與 `True Ending（抓到真兇）`
- [ ] **防幻覺測試**：示範問「〈雨夜月台〉這幅畫值多少錢？」，截圖顯示 AI 拒絕憑空臆測
- [ ] **反思與限制**：說明選用輕量 TF-IDF＋REST API 取代大型向量庫的取捨、限制與未來改進
