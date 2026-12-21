import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import requests


DATA_PATH = Path(__file__).parent / "case_data.json"


def load_case_data() -> Dict:
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _tokenize(text: str) -> List[str]:
    """輕量中英文混合分詞：英文/數字/時間詞 + 中文 2-gram / 1-gram。"""
    text = text.lower()
    tokens: List[str] = []
    # 保留時間 (20:21)、ID (t1, l4, e3) 與英文數字
    tokens.extend(re.findall(r"[a-z]\d+|\d{1,2}:\d{2}|[a-z0-9]+", text))
    # 取出中文字元做 1-gram 與 2-gram
    zh_chunks = re.findall(r"[\u4e00-\u9fff]+", text)
    for chunk in zh_chunks:
        for ch in chunk:
            tokens.append(ch)
        for i in range(len(chunk) - 1):
            tokens.append(chunk[i : i + 2])
    return tokens


class SimpleRAGRetriever:
    """不需下載大型模型的輕量 TF-IDF 餘弦相似度檢索器，穩定且適合 Streamlit Cloud 免費方案。"""

    def __init__(self, evidence_list: List[Dict]):
        self.evidence_list = evidence_list
        self.id_map = {item["id"]: item for item in evidence_list}
        self.docs_tokens = [
            _tokenize(
                f"{item['id']} {item['type']} {item['title']} "
                f"{item['time']} {item['person']} {item['content']}"
            )
            for item in evidence_list
        ]
        self.df = Counter()
        for tokens in self.docs_tokens:
            for t in set(tokens):
                self.df[t] += 1
        self.n_docs = len(evidence_list)
        self.doc_vectors = [self._tfidf(tokens) for tokens in self.docs_tokens]

    def _tfidf(self, tokens: List[str]) -> Dict[str, float]:
        tf = Counter(tokens)
        vec = {}
        for t, count in tf.items():
            idf = math.log((self.n_docs + 1) / (self.df.get(t, 0) + 1)) + 1.0
            vec[t] = (1.0 + math.log(count)) * idf
        return vec

    @staticmethod
    def _cosine(v1: Dict[str, float], v2: Dict[str, float]) -> float:
        dot = sum(w * v2.get(t, 0.0) for t, w in v1.items())
        n1 = math.sqrt(sum(w * w for w in v1.values()))
        n2 = math.sqrt(sum(w * w for w in v2.values()))
        if n1 == 0 or n2 == 0:
            return 0.0
        return dot / (n1 * n2)

    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[Dict, float]]:
        q_vec = self._tfidf(_tokenize(query))
        scored = []
        for item, d_vec in zip(self.evidence_list, self.doc_vectors):
            score = self._cosine(q_vec, d_vec)
            # 若查詢中明確提到證據 ID (如 L3 / E1)，給予小幅加權
            if item["id"].lower() in query.lower():
                score += 0.35
            scored.append((item, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def get_by_ids(self, ids: List[str]) -> List[Dict]:
        return [self.id_map[eid] for eid in ids if eid in self.id_map]


def format_evidence_context(evidence_items: List[Dict]) -> str:
    lines = []
    for item in evidence_items:
        lines.append(
            f"[{item['id']}] ({item['type']}｜時間：{item['time']}｜人物：{item['person']}) "
            f"{item['title']}：{item['content']}"
        )
    return "\n".join(lines)


def call_gemini_api(
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    model: str = "gemini-3.5-flash-lite",
    temperature: float = 0.2,
    timeout: int = 25,
) -> str:
    """直接以 REST 呼叫 Gemini generateContent API，避免額外 SDK 版本相容問題。"""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"temperature": temperature, "maxOutputTokens": 450},
    }
    resp = requests.post(url, json=payload, timeout=timeout)
    if resp.status_code != 200:
        raise RuntimeError(f"Gemini API 回應錯誤 ({resp.status_code})：{resp.text[:250]}")
    data = resp.json()
    candidates = data.get("candidates", [])
    if not candidates:
        raise RuntimeError("Gemini API 未回傳候選內容，請稍後再試。")
    parts = candidates[0].get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts).strip()


def generate_choice_feedback(
    question_obj: Dict,
    selected_index: int,
    evidence_items: List[Dict],
    api_key: str = "",
    model: str = "gemini-3.5-flash-lite",
) -> Tuple[str, bool]:
    """回傳 (解說文字, 是否真的呼叫了 LLM API)。"""
    is_correct = selected_index == question_obj["answer_index"]
    selected_text = question_obj["options"][selected_index]
    context = format_evidence_context(evidence_items)

    # 若未設定 API Key，使用內建的接地模板（離線預覽模式）
    if not api_key:
        if is_correct:
            return (
                f"【離線預覽模式】{question_obj['correct_hint']}\n\n"
                f"（設定 Gemini API Key 後，此處將由 {model} 依據檢索到的證據動態生成引導解說。）",
                False,
            )
        return (
            f"【離線預覽模式】你的選擇「{selected_text}」與現有紀錄不完全一致。{question_obj['wrong_hint']}\n\n"
            f"（設定 Gemini API Key 後，此處將由 {model} 依據檢索到的證據動態生成引導解說。）",
            False,
        )

    system_prompt = (
        "你是「AI 推理案件調查室」的調查助理。你必須嚴格遵守以下規則：\n"
        "1. 只能依據下方提供的【案件證據片段】回答，絕對不可編造未提及的人物、動機、金額或細節。\n"
        "2. 每個關鍵事實後必須標註來源 ID，例如 [L2]、[T1]。\n"
        "3. 回覆簡潔親切，控制在 2 至 4 句繁體中文內。\n"
        "4. 若使用者答錯，請不要直接說出正確選項，而是溫和指出哪筆證據與其選擇衝突，引導他重新思考。\n"
        "5. 若使用者答對，請肯定其推理並清楚列出支持證據 ID。"
    )
    status_label = "答對" if is_correct else "答錯"
    user_prompt = (
        f"【案件證據片段】\n{context}\n\n"
        f"【當前推理題】{question_obj['question']}\n"
        f"【玩家選擇】{selected_text}（系統判定：{status_label}）\n\n"
        "請用繁體中文回覆玩家。"
    )
    text = call_gemini_api(api_key, system_prompt, user_prompt, model=model)
    return text, True


def generate_freeform_answer(
    user_query: str,
    retrieved: List[Tuple[Dict, float]],
    api_key: str = "",
    model: str = "gemini-3.5-flash-lite",
) -> Tuple[str, bool]:
    """處理自由提問區，強化防幻覺回覆。"""
    top_score = retrieved[0][1] if retrieved else 0.0
    evidence_items = [item for item, _ in retrieved]
    context = format_evidence_context(evidence_items)

    # 低相似度閾值保護（即使在離線模式也能展示防幻覺）
    if not api_key:
        if top_score < 0.14:
            return (
                "【離線預覽模式】案件資料未提及這個問題，無法判斷。"
                "（目前檢索相似度偏低，系統拒絕憑空臆測。）",
                False,
            )
        refs = "、".join(f"[{e['id']}] {e['title']}" for e in evidence_items)
        return (
            f"【離線預覽模式】已檢索到相關證據：{refs}。\n"
            "請在左側或 Streamlit Secrets 設定 `GEMINI_API_KEY`，即可由 LLM 依據這些片段整合回答。",
            False,
        )

    system_prompt = (
        "你是「AI 推理案件調查室」的調查助理。你必須嚴格遵守以下規則：\n"
        "1. 只能依據【檢索到的案件證據】回答，不可使用任何外部常識補充案情。\n"
        "2. 如果問題涉及證據沒有寫的內容（例如犯案動機、畫作價格、角色背景、未來判決、其他人物等），"
        "請直接回覆：「案件資料未提及，無法判斷。」不要猜測。\n"
        "3. 引用事實時必須標註來源 ID，例如 [L4]、[E3]。\n"
        "4. 不要直接爆雷最終兇手，除非使用者明確問誰最可疑或要求總結證據矛盾。\n"
        "5. 請使用繁體中文，語氣精簡客觀，控制在 3 至 5 句內。"
    )
    user_prompt = (
        f"【檢索到的案件證據】\n{context}\n\n"
        f"【使用者問題】{user_query}\n\n"
        "請嚴格根據上述證據回答。"
    )
    text = call_gemini_api(api_key, system_prompt, user_prompt, model=model)
    return text, True
