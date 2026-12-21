import os
from pathlib import Path
from typing import Optional

import streamlit as st

from rag_engine import (
    SimpleRAGRetriever,
    generate_choice_feedback,
    generate_freeform_answer,
    load_case_data,
)

BASE_DIR = Path(__file__).parent
IMAGES_DIR = BASE_DIR / "images"

st.set_page_config(
    page_title="AI 推理案件調查室｜〈雨夜月台〉失竊案",
    page_icon="🕵️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 復古像素偵探檔案館風格 CSS
st.markdown(
    """
    <style>
    .case-banner {
        background: linear-gradient(135deg, #1a2030 0%, #2a344a 100%);
        color: #f5f1e8;
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        border-left: 6px solid #d4a359;
        margin-bottom: 0.9rem;
    }
    .case-banner h1 {
        margin: 0;
        font-size: 1.7rem;
        color: #f8e3bc;
    }
    .case-banner p {
        margin: 0.4rem 0 0 0;
        font-size: 0.94rem;
        color: #dde3ee;
    }
    .evidence-card {
        background-color: #f8f6f1;
        border: 1px solid #dfd7c5;
        border-left: 4px solid #b88940;
        border-radius: 8px;
        padding: 0.7rem 0.85rem;
        margin-bottom: 0.6rem;
        color: #262930;
        font-size: 0.88rem;
    }
    .evidence-badge {
        display: inline-block;
        background-color: #2c3547;
        color: #f8e3bc;
        font-weight: 700;
        font-size: 0.74rem;
        padding: 0.1rem 0.45rem;
        border-radius: 4px;
        margin-right: 0.4rem;
    }
    .question-box {
        background-color: #ffffff;
        border: 1px solid #e2e6ee;
        border-radius: 12px;
        padding: 1.1rem 1.35rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 2px 8px rgba(20, 28, 45, 0.05);
    }
    .stage-pill {
        display: inline-block;
        background-color: #f3e6cc;
        color: #7c561a;
        font-weight: 600;
        font-size: 0.78rem;
        padding: 0.15rem 0.6rem;
        border-radius: 999px;
        margin-bottom: 0.45rem;
    }
    .ending-banner-true {
        background: linear-gradient(135deg, #1f3328 0%, #2d4c3b 100%);
        color: #f5f1e8;
        padding: 1rem 1.3rem;
        border-radius: 10px;
        border-left: 6px solid #e0b35e;
        margin-bottom: 0.8rem;
    }
    .ending-banner-bad {
        background: linear-gradient(135deg, #3b1e22 0%, #52292f 100%);
        color: #f7ebec;
        padding: 1rem 1.3rem;
        border-radius: 10px;
        border-left: 6px solid #d96b6b;
        margin-bottom: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def resolve_image(filename: Optional[str]) -> Optional[Path]:
    """安全尋找圖片路徑，支援檔名微調（如 cafe.jepg.jpeg 或 cafe.jpeg）。"""
    if not filename:
        return None
    direct = IMAGES_DIR / filename
    if direct.exists():
        return direct
    stem = Path(filename).name.split(".")[0]
    for ext in (".jpeg", ".jpg", ".png", ".webp", ".jepg.jpeg"):
        candidate = IMAGES_DIR / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


@st.cache_resource
def init_resources():
    data = load_case_data()
    retriever = SimpleRAGRetriever(data["evidence"])
    return data, retriever


case_data, retriever = init_resources()
case_info = case_data["case_info"]
characters = case_data.get("characters", [])
questions = case_data["questions"]
evidence_list = case_data["evidence"]

# 初始化 Session State
if "q_idx" not in st.session_state:
    st.session_state.q_idx = 0
if "ending_type" not in st.session_state:
    st.session_state.ending_type = None  # None | "true" | "bad"
if "accused_index" not in st.session_state:
    st.session_state.accused_index = None
if "ending_feedback" not in st.session_state:
    st.session_state.ending_feedback = None
if "first_try_correct" not in st.session_state:
    st.session_state.first_try_correct = {}
if "current_feedback" not in st.session_state:
    st.session_state.current_feedback = None
if "freeform_history" not in st.session_state:
    st.session_state.freeform_history = []


def reset_investigation():
    st.session_state.q_idx = 0
    st.session_state.ending_type = None
    st.session_state.accused_index = None
    st.session_state.ending_feedback = None
    st.session_state.first_try_correct = {}
    st.session_state.current_feedback = None


def retry_final_accusation():
    st.session_state.q_idx = len(questions) - 1
    st.session_state.ending_type = None
    st.session_state.accused_index = None
    st.session_state.ending_feedback = None
    st.session_state.current_feedback = None


def get_api_key(user_input_key: str) -> str:
    if user_input_key.strip():
        return user_input_key.strip()
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "").strip()


def render_evidence_card(item: dict, show_avatar: bool = False):
    img_path = resolve_image(item.get("image")) if show_avatar else None
    if img_path:
        c_img, c_txt = st.columns([0.9, 2.1], vertical_alignment="top")
        with c_img:
            st.image(str(img_path), use_container_width=True)
        with c_txt:
            st.markdown(
                f"""
                <div class="evidence-card" style="margin-bottom:0.4rem;">
                    <span class="evidence-badge">{item['id']}</span>
                    <strong>{item['person']}</strong>
                    <div style="font-size:0.74rem; color:#666; margin:0.15rem 0 0.25rem 0;">
                        {item['time']}
                    </div>
                    <div style="font-size:0.83rem;">{item['content']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            f"""
            <div class="evidence-card">
                <span class="evidence-badge">{item['id']}</span>
                <strong>{item['title']}</strong>
                <div style="font-size:0.78rem; color:#666; margin:0.15rem 0 0.35rem 0;">
                    {item['type']}｜時間：{item['time']}｜人物：{item['person']}
                </div>
                <div>{item['content']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def handle_option_selection(q_obj: dict, opt_idx: int, api_key: str, model_name: str):
    opt_text = q_obj["options"][opt_idx]
    is_correct = opt_idx == q_obj["answer_index"]
    if q_obj["id"] not in st.session_state.first_try_correct:
        st.session_state.first_try_correct[q_obj["id"]] = is_correct

    query_text = f"{q_obj['question']} {opt_text}"
    retrieved_pairs = retriever.retrieve(query_text, top_k=3)
    merged_map = {item["id"]: item for item, _ in retrieved_pairs}
    for eid in q_obj["target_ids"]:
        for e in retriever.get_by_ids([eid]):
            merged_map[e["id"]] = e
    context_items = list(merged_map.values())

    with st.spinner("RAG 檢索證據並生成解說中..."):
        try:
            feedback_text, used_llm = generate_choice_feedback(
                question_obj=q_obj,
                selected_index=opt_idx,
                evidence_items=context_items,
                api_key=api_key,
                model=model_name,
            )
        except Exception as exc:
            feedback_text = (
                f"呼叫 LLM 失敗，已改用離線引導：{exc}\n\n"
                f"{q_obj['correct_hint'] if is_correct else q_obj['wrong_hint']}"
            )
            used_llm = False

    payload = {
        "q_id": q_obj["id"],
        "is_correct": is_correct,
        "selected": opt_text,
        "text": feedback_text,
        "used_llm": used_llm,
        "sources": context_items,
    }

    # 第 7 題無論選誰，直接進入對應的雙結局畫面
    if q_obj["id"] == len(questions):
        st.session_state.accused_index = opt_idx
        st.session_state.ending_feedback = payload
        st.session_state.ending_type = "true" if is_correct else "bad"
        st.session_state.current_feedback = None
        st.rerun()
    else:
        st.session_state.current_feedback = payload


# ---------------- 側邊欄：案件檔案庫與設定 ----------------
with st.sidebar:
    st.markdown("## 📂 案件檔案庫")
    st.caption(f"{case_info['location']}｜發現時間：{case_info['discovery_time']}")

    tab_t, tab_l, tab_e = st.tabs(["證詞 (T)", "時間線 (L)", "物證 (E)"])
    with tab_t:
        for item in evidence_list:
            if item["type"] == "證詞":
                render_evidence_card(item, show_avatar=True)
    with tab_l:
        for item in evidence_list:
            if item["type"] == "時間線":
                render_evidence_card(item)
    with tab_e:
        for item in evidence_list:
            if item["type"] == "物證":
                render_evidence_card(item)

    st.divider()
    st.markdown("### ⚙️ AI 模型設定")
    model_name = st.selectbox(
        "Gemini 模型",
        ["gemini-2.5-flash", "gemini-2.0-flash"],
        index=0,
    )
    manual_key = st.text_input(
        "Gemini API Key（選填）",
        type="password",
        help="若已於 Streamlit Community Cloud 設定 Secrets，此處留空即可自動讀取。",
    )
    api_key = get_api_key(manual_key)
    if api_key:
        st.success(f"已連線 AI 模式：{model_name}")
    else:
        st.warning("目前為離線預覽模式（未設定 API Key）")

    if st.button("🔄 重新開始調查", use_container_width=True):
        reset_investigation()
        st.rerun()


# ---------------- 主畫面：標題橫幅＋像素主背景圖 ----------------
st.markdown(
    f"""
    <div class="case-banner">
        <h1>🕵️ AI 推理案件調查室：{case_info['title']}</h1>
        <p>{case_info['summary']}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

bg_path = resolve_image(case_info.get("background_image"))
if bg_path and st.session_state.ending_type is None:
    st.image(str(bg_path), caption="案發現場：月台咖啡館二樓走廊（牆上只剩空畫框與掛鉤）", use_container_width=True)

# 雙欄佈局：左側 7 題互動推理 / 雙結局，右側自由提問 AI 調查助理
col_main, col_chat = st.columns([1.45, 1.0], gap="large")

with col_main:
    if st.session_state.ending_type is None:
        q_idx = st.session_state.q_idx
        q_obj = questions[q_idx]
        total_q = len(questions)

        st.progress(q_idx / total_q, text=f"調查進度：第 {q_idx + 1} / {total_q} 題（{q_obj['stage']}）")

        st.markdown(
            f"""
            <div class="question-box">
                <div class="stage-pill">關卡 {q_obj['id']}｜{q_obj['stage']}</div>
                <h3 style="margin:0.2rem 0 0 0; color:#1e2430;">{q_obj['question']}</h3>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 第 7 題改為三欄角色立繪卡片＋指認按鈕
        if q_obj["id"] == total_q and len(characters) == 3:
            suspect_cols = st.columns(3, gap="medium")
            for idx, char in enumerate(characters):
                with suspect_cols[idx]:
                    c_path = resolve_image(char.get("image"))
                    if c_path:
                        st.image(str(c_path), use_container_width=True)
                    st.markdown(f"**{char['name']}**")
                    st.caption(f"{char['role']}｜證詞 `[{char['evidence_id']}]`")
                    if st.button(f"👉 指認 {char['name']}", key=f"accuse_{idx}", type="primary", use_container_width=True):
                        handle_option_selection(q_obj, idx, api_key, model_name)
        else:
            for opt_idx, opt_text in enumerate(q_obj["options"]):
                if st.button(opt_text, key=f"q{q_obj['id']}_opt{opt_idx}", use_container_width=True):
                    handle_option_selection(q_obj, opt_idx, api_key, model_name)

        # 顯示回饋與 RAG 檢索到的來源卡片
        fb = st.session_state.current_feedback
        if fb and fb["q_id"] == q_obj["id"]:
            source_tag = "Gemini LLM 生成" if fb["used_llm"] else "離線預覽模板"
            if fb["is_correct"]:
                st.success(f"**判斷正確！**（你選擇：{fb['selected']}）\n\n{fb['text']}")
            else:
                st.error(f"**再檢查一下證據！**（你選擇：{fb['selected']}）\n\n{fb['text']}")

            st.caption(f"回答來源：{source_tag}｜依據資料 ID：" + " ".join(f"`[{s['id']}]`" for s in fb["sources"]))
            with st.expander("🔍 展開查看本次 RAG 檢索到的證據原文", expanded=False):
                for s in fb["sources"]:
                    render_evidence_card(s)

            if fb["is_correct"] and q_idx < total_q - 1:
                if st.button("➡️ 前往下一題", type="primary", use_container_width=True):
                    st.session_state.q_idx += 1
                    st.session_state.current_feedback = None
                    st.rerun()

    # ---------------- True Ending：抓到真兇 ----------------
    elif st.session_state.ending_type == "true":
        total_q = len(questions)
        first_correct = sum(1 for v in st.session_state.first_try_correct.values() if v)
        st.progress(1.0, text=f"調查進度：{total_q} / {total_q} 題（破案成功）")
        st.balloons()

        st.markdown(
            """
            <div class="ending-banner-true">
                <h2 style="margin:0; color:#f8e3bc;">🎉 True Ending｜成功抓到真兇！</h2>
                <p style="margin:0.3rem 0 0 0;">證據鏈完整閉合，〈雨夜月台〉失竊案正式偵破。</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        true_img = resolve_image(case_info.get("true_end_image"))
        if true_img:
            st.image(str(true_img), caption="破案結算：證據鏈指向兼職店員周以安", use_container_width=True)

        m1, m2, m3 = st.columns(3)
        m1.metric("主要嫌疑人", case_info["culprit"])
        m2.metric("一次答對題數", f"{first_correct} / {total_q}")
        m3.metric("核心證據數", f"{len(evidence_list)} 筆")

        fb = st.session_state.ending_feedback
        if fb:
            source_tag = "Gemini LLM 生成" if fb["used_llm"] else "離線預覽模板"
            st.success(f"**AI 結案評語（{source_tag}）**\n\n{fb['text']}")

        st.info(f"**完整真相復盤**\n\n{case_info['solution_summary']}")

        with st.expander("📋 查看 7 題關鍵證據鏈對照"):
            for q in questions:
                refs = "、".join(f"`{eid}`" for eid in q["target_ids"])
                st.markdown(f"- **第 {q['id']} 題（{q['stage']}）**：{q['options'][q['answer_index']]}（依據：{refs}）")

        if st.button("🔁 重新調查本案", type="primary", use_container_width=True):
            reset_investigation()
            st.rerun()

    # ---------------- Bad Ending：冤枉嫌犯 ----------------
    else:
        total_q = len(questions)
        acc_idx = st.session_state.accused_index
        accused_char = characters[acc_idx] if acc_idx is not None and acc_idx < len(characters) else None
        accused_name = accused_char["name"] if accused_char else "無辜角色"
        st.progress(1.0, text=f"調查進度：{total_q} / {total_q} 題（冤枉嫌犯）")

        st.markdown(
            f"""
            <div class="ending-banner-bad">
                <h2 style="margin:0; color:#ffd6d6;">⚠️ Bad Ending｜冤枉了無辜的{accused_name}！</h2>
                <p style="margin:0.3rem 0 0 0;">真正的犯人趁亂溜出了員工服務門……請重新檢視證據。</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        bad_img = resolve_image(case_info.get("bad_end_image"))
        if bad_img:
            st.image(str(bad_img), caption="偵查失敗：誤指認無辜嫌犯，真兇仍逍遙法外", use_container_width=True)

        if accused_char and accused_char.get("wrong_reason"):
            st.error(f"**為什麼「{accused_name}」不是兇手？**\n\n{accused_char['wrong_reason']}")

        fb = st.session_state.ending_feedback
        if fb:
            source_tag = "Gemini LLM 生成" if fb["used_llm"] else "離線預覽模板"
            st.warning(f"**AI 結案提示（{source_tag}）**\n\n{fb['text']}")

        b1, b2 = st.columns(2)
        if b1.button("↩️ 回到第 7 題重新指認", type="primary", use_container_width=True):
            retry_final_accusation()
            st.rerun()
        if b2.button("🔄 從第 1 題重新調查", use_container_width=True):
            reset_investigation()
            st.rerun()

with col_chat:
    st.markdown("### 💬 自由提問：AI 調查助理")
    st.caption("輸入問題後，系統會先執行 RAG 檢索，再嚴格依據證據回答。試著問「畫作值多少錢？」測試防幻覺機制。")

    sample_col1, sample_col2 = st.columns(2)
    quick_query = ""
    if sample_col1.button("周以安說法有什麼矛盾？", use_container_width=True):
        quick_query = "周以安的說法有什麼矛盾？"
    if sample_col2.button("這幅畫值多少錢？", use_container_width=True):
        quick_query = "〈雨夜月台〉這幅畫值多少錢？"

    with st.form("freeform_form", clear_on_submit=True):
        typed_query = st.text_input("輸入你的問題", placeholder="例如：陳柏宇幾點下樓？")
        submitted = st.form_submit_button("送出提問", use_container_width=True)

    active_query = quick_query if quick_query else (typed_query.strip() if submitted else "")

    if active_query:
        retrieved = retriever.retrieve(active_query, top_k=3)
        with st.spinner("檢索案件證據中..."):
            try:
                ans, used_llm = generate_freeform_answer(
                    user_query=active_query,
                    retrieved=retrieved,
                    api_key=api_key,
                    model=model_name,
                )
            except Exception as exc:
                ans = f"呼叫 LLM 失敗：{exc}"
                used_llm = False

        st.session_state.freeform_history.insert(
            0,
            {
                "query": active_query,
                "answer": ans,
                "used_llm": used_llm,
                "retrieved": retrieved,
            },
        )

    for entry in st.session_state.freeform_history[:5]:
        with st.container(border=True):
            st.markdown(f"**問：{entry['query']}**")
            st.write(entry["answer"])
            tags = " ".join(f"`[{item['id']}] ({score:.2f})`" for item, score in entry["retrieved"])
            mode_label = "Gemini LLM" if entry["used_llm"] else "離線預覽"
            st.caption(f"{mode_label}｜Top-3 檢索與相似度：{tags}")
