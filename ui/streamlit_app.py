"""Streamlit chat UI for the graduation planning agent."""

from __future__ import annotations

import uuid

import streamlit as st

from agent.react_agent import GraduationAgentApp, extract_final_answer, extract_tool_trace

st.set_page_config(page_title="졸업 설계 Agent", layout="wide")


def get_app() -> GraduationAgentApp:
    if "agent_app" not in st.session_state:
        st.session_state.agent_app = GraduationAgentApp()
    return st.session_state.agent_app


def get_thread_id() -> str:
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    return st.session_state.thread_id


if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("학교 수강·졸업 설계 도우미")

with st.sidebar:
    st.subheader("Agent 설정")
    cohort_options = ["미선택", "26학번", "25학번", "24학번", "23학번", "22학번", "21학번", "20학번"]
    selected_cohort = st.selectbox(
        "학번 선택",
        options=cohort_options,
        index=cohort_options.index(st.session_state.get("selected_cohort", "미선택"))
        if st.session_state.get("selected_cohort", "미선택") in cohort_options
        else 0,
        help="25학번을 선택하면 2025학년도 요람 문서만 검색합니다.",
    )
    st.session_state.selected_cohort = selected_cohort
    cohort_year = None if selected_cohort == "미선택" else int(selected_cohort[:2])

    recursion_limit = st.slider("recursion_limit", min_value=3, max_value=20, value=10)
    if st.button("새 대화"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.rerun()
    st.caption("도구 호출 흐름은 각 답변 아래에 표시됩니다.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("trace"):
            with st.expander("Tool trace", expanded=False):
                for item in message["trace"]:
                    st.json(item)

prompt = st.chat_input("졸업요건, 부족 학점, 다음 학기 계획을 질문해보세요.")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Agent가 필요한 도구를 판단하는 중입니다..."):
            try:
                result = get_app().invoke(
                    prompt,
                    cohort_year=cohort_year,
                    thread_id=get_thread_id(),
                    recursion_limit=recursion_limit,
                )
                answer = extract_final_answer(result)
                trace = extract_tool_trace(result)
            except Exception as exc:
                answer = f"실행 중 오류가 발생했습니다: {type(exc).__name__}: {exc}"
                trace = []

        st.markdown(answer)
        if trace:
            with st.expander("Tool trace", expanded=True):
                for item in trace:
                    st.json(item)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "trace": trace}
    )
