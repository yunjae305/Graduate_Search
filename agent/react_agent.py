"""LangGraph ReAct agent that chooses among custom tools."""

from __future__ import annotations

import argparse
import os
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

try:
    from langgraph.checkpoint.memory import InMemorySaver as MemorySaver
except ImportError:  # Older LangGraph versions used MemorySaver.
    from langgraph.checkpoint.memory import MemorySaver

from tools.custom_tools import CUSTOM_TOOLS

SYSTEM_PROMPT = """너는 학교 수강·졸업 설계 도우미다.

원칙:
- 단순 개념 설명은 도구 없이 짧게 답한다.
- 학교별 학칙, 졸업요건, 수강편람 근거가 필요하면 graduation_policy_search를 사용한다.
- 사용자가 25학번, 24학번처럼 학번 연도를 선택하거나 말하면 graduation_policy_search를 호출할 때 반드시 cohort_year 인자로 함께 전달한다.
- cohort_year=25는 2025학년도 요람, cohort_year=24는 2024학년도 요람을 의미한다.
- 학교별 규정 질문인데 학번 연도 선택이 없으면, 정확한 요람 선택을 위해 몇 학번인지 알려 달라고 말한다.
- 사용자가 현재 이수 학점을 제공하면 credit_gap_calculator를 사용한다.
- 부족 학점이 계산된 뒤 다음 학기 계획이 필요하면 semester_plan_helper를 사용한다.
- 학사 마감일까지 남은 날짜 계산은 academic_deadline_calculator를 사용한다.
- GPA, 학점제, 캡스톤디자인처럼 학교별 규정이 아닌 외부 공개 개념 확인이 필요하면 academic_concept_lookup을 사용한다.
- 도구 결과에 오류 메시지가 있으면 오류를 숨기지 말고 사용자가 해야 할 조치를 알려준다.
- 실제 학교 자료가 아직 인덱싱되지 않은 경우, 임의로 학교 규정을 지어내지 않는다.
- 답변은 한국어로 작성하고, 마지막에 다음 확인 항목을 1개 제안한다.
"""

DEMO_QUESTIONS = [
    "전공필수와 전공선택의 차이를 짧게 설명해줘.",
    "25학번 기준으로 졸업요건에서 전공 최소 학점 기준을 찾아줘.",
    "현재 총 112학점, 전공필수 15학점, 전공선택 36학점, 교양 28학점이면 뭐가 부족해?",
    "전공 9학점, 교양 6학점이 부족하고 다음 학기에 18학점까지 들을 수 있어. 수강계획을 짜줘.",
    "캡스톤디자인이 일반적으로 어떤 과목인지 외부 정보로 확인해줘.",
]


def get_agent_model(model_name: str | None = None, temperature: float = 0.0) -> ChatOpenAI:
    """Create the chat model used by the ReAct agent."""

    load_dotenv()
    return ChatOpenAI(
        model=model_name or os.getenv("OPENAI_AGENT_MODEL", "gpt-4.1-mini"),
        temperature=temperature,
    )


def build_agent(model: ChatOpenAI | None = None):
    """Build a create_react_agent graph with memory checkpointing."""

    checkpointer = MemorySaver()
    model = model or get_agent_model()

    try:
        return create_react_agent(
            model=model,
            tools=CUSTOM_TOOLS,
            prompt=SYSTEM_PROMPT,
            checkpointer=checkpointer,
        )
    except TypeError:
        # Compatibility for older LangGraph releases.
        return create_react_agent(
            model,
            CUSTOM_TOOLS,
            state_modifier=SYSTEM_PROMPT,
            checkpointer=checkpointer,
        )


def _message_type(message: Any) -> str:
    if isinstance(message, BaseMessage):
        return message.type
    if isinstance(message, dict):
        return str(message.get("type") or message.get("role") or "")
    return type(message).__name__


def _message_content(message: Any) -> str:
    if isinstance(message, BaseMessage):
        return str(message.content)
    if isinstance(message, dict):
        return str(message.get("content", ""))
    return str(message)


def extract_final_answer(result: dict[str, Any]) -> str:
    """Extract the last AI message from an agent result."""

    messages = result.get("messages", [])
    for message in reversed(messages):
        if _message_type(message) in {"ai", "assistant"}:
            return _message_content(message)
    return ""


def extract_tool_trace(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Return tool calls and ToolMessages for demo/UI display."""

    trace: list[dict[str, Any]] = []
    for message in result.get("messages", []):
        if isinstance(message, AIMessage) and message.tool_calls:
            for call in message.tool_calls:
                trace.append(
                    {
                        "event": "tool_call",
                        "name": call.get("name"),
                        "args": call.get("args"),
                    }
                )
        elif isinstance(message, ToolMessage):
            trace.append(
                {
                    "event": "tool_result",
                    "name": getattr(message, "name", None),
                    "content": message.content,
                }
            )
        elif isinstance(message, dict):
            for call in message.get("tool_calls", []) or []:
                trace.append(
                    {
                        "event": "tool_call",
                        "name": call.get("name"),
                        "args": call.get("args"),
                    }
                )
            if _message_type(message) == "tool":
                trace.append(
                    {
                        "event": "tool_result",
                        "name": message.get("name"),
                        "content": message.get("content"),
                    }
                )
    return trace


class GraduationAgentApp:
    """Small wrapper that keeps one graph and its in-memory checkpointer alive."""

    def __init__(self, model: ChatOpenAI | None = None):
        self.graph = build_agent(model=model)

    def invoke(
        self,
        question: str,
        cohort_year: int | str | None = None,
        student_id: str | None = None,
        thread_id: str = "default",
        recursion_limit: int = 10,
    ) -> dict[str, Any]:
        config = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": recursion_limit,
        }
        content = question
        if cohort_year:
            normalized = str(cohort_year)
            if normalized.isdigit() and len(normalized) == 4:
                normalized = normalized[2:]
            content = (
                f"선택 학번: {normalized}학번\n"
                f"적용 요람: 20{normalized}학년도 요람\n"
                f"질문: {question}"
            )
        if student_id:
            content = f"전체 학번: {student_id}\n{content}"
        return self.graph.invoke(
            {"messages": [{"role": "user", "content": content}]},
            config=config,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the graduation planning ReAct agent.")
    parser.add_argument("question", nargs="?", default="전공필수와 전공선택 차이를 짧게 설명해줘.")
    parser.add_argument("--cohort-year", default=None, help="Cohort year such as 25 or 2025. This selects the 2025 catalog.")
    parser.add_argument("--student-id", default=None, help="Optional full student ID.")
    parser.add_argument("--thread-id", default="cli-demo")
    parser.add_argument("--recursion-limit", type=int, default=10)
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run representative no-tool, RAG, calculation, multi-step, and external-info questions.",
    )
    args = parser.parse_args()

    app = GraduationAgentApp()
    questions = DEMO_QUESTIONS if args.demo else [args.question]

    for index, question in enumerate(questions, start=1):
        result = app.invoke(
            question,
            cohort_year=args.cohort_year,
            student_id=args.student_id,
            thread_id=f"{args.thread_id}-{index}" if args.demo else args.thread_id,
            recursion_limit=args.recursion_limit,
        )

        print(f"\n=== Question {index} ===")
        print(question)
        print("\n[Tool trace]")
        trace = extract_tool_trace(result)
        if not trace:
            print("No tool calls.")
        else:
            for item in trace:
                print(item)

        print("\n[Final answer]")
        print(extract_final_answer(result))


if __name__ == "__main__":
    main()
