"""Compare fixed RAG Chain responses with ReAct Agent responses."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from agent.react_agent import GraduationAgentApp, extract_final_answer, extract_tool_trace


@dataclass
class ComparisonRow:
    question: str
    rag_answer: str
    rag_seconds: float
    agent_answer: str
    agent_seconds: float
    tool_call_count: int
    tool_names: list[str]
    tool_trace: list[dict[str, Any]]
    note: str


QUESTIONS = [
    "전공필수와 전공선택의 차이를 짧게 설명해줘.",
    "내 학번 기준으로 졸업요건에서 전공 최소 학점 기준을 알려줘.",
    "현재 총 112학점, 전공필수 15학점, 전공선택 36학점, 교양 28학점이면 뭐가 부족해?",
    "전공 9학점, 교양 6학점이 부족하고 다음 학기에 18학점까지 들을 수 있어. 계획 짜줘.",
    "졸업 신청 마감일이 2026-06-20이면 오늘 기준 며칠 남았어?",
    "캡스톤디자인이 일반적으로 어떤 과목인지 외부 정보로 확인해줘.",
]
DEFAULT_STUDENT_ID = "202512345"
DEFAULT_COHORT_YEAR = 25


def _safe_rag(
    question: str,
    cohort_year: int | str | None = None,
    student_id: str | None = None,
) -> str:
    try:
        from rag.rag_chain import invoke_rag

        return invoke_rag(question, cohort_year=cohort_year, student_id=student_id)
    except Exception as exc:
        return f"RAG unavailable: {type(exc).__name__}: {exc}"


def _classify_fit(question: str, tool_call_count: int) -> str:
    if "며칠" in question or ("학점" in question and "현재" in question):
        return "Agent is expected to fit better because calculation is required."
    if "외부 정보" in question or "일반적으로" in question:
        return "Agent can choose external lookup; fixed RAG is limited to indexed school documents."
    if "계획" in question:
        return "Agent is expected to fit better because it can chain calculation and planning tools."
    if tool_call_count == 0:
        return "No-tool agent response is enough; fixed RAG may be unnecessary."
    return "RAG is useful for policy grounding; agent adds routing overhead."


def run_comparison(
    cohort_year: int | str | None = DEFAULT_COHORT_YEAR,
    student_id: str | None = None,
) -> list[ComparisonRow]:
    agent = GraduationAgentApp()
    rows: list[ComparisonRow] = []

    for index, question in enumerate(QUESTIONS, start=1):
        rag_start = time.perf_counter()
        rag_answer = _safe_rag(question, cohort_year=cohort_year, student_id=student_id)
        rag_seconds = time.perf_counter() - rag_start

        agent_start = time.perf_counter()
        try:
            agent_result = agent.invoke(
                question,
                cohort_year=cohort_year,
                student_id=student_id,
                thread_id=f"compare-{index}",
            )
            agent_answer = extract_final_answer(agent_result)
            tool_trace = extract_tool_trace(agent_result)
        except Exception as exc:
            agent_answer = f"Agent unavailable: {type(exc).__name__}: {exc}"
            tool_trace = []
        agent_seconds = time.perf_counter() - agent_start

        tool_call_count = sum(1 for item in tool_trace if item["event"] == "tool_call")
        tool_names = [
            str(item.get("name"))
            for item in tool_trace
            if item["event"] == "tool_call" and item.get("name")
        ]
        rows.append(
            ComparisonRow(
                question=question,
                rag_answer=rag_answer,
                rag_seconds=rag_seconds,
                agent_answer=agent_answer,
                agent_seconds=agent_seconds,
                tool_call_count=tool_call_count,
                tool_names=tool_names,
                tool_trace=tool_trace,
                note=_classify_fit(question, tool_call_count),
            )
        )

    return rows


def print_markdown_table(rows: list[ComparisonRow]) -> None:
    print(
        "| # | Question | RAG seconds | Agent seconds | Tool calls | Tools | Note |\n"
        "|---|---|---:|---:|---:|---|---|"
    )
    for index, row in enumerate(rows, start=1):
        question = row.question.replace("|", "\\|")
        tools = ", ".join(row.tool_names) if row.tool_names else "none"
        note = row.note.replace("|", "\\|")
        print(
            f"| {index} | {question} | {row.rag_seconds:.2f} | "
            f"{row.agent_seconds:.2f} | {row.tool_call_count} | {tools} | {note} |"
        )

    print("\n## Detailed outputs")
    for index, row in enumerate(rows, start=1):
        print(f"\n### {index}. {row.question}")
        print(f"\nRAG Chain:\n{row.rag_answer}")
        print("\nAgent tool trace:")
        if row.tool_trace:
            for item in row.tool_trace:
                print(f"- {item}")
        else:
            print("- No tool calls.")
        print(f"\nAgent:\n{row.agent_answer}")


def main() -> None:
    print(f"Comparison cohort_year: {DEFAULT_COHORT_YEAR}학번")
    rows = run_comparison(cohort_year=DEFAULT_COHORT_YEAR)
    print_markdown_table(rows)


if __name__ == "__main__":
    main()
