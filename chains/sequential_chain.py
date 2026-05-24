"""A multi-step LCEL chain for graduation planning.

The flow is intentionally fixed because each stage has a stable responsibility:
student profile -> credit gap analysis -> semester plan draft -> plan review.
This is a good fit for Chains. Open-ended tool selection remains in the Agent.
"""

from __future__ import annotations

import json
import os
from typing import Any

from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from chains.basic_chains import (
    DEFAULT_GRADUATION_REQUIREMENTS,
    CreditGapAnalysis,
    build_credit_gap_chain,
)
from prompts.templates import build_plan_review_prompt, build_semester_plan_prompt


class SemesterPlan(BaseModel):
    """Structured output for a next-semester plan draft."""

    recommended_total_credits: int = Field(ge=0, description="Recommended credits to take.")
    course_mix: list[str] = Field(description="Suggested mix of course categories.")
    risk_notes: list[str] = Field(description="Risks or constraints to check.")
    next_action: str = Field(description="The single most important next action.")


def get_chat_model(model_name: str | None = None, temperature: float = 0.2) -> ChatOpenAI:
    """Create a chat model for planning chains."""

    load_dotenv()
    return ChatOpenAI(
        model=model_name or os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini"),
        temperature=temperature,
    )


def _jsonable(value: Any) -> str:
    if isinstance(value, BaseModel):
        return value.model_dump_json()
    return json.dumps(value, ensure_ascii=False)


def _build_student_case(inputs: dict[str, Any]) -> str:
    gap: CreditGapAnalysis = inputs["gap_analysis"]
    max_credits = inputs.get("max_next_semester_credits", 18)
    return (
        f"총 부족 {gap.total_missing}학점, "
        f"전공필수 부족 {gap.major_required_missing}학점, "
        f"전공선택 부족 {gap.major_elective_missing}학점, "
        f"교양 부족 {gap.general_education_missing}학점, "
        f"다음 학기 최대 {max_credits}학점"
    )


def build_semester_plan_chain(model: ChatOpenAI | None = None):
    """Create the structured semester-plan chain."""

    parser = PydanticOutputParser(pydantic_object=SemesterPlan)
    prompt = build_semester_plan_prompt().partial(
        format_instructions=parser.get_format_instructions()
    )
    return prompt | (model or get_chat_model()) | parser


def build_graduation_planning_sequence(model: ChatOpenAI | None = None):
    """Build a 3-stage sequential LCEL chain.

    Stage 1 produces gap_analysis from the student profile.
    Stage 2 consumes gap_analysis and produces a structured semester_plan.
    Stage 3 consumes both previous outputs and produces a review narrative.

    Input keys:
    - student_profile: dict or JSON-serializable object
    - graduation_requirements: optional dict; defaults to DEFAULT_GRADUATION_REQUIREMENTS
    - max_next_semester_credits: optional int; defaults to 18
    """

    model = model or get_chat_model()
    gap_chain = build_credit_gap_chain(model)
    plan_chain = build_semester_plan_chain(model)
    review_chain = build_plan_review_prompt() | model | StrOutputParser()

    prepare_gap_input = RunnableLambda(
        lambda x: {
            "graduation_requirements": _jsonable(
                x.get("graduation_requirements", DEFAULT_GRADUATION_REQUIREMENTS)
            ),
            "student_profile": _jsonable(x["student_profile"]),
        }
    )

    # Stage 1: current credits -> structured missing-credit analysis.
    add_gap = RunnablePassthrough.assign(gap_analysis=prepare_gap_input | gap_chain)

    # Stage 2: missing-credit analysis -> structured next-semester plan.
    add_plan = RunnablePassthrough.assign(
        semester_plan=RunnableLambda(_build_student_case)
        | RunnableLambda(lambda student_case: {"student_case": student_case})
        | plan_chain
    )

    # Stage 3: profile + gap analysis + plan -> final risk review.
    add_review = RunnablePassthrough.assign(
        plan_review=RunnableLambda(
            lambda x: {
                "student_profile": _jsonable(x["student_profile"]),
                "gap_analysis": _jsonable(x["gap_analysis"]),
                "semester_plan": _jsonable(x["semester_plan"]),
            }
        )
        | review_chain
    )

    return add_gap | add_plan | add_review


def demo() -> None:
    """Run the sequential chain with sample data."""

    chain = build_graduation_planning_sequence()
    result = chain.invoke(
        {
            "student_profile": {
                "completed_total_credits": 112,
                "completed_major_required_credits": 15,
                "completed_major_elective_credits": 36,
                "completed_general_education_credits": 28,
            },
            "max_next_semester_credits": 18,
        }
    )

    print("\n[Gap analysis]")
    print(result["gap_analysis"].model_dump_json(indent=2))
    print("\n[Semester plan]")
    print(result["semester_plan"].model_dump_json(indent=2))
    print("\n[Plan review]")
    print(result["plan_review"])


if __name__ == "__main__":
    demo()
