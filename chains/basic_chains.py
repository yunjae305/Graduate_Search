"""Basic LCEL chains used by the project.

Each builder returns a reusable Runnable composed with the LCEL pipe operator:
prompt | model | parser.
"""

from __future__ import annotations

import json
import os
from typing import Literal

from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from prompts.templates import (
    build_credit_gap_prompt,
    build_policy_answer_prompt,
    build_question_classifier_prompt,
)


class QuestionClassification(BaseModel):
    """Structured output for routing a student question."""

    category: Literal[
        "general",
        "policy_search",
        "credit_calculation",
        "semester_planning",
        "mixed",
    ] = Field(description="Best category for the question.")
    needs_rag: bool = Field(description="Whether school policy retrieval is needed.")
    needs_calculation: bool = Field(description="Whether numeric credit calculation is needed.")
    needs_planning: bool = Field(description="Whether a semester plan should be generated.")
    rationale: str = Field(description="Short Korean explanation for the classification.")


class CreditGapAnalysis(BaseModel):
    """Structured output for graduation credit gap analysis."""

    total_missing: int = Field(ge=0, description="Missing total credits.")
    major_required_missing: int = Field(ge=0, description="Missing required major credits.")
    major_elective_missing: int = Field(ge=0, description="Missing elective major credits.")
    general_education_missing: int = Field(ge=0, description="Missing general education credits.")
    graduation_ready: bool = Field(description="True if all tracked requirements are satisfied.")
    explanation: str = Field(description="Short Korean explanation.")
    next_checks: list[str] = Field(description="Policy items the student should verify next.")


DEFAULT_GRADUATION_REQUIREMENTS = {
    "total_credits": 130,
    "major_required_credits": 18,
    "major_elective_credits": 42,
    "general_education_credits": 30,
}


def get_chat_model(model_name: str | None = None, temperature: float = 0.0) -> ChatOpenAI:
    """Create the default chat model used by LCEL chains."""

    load_dotenv()
    return ChatOpenAI(
        model=model_name or os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini"),
        temperature=temperature,
    )


def build_question_classifier_chain(model: ChatOpenAI | None = None):
    """Classify a question with a few-shot prompt and Pydantic parser."""

    parser = PydanticOutputParser(pydantic_object=QuestionClassification)
    prompt = build_question_classifier_prompt().partial(
        format_instructions=parser.get_format_instructions()
    )
    return prompt | (model or get_chat_model()) | parser


def build_credit_gap_chain(model: ChatOpenAI | None = None):
    """Analyze missing graduation credits with structured output."""

    parser = PydanticOutputParser(pydantic_object=CreditGapAnalysis)
    prompt = build_credit_gap_prompt().partial(
        format_instructions=parser.get_format_instructions()
    )
    return prompt | (model or get_chat_model()) | parser


def build_policy_answer_chain(model: ChatOpenAI | None = None):
    """Answer a policy question from supplied context."""

    prompt = build_policy_answer_prompt()
    return prompt | (model or get_chat_model()) | StrOutputParser()


def demo() -> None:
    """Run a small demonstration for the three required LCEL chains."""

    load_dotenv()
    classifier_chain = build_question_classifier_chain()
    gap_chain = build_credit_gap_chain()
    policy_chain = build_policy_answer_chain()

    question = "총 112학점이고 전공필수 15학점, 전공선택 36학점, 교양 28학점이면 뭐가 부족해?"
    print("\n[1] Question classifier")
    print(classifier_chain.invoke({"question": question}).model_dump_json(indent=2))

    print("\n[2] Credit gap analyzer")
    student_profile = {
        "completed_total_credits": 112,
        "completed_major_required_credits": 15,
        "completed_major_elective_credits": 36,
        "completed_general_education_credits": 28,
    }
    gap_result = gap_chain.invoke(
        {
            "graduation_requirements": json.dumps(
                DEFAULT_GRADUATION_REQUIREMENTS, ensure_ascii=False
            ),
            "student_profile": json.dumps(student_profile, ensure_ascii=False),
        }
    )
    print(gap_result.model_dump_json(indent=2))

    print("\n[3] Policy answer chain")
    print(
        policy_chain.invoke(
            {
                "question": "전공필수 과목을 졸업 전에 모두 들어야 하나요?",
                "context": "전공필수 과목은 졸업 전까지 모두 이수해야 하며, 대체 인정은 학과 승인이 필요하다.",
            }
        )
    )


if __name__ == "__main__":
    demo()

