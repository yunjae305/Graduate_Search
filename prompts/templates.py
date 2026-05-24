"""Reusable prompt templates.

The functions return ChatPromptTemplate instances so each prompt can be reused
as a component in multiple LCEL chains.
"""

from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate

from prompts.few_shot_examples import (
    PLAN_STYLE_EXAMPLES,
    QUESTION_CLASSIFICATION_EXAMPLES,
)


def build_question_classifier_prompt() -> ChatPromptTemplate:
    """Return a few-shot prompt that classifies a student question."""

    example_prompt = ChatPromptTemplate.from_messages(
        [
            ("human", "{question}"),
            ("ai", "{classification_json}"),
        ]
    )
    few_shot_prompt = FewShotChatMessagePromptTemplate(
        example_prompt=example_prompt,
        examples=QUESTION_CLASSIFICATION_EXAMPLES,
    )

    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "너는 대학 수강·졸업 상담 질문을 분류하는 라우터다. "
                "반드시 주어진 JSON 스키마에 맞춰 답한다.\n{format_instructions}",
            ),
            few_shot_prompt,
            ("human", "{question}"),
        ]
    )


def build_policy_answer_prompt() -> ChatPromptTemplate:
    """Return a RAG answer prompt for school policy and catalog questions."""

    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "너는 대학 학칙과 수강편람을 근거로 답하는 졸업 상담 조교다. "
                "제공된 문맥에 없는 내용은 추측하지 말고, 확인이 필요하다고 말한다. "
                "답변 끝에는 사용자가 다음에 확인할 항목을 1개 제안한다.",
            ),
            (
                "human",
                "질문:\n{question}\n\n검색된 문맥:\n{context}\n\n"
                "위 문맥만 근거로 한국어로 답변해줘.",
            ),
        ]
    )


def build_credit_gap_prompt() -> ChatPromptTemplate:
    """Return a structured-output prompt for graduation credit gap analysis."""

    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "너는 졸업요건 충족 여부를 계산하는 분석가다. "
                "입력된 학생 현황과 졸업요건만 사용해서 부족 학점을 계산한다. "
                "반드시 JSON 스키마에 맞춰 답한다.\n{format_instructions}",
            ),
            (
                "human",
                "졸업요건:\n{graduation_requirements}\n\n"
                "학생 현황:\n{student_profile}",
            ),
        ]
    )


def build_semester_plan_prompt() -> ChatPromptTemplate:
    """Return a few-shot structured prompt for next-semester planning."""

    example_prompt = ChatPromptTemplate.from_messages(
        [
            ("human", "{student_case}"),
            ("ai", "{plan_json}"),
        ]
    )
    few_shot_prompt = FewShotChatMessagePromptTemplate(
        example_prompt=example_prompt,
        examples=PLAN_STYLE_EXAMPLES,
    )

    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "너는 현실적인 다음 학기 수강계획을 작성하는 조교다. "
                "부족 학점, 최대 수강 가능 학점, 위험 요인을 반영한다. "
                "반드시 JSON 스키마에 맞춰 답한다.\n{format_instructions}",
            ),
            few_shot_prompt,
            ("human", "{student_case}"),
        ]
    )


def build_plan_review_prompt() -> ChatPromptTemplate:
    """Return a prompt that reviews a generated semester plan."""

    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "너는 수강계획의 위험을 점검하는 학사 상담 검토자다. "
                "과도한 학점, 필수과목 누락, 선이수 조건, 시간표 충돌 가능성을 확인한다.",
            ),
            (
                "human",
                "학생 현황:\n{student_profile}\n\n"
                "부족 학점 분석:\n{gap_analysis}\n\n"
                "수강계획 초안:\n{semester_plan}\n\n"
                "계획의 장점, 위험, 수정 제안을 한국어 bullet로 정리해줘.",
            ),
        ]
    )

