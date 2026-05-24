"""Custom LangChain tools for the graduation planning agent."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from chains.basic_chains import DEFAULT_GRADUATION_REQUIREMENTS


class PolicySearchInput(BaseModel):
    query: str = Field(description="Korean query about school policy, catalog, or graduation rules.")
    cohort_year: int | str | None = Field(
        default=None,
        description="Cohort year selected by the user, such as 25, '25학번', or 2025. This selects the matching catalog year.",
    )
    student_id: str | None = Field(
        default=None,
        description="Optional full student ID. Prefer cohort_year when the UI provides a cohort selection.",
    )
    catalog_year: int | None = Field(
        default=None,
        ge=2000,
        le=2099,
        description="Optional explicit catalog year. Use this only when the user directly provides the catalog year.",
    )


class CreditGapInput(BaseModel):
    completed_total_credits: int = Field(ge=0, description="Credits the student has completed in total.")
    completed_major_required_credits: int = Field(
        ge=0, description="Completed required major credits."
    )
    completed_major_elective_credits: int = Field(
        ge=0, description="Completed elective major credits."
    )
    completed_general_education_credits: int = Field(
        ge=0, description="Completed general education credits."
    )
    required_total_credits: int = Field(
        default=DEFAULT_GRADUATION_REQUIREMENTS["total_credits"],
        ge=0,
        description="Required total credits for graduation.",
    )
    required_major_required_credits: int = Field(
        default=DEFAULT_GRADUATION_REQUIREMENTS["major_required_credits"],
        ge=0,
        description="Required major-required credits.",
    )
    required_major_elective_credits: int = Field(
        default=DEFAULT_GRADUATION_REQUIREMENTS["major_elective_credits"],
        ge=0,
        description="Required major-elective credits.",
    )
    required_general_education_credits: int = Field(
        default=DEFAULT_GRADUATION_REQUIREMENTS["general_education_credits"],
        ge=0,
        description="Required general education credits.",
    )


class SemesterPlanInput(BaseModel):
    missing_total_credits: int = Field(ge=0, description="Total missing credits.")
    missing_major_required_credits: int = Field(
        default=0, ge=0, description="Missing required major credits."
    )
    missing_major_elective_credits: int = Field(
        default=0, ge=0, description="Missing elective major credits."
    )
    missing_general_education_credits: int = Field(
        default=0, ge=0, description="Missing general education credits."
    )
    max_next_semester_credits: int = Field(
        default=18, ge=1, le=24, description="Maximum credits the student can take next semester."
    )
    allow_summer_session: bool = Field(
        default=False, description="Whether summer or winter session can be used."
    )


class DeadlineInput(BaseModel):
    deadline: str = Field(description="Academic deadline date in YYYY-MM-DD format.")
    today: str | None = Field(
        default=None,
        description="Optional current date in YYYY-MM-DD format. Defaults to system date.",
    )


class AcademicConceptLookupInput(BaseModel):
    query: str = Field(
        description="Academic concept or public term to look up, such as GPA, credit hour, or capstone design."
    )
    language: str = Field(
        default="ko",
        pattern="^(ko|en)$",
        description="Wikipedia language code. Use ko for Korean and en for English.",
    )


def _missing(required: int, completed: int) -> int:
    return max(required - completed, 0)


@tool(args_schema=PolicySearchInput)
def graduation_policy_search(
    query: str,
    cohort_year: int | str | None = None,
    student_id: str | None = None,
    catalog_year: int | None = None,
) -> str:
    """Search the indexed school policy, course catalog, and graduation requirement documents.

    Use this when the answer depends on school-specific rules, official wording,
    course catalog policies, graduation requirements, prerequisites, or exception
    rules. If the user selects a cohort such as 25학번, pass cohort_year=25 so
    the tool searches the 2025 catalog. Do not use it for simple arithmetic.
    """

    try:
        from rag.rag_chain import invoke_rag

        return invoke_rag(
            query,
            cohort_year=cohort_year,
            student_id=student_id,
            catalog_year=catalog_year,
        )
    except FileNotFoundError as exc:
        return (
            "Requested catalog is unavailable. "
            f"{exc}"
        )
    except Exception as exc:  # Tool failures should be visible to the agent.
        return (
            "RAG search is unavailable. Put actual school documents in data/raw and run "
            "`python -m rag.ingest --rebuild`. "
            f"Error: {type(exc).__name__}: {exc}"
        )


@tool(args_schema=CreditGapInput)
def credit_gap_calculator(
    completed_total_credits: int,
    completed_major_required_credits: int,
    completed_major_elective_credits: int,
    completed_general_education_credits: int,
    required_total_credits: int = DEFAULT_GRADUATION_REQUIREMENTS["total_credits"],
    required_major_required_credits: int = DEFAULT_GRADUATION_REQUIREMENTS[
        "major_required_credits"
    ],
    required_major_elective_credits: int = DEFAULT_GRADUATION_REQUIREMENTS[
        "major_elective_credits"
    ],
    required_general_education_credits: int = DEFAULT_GRADUATION_REQUIREMENTS[
        "general_education_credits"
    ],
) -> str:
    """Calculate which graduation credit categories are still missing.

    Use this when the user provides completed credits and asks what is missing,
    whether they can graduate, or how many credits remain. The result is a JSON
    string with per-category gaps and a short recommendation.
    """

    result = {
        "missing_total_credits": _missing(required_total_credits, completed_total_credits),
        "missing_major_required_credits": _missing(
            required_major_required_credits, completed_major_required_credits
        ),
        "missing_major_elective_credits": _missing(
            required_major_elective_credits, completed_major_elective_credits
        ),
        "missing_general_education_credits": _missing(
            required_general_education_credits, completed_general_education_credits
        ),
    }
    result["graduation_ready"] = all(value == 0 for value in result.values())
    result["recommendation"] = (
        "모든 추적 학점 기준을 충족했습니다. 졸업논문, 인증, 필수과목 대체 인정 여부를 추가 확인하세요."
        if result["graduation_ready"]
        else "부족 학점이 있는 범주를 우선 채우고, 학교 문서에서 세부 인정 기준을 확인하세요."
    )
    return json.dumps(result, ensure_ascii=False, indent=2)


@tool(args_schema=SemesterPlanInput)
def semester_plan_helper(
    missing_total_credits: int,
    missing_major_required_credits: int = 0,
    missing_major_elective_credits: int = 0,
    missing_general_education_credits: int = 0,
    max_next_semester_credits: int = 18,
    allow_summer_session: bool = False,
) -> str:
    """Create a practical next-semester credit allocation plan.

    Use this after missing credits are known. It does not select exact course
    names; it suggests a category-level plan that should be checked against the
    official course catalog and timetable.
    """

    remaining_capacity = max_next_semester_credits
    plan: list[str] = []

    def allocate(label: str, missing: int) -> int:
        nonlocal remaining_capacity
        credits = min(missing, remaining_capacity)
        if credits > 0:
            plan.append(f"{label} {credits}학점")
            remaining_capacity -= credits
        return missing - credits

    after_required = allocate("전공필수", missing_major_required_credits)
    after_elective = allocate("전공선택", missing_major_elective_credits)
    after_general = allocate("교양", missing_general_education_credits)

    category_allocated = max_next_semester_credits - remaining_capacity
    remaining_total_after_semester = max(missing_total_credits - category_allocated, 0)

    if remaining_capacity > 0 and remaining_total_after_semester > 0:
        filler = min(remaining_capacity, remaining_total_after_semester)
        plan.append(f"일반선택 또는 졸업 인정 과목 {filler}학점")
        remaining_capacity -= filler
        remaining_total_after_semester -= filler

    risks = []
    if after_required > 0 or after_elective > 0 or after_general > 0:
        risks.append("다음 학기만으로 모든 범주별 부족 학점을 채우기 어렵습니다.")
    if max_next_semester_credits >= 18:
        risks.append("18학점 이상 수강은 시간표 충돌과 성적 부담을 함께 점검해야 합니다.")
    if allow_summer_session and remaining_total_after_semester > 0:
        risks.append("계절학기로 남은 학점을 분산할 수 있지만 개설 과목과 인정 범위를 확인해야 합니다.")

    result = {
        "recommended_plan": plan or ["추가 수강 학점이 필요하지 않습니다."],
        "planned_credits": max_next_semester_credits - remaining_capacity,
        "remaining_total_after_semester": remaining_total_after_semester,
        "unresolved_category_gaps": {
            "major_required": after_required,
            "major_elective": after_elective,
            "general_education": after_general,
        },
        "risk_notes": risks,
        "next_action": "정확한 과목명은 RAG 검색으로 수강편람과 개설 과목표를 확인하세요.",
    }
    return json.dumps(result, ensure_ascii=False, indent=2)


@tool(args_schema=DeadlineInput)
def academic_deadline_calculator(deadline: str, today: str | None = None) -> str:
    """Calculate days remaining until an academic deadline.

    Use this for questions about how many days remain until course registration,
    graduation application, document submission, or similar academic deadlines.
    Dates must be provided in YYYY-MM-DD format.
    """

    deadline_date = datetime.strptime(deadline, "%Y-%m-%d").date()
    today_date = (
        datetime.strptime(today, "%Y-%m-%d").date() if today else date.today()
    )
    days_remaining = (deadline_date - today_date).days
    result = {
        "today": today_date.isoformat(),
        "deadline": deadline_date.isoformat(),
        "days_remaining": days_remaining,
        "status": "upcoming" if days_remaining >= 0 else "past",
    }
    return json.dumps(result, ensure_ascii=False, indent=2)


def _wikipedia_opensearch(query: str, language: str) -> list[dict[str, str]]:
    encoded_query = urllib.parse.urlencode(
        {
            "action": "opensearch",
            "search": query,
            "limit": 3,
            "namespace": 0,
            "format": "json",
        }
    )
    url = f"https://{language}.wikipedia.org/w/api.php?{encoded_query}"
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "graduation-planning-agent/1.0"},
    )
    with urllib.request.urlopen(request, timeout=8) as response:
        payload = json.loads(response.read().decode("utf-8"))

    titles = payload[1] if len(payload) > 1 else []
    descriptions = payload[2] if len(payload) > 2 else []
    urls = payload[3] if len(payload) > 3 else []
    return [
        {"title": title, "description": description, "url": result_url}
        for title, description, result_url in zip(titles, descriptions, urls)
    ]


@tool(args_schema=AcademicConceptLookupInput)
def academic_concept_lookup(query: str, language: str = "ko") -> str:
    """Look up public academic concepts from Wikipedia without using school policy documents.

    Use this when the user asks for general external information such as GPA,
    credit hour systems, capstone design, accreditation, or other academic terms.
    Do not use it for school-specific graduation rules; use graduation_policy_search
    for official school documents instead.
    """

    try:
        results = _wikipedia_opensearch(query, language)
        fallback_used = None
        if not results and language == "ko" and "캡스톤" in query:
            fallback_used = "en:capstone course"
            results = _wikipedia_opensearch("capstone course", "en")
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        return json.dumps(
            {
                "query": query,
                "status": "error",
                "message": f"External concept lookup failed: {type(exc).__name__}: {exc}",
            },
            ensure_ascii=False,
            indent=2,
        )

    return json.dumps(
        {
            "query": query,
            "source": f"{language}.wikipedia.org",
            "fallback_used": fallback_used,
            "results": results,
            "note": "Use this as public background only, not as official school policy.",
        },
        ensure_ascii=False,
        indent=2,
    )


CUSTOM_TOOLS = [
    graduation_policy_search,
    credit_gap_calculator,
    semester_plan_helper,
    academic_deadline_calculator,
    academic_concept_lookup,
]
