"""Few-shot examples used by reusable ChatPromptTemplate objects."""

QUESTION_CLASSIFICATION_EXAMPLES = [
    {
        "question": "전공필수와 전공선택의 차이를 짧게 설명해줘.",
        "classification_json": (
            '{"category": "general", "needs_rag": false, '
            '"needs_calculation": false, "needs_planning": false, '
            '"rationale": "일반 개념 설명이므로 도구 없이 답할 수 있다."}'
        ),
    },
    {
        "question": "우리 학교 졸업하려면 전공 최소 학점이 몇 학점이야?",
        "classification_json": (
            '{"category": "policy_search", "needs_rag": true, '
            '"needs_calculation": false, "needs_planning": false, '
            '"rationale": "학교별 졸업요건 문서 확인이 필요하다."}'
        ),
    },
    {
        "question": "총 112학점, 전공필수 15학점, 전공선택 36학점이면 뭐가 부족해?",
        "classification_json": (
            '{"category": "credit_calculation", "needs_rag": false, '
            '"needs_calculation": true, "needs_planning": false, '
            '"rationale": "현재 이수 학점과 기준 학점의 차이를 계산해야 한다."}'
        ),
    },
    {
        "question": "전공 6학점 부족하고 다음 학기에 18학점까지 들을 수 있는데 계획 짜줘.",
        "classification_json": (
            '{"category": "semester_planning", "needs_rag": true, '
            '"needs_calculation": true, "needs_planning": true, '
            '"rationale": "요건 확인, 부족 학점 계산, 수강계획 생성이 모두 필요하다."}'
        ),
    },
]

PLAN_STYLE_EXAMPLES = [
    {
        "student_case": "전공 6학점 부족, 교양 0학점 부족, 다음 학기 최대 18학점",
        "plan_json": (
            '{"recommended_total_credits": 12, '
            '"course_mix": ["전공필수 또는 전공선택 2과목", "졸업논문/캡스톤 요건 확인"], '
            '"risk_notes": ["전공필수 대체 인정 여부를 수강편람에서 확인해야 한다."], '
            '"next_action": "학과 개설 과목표에서 전공 인정 과목을 우선 확인한다."}'
        ),
    },
    {
        "student_case": "총 18학점 부족, 전공 9학점 부족, 교양 6학점 부족, 다음 학기 최대 21학점",
        "plan_json": (
            '{"recommended_total_credits": 18, '
            '"course_mix": ["전공 3과목", "교양 2과목", "일반선택 1과목"], '
            '"risk_notes": ["한 학기에 18학점 이상은 시간표 충돌과 성적 부담이 커진다."], '
            '"next_action": "필수 과목 선이수 조건과 시간표 충돌을 먼저 점검한다."}'
        ),
    },
]

