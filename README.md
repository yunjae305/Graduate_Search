# 학교 수강·졸업 설계 도우미 Agent

LangChain LCEL 체인, LangChain RAG, Custom Tools, LangGraph ReAct Agent를 통합한 개인 과제용 프로젝트입니다. 실제 학교의 학칙, 수강편람, 졸업요건, 과목 목록을 `data/raw/`에 넣고 인덱싱하면 학생별 졸업 요건 확인과 다음 학기 수강 계획 생성을 도와줍니다. 요람이 입학년도별로 다를 수 있으므로, 사용자가 `25학번`, `24학번`처럼 학번 연도를 선택하면 해당 학년도 요람을 우선 검색합니다.

## 도메인 선택 이유

수강·졸업 설계는 단순 질의응답보다 복합적인 판단이 필요합니다.

- 학칙과 수강편람은 RAG로 검색해야 합니다.
- 현재 이수 학점과 졸업요건은 계산 도구가 필요합니다.
- 다음 학기 계획은 검색, 계산, 제약 조건 해석을 순서대로 조합해야 합니다.

따라서 고정된 RAG Chain과 자율적으로 도구를 고르는 ReAct Agent의 차이를 비교하기 좋은 도메인입니다.

## 주요 기능

- Prompt Templates: 재사용 가능한 `ChatPromptTemplate` 2개 이상, Few-Shot Prompt 포함
- LCEL Chains: `prompt | model | parser` 형태의 체인 3개 이상
- Structured Output: `PydanticOutputParser` 기반 구조화 출력
- Sequential Chain: 학생 상황 분석 -> 수강 계획 초안 -> 위험 검토
- RAG: `PyPDFLoader`, `TextLoader`, `CSVLoader`, `RecursiveCharacterTextSplitter`, `Chroma`
- Custom Tools:
  - `graduation_policy_search`: RAG 체인을 도구로 래핑
  - `credit_gap_calculator`: 졸업요건 대비 부족 학점 계산
  - `semester_plan_helper`: 부족 학점과 수강 가능 학점을 기반으로 다음 학기 계획 생성
  - `academic_deadline_calculator`: 특정 마감일까지 남은 날짜 계산
  - `academic_concept_lookup`: 위키백과 공개 API로 일반 학사 개념 검색
- Agent: `langgraph.prebuilt.create_react_agent`
- 확장 기능: Streamlit UI, LangGraph MemorySaver/InMemorySaver, LangSmith trace

## 2.1 A/B 요구사항 구현 위치

### A. Prompt Templates와 Chat Model

- `prompts/templates.py`
  - `build_question_classifier_prompt()`: System/Human 메시지와 `{question}`, `{format_instructions}` 변수를 가진 재사용 템플릿
  - `build_policy_answer_prompt()`: RAG 답변용 System/Human 메시지와 `{question}`, `{context}` 변수를 가진 재사용 템플릿
  - `build_credit_gap_prompt()`: 구조화 출력용 System/Human 메시지와 `{graduation_requirements}`, `{student_profile}` 변수를 가진 재사용 템플릿
  - `build_semester_plan_prompt()`: Few-Shot 예제를 포함한 다음 학기 계획 템플릿
- `prompts/few_shot_examples.py`
  - 질문 분류용 예제 4개
  - 수강계획 출력 스타일 예제 2개
- 템플릿은 문자열 포매팅 함수가 아니라 `ChatPromptTemplate` 객체를 반환하는 빌더 함수로 구현되어, 여러 체인에서 `prompt | model | parser`의 앞단 컴포넌트로 재사용됩니다.

### B. LCEL 체인

- `chains/basic_chains.py`
  - `build_question_classifier_chain()`: `prompt | model | PydanticOutputParser`
  - `build_credit_gap_chain()`: `prompt | model | PydanticOutputParser`
  - `build_policy_answer_chain()`: `prompt | model | StrOutputParser`
- `chains/sequential_chain.py`
  - `build_semester_plan_chain()`: `prompt | model | PydanticOutputParser`
  - `build_graduation_planning_sequence()`: 여러 LCEL Runnable을 합성한 다단계 체인
- Pydantic 스키마:
  - `QuestionClassification`
  - `CreditGapAnalysis`
  - `SemesterPlan`
- 실행 확인:

```bash
python -m chains.basic_chains
python -m chains.sequential_chain
```

### C. Sequential Chain 체인 합성

- 구현 위치: `chains/sequential_chain.py`
- 핵심 함수: `build_graduation_planning_sequence()`
- 시나리오: 학생의 현재 이수 학점 정보를 받아 졸업 부족 학점을 계산하고, 그 결과를 다음 학기 수강계획 생성에 넘긴 뒤, 생성된 계획을 다시 검토 체인에 넘깁니다.
- 단계 흐름:
  1. `student_profile` -> `build_credit_gap_chain()` -> `gap_analysis`
  2. `gap_analysis` + `max_next_semester_credits` -> `build_semester_plan_chain()` -> `semester_plan`
  3. `student_profile` + `gap_analysis` + `semester_plan` -> `build_plan_review_prompt() | model | StrOutputParser()` -> `plan_review`
- LCEL 합성 방식:
  - `RunnablePassthrough.assign()`으로 앞 단계 결과를 원본 입력에 누적합니다.
  - `RunnableLambda`로 앞 단계의 구조화 출력인 `CreditGapAnalysis`를 다음 체인의 입력 문장으로 변환합니다.
  - 마지막에 `add_gap | add_plan | add_review` 형태로 파이프 합성합니다.
- 단순한 “요약 -> 번역”이 아니라, `부족 학점 계산 -> 수강 계획 생성 -> 위험 검토`로 각 단계가 독립적인 책임을 가지며 함께 더 큰 상담 결과를 만듭니다.

### D. LangChain 기반 RAG 체인

- 구현 위치:
  - `rag/ingest.py`: 문서 로딩, 분할, Chroma 인덱싱
  - `rag/rag_chain.py`: Retriever를 LCEL 체인의 일부로 통합
- 학번별 요람 선택:
  - PDF 파일명에서 `2020`, `2021`, `2025` 같은 요람 연도를 추출해 `catalog_year` 메타데이터로 저장합니다.
  - 사용자가 `25학번`을 선택하면 `2025학년도`, `23학번`을 선택하면 `2023학년도` 요람만 검색합니다.
  - 선택한 학년도 요람 PDF가 없으면 다른 연도로 임의 대체하지 않고, 해당 요람 자료가 없다고 알려줍니다.
- Document Loader:
  - `.pdf`는 `PyPDFLoader`
  - `.txt`, `.md`는 `TextLoader`
  - `.csv`는 `CSVLoader`
- Text Splitter:
  - `RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120)`
  - 코드 주석에 선택 근거를 명시했습니다. 학칙 문단과 표 내용을 너무 잘게 쪼개지 않으면서, 졸업요건처럼 문단 경계에 걸치는 정보를 overlap으로 보존하기 위한 값입니다.
- Vector Store:
  - `langchain_chroma.Chroma`
  - 저장 위치는 `.env`의 `CHROMA_PERSIST_DIR`, 기본값은 `data/vectorstore`
- Retriever -> LCEL:
  - `build_rag_chain()`에서 `RunnableParallel({"context": retriever | format_docs, "question": RunnableLambda(...)}) | prompt | model | StrOutputParser()` 형태로 검색기를 체인 안에 포함합니다.
- 100개 이상 청크 검증:

```bash
python -m rag.ingest --rebuild --min-chunks 100
python -m rag.ingest --check-only --min-chunks 100
```

- raw Python RAG와 LangChain RAG 비교 포인트:
  - raw Python 구현은 로딩, 분할, 임베딩 호출, 벡터 검색, 프롬프트 조립, 출처 포맷팅을 직접 연결해야 합니다.
  - LangChain 구현은 Loader/Splitter/VectorStore/Retriever가 표준 인터페이스를 제공해 교체가 쉽습니다.
  - LCEL 덕분에 `retriever | format_docs | prompt | model | parser` 흐름이 선언적으로 드러나 가독성과 디버깅이 좋아집니다.
  - LangSmith를 켜면 검색, 프롬프트, 모델 호출, Agent 도구 호출이 trace로 남아 보고서 분석에 활용할 수 있습니다.

### E. Custom Tools와 ReAct Agent

- 구현 위치:
  - `tools/custom_tools.py`: `@tool` 기반 Custom Tool 정의
  - `agent/react_agent.py`: `langgraph.prebuilt.create_react_agent` 구성
- Custom Tools:
  - `graduation_policy_search`: D 항목의 RAG 체인을 래핑한 공식 문서 검색 도구. `cohort_year`를 받아 `25학번 -> 2025학년도 요람`처럼 학번별 요람을 검색합니다.
  - `credit_gap_calculator`: 이수 학점과 졸업요건 차이를 계산하는 처리 도구
  - `semester_plan_helper`: 부족 학점과 최대 수강 가능 학점으로 다음 학기 계획을 만드는 계획 도구
  - `academic_deadline_calculator`: 학사 마감일까지 남은 날짜를 계산하는 날짜 도구
  - `academic_concept_lookup`: Wikipedia API를 호출하는 외부 정보 도구
- 각 도구는 Pydantic `args_schema`, 표준 타입 힌트, LLM 도구 선택용 docstring을 포함합니다.
- Agent는 `MemorySaver`/`InMemorySaver` checkpointer와 `recursion_limit`를 사용합니다.
- Tool call과 ToolMessage 흐름은 `extract_tool_trace()`가 추출하고 CLI/UI/비교 스크립트에서 표시합니다.
- Agent 도구 선택 데모:

```bash
python -m agent.react_agent --demo
```

### F. Chain vs Agent 비교

- 구현 위치: `compare/compare_chain_agent.py`
- 동일한 6개 질문에 대해 고정 RAG Chain과 ReAct Agent를 비교합니다.
- 출력 지표:
  - RAG 응답 시간
  - Agent 응답 시간
  - Agent tool call 횟수
  - 호출 도구 이름
  - Agent tool trace
  - 질문 유형별 정성 평가
- 실행:

```bash
python -m compare.compare_chain_agent
```

## 설치

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS/Linux에서는 활성화 명령만 다음처럼 바꾸면 됩니다.

```bash
source .venv/bin/activate
```

## 환경변수

`.env.example`을 참고해서 `.env` 파일을 만듭니다.

```bash
OPENAI_API_KEY=your-openai-api-key
OPENAI_CHAT_MODEL=gpt-4.1-mini
OPENAI_AGENT_MODEL=gpt-4.1-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small

LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-langsmith-api-key
LANGSMITH_PROJECT=graduation-agent
```

LangSmith를 쓰지 않으면 `LANGSMITH_TRACING=false`로 두면 됩니다.

## 실제 학교 자료 넣기

`data/raw/`에 실제 학교 자료를 넣습니다.

지원 확장자:

- `.pdf`: 학칙, 수강편람, 졸업요건 PDF
- `.txt`, `.md`: 텍스트 문서
- `.csv`: 과목 목록, 졸업요건 표

예시:

```text
data/raw/
├── graduation_policy.pdf
├── course_catalog.pdf
└── courses.csv
```

## RAG 인덱스 생성

```bash
python -m rag.ingest --rebuild
```

인덱스가 이미 있으면 기본적으로 재사용합니다. 문서를 바꾼 뒤 새로 만들려면 `--rebuild`를 사용합니다.

과제 조건상 최종 제출 전에는 청크 수가 100개 이상인지 확인하세요.

```bash
python -m rag.ingest --check-only --min-chunks 100
```

## 실행 예시

LCEL 기본 체인:

```bash
python -m chains.basic_chains
```

Sequential Chain:

```bash
python -m chains.sequential_chain
```

RAG Chain:

```bash
python -m rag.rag_chain "전공필수 이수 기준을 알려줘" --cohort-year 25
```

ReAct Agent:

```bash
python -m agent.react_agent "내 학번 기준으로 전공 최소 학점 기준을 알려줘" --cohort-year 25
```

Chain vs Agent 비교:

```bash
python -m compare.compare_chain_agent
```

Streamlit UI:

```bash
streamlit run ui/streamlit_app.py
```

UI 사이드바의 `학번 선택`에서 `25학번`, `24학번` 등을 고르면 Agent가 해당 학년도 요람을 검색합니다.

## 모델 선택

- 기본 채팅 모델: `gpt-4.1-mini`
  - 비용과 품질의 균형이 좋아 기본 체인과 데모에 적합합니다.
- Agent 모델: 기본값은 `gpt-4.1-mini`
  - 멀티스텝 추론 품질이 부족하면 `.env`의 `OPENAI_AGENT_MODEL`을 더 강한 모델로 바꿔 실험할 수 있습니다.
- 임베딩 모델: `text-embedding-3-small`
  - RAG 인덱스 구축 비용이 낮고 과제 요구사항에 부합합니다.

## 보고서에 포함할 분석 포인트

- raw Python RAG 대비 LangChain RAG의 차이:
  - 로더, 스플리터, 벡터스토어, 리트리버가 표준 인터페이스로 연결되어 코드가 짧아집니다.
  - LCEL로 검색 결과와 프롬프트, 모델, 파서를 선언적으로 합성할 수 있습니다.
  - LangSmith trace를 통해 RAG와 Agent의 각 단계를 디버깅하기 쉽습니다.
- Chain vs Agent:
  - 단순 학칙 질문은 고정 RAG Chain이 빠르고 안정적입니다.
  - 개인별 졸업 판단, 계산, 수강 계획처럼 분기가 있는 질문은 Agent가 유리합니다.
  - Agent는 비용과 비결정성이 크므로 `recursion_limit`와 도구 에러 처리가 필요합니다.
