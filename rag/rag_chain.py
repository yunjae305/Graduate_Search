"""LCEL RAG chain for graduation policy questions."""

from __future__ import annotations

import argparse

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnableParallel

from chains.basic_chains import get_chat_model
from prompts.templates import build_policy_answer_prompt
from rag.ingest import (
    build_or_load_vectorstore,
    get_available_catalog_years,
    has_existing_index,
    normalize_cohort_year,
    select_catalog_year,
)


def format_docs(docs: list[Document]) -> str:
    """Format retrieved documents with compact source metadata."""

    formatted: list[str] = []
    for index, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        catalog_year = doc.metadata.get("catalog_year")
        page = doc.metadata.get("page")
        location = f"{source}" if page is None else f"{source}, page {page + 1}"
        if catalog_year:
            location = f"{location}, catalog_year {catalog_year}"
        formatted.append(f"[{index}] {location}\n{doc.page_content}")
    return "\n\n".join(formatted)


def build_retriever(
    k: int = 4,
    student_id: str | None = None,
    cohort_year: int | str | None = None,
    catalog_year: int | None = None,
):
    """Load the persistent Chroma retriever."""

    if not has_existing_index():
        raise FileNotFoundError(
            "RAG index is missing. Put school documents in data/raw and run "
            "`python -m rag.ingest --rebuild` first."
        )
    vectorstore = build_or_load_vectorstore(rebuild=False)
    selected_year = select_catalog_year(
        student_id=student_id,
        cohort_year=cohort_year,
        catalog_year=catalog_year,
    )
    search_kwargs: dict = {"k": k}
    if selected_year is not None:
        available_years = get_available_catalog_years()
        if selected_year not in available_years:
            raise FileNotFoundError(
                f"{selected_year}학년도 요람 PDF가 data/raw에 없습니다. "
                f"현재 사용 가능한 요람 연도: {available_years}"
            )
        search_kwargs["filter"] = {"catalog_year": selected_year}
    return vectorstore.as_retriever(search_kwargs=search_kwargs)


def _question_with_catalog_context(
    question: str,
    student_id: str | None,
    cohort_year: int | str | None,
    catalog_year: int | None,
) -> str:
    selected_year = select_catalog_year(
        student_id=student_id,
        cohort_year=cohort_year,
        catalog_year=catalog_year,
    )
    if selected_year is None:
        return question

    normalized_cohort = normalize_cohort_year(cohort_year)
    cohort_text = f"선택 학번: {str(normalized_cohort)[2:]}학번\n" if normalized_cohort else ""
    student_text = f"전체 학번: {student_id}\n" if student_id else ""
    return (
        f"{cohort_text}"
        f"{student_text}"
        f"적용 요람: {selected_year}학년도 요람\n"
        f"질문: {question}"
    )


def build_rag_chain(
    k: int = 4,
    model=None,
    student_id: str | None = None,
    cohort_year: int | str | None = None,
    catalog_year: int | None = None,
):
    """Build Retriever -> prompt -> model -> parser as an LCEL chain."""

    retriever = build_retriever(
        k=k,
        student_id=student_id,
        cohort_year=cohort_year,
        catalog_year=catalog_year,
    )
    prompt = build_policy_answer_prompt()
    model = model or get_chat_model()

    return (
        RunnableParallel(
            {
                "context": retriever | format_docs,
                "question": RunnableLambda(
                    lambda question: _question_with_catalog_context(
                        question,
                        student_id=student_id,
                        cohort_year=cohort_year,
                        catalog_year=catalog_year,
                    )
                ),
            }
        )
        | prompt
        | model
        | StrOutputParser()
    )


def invoke_rag(
    question: str,
    k: int = 4,
    student_id: str | None = None,
    cohort_year: int | str | None = None,
    catalog_year: int | None = None,
) -> str:
    """Convenience wrapper used by scripts and tools."""

    return build_rag_chain(
        k=k,
        student_id=student_id,
        cohort_year=cohort_year,
        catalog_year=catalog_year,
    ).invoke(question)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question against the RAG chain.")
    parser.add_argument("question", nargs="?", default="졸업요건에서 전공 학점 기준을 알려줘.")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--cohort-year", default=None, help="Cohort year such as 25 or 2025. This selects the 2025 catalog.")
    parser.add_argument("--student-id", default=None, help="Optional full student ID for backward compatibility.")
    parser.add_argument("--catalog-year", type=int, default=None, help="Explicit catalog year override.")
    args = parser.parse_args()
    try:
        print(
            invoke_rag(
                args.question,
                k=args.k,
                student_id=args.student_id,
                cohort_year=args.cohort_year,
                catalog_year=args.catalog_year,
            )
        )
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
