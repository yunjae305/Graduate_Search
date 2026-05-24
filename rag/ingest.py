"""Load real school documents and build a persistent Chroma index."""

from __future__ import annotations

import argparse
import os
import re
import shutil
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import CSVLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_PERSIST_DIR = PROJECT_ROOT / "data" / "vectorstore"
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv"}
MIN_REQUIRED_CHUNKS = 100
CHROMA_ADD_BATCH_SIZE = 96
CATALOG_YEAR_PATTERN = re.compile(r"(20\d{2})")


def get_persist_dir() -> Path:
    load_dotenv()
    return Path(os.getenv("CHROMA_PERSIST_DIR", str(DEFAULT_PERSIST_DIR)))


def get_collection_name() -> str:
    load_dotenv()
    return os.getenv("RAG_COLLECTION_NAME", "graduation_policy")


def get_embeddings() -> OpenAIEmbeddings:
    load_dotenv()
    return OpenAIEmbeddings(
        model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    )


def discover_source_files(raw_dir: Path = RAW_DIR) -> list[Path]:
    """Return supported source files from the raw data directory."""

    if not raw_dir.exists():
        return []
    return sorted(
        path
        for path in raw_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def extract_catalog_year(path: Path) -> int | None:
    """Extract a catalog year such as 2025 from a school catalog filename."""

    match = CATALOG_YEAR_PATTERN.search(path.name)
    if not match:
        return None
    return int(match.group(1))


def get_available_catalog_years(raw_dir: Path = RAW_DIR) -> list[int]:
    """Return catalog years available in data/raw filenames."""

    years = {
        year
        for path in discover_source_files(raw_dir)
        if (year := extract_catalog_year(path)) is not None
    }
    return sorted(years)


def derive_admission_year(student_id: str | None) -> int | None:
    """Infer admission year from the first four digits in a student ID."""

    if not student_id:
        return None
    digits = re.sub(r"\D", "", student_id)
    if len(digits) < 4:
        return None
    year = int(digits[:4])
    if 2000 <= year <= 2099:
        return year
    return None


def normalize_cohort_year(cohort_year: int | str | None) -> int | None:
    """Normalize cohort input like 25 or '25학번' to a full year like 2025."""

    if cohort_year is None:
        return None
    digits = re.sub(r"\D", "", str(cohort_year))
    if not digits:
        return None
    year = int(digits)
    if 0 <= year <= 99:
        return 2000 + year
    if 2000 <= year <= 2099:
        return year
    return None


def select_catalog_year(
    student_id: str | None = None,
    cohort_year: int | str | None = None,
    catalog_year: int | None = None,
) -> int | None:
    """Select the catalog year to use for RAG filtering.

    The UI path uses cohort_year, e.g. 25 -> 2025. student_id remains supported
    for CLI/backward compatibility, but the app should prefer cohort selection.
    """

    if catalog_year is not None:
        return catalog_year

    normalized_cohort = normalize_cohort_year(cohort_year)
    if normalized_cohort is not None:
        return normalized_cohort

    admission_year = derive_admission_year(student_id)
    if admission_year is None:
        return None
    return admission_year


def load_documents(raw_dir: Path = RAW_DIR) -> list[Document]:
    """Load PDFs, text files, markdown files, and CSV files."""

    docs: list[Document] = []
    for path in discover_source_files(raw_dir):
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            loader = PyPDFLoader(str(path))
        elif suffix == ".csv":
            loader = CSVLoader(str(path), encoding="utf-8")
        else:
            loader = TextLoader(str(path), encoding="utf-8")

        loaded = loader.load()
        catalog_year = extract_catalog_year(path)
        for doc in loaded:
            doc.metadata["source"] = str(path.relative_to(PROJECT_ROOT))
            doc.metadata["catalog_year"] = catalog_year
            doc.metadata["catalog_name"] = path.stem
        docs.extend(loaded)
    return docs


def split_documents(documents: list[Document]) -> list[Document]:
    """Split documents into chunks for retrieval.

    chunk_size=900 keeps Korean policy paragraphs and table rows together often
    enough for answer grounding. chunk_overlap=120 preserves cross-reference
    text around graduation requirements without creating excessive duplicates.
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=120,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def has_existing_index(persist_dir: Path | None = None) -> bool:
    persist_dir = persist_dir or get_persist_dir()
    return persist_dir.exists() and any(persist_dir.iterdir())


def build_or_load_vectorstore(rebuild: bool = False) -> Chroma:
    """Build the Chroma index or load an existing one.

    This script is idempotent: without --rebuild, an existing persistent index is
    reused instead of embedding the same source documents again.
    """

    persist_dir = get_persist_dir()
    collection_name = get_collection_name()
    embeddings = get_embeddings()

    if has_existing_index(persist_dir) and not rebuild:
        return Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=str(persist_dir),
        )

    if rebuild and persist_dir.exists():
        shutil.rmtree(persist_dir)

    documents = load_documents()
    if not documents:
        raise FileNotFoundError(
            f"No source documents found in {RAW_DIR}. "
            f"Add files with extensions: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    chunks = split_documents(documents)
    persist_dir.mkdir(parents=True, exist_ok=True)
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )

    # Add chunks in small batches. Sending all chunks at once can exceed the
    # OpenAI embeddings per-request token limit on large school catalog PDFs.
    for start in range(0, len(chunks), CHROMA_ADD_BATCH_SIZE):
        batch = chunks[start : start + CHROMA_ADD_BATCH_SIZE]
        ids = [f"chunk-{index}" for index in range(start, start + len(batch))]
        vectorstore.add_documents(batch, ids=ids)
        print(f"Indexed {start + len(batch)} / {len(chunks)} chunks")

    return vectorstore


def count_indexed_chunks(vectorstore: Chroma | None = None) -> int:
    vectorstore = vectorstore or build_or_load_vectorstore(rebuild=False)
    return vectorstore._collection.count()


def ensure_minimum_chunks(chunk_count: int, min_chunks: int = MIN_REQUIRED_CHUNKS) -> None:
    """Raise an error when the indexed corpus is too small for the assignment."""

    if chunk_count < min_chunks:
        raise ValueError(
            f"Indexed chunks: {chunk_count}. "
            f"The assignment requires at least {min_chunks} chunks. "
            "Add more real school documents to data/raw or rebuild the index."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or inspect the Chroma RAG index.")
    parser.add_argument("--rebuild", action="store_true", help="Delete and rebuild the index.")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only print whether an index exists and how many chunks it contains.",
    )
    parser.add_argument(
        "--min-chunks",
        type=int,
        default=None,
        help="Fail if the indexed chunk count is below this value. Use 100 for final checks.",
    )
    args = parser.parse_args()

    if args.check_only:
        if not has_existing_index():
            message = "No Chroma index found. Run: python -m rag.ingest --rebuild"
            if args.min_chunks is not None:
                raise SystemExit(message)
            print(message)
            return
        vectorstore = build_or_load_vectorstore(rebuild=False)
        chunk_count = count_indexed_chunks(vectorstore)
        print(f"Indexed chunks: {chunk_count}")
        if args.min_chunks is not None:
            try:
                ensure_minimum_chunks(chunk_count, args.min_chunks)
            except ValueError as exc:
                raise SystemExit(str(exc)) from exc
        return

    vectorstore = build_or_load_vectorstore(rebuild=args.rebuild)
    chunk_count = count_indexed_chunks(vectorstore)
    print(f"Chroma index ready: {get_persist_dir()}")
    print(f"Indexed chunks: {chunk_count}")
    if args.min_chunks is not None:
        try:
            ensure_minimum_chunks(chunk_count, args.min_chunks)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    elif chunk_count < MIN_REQUIRED_CHUNKS:
        print(
            f"Warning: final submission requires at least {MIN_REQUIRED_CHUNKS} indexed chunks."
        )


if __name__ == "__main__":
    main()
