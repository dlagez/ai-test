import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.openai import OpenAIEmbedding
from openai import OpenAI


@dataclass(frozen=True)
class RuntimeConfig:
    api_key: str
    api_base: str
    llm_model: str
    embed_model: str
    docs_dir: Path
    persist_dir: Path
    query: str


def load_runtime_config() -> RuntimeConfig:
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY")
    api_base = os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY is required. Set it in your .env file.")
    if not api_base:
        raise EnvironmentError(
            "OPENAI_BASE_URL (or OPENAI_API_BASE) is required for OpenAI-compatible APIs."
        )

    return RuntimeConfig(
        api_key=api_key,
        api_base=api_base,
        llm_model=os.getenv("LLM_MODEL", "qwen-plus"),
        embed_model=os.getenv("EMBED_MODEL", "text-embedding-v3"),
        docs_dir=Path(os.getenv("RAG_DOCS_DIR", "data")),
        persist_dir=Path(os.getenv("RAG_PERSIST_DIR", "storage")),
        query=os.getenv("RAG_QUERY", "What are the high-risk clauses in this contract?"),
    )


def discover_input_files(docs_dir: Path) -> list[Path]:
    if not docs_dir.exists():
        return []

    # Ignore placeholder files used only for keeping empty folders in git.
    return [
        path
        for path in docs_dir.rglob("*")
        if path.is_file() and path.name != ".gitkeep"
    ]


def build_and_persist_index(
    docs_dir: Path, persist_dir: Path, embed_model: BaseEmbedding
) -> Optional[VectorStoreIndex]:
    input_files = discover_input_files(docs_dir)
    if not input_files:
        print(f"No files found in {docs_dir}. Skip indexing.")
        return None

    documents = SimpleDirectoryReader(
        input_files=[str(file_path) for file_path in input_files]
    ).load_data()
    if not documents:
        print(f"No readable documents found in {docs_dir}. Skip indexing.")
        return None

    pipeline = IngestionPipeline(
        transformations=[
            SentenceSplitter(chunk_size=300, chunk_overlap=50),
            embed_model,
        ]
    )

    nodes = pipeline.run(documents=documents)
    if not nodes:
        print("No nodes generated from documents. Skip indexing.")
        return None

    index = VectorStoreIndex(nodes)
    index.storage_context.persist(persist_dir=str(persist_dir))
    return index


def get_or_create_index(docs_dir: Path, persist_dir: Path) -> Optional[VectorStoreIndex]:
    has_persisted_index = persist_dir.exists() and any(persist_dir.iterdir())
    if has_persisted_index:
        print(f"Loading existing index from: {persist_dir}")
        print(
            "If you changed EMBED_MODEL, remove the storage folder and rebuild the index."
        )
        storage_context = StorageContext.from_defaults(persist_dir=str(persist_dir))
        return load_index_from_storage(storage_context)

    print(f"No persisted index found. Building a new index at: {persist_dir}")
    return build_and_persist_index(docs_dir, persist_dir, Settings.embed_model)


def configure_openai_compatible_client(config: RuntimeConfig) -> OpenAI:
    client = OpenAI(api_key=config.api_key, base_url=config.api_base)

    # OpenAIEmbedding validates `model` against OpenAI enums.
    # Use a valid fallback enum value, and pass provider-specific model via `model_name`.
    Settings.embed_model = OpenAIEmbedding(
        model="text-embedding-3-small",
        model_name=config.embed_model,
        api_key=config.api_key,
        api_base=config.api_base,
    )
    return client


def answer_directly(client: OpenAI, llm_model: str, query: str) -> str:
    response = client.chat.completions.create(
        model=llm_model,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant. Answer clearly and concisely.",
            },
            {"role": "user", "content": query},
        ],
    )
    return response.choices[0].message.content or ""


def answer_with_rag(
    client: OpenAI,
    llm_model: str,
    index: VectorStoreIndex,
    query: str,
    similarity_top_k: int = 5,
) -> str:
    retriever = index.as_retriever(similarity_top_k=similarity_top_k)
    nodes = retriever.retrieve(query)

    if not nodes:
        print("Retriever returned no context. Falling back to direct answer.")
        return answer_directly(client, llm_model, query)

    context = "\n\n".join(node.node.get_content() for node in nodes)
    prompt = (
        "Use only the provided context to answer the question. "
        "If the context is insufficient, say what is missing.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}"
    )

    response = client.chat.completions.create(
        model=llm_model,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": "You are a retrieval-augmented assistant.",
            },
            {"role": "user", "content": prompt},
        ],
    )
    return response.choices[0].message.content or ""


def print_answer_block(mode: str, answer: str) -> None:
    print(f"\n{'=' * 24} MODEL ANSWER [{mode}] START {'=' * 24}")
    print(answer.strip() if answer else "[empty response]")
    print(f"{'=' * 25} MODEL ANSWER [{mode}] END {'=' * 25}\n")


def main() -> None:
    config = load_runtime_config()
    client = configure_openai_compatible_client(config)

    print(f"LLM model: {config.llm_model}")
    print(f"Embedding model: {config.embed_model}")
    print(f"Base URL: {config.api_base}")

    index = get_or_create_index(config.docs_dir, config.persist_dir)
    if index is None:
        print("No index available. Answering directly with LLM (no RAG).")
        answer = answer_directly(client, config.llm_model, config.query)
        print_answer_block("DIRECT", answer)
        return

    answer = answer_with_rag(
        client, config.llm_model, index, config.query, similarity_top_k=5
    )
    print_answer_block("RAG", answer)


if __name__ == "__main__":
    main()

# Usage: python src/LlamaIndex/demo.py
