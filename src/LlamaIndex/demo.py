import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import requests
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
    embed_api_base: str
    embed_api_key: str
    use_local_embedding: bool
    docs_dir: Path
    persist_dir: Path
    query_file: Path
    query: str


def print_step_time(step: str, start_time: float) -> None:
    elapsed = time.perf_counter() - start_time
    print(f"[TIME] {step:<36} {elapsed:.3f}s")


def print_usage(stage: str, response: object) -> None:
    usage = getattr(response, "usage", None)
    if usage is None:
        print(f"[USAGE] {stage:<36} usage unavailable")
        return

    prompt_tokens = getattr(usage, "prompt_tokens", None)
    completion_tokens = getattr(usage, "completion_tokens", None)
    total_tokens = getattr(usage, "total_tokens", None)
    print(
        f"[USAGE] {stage:<36} "
        f"prompt_tokens={prompt_tokens}, "
        f"completion_tokens={completion_tokens}, "
        f"total_tokens={total_tokens}"
    )


def load_query_text(query_file: Path, fallback_query: str) -> str:
    if query_file.exists():
        text = query_file.read_text(encoding="utf-8").strip()
        if text:
            return text
        print(f"Prompt file is empty: {query_file}. Falling back to RAG_QUERY.")
    else:
        print(f"Prompt file not found: {query_file}. Falling back to RAG_QUERY.")
    return fallback_query


def resolve_local_embedding_model(
    embed_api_base: str, configured_model: str, timeout: float = 10.0
) -> str:
    models_url = f"{embed_api_base.rstrip('/')}/models"
    try:
        response = requests.get(models_url, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:
        print(
            f"Warning: failed to query local embedding models from {models_url}: {exc}. "
            "Use LOCAL_EMBEDDING_MODEL as-is."
        )
        return configured_model

    data = payload.get("data", []) if isinstance(payload, dict) else []
    if not isinstance(data, list):
        print(
            f"Warning: unexpected /models response from {models_url}. "
            "Use LOCAL_EMBEDDING_MODEL as-is."
        )
        return configured_model

    model_ids: list[str] = []
    root_to_id: dict[str, str] = {}
    for item in data:
        if not isinstance(item, dict):
            continue
        model_id = item.get("id")
        root = item.get("root")
        if isinstance(model_id, str) and model_id:
            model_ids.append(model_id)
            if isinstance(root, str) and root:
                root_to_id[root] = model_id

    if configured_model in model_ids:
        return configured_model

    if configured_model in root_to_id:
        resolved = root_to_id[configured_model]
        print(
            "Resolved LOCAL_EMBEDDING_MODEL from root path "
            f"'{configured_model}' to model id '{resolved}'."
        )
        return resolved

    available = ", ".join(model_ids) if model_ids else "(none)"
    raise EnvironmentError(
        f"LOCAL_EMBEDDING_MODEL '{configured_model}' not found at {models_url}. "
        f"Available model ids: {available}"
    )


def load_runtime_config() -> RuntimeConfig:
    load_dotenv()
    project_root = Path(__file__).resolve().parents[2]

    api_key = os.getenv("OPENAI_API_KEY")
    api_base = os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY is required. Set it in your .env file.")
    if not api_base:
        raise EnvironmentError(
            "OPENAI_BASE_URL (or OPENAI_API_BASE) is required for OpenAI-compatible APIs."
        )

    local_embed_base = os.getenv("LOCAL_EMBEDDING_BASE_URL", "").strip()
    local_embed_model = os.getenv("LOCAL_EMBEDDING_MODEL", "").strip()
    local_embed_key = os.getenv("LOCAL_EMBEDDING_API_KEY", "").strip()

    if bool(local_embed_base) != bool(local_embed_model):
        raise EnvironmentError(
            "LOCAL_EMBEDDING_BASE_URL and LOCAL_EMBEDDING_MODEL must be set together."
        )

    if local_embed_base and local_embed_model:
        embed_model = resolve_local_embedding_model(
            embed_api_base=local_embed_base, configured_model=local_embed_model
        )
        embed_api_base = local_embed_base
        # Many OpenAI-compatible local servers accept any non-empty key.
        embed_api_key = local_embed_key or api_key or "EMPTY"
        use_local_embedding = True
    else:
        embed_model = os.getenv("EMBED_MODEL", "text-embedding-v3")
        embed_api_base = api_base
        embed_api_key = api_key
        use_local_embedding = False

    query_file = Path(os.getenv("RAG_QUERY_FILE", "prompts/rag_query.txt"))
    if not query_file.is_absolute():
        query_file = project_root / query_file

    fallback_query = os.getenv("RAG_QUERY", "What are the high-risk clauses in this contract?")
    query = load_query_text(query_file=query_file, fallback_query=fallback_query)

    return RuntimeConfig(
        api_key=api_key,
        api_base=api_base,
        llm_model=os.getenv("LLM_MODEL", "qwen-plus"),
        embed_model=embed_model,
        embed_api_base=embed_api_base,
        embed_api_key=embed_api_key,
        use_local_embedding=use_local_embedding,
        docs_dir=Path(os.getenv("RAG_DOCS_DIR", "data")),
        persist_dir=Path(os.getenv("RAG_PERSIST_DIR", "storage")),
        query_file=query_file,
        query=query,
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
    step_start = time.perf_counter()
    input_files = discover_input_files(docs_dir)
    print_step_time("discover_input_files", step_start)
    if not input_files:
        print(f"No files found in {docs_dir}. Skip indexing.")
        return None

    step_start = time.perf_counter()
    documents = SimpleDirectoryReader(
        input_files=[str(file_path) for file_path in input_files]
    ).load_data()
    print_step_time("load_documents", step_start)
    if not documents:
        print(f"No readable documents found in {docs_dir}. Skip indexing.")
        return None

    step_start = time.perf_counter()
    pipeline = IngestionPipeline(
        transformations=[
            SentenceSplitter(chunk_size=300, chunk_overlap=50),
            embed_model,
        ]
    )
    nodes = pipeline.run(documents=documents)
    print_step_time("ingestion_pipeline_run", step_start)
    if not nodes:
        print("No nodes generated from documents. Skip indexing.")
        return None

    step_start = time.perf_counter()
    index = VectorStoreIndex(nodes)
    print_step_time("build_vector_index", step_start)

    step_start = time.perf_counter()
    index.storage_context.persist(persist_dir=str(persist_dir))
    print_step_time("persist_index", step_start)
    return index


def get_or_create_index(docs_dir: Path, persist_dir: Path) -> Optional[VectorStoreIndex]:
    total_start = time.perf_counter()
    has_persisted_index = persist_dir.exists() and any(persist_dir.iterdir())
    if has_persisted_index:
        print(f"Loading existing index from: {persist_dir}")
        print(
            "If you changed EMBED_MODEL, remove the storage folder and rebuild the index."
        )
        step_start = time.perf_counter()
        storage_context = StorageContext.from_defaults(persist_dir=str(persist_dir))
        index = load_index_from_storage(storage_context)
        print_step_time("load_index_from_storage", step_start)
        print_step_time("index_stage_total", total_start)
        return index

    print(f"No persisted index found. Building a new index at: {persist_dir}")
    index = build_and_persist_index(docs_dir, persist_dir, Settings.embed_model)
    print_step_time("index_stage_total", total_start)
    return index


def configure_openai_compatible_client(config: RuntimeConfig) -> OpenAI:
    step_start = time.perf_counter()
    client = OpenAI(api_key=config.api_key, base_url=config.api_base)

    # OpenAIEmbedding validates `model` against OpenAI enums.
    # Use a valid fallback enum value, and pass provider-specific model via `model_name`.
    Settings.embed_model = OpenAIEmbedding(
        model="text-embedding-3-small",
        model_name=config.embed_model,
        api_key=config.embed_api_key,
        api_base=config.embed_api_base,
    )
    print_step_time("configure_clients_and_embedding", step_start)
    return client


def answer_directly(client: OpenAI, llm_model: str, query: str) -> str:
    system_prompt = "You are a helpful assistant. Answer clearly and concisely."
    print(
        "[RAG] direct_input_chars="
        f"{len(system_prompt) + len(query)} (system={len(system_prompt)}, query={len(query)})"
    )

    step_start = time.perf_counter()
    response = client.chat.completions.create(
        model=llm_model,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {"role": "user", "content": query},
        ],
    )
    print_step_time("llm_direct_completion", step_start)
    print_usage("llm_direct_completion", response)
    return response.choices[0].message.content or ""


def answer_with_rag(
    client: OpenAI,
    llm_model: str,
    index: VectorStoreIndex,
    query: str,
    similarity_top_k: int = 5,
) -> str:
    total_start = time.perf_counter()

    step_start = time.perf_counter()
    retriever = index.as_retriever(similarity_top_k=similarity_top_k)
    nodes = retriever.retrieve(query)
    print_step_time("rag_retrieve", step_start)
    print(f"[RAG] retrieved_nodes={len(nodes)}")

    if not nodes:
        print("Retriever returned no context. Falling back to direct answer.")
        answer = answer_directly(client, llm_model, query)
        print_step_time("rag_total", total_start)
        return answer

    per_node_chars = [len(node.node.get_content()) for node in nodes]
    for i, (node, chars) in enumerate(zip(nodes, per_node_chars), start=1):
        print(
            f"[RAG] node_{i}: chars={chars}, score={getattr(node, 'score', None)}"
        )

    step_start = time.perf_counter()
    context = "\n\n".join(node.node.get_content() for node in nodes)
    context_chars = len(context)
    print(
        f"[RAG] context_chars={context_chars}, "
        f"context_lines={context.count(chr(10)) + 1 if context else 0}"
    )

    system_prompt = "You are a retrieval-augmented assistant."
    prompt = (
        "Use only the provided context to answer the question. "
        "If the context is insufficient, say what is missing.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}"
    )
    print(
        "[RAG] llm_input_chars="
        f"{len(system_prompt) + len(prompt)} "
        f"(system={len(system_prompt)}, user_prompt={len(prompt)})"
    )
    print_step_time("rag_build_prompt", step_start)

    step_start = time.perf_counter()
    response = client.chat.completions.create(
        model=llm_model,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {"role": "user", "content": prompt},
        ],
    )
    print_step_time("rag_llm_completion", step_start)
    print_usage("rag_llm_completion", response)
    print_step_time("rag_total", total_start)
    return response.choices[0].message.content or ""


def print_answer_block(mode: str, answer: str) -> None:
    print(f"\n{'=' * 24} MODEL ANSWER [{mode}] START {'=' * 24}")
    print(answer.strip() if answer else "[empty response]")
    print(f"{'=' * 25} MODEL ANSWER [{mode}] END {'=' * 25}\n")


def main() -> None:
    main_total_start = time.perf_counter()

    step_start = time.perf_counter()
    config = load_runtime_config()
    print_step_time("load_runtime_config", step_start)

    client = configure_openai_compatible_client(config)

    print(f"LLM model: {config.llm_model}")
    print(f"Embedding model: {config.embed_model}")
    print(f"LLM Base URL: {config.api_base}")
    print(f"Embedding Base URL: {config.embed_api_base}")
    print(f"Use local embedding: {config.use_local_embedding}")
    print(f"Query prompt file: {config.query_file}")

    index = get_or_create_index(config.docs_dir, config.persist_dir)
    if index is None:
        print("No index available. Answering directly with LLM (no RAG).")
        answer = answer_directly(client, config.llm_model, config.query)
        print_answer_block("DIRECT", answer)
        print_step_time("main_total", main_total_start)
        return

    answer = answer_with_rag(
        client, config.llm_model, index, config.query, similarity_top_k=5
    )
    print_answer_block("RAG", answer)
    print_step_time("main_total", main_total_start)


if __name__ == "__main__":
    main()

# Usage: python src/LlamaIndex/demo.py
