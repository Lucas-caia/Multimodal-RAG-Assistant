import json
from pathlib import Path
from statistics import mean
from typing import Any

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from project_paths import PROCESSED_DIR, EVAL_DIR, REPORTS_DIR, STORAGE_DIR


AUDITED_JSONL = PROCESSED_DIR / "documents_chunks_audited.jsonl"
EVAL_QUERIES_JSON = EVAL_DIR / "search_eval_queries.json"
EVAL_TEMPLATE_JSON = EVAL_DIR / "search_eval_queries_template.json"
OUTPUT_REPORT_JSON = REPORTS_DIR / "search_evaluation_report.json"

CHROMA_DIR = Path("storage")
COLLECTION_NAME = "quantitative_biology_chunks"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

DEFAULT_K_VALUES = [3, 5, 10]
DEFAULT_SEARCH_POOL = 25


SAMPLE_TEMPLATE = [
    {
        "query": "Leaf Temperature",
        "level": "document",
        "relevant_doc_ids": ["doc_0016"],
    },
    {
        "query": "Chunker DNA",
        "level": "document",
        "relevant_doc_ids": ["doc_0002"]
    },
    {
        "query": "Deep Learning",
        "level": "document",
        "relevant_doc_ids": ["doc_0018", "doc_0020"]
    }
]


def load_jsonl_records(jsonl_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))

    return records



def save_json(data: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)



def save_template_if_missing() -> None:
    if EVAL_TEMPLATE_JSON.exists():
        return

    EVAL_TEMPLATE_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(EVAL_TEMPLATE_JSON, "w", encoding="utf-8") as f:
        json.dump(SAMPLE_TEMPLATE, f, ensure_ascii=False, indent=2)



def create_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    embedding_function = SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )

    collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function,
    )
    return collection



def search_chunks(collection, query: str, n_results: int = DEFAULT_SEARCH_POOL) -> dict[str, Any]:
    return collection.query(
        query_texts=[query],
        n_results=n_results,
    )



def deduplicate_results_by_document(results: dict[str, Any], limit: int | None = None) -> list[dict[str, Any]]:
    ids = results["ids"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    seen_doc_ids: set[str] = set()
    unique_results: list[dict[str, Any]] = []

    for i in range(len(ids)):
        metadata = metadatas[i]
        doc_id = metadata["doc_id"]

        if doc_id in seen_doc_ids:
            continue

        seen_doc_ids.add(doc_id)
        unique_results.append(
            {
                "id": ids[i],
                "doc_id": doc_id,
                "title": metadata["title"],
                "chunk_index": metadata["chunk_index"],
                "text": documents[i],
            }
        )

        if limit is not None and len(unique_results) >= limit:
            break

    return unique_results



def recall_at_k(results: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0

    retrieved_k = results[:k]
    hits = sum(1 for item in retrieved_k if item in relevant)
    return hits / len(relevant)



def reciprocal_rank(results: list[str], relevant: set[str]) -> float:
    for i, item in enumerate(results, start=1):
        if item in relevant:
            return 1 / i
    return 0.0



def first_relevant_position(results: list[str], relevant: set[str]) -> int | None:
    for i, item in enumerate(results, start=1):
        if item in relevant:
            return i
    return None



def load_query_specs(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if EVAL_QUERIES_JSON.exists():
        with open(EVAL_QUERIES_JSON, "r", encoding="utf-8") as f:
            return json.load(f)

    save_template_if_missing()

    example_doc_ids = sorted({record.get("doc_id") for record in records})[:5]
    raise FileNotFoundError(
        "Arquivo de avaliação não encontrado. "
        f"Crie {EVAL_QUERIES_JSON} usando o template salvo em {EVAL_TEMPLATE_JSON}. "
        f"Exemplo de doc_ids disponíveis: {example_doc_ids}"
    )



def evaluate_query(
    collection,
    query_spec: dict[str, Any],
    k_values: list[int],
    search_pool: int,
) -> dict[str, Any]:
    query = query_spec["query"]
    level = query_spec.get("level", "document").lower()

    if level not in {"document", "chunk"}:
        raise ValueError(f"Nível inválido para a query '{query}': {level}")

    raw_results = search_chunks(collection, query=query, n_results=search_pool)

    if level == "document":
        deduped = deduplicate_results_by_document(raw_results)
        retrieved_ids = [item["doc_id"] for item in deduped]
        relevant = set(query_spec.get("relevant_doc_ids", []))
        top_items = deduped
    else:
        retrieved_ids = raw_results["ids"][0]
        relevant = set(query_spec.get("relevant_chunk_ids", []))
        top_items = [
            {
                "id": raw_results["ids"][0][i],
                "doc_id": raw_results["metadatas"][0][i]["doc_id"],
                "title": raw_results["metadatas"][0][i]["title"],
                "chunk_index": raw_results["metadatas"][0][i]["chunk_index"],
                "text": raw_results["documents"][0][i],
            }
            for i in range(len(raw_results["ids"][0]))
        ]

    per_k = {
        f"recall_at_{k}": round(recall_at_k(retrieved_ids, relevant, k), 4)
        for k in k_values
    }
    rr = round(reciprocal_rank(retrieved_ids, relevant), 4)
    first_pos = first_relevant_position(retrieved_ids, relevant)

    return {
        "query": query,
        "level": level,
        "relevant_ids": sorted(relevant),
        "retrieved_ids": retrieved_ids,
        "first_relevant_position": first_pos,
        "mrr_component": rr,
        "metrics": {
            **per_k,
            "reciprocal_rank": rr,
        },
        "top_results_preview": [
            {
                "id": item.get("id"),
                "doc_id": item.get("doc_id"),
                "title": item.get("title"),
                "chunk_index": item.get("chunk_index"),
                "text_preview": item.get("text", "")[:220],
            }
            for item in top_items[:10]
        ],
    }



def build_report(results: list[dict[str, Any]], k_values: list[int]) -> dict[str, Any]:
    if not results:
        return {
            "queries_evaluated": 0,
            "macro_metrics": {},
            "per_query": [],
        }

    macro_metrics: dict[str, float] = {}
    for k in k_values:
        key = f"recall_at_{k}"
        macro_metrics[key] = round(mean(result["metrics"][key] for result in results), 4)

    macro_metrics["mrr"] = round(mean(result["metrics"]["reciprocal_rank"] for result in results), 4)

    return {
        "collection_name": COLLECTION_NAME,
        "embedding_model": EMBEDDING_MODEL,
        "queries_evaluated": len(results),
        "macro_metrics": macro_metrics,
        "per_query": results,
    }



def main() -> None:
    if not AUDITED_JSONL.exists():
        raise FileNotFoundError(f"Arquivo auditado não encontrado: {AUDITED_JSONL}")

    records = load_jsonl_records(AUDITED_JSONL)
    query_specs = load_query_specs(records)
    collection = create_collection()

    results: list[dict[str, Any]] = []
    for query_spec in query_specs:
        result = evaluate_query(
            collection=collection,
            query_spec=query_spec,
            k_values=DEFAULT_K_VALUES,
            search_pool=DEFAULT_SEARCH_POOL,
        )
        results.append(result)

    report = build_report(results, DEFAULT_K_VALUES)
    save_json(report, OUTPUT_REPORT_JSON)

    print(f"[OK] Relatório salvo em: {OUTPUT_REPORT_JSON}")
    print(f"[INFO] Queries avaliadas: {report['queries_evaluated']}")
    for metric_name, metric_value in report["macro_metrics"].items():
        print(f"[INFO] {metric_name}: {metric_value}")


if __name__ == "__main__":
    main()
