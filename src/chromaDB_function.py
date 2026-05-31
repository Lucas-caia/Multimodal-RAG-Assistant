import json
from pathlib import Path

import chromadb
from project_paths import PROCESSED_DIR, STORAGE_DIR
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction


JSONL_PATH = PROCESSED_DIR / "documents_chunks_audited.jsonl"
CHROMA_DIR = STORAGE_DIR
COLLECTION_NAME = "quantitative_biology_chunks"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
ALLOWED_STATUSES = {"keep", "review"}


def carregar_registros(jsonl_path: Path, allowed_statuses: set[str] | None = None) -> list[dict]:
    registros = []

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for linha in f:
            linha = linha.strip()
            if not linha:
                continue

            registro = json.loads(linha)

            if allowed_statuses is not None:
                status = registro.get("status")
                if status not in allowed_statuses:
                    continue

            if "id" not in registro or "text" not in registro:
                continue

            registros.append(registro)

    return registros


def criar_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    embedding_function = SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function
    )
    return collection


def inserir_registros(collection, registros: list[dict], batch_size: int = 100):
    ids = [r["id"] for r in registros]
    docs = [r["text"] for r in registros]
    metas = [
        {
            "doc_id": r["doc_id"],
            "title": r["title"],
            "chunk_index": int(r["chunk_index"]),
            "status": r.get("status", "unknown"),
            "quality_label": r.get("quality_label", "unknown"),
            "quality_score": float(r.get("quality_score", 0)),
        }
        for r in registros
    ]

    for i in range(0, len(registros), batch_size):
        collection.upsert(
            ids=ids[i:i + batch_size],
            documents=docs[i:i + batch_size],
            metadatas=metas[i:i + batch_size]
        )
        print(f"Lote inserido: {i} até {min(i + batch_size, len(registros))}")


def buscar(collection, consulta: str, n_resultados: int = 5):
    resultados = collection.query(
        query_texts=[consulta],
        n_results=n_resultados
    )
    return resultados


if __name__ == "__main__":
    registros = carregar_registros(JSONL_PATH, allowed_statuses=ALLOWED_STATUSES)
    print(f"[INFO] Registros carregados para ingestão: {len(registros)}")

    collection = criar_collection()
    inserir_registros(collection, registros)

    consulta = "mathematical models for disease spread in biological populations"
    resultados = buscar(collection, consulta)

    print("\nResultados:\n")
    for i, result_id in enumerate(resultados["ids"][0]):
        meta = resultados["metadatas"][0][i]
        trecho = resultados["documents"][0][i][:400]

        print(f"ID: {result_id}")
        print(f"Título: {meta['title']}")
        print(f"Chunk: {meta['chunk_index']}")
        print(f"Status: {meta['status']}")
        print(f"Quality label: {meta['quality_label']}")
        print(f"Quality score: {meta['quality_score']}")
        print(f"Trecho: {trecho}...")
        print("-" * 80)
