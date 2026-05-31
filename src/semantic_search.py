from __future__ import annotations

from project_paths import STORAGE_DIR

CHROMA_DIR = STORAGE_DIR
COLLECTION_NAME = "quantitative_biology_chunks"
EXCLUDED_TITLE_TERMS = ("exercise prescriptions", "large language model")


def abrir_collection():
    import chromadb

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(name=COLLECTION_NAME)
    return collection


def buscar_chunks(collection, consulta: str, n_resultados: int = 5):
    return collection.query(
        query_texts=[consulta],
        n_results=n_resultados,
    )


def buscar_documentos_unicos(
    collection,
    consulta: str,
    n_resultados_finais: int = 5,
    n_busca_inicial: int = 20,
):
    resultados = collection.query(
        query_texts=[consulta],
        n_results=n_busca_inicial,
    )

    ids = resultados.get("ids", [[]])[0]
    documentos = resultados.get("documents", [[]])[0]
    metadatas = resultados.get("metadatas", [[]])[0]
    distances = resultados.get("distances", [[]])[0] if resultados.get("distances") else []

    vistos = set()
    resultados_unicos = []

    for i in range(len(ids)):
        meta = metadatas[i] or {}
        doc_id = meta.get("doc_id") or f"doc_{i}"

        title = str(meta.get("title", "")).lower()
        if any(term in title for term in EXCLUDED_TITLE_TERMS):
            continue

        if doc_id in vistos:
            continue

        vistos.add(doc_id)
        resultados_unicos.append(
            {
                "id": ids[i],
                "doc_id": doc_id,
                "title": meta.get("title", "Documento sem título"),
                "chunk_index": meta.get("chunk_index", "-"),
                "quality_label": meta.get("quality_label", "unknown"),
                "quality_score": meta.get("quality_score", 0),
                "distance": distances[i] if i < len(distances) else None,
                "text": documentos[i] if i < len(documentos) else "",
            }
        )

        if len(resultados_unicos) >= n_resultados_finais:
            break

    return resultados_unicos


# Funções abaixo foram mantidas para desenvolvimento e inspeção local.
# Elas não fazem parte do fluxo principal da entrega parcial, que usa o front web.

def mostrar_resultados_chunks(resultados):
    print("\nResultados por chunk:\n")

    ids = resultados["ids"][0]
    documentos = resultados["documents"][0]
    metadatas = resultados["metadatas"][0]

    for i in range(len(ids)):
        print(f"ID: {ids[i]}")
        print(f"Título: {metadatas[i].get('title')}")
        print(f"Doc ID: {metadatas[i].get('doc_id')}")
        print(f"Chunk: {metadatas[i].get('chunk_index')}")
        print(f"Trecho: {documentos[i][:400]}...")
        print("-" * 80)


def mostrar_resultados_documentos(resultados_unicos):
    print("\nResultados deduplicados por documento:\n")

    for item in resultados_unicos:
        print(f"ID do chunk: {item['id']}")
        print(f"Doc ID: {item['doc_id']}")
        print(f"Título: {item['title']}")
        print(f"Chunk mais relevante: {item['chunk_index']}")
        print(f"Trecho: {item['text'][:400]}...")
        print("-" * 80)


if __name__ == "__main__":
    collection = abrir_collection()
    consulta = "genome Architecture"
    resultados = buscar_chunks(collection, consulta, n_resultados=5)
    mostrar_resultados_chunks(resultados)

    resultados_unicos = buscar_documentos_unicos(
        collection=collection,
        consulta=consulta,
        n_resultados_finais=5,
        n_busca_inicial=20,
    )
    mostrar_resultados_documentos(resultados_unicos)
