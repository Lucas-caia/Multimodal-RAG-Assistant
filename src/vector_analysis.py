import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from project_paths import PROCESSED_DIR, REPORTS_DIR, PLOTS_DIR


INPUT_JSONL = PROCESSED_DIR / "documents_chunks_audited.jsonl"
OUTPUT_JSONL = PROCESSED_DIR / "documents_chunks_vector_analysis.jsonl"
OUTPUT_REPORT_JSON = REPORTS_DIR / "vector_analysis_report.json"
PLOTS_DIR = Path("data/plots")

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
ALLOWED_STATUS = {"keep", "review"}
NEAR_DUPLICATE_THRESHOLD = 0.95
ISOLATION_CONTAMINATION = 0.05
KMEANS_K_RANGE = range(2, 9)
DBSCAN_EPS = 0.18
DBSCAN_MIN_SAMPLES = 4
BATCH_SIZE = 32



def load_jsonl_records(jsonl_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))

    return records



def save_jsonl(records: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for record in records:
            serializable_record = make_json_serializable(record)
            f.write(json.dumps(serializable_record, ensure_ascii=False) + "\n")



def save_json(data: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(make_json_serializable(data), f, ensure_ascii=False, indent=2)



def make_json_serializable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): make_json_serializable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [make_json_serializable(v) for v in value]
    if isinstance(value, tuple):
        return [make_json_serializable(v) for v in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value



def filter_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    filtered = []
    for record in records:
        status = record.get("status", "keep")
        text = record.get("text", "").strip()
        if status in ALLOWED_STATUS and text:
            filtered.append(record)
    return filtered



def generate_embeddings(texts: list[str], model_name: str) -> np.ndarray:
    model = SentenceTransformer(model_name)
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return embeddings



def detect_near_duplicates(records: list[dict[str, Any]], embeddings: np.ndarray) -> list[dict[str, Any]]:
    if len(records) <= 1:
        return []

    neighbors = NearestNeighbors(metric="cosine", n_neighbors=min(6, len(records)))
    neighbors.fit(embeddings)
    distances, indices = neighbors.kneighbors(embeddings)

    pairs: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()

    for row_idx, record in enumerate(records):
        base_id = record["id"]
        best_similarity = -1.0
        best_partner_id: str | None = None

        for dist, idx in zip(distances[row_idx][1:], indices[row_idx][1:]):
            sim = 1 - float(dist)
            partner_id = records[idx]["id"]

            if sim > best_similarity:
                best_similarity = sim
                best_partner_id = partner_id

            if sim >= NEAR_DUPLICATE_THRESHOLD:
                pair = tuple(sorted((base_id, partner_id)))
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    pairs.append(
                        {
                            "id_a": pair[0],
                            "id_b": pair[1],
                            "similarity": round(sim, 4),
                        }
                    )

        record["nearest_neighbor_id"] = best_partner_id
        record["nearest_neighbor_similarity"] = round(best_similarity, 4) if best_similarity >= 0 else None
        record["is_near_duplicate"] = bool(best_similarity >= NEAR_DUPLICATE_THRESHOLD)

    return sorted(pairs, key=lambda item: item["similarity"], reverse=True)



def detect_anomalies(records: list[dict[str, Any]], embeddings: np.ndarray) -> dict[str, Any]:
    if len(records) < 10:
        for record in records:
            record["is_anomaly"] = False
            record["anomaly_score"] = None
            record["anomaly_label"] = "not_evaluated"
        return {"anomaly_count": 0, "anomaly_rate": 0.0}

    iso = IsolationForest(
        contamination=ISOLATION_CONTAMINATION,
        random_state=42,
    )
    pred = iso.fit_predict(embeddings)
    scores = iso.decision_function(embeddings)

    anomaly_count = 0
    for record, pred_label, score in zip(records, pred, scores):
        is_anomaly = bool(pred_label == -1)
        if is_anomaly:
            anomaly_count += 1

        record["is_anomaly"] = is_anomaly
        record["anomaly_score"] = round(float(score), 6)
        record["anomaly_label"] = "anomaly" if is_anomaly else "normal"

    return {
        "anomaly_count": anomaly_count,
        "anomaly_rate": round(anomaly_count / len(records), 4),
    }



def choose_best_k(embeddings: np.ndarray) -> int | None:
    n_samples = len(embeddings)
    if n_samples < 3:
        return None

    best_k: int | None = None
    best_score = -1.0

    upper_k = min(max(KMEANS_K_RANGE), n_samples - 1)
    for k in range(min(KMEANS_K_RANGE), upper_k + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(embeddings)

        if len(set(labels)) < 2:
            continue

        score = silhouette_score(embeddings, labels, metric="euclidean")
        if score > best_score:
            best_score = score
            best_k = k

    return best_k



def run_kmeans(records: list[dict[str, Any]], embeddings: np.ndarray) -> dict[str, Any]:
    best_k = choose_best_k(embeddings)
    if best_k is None:
        for record in records:
            record["kmeans_cluster"] = None
        return {"best_k": None, "silhouette": None, "cluster_sizes": {}}

    model = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    labels = model.fit_predict(embeddings)

    sil = silhouette_score(embeddings, labels, metric="euclidean") if best_k > 1 else None

    counts = Counter(int(label) for label in labels)
    for record, label in zip(records, labels):
        record["kmeans_cluster"] = int(label)

    return {
        "best_k": int(best_k),
        "silhouette": round(float(sil), 4) if sil is not None else None,
        "cluster_sizes": dict(sorted(counts.items())),
    }



def run_dbscan(records: list[dict[str, Any]], embeddings: np.ndarray) -> dict[str, Any]:
    model = DBSCAN(
        eps=DBSCAN_EPS,
        min_samples=DBSCAN_MIN_SAMPLES,
        metric="cosine",
    )
    labels = model.fit_predict(embeddings)

    counts = Counter(int(label) for label in labels)
    for record, label in zip(records, labels):
        record["dbscan_cluster"] = int(label)

    non_noise_clusters = [label for label in counts if label != -1]
    return {
        "cluster_count_without_noise": len(non_noise_clusters),
        "noise_points": counts.get(-1, 0),
        "cluster_sizes": dict(sorted(counts.items())),
    }



def add_pca_coordinates(records: list[dict[str, Any]], embeddings: np.ndarray) -> np.ndarray:
    if len(records) < 2:
        coords = np.zeros((len(records), 2), dtype=float)
    else:
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(embeddings)

    for record, coord in zip(records, coords):
        record["pca_x"] = round(float(coord[0]), 6)
        record["pca_y"] = round(float(coord[1]), 6)

    return coords



def save_cluster_plot(coords: np.ndarray, labels: np.ndarray, output_path: Path, title: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 7))
    plt.scatter(coords[:, 0], coords[:, 1], c=labels, s=14)
    plt.title(title)
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()



def save_anomaly_plot(coords: np.ndarray, anomaly_flags: np.ndarray, output_path: Path, title: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 7))

    normal = ~anomaly_flags
    anomalous = anomaly_flags

    plt.scatter(coords[normal, 0], coords[normal, 1], s=14)
    if anomalous.any():
        plt.scatter(coords[anomalous, 0], coords[anomalous, 1], s=26, marker="x")

    plt.title(title)
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()



def build_report(
    input_records: list[dict[str, Any]],
    analyzed_records: list[dict[str, Any]],
    near_duplicate_pairs: list[dict[str, Any]],
    anomaly_summary: dict[str, Any],
    kmeans_summary: dict[str, Any],
    dbscan_summary: dict[str, Any],
) -> dict[str, Any]:
    anomaly_examples = [
        {
            "id": record["id"],
            "doc_id": record["doc_id"],
            "title": record["title"],
            "chunk_index": record["chunk_index"],
            "text_preview": record["text"][:220],
        }
        for record in analyzed_records
        if record.get("is_anomaly")
    ][:10]

    near_duplicate_examples = near_duplicate_pairs[:10]

    return {
        "input_file": str(INPUT_JSONL),
        "output_file": str(OUTPUT_JSONL),
        "embedding_model": EMBEDDING_MODEL,
        "records_in_input": len(input_records),
        "records_analyzed": len(analyzed_records),
        "status_filter": sorted(ALLOWED_STATUS),
        "near_duplicate_threshold": NEAR_DUPLICATE_THRESHOLD,
        "near_duplicate_pair_count": len(near_duplicate_pairs),
        "near_duplicate_examples": near_duplicate_examples,
        "anomaly_detection": anomaly_summary,
        "anomaly_examples": anomaly_examples,
        "kmeans": kmeans_summary,
        "dbscan": dbscan_summary,
        "plots": {
            "kmeans_pca": str(PLOTS_DIR / "pca_kmeans_clusters.png"),
            "anomalies_pca": str(PLOTS_DIR / "pca_anomalies.png"),
        },
    }



def main() -> None:
    if not INPUT_JSONL.exists():
        raise FileNotFoundError(f"Arquivo auditado não encontrado: {INPUT_JSONL}")

    input_records = load_jsonl_records(INPUT_JSONL)
    analyzed_records = filter_records(input_records)
    if not analyzed_records:
        raise ValueError("Nenhum chunk disponível para análise após filtrar os status permitidos.")

    texts = [record["text"] for record in analyzed_records]
    embeddings = generate_embeddings(texts, EMBEDDING_MODEL)

    near_duplicate_pairs = detect_near_duplicates(analyzed_records, embeddings)
    anomaly_summary = detect_anomalies(analyzed_records, embeddings)
    kmeans_summary = run_kmeans(analyzed_records, embeddings)
    dbscan_summary = run_dbscan(analyzed_records, embeddings)
    coords = add_pca_coordinates(analyzed_records, embeddings)

    save_cluster_plot(
        coords,
        np.array([record.get("kmeans_cluster", -1) if record.get("kmeans_cluster") is not None else -1 for record in analyzed_records]),
        PLOTS_DIR / "pca_kmeans_clusters.png",
        "Clusters de chunks em PCA (KMeans)",
    )
    save_anomaly_plot(
        coords,
        np.array([bool(record.get("is_anomaly")) for record in analyzed_records]),
        PLOTS_DIR / "pca_anomalies.png",
        "Anomalias de chunks em PCA (Isolation Forest)",
    )

    report = build_report(
        input_records=input_records,
        analyzed_records=analyzed_records,
        near_duplicate_pairs=near_duplicate_pairs,
        anomaly_summary=anomaly_summary,
        kmeans_summary=kmeans_summary,
        dbscan_summary=dbscan_summary,
    )

    save_jsonl(analyzed_records, OUTPUT_JSONL)
    save_json(report, OUTPUT_REPORT_JSON)

    print(f"[OK] Análise vetorial salva em: {OUTPUT_JSONL}")
    print(f"[OK] Relatório salvo em: {OUTPUT_REPORT_JSON}")
    print(f"[INFO] Chunks analisados: {report['records_analyzed']}")
    print(f"[INFO] Near-duplicatas: {report['near_duplicate_pair_count']}")
    print(f"[INFO] Anomalias: {report['anomaly_detection']['anomaly_count']}")
    print(f"[INFO] Melhor K no KMeans: {report['kmeans']['best_k']}")


if __name__ == "__main__":
    main()
