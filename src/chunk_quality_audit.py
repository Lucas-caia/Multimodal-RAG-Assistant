import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from project_paths import PROCESSED_DIR, REPORTS_DIR


INPUT_JSONL = PROCESSED_DIR / "documents_chunks.jsonl"
OUTPUT_AUDITED_JSONL = PROCESSED_DIR / "documents_chunks_audited.jsonl"
OUTPUT_REPORT_JSON = REPORTS_DIR / "chunk_quality_audit_report.json"

DELETE_INPUT_AFTER_SUCCESS = False


def carregar_registros(jsonl_path: Path) -> list[dict]:
    registros = []

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for numero_linha, linha in enumerate(f, start=1):
            linha = linha.strip()
            if not linha:
                continue

            try:
                registro = json.loads(linha)
            except json.JSONDecodeError as e:
                print(f"[AVISO] JSON inválido na linha {numero_linha}: {e}")
                continue

            if "text" not in registro:
                print(f"[AVISO] Campo 'text' ausente na linha {numero_linha}")
                continue

            registros.append(registro)

    return registros


def salvar_jsonl(registros: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for registro in registros:
            f.write(json.dumps(registro, ensure_ascii=False) + "\n")


def salvar_json(dados: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dados, f, ensure_ascii=False, indent=2)


def normalizar_texto_para_duplicata(texto: str) -> str:
    texto = unicodedata.normalize("NFKC", texto)
    texto = texto.lower()
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


def tokenizar_palavras(texto: str) -> list[str]:
    return re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", texto.lower())


def contar_linhas_curtas(linhas: list[str], max_len: int = 25) -> int:
    return sum(1 for linha in linhas if linha.strip() and len(linha.strip()) <= max_len)


def contar_linhas_numericas(linhas: list[str]) -> int:
    return sum(1 for linha in linhas if re.fullmatch(r"[\d\s\.\,\-\+\(\)%/]+", linha.strip() or ""))


def maior_token_sem_espaco(texto: str) -> int:
    tokens = texto.split()
    if not tokens:
        return 0
    return max(len(token) for token in tokens)


def proporcao_maiusculas(texto: str) -> float:
    letras = [c for c in texto if c.isalpha()]
    if not letras:
        return 0.0
    maiusculas = sum(1 for c in letras if c.isupper())
    return maiusculas / len(letras)


def proporcao_letras(texto: str) -> float:
    if not texto:
        return 0.0
    letras = sum(1 for c in texto if c.isalpha())
    return letras / len(texto)


def proporcao_digitos(texto: str) -> float:
    if not texto:
        return 0.0
    digitos = sum(1 for c in texto if c.isdigit())
    return digitos / len(texto)


def proporcao_simbolos(texto: str) -> float:
    if not texto:
        return 0.0
    simbolos = sum(1 for c in texto if not c.isalnum() and not c.isspace())
    return simbolos / len(texto)


def proporcao_espacos(texto: str) -> float:
    if not texto:
        return 0.0
    espacos = sum(1 for c in texto if c.isspace())
    return espacos / len(texto)


def proporcao_palavras_unicas(palavras: list[str]) -> float:
    if not palavras:
        return 0.0
    return len(set(palavras)) / len(palavras)


def proporcao_repeticao_palavras(palavras: list[str]) -> float:
    if not palavras:
        return 0.0

    contagem = Counter(palavras)
    repetidas = sum(freq for freq in contagem.values() if freq > 1)
    return repetidas / len(palavras)


def extrair_metricas_chunk(texto: str) -> dict:
    texto_norm = unicodedata.normalize("NFKC", texto)
    linhas = [linha.rstrip() for linha in texto_norm.splitlines()]
    linhas_nao_vazias = [linha for linha in linhas if linha.strip()]
    palavras = tokenizar_palavras(texto_norm)

    total_chars = len(texto_norm)
    total_palavras = len(palavras)
    total_linhas = len(linhas_nao_vazias)

    metricas = {
        "char_count": total_chars,
        "word_count": total_palavras,
        "line_count": total_linhas,
        "avg_word_length": round(sum(len(p) for p in palavras) / total_palavras, 4) if total_palavras else 0.0,
        "alpha_ratio": round(proporcao_letras(texto_norm), 4),
        "digit_ratio": round(proporcao_digitos(texto_norm), 4),
        "symbol_ratio": round(proporcao_simbolos(texto_norm), 4),
        "whitespace_ratio": round(proporcao_espacos(texto_norm), 4),
        "uppercase_ratio": round(proporcao_maiusculas(texto_norm), 4),
        "unique_word_ratio": round(proporcao_palavras_unicas(palavras), 4),
        "repeated_word_ratio": round(proporcao_repeticao_palavras(palavras), 4),
        "short_line_ratio": round(contar_linhas_curtas(linhas_nao_vazias) / total_linhas, 4) if total_linhas else 0.0,
        "numeric_line_ratio": round(contar_linhas_numericas(linhas_nao_vazias) / total_linhas, 4) if total_linhas else 0.0,
        "longest_token_length": maior_token_sem_espaco(texto_norm),
    }

    return metricas


def gerar_flags_qualidade(metricas: dict) -> list[str]:
    flags = []

    if metricas["char_count"] == 0 or metricas["word_count"] == 0:
        flags.append("empty_text")

    if metricas["word_count"] < 40:
        flags.append("too_short")

    if metricas["char_count"] > 2200:
        flags.append("too_long")

    if metricas["alpha_ratio"] < 0.55:
        flags.append("low_alpha_ratio")

    if metricas["digit_ratio"] > 0.20:
        flags.append("high_digit_ratio")

    if metricas["symbol_ratio"] > 0.18:
        flags.append("high_symbol_ratio")

    if metricas["unique_word_ratio"] < 0.35 and metricas["word_count"] >= 30:
        flags.append("low_unique_word_ratio")

    if metricas["repeated_word_ratio"] > 0.65 and metricas["word_count"] >= 30:
        flags.append("high_repetition")

    if metricas["longest_token_length"] >= 45:
        flags.append("contains_long_token")

    if metricas["short_line_ratio"] > 0.45 and metricas["line_count"] >= 4:
        flags.append("many_short_lines")

    if metricas["numeric_line_ratio"] > 0.30 and metricas["line_count"] >= 4:
        flags.append("many_numeric_lines")

    if metricas["uppercase_ratio"] > 0.85 and metricas["word_count"] >= 10:
        flags.append("mostly_uppercase")

    if (
        metricas["digit_ratio"] > 0.12
        and metricas["symbol_ratio"] > 0.12
        and metricas["short_line_ratio"] > 0.25
    ):
        flags.append("possible_table_or_formula_noise")

    if (
        metricas["alpha_ratio"] < 0.45
        and (
            metricas["longest_token_length"] >= 45
            or metricas["symbol_ratio"] > 0.20
        )
    ):
        flags.append("possible_extraction_corruption")

    return flags


def calcular_quality_score(metricas: dict, flags: list[str]) -> tuple[int, str, str]:
    score = 100
    motivos = []

    penalidades = {
        "empty_text": 100,
        "too_short": 25,
        "too_long": 8,
        "low_alpha_ratio": 18,
        "high_digit_ratio": 12,
        "high_symbol_ratio": 18,
        "low_unique_word_ratio": 12,
        "high_repetition": 14,
        "contains_long_token": 12,
        "many_short_lines": 10,
        "many_numeric_lines": 12,
        "mostly_uppercase": 10,
        "possible_table_or_formula_noise": 18,
        "possible_extraction_corruption": 25,
        "exact_duplicate": 100,
    }

    for flag in flags:
        if flag in penalidades:
            score -= penalidades[flag]
            motivos.append(flag)

    if (
        metricas["word_count"] >= 80
        and metricas["alpha_ratio"] >= 0.70
        and metricas["unique_word_ratio"] >= 0.45
        and metricas["symbol_ratio"] <= 0.10
    ):
        score += 5
        motivos.append("healthy_text_profile")

    score = max(0, min(100, score))

    if score >= 80:
        label = "good"
    elif score >= 50:
        label = "acceptable"
    else:
        label = "suspect"

    explicacao = ", ".join(motivos) if motivos else "no_major_issues"
    return score, label, explicacao


def marcar_duplicatas_exatas(registros: list[dict]) -> None:
    hashes_vistos = {}

    for registro in registros:
        texto = registro.get("text", "")
        texto_norm = normalizar_texto_para_duplicata(texto)
        texto_hash = hashlib.sha1(texto_norm.encode("utf-8")).hexdigest()

        registro["duplicate_hash"] = texto_hash
        registro["is_exact_duplicate"] = False
        registro["duplicate_of"] = None

        if texto_hash in hashes_vistos:
            registro["is_exact_duplicate"] = True
            registro["duplicate_of"] = hashes_vistos[texto_hash]
        else:
            hashes_vistos[texto_hash] = registro.get("id")


def decidir_status(registro: dict) -> str:
    if registro.get("is_exact_duplicate", False):
        return "drop"

    flags = set(registro.get("quality_flags", []))
    score = registro.get("quality_score", 0)

    if "empty_text" in flags:
        return "drop"

    if score < 40:
        return "drop"

    if "possible_extraction_corruption" in flags:
        return "review"

    if score < 70:
        return "review"

    return "keep"


def enriquecer_registros(registros: list[dict]) -> list[dict]:
    enriquecidos = []

    for registro in registros:
        texto = registro.get("text", "")
        metricas = extrair_metricas_chunk(texto)
        flags = gerar_flags_qualidade(metricas)

        registro_enriquecido = dict(registro)
        registro_enriquecido["chunk_metrics"] = metricas
        registro_enriquecido["quality_flags"] = flags
        enriquecidos.append(registro_enriquecido)

    marcar_duplicatas_exatas(enriquecidos)

    for registro in enriquecidos:
        flags = list(registro["quality_flags"])

        if registro.get("is_exact_duplicate", False):
            flags.append("exact_duplicate")

        flags = sorted(set(flags))
        registro["quality_flags"] = flags

        score, label, explicacao = calcular_quality_score(registro["chunk_metrics"], flags)
        registro["quality_score"] = score
        registro["quality_label"] = label
        registro["quality_explanation"] = explicacao
        registro["status"] = decidir_status(registro)

    return enriquecidos


def construir_relatorio(registros: list[dict]) -> dict:
    total_registros = len(registros)
    total_documentos = len({registro.get("doc_id") for registro in registros})

    distribuicao_labels = Counter(registro.get("quality_label", "unknown") for registro in registros)
    distribuicao_status = Counter(registro.get("status", "unknown") for registro in registros)

    contador_flags = Counter()
    for registro in registros:
        for flag in registro.get("quality_flags", []):
            contador_flags[flag] += 1

    duplicatas_exatas = sum(1 for registro in registros if registro.get("is_exact_duplicate", False))

    media_score = round(
        sum(registro.get("quality_score", 0) for registro in registros) / total_registros, 2
    ) if total_registros else 0.0

    media_chars = round(
        sum(registro.get("chunk_metrics", {}).get("char_count", 0) for registro in registros) / total_registros, 2
    ) if total_registros else 0.0

    media_palavras = round(
        sum(registro.get("chunk_metrics", {}).get("word_count", 0) for registro in registros) / total_registros, 2
    ) if total_registros else 0.0

    report = {
        "input_file": str(INPUT_JSONL),
        "audited_output_file": str(OUTPUT_AUDITED_JSONL),
        "total_documents": total_documentos,
        "total_chunks": total_registros,
        "exact_duplicate_chunks": duplicatas_exatas,
        "average_quality_score": media_score,
        "average_char_count": media_chars,
        "average_word_count": media_palavras,
        "quality_label_distribution": dict(distribuicao_labels),
        "status_distribution": dict(distribuicao_status),
        "top_quality_flags": dict(contador_flags.most_common(15)),
        "suggested_ingestion_policy": {
            "recommended_statuses": ["keep", "review"],
            "default_excluded_statuses": ["drop"]
        }
    }

    return report


def maybe_delete_input_file(input_path: Path, audited_path: Path, report_path: Path) -> None:
    if not DELETE_INPUT_AFTER_SUCCESS:
        return

    if not audited_path.exists() or not report_path.exists():
        raise RuntimeError("Arquivos de saída não encontrados; a exclusão do arquivo de entrada foi cancelada.")

    input_path.unlink()
    print(f"[OK] Arquivo original removido: {input_path}")


def main() -> None:
    if not INPUT_JSONL.exists():
        raise FileNotFoundError(f"Arquivo de entrada não encontrado: {INPUT_JSONL}")

    registros = carregar_registros(INPUT_JSONL)
    print(f"[INFO] Registros carregados: {len(registros)}")

    registros_enriquecidos = enriquecer_registros(registros)
    relatorio = construir_relatorio(registros_enriquecidos)

    salvar_jsonl(registros_enriquecidos, OUTPUT_AUDITED_JSONL)
    salvar_json(relatorio, OUTPUT_REPORT_JSON)
    maybe_delete_input_file(INPUT_JSONL, OUTPUT_AUDITED_JSONL, OUTPUT_REPORT_JSON)

    print(f"[OK] JSONL auditado salvo em: {OUTPUT_AUDITED_JSONL}")
    print(f"[OK] Relatório salvo em: {OUTPUT_REPORT_JSON}")
    print(f"[INFO] Total de chunks: {relatorio['total_chunks']}")
    print(f"[INFO] Duplicatas exatas: {relatorio['exact_duplicate_chunks']}")
    print(f"[INFO] Média do quality score: {relatorio['average_quality_score']}")
    print(f"[INFO] Distribuição de status: {relatorio['status_distribution']}")


if __name__ == "__main__":
    main()
