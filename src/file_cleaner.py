import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Optional

from pypdf import PdfReader
from project_paths import RAW_DIR, PROCESSED_DIR


PASTA_ENTRADA = RAW_DIR
PASTA_SAIDA = PROCESSED_DIR
ARQUIVO_JSONL = PASTA_SAIDA / "documents_chunks.jsonl"

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
EXTENSOES_TEXTO_SIMPLES = {".txt", ".md"}


def normalizar_unicode(texto: str) -> str:
    texto = unicodedata.normalize("NFKC", texto)
    texto = texto.replace("\u00a0", " ")
    substituicoes = {
        "–": "-",
        "—": "-",
        "−": "-",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "\r": "\n",
        "\uf0b7": "-",
    }
    for antigo, novo in substituicoes.items():
        texto = texto.replace(antigo, novo)

    texto = "".join(
        ch for ch in texto
        if unicodedata.category(ch)[0] != "C" or ch in "\n\t"
    )
    return texto


def limpar_espacos(texto: str) -> str:
    texto = re.sub(r"[ \t]+", " ", texto)
    texto = re.sub(r"\n{3,}", "\n\n", texto)
    return texto.strip()


def eh_titulo_referencias(linha: str) -> bool:
    linha_limpa = linha.strip().lower()
    padroes = {
        "references",
        "bibliography",
        "works cited",
        "literature cited",
        "referencias",
        "referências",
    }
    return linha_limpa in padroes


def cortar_referencias(texto: str) -> str:
    linhas = texto.splitlines()
    for i, linha in enumerate(linhas):
        if eh_titulo_referencias(linha):
            return "\n".join(linhas[:i]).strip()
    return texto


def contar_repeticoes_bordas(paginas: list[str], n_linhas_borda: int = 2) -> set[str]:
    contador = Counter()

    for pagina in paginas:
        linhas = [l.strip() for l in pagina.splitlines() if l.strip()]
        if not linhas:
            continue

        candidatos = linhas[:n_linhas_borda] + linhas[-n_linhas_borda:]
        for linha in candidatos:
            if len(linha) >= 5:
                contador[linha] += 1

    repetidas = {linha for linha, freq in contador.items() if freq >= 3}
    return repetidas


def remover_cabecalhos_rodapes(paginas: list[str]) -> list[str]:
    repetidas = contar_repeticoes_bordas(paginas)
    paginas_limpas = []

    for pagina in paginas:
        linhas = [l.rstrip() for l in pagina.splitlines()]
        novas_linhas = []

        for linha in linhas:
            linha_strip = linha.strip()
            if linha_strip in repetidas:
                continue
            novas_linhas.append(linha)

        paginas_limpas.append("\n".join(novas_linhas))

    return paginas_limpas


def proporcao_maiusculas(texto: str) -> float:
    letras = [c for c in texto if c.isalpha()]
    if not letras:
        return 0.0
    maiusculas = sum(1 for c in letras if c.isupper())
    return maiusculas / len(letras)


def maior_token_sem_espaco(linha: str) -> int:
    tokens = linha.split()
    if not tokens:
        return 0
    return max(len(tok) for tok in tokens)


def proporcao_acgt(linha: str) -> float:
    letras = [c.upper() for c in linha if c.isalpha()]
    if not letras:
        return 0.0
    validas = sum(1 for c in letras if c in {"A", "C", "G", "T"})
    return validas / len(letras)


def linha_parece_ruido(linha: str) -> bool:
    s = linha.strip()
    if not s:
        return False

    if re.fullmatch(r"\d+", s):
        return True

    if len(s) < 4 and not re.search(r"[A-Za-z]", s):
        return True

    if maior_token_sem_espaco(s) >= 45:
        return True

    if len(s) >= 35 and proporcao_acgt(s) >= 0.85 and " " not in s:
        return True

    if 8 <= len(s) <= 40 and proporcao_maiusculas(s) >= 0.9:
        return True

    letras = sum(1 for c in s if c.isalpha())
    simbolos = sum(1 for c in s if not c.isalnum() and not c.isspace())
    if letras > 0 and simbolos > letras * 1.2 and len(s) < 80:
        return True

    return False


def fundir_linhas_quebradas(linhas: list[str]) -> list[str]:
    resultado = []

    for linha in linhas:
        atual = linha.strip()
        if not atual:
            if resultado and resultado[-1] != "":
                resultado.append("")
            continue

        if not resultado:
            resultado.append(atual)
            continue

        anterior = resultado[-1]

        if anterior == "":
            resultado.append(atual)
            continue

        termina_com_hifen = anterior.endswith("-")
        anterior_parece_continuacao = anterior and anterior[-1] not in ".!?;:"
        atual_comeca_minuscula = atual[:1].islower()

        if termina_com_hifen:
            resultado[-1] = anterior[:-1] + atual
        elif anterior_parece_continuacao and atual_comeca_minuscula:
            resultado[-1] = anterior + " " + atual
        else:
            resultado.append(atual)

    return resultado


def limpar_texto_paginas(paginas: list[str]) -> str:
    paginas = [normalizar_unicode(p) for p in paginas]
    paginas = remover_cabecalhos_rodapes(paginas)

    todas_linhas = []
    for pagina in paginas:
        linhas = pagina.splitlines()
        for linha in linhas:
            linha = linha.strip()
            if not linha:
                todas_linhas.append("")
                continue

            linha = re.sub(r"\s+", " ", linha).strip()

            if linha_parece_ruido(linha):
                continue

            todas_linhas.append(linha)

    linhas_fundidas = fundir_linhas_quebradas(todas_linhas)
    texto = "\n".join(linhas_fundidas)
    texto = cortar_referencias(texto)
    texto = limpar_espacos(texto)

    return texto


def limpar_texto_simples(texto: str) -> str:
    texto = normalizar_unicode(texto)
    texto = cortar_referencias(texto)
    texto = limpar_espacos(texto)
    return texto


def extrair_paginas(pdf_path: Path) -> list[str]:
    reader = PdfReader(str(pdf_path))
    paginas = []

    for pagina in reader.pages:
        try:
            txt = pagina.extract_text()
            if txt and txt.strip():
                paginas.append(txt.strip())
        except Exception as e:
            print(f"Erro ao ler página de {pdf_path.name}: {e}")

    return paginas


def extrair_texto_simples(text_path: Path) -> str:
    return text_path.read_text(encoding="utf-8", errors="ignore")


def obter_titulo(pdf_path: Path, paginas_brutas: list[str]) -> str:
    reader = PdfReader(str(pdf_path))

    try:
        metadata = reader.metadata
        if metadata and metadata.title:
            titulo = str(metadata.title).strip()
            if len(titulo) >= 8:
                return limpar_espacos(normalizar_unicode(titulo))
    except Exception:
        pass

    if paginas_brutas:
        linhas = [linha.strip() for linha in paginas_brutas[0].splitlines() if linha.strip()]
        for linha in linhas[:12]:
            linha_norm = limpar_espacos(normalizar_unicode(linha))
            if "@" in linha_norm:
                continue
            if linha_norm.lower().startswith(("abstract", "keywords")):
                continue
            if 8 <= len(linha_norm) <= 300 and not linha_parece_ruido(linha_norm):
                return linha_norm

    return pdf_path.stem.replace("_", " ").replace("-", " ").strip()


def obter_titulo_texto_simples(text_path: Path, texto: str) -> str:
    linhas = [linha.strip() for linha in texto.splitlines() if linha.strip()]
    for linha in linhas[:12]:
        linha_norm = limpar_espacos(normalizar_unicode(linha))
        if 8 <= len(linha_norm) <= 300:
            return linha_norm
    return text_path.stem.replace("_", " ").replace("-", " ").strip()


def dividir_em_chunks(texto: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    if not texto:
        return []

    chunks = []
    inicio = 0

    while inicio < len(texto):
        fim = inicio + chunk_size

        if fim < len(texto):
            corte = texto.rfind(" ", inicio, fim)
            if corte > inicio + int(chunk_size * 0.6):
                fim = corte

        chunk = texto[inicio:fim].strip()
        if chunk:
            chunks.append(chunk)

        if fim >= len(texto):
            break

        inicio = max(fim - overlap, inicio + 1)

    return chunks


def construir_registros(doc_index: int, titulo: str, chunks: list[str], source_path: Path, source_type: str) -> list[dict]:
    registros = []
    for chunk_index, chunk in enumerate(chunks, start=1):
        registros.append({
            "id": f"doc_{doc_index:04d}_chunk_{chunk_index:03d}",
            "doc_id": f"doc_{doc_index:04d}",
            "title": titulo,
            "chunk_index": chunk_index,
            "text": chunk,
            "source_type": source_type,
            "source_file": source_path.name,
        })
    return registros


def processar_pdf(pdf_path: Path, doc_index: int) -> list[dict]:
    paginas_brutas = extrair_paginas(pdf_path)
    titulo = obter_titulo(pdf_path, paginas_brutas)
    texto_limpo = limpar_texto_paginas(paginas_brutas)
    chunks = dividir_em_chunks(texto_limpo)
    return construir_registros(doc_index, titulo, chunks, pdf_path, "pdf")


def processar_texto_simples(text_path: Path, doc_index: int) -> list[dict]:
    texto_bruto = extrair_texto_simples(text_path)
    titulo = obter_titulo_texto_simples(text_path, texto_bruto)
    texto_limpo = limpar_texto_simples(texto_bruto)
    chunks = dividir_em_chunks(texto_limpo)
    return construir_registros(doc_index, titulo, chunks, text_path, "text")


def converter_arquivos_para_jsonl():
    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)

    arquivos = sorted(
        list(PASTA_ENTRADA.glob("*.pdf")) +
        list(PASTA_ENTRADA.glob("*.txt")) +
        list(PASTA_ENTRADA.glob("*.md"))
    )

    with open(ARQUIVO_JSONL, "w", encoding="utf-8") as out:
        for i, arquivo in enumerate(arquivos, start=1):
            try:
                if arquivo.suffix.lower() == ".pdf":
                    registros = processar_pdf(arquivo, i)
                elif arquivo.suffix.lower() in EXTENSOES_TEXTO_SIMPLES:
                    registros = processar_texto_simples(arquivo, i)
                else:
                    continue

                for registro in registros:
                    out.write(json.dumps(registro, ensure_ascii=False) + "\n")

                print(f"[OK] {arquivo.name} -> {len(registros)} chunks")
            except Exception as e:
                print(f"[ERRO] {arquivo.name}: {e}")


if __name__ == "__main__":
    converter_arquivos_para_jsonl()