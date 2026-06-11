# BioQuant AI Assistant

Assistente de IA para **Quantitative Biology** com FastAPI, RAG com ChromaDB, Gemini e fallback local via **LM Studio**.

## Recursos principais

- Chat textual com histórico de conversa.
- Entrada multimodal: texto, imagem e áudio.
- RAG com documentos em `data/raw` indexados no ChromaDB.
- Gemini como provedor principal.
- LM Studio como fallback local quando o Gemini falhar.
- Geração de imagem e áudio via Gemini.
- Avaliação automática em `POST /api/evaluate`.
- Swagger em `/docs`.

## Configuração

Crie o arquivo `.env`:

```bash
cp .env.example .env
```

No Windows PowerShell:

```powershell
copy .env.example .env
```

Preencha:

```env
GEMINI_API_KEY=SUA_CHAVE_AQUI
GEMINI_TEXT_MODEL=gemini-3.5-flash
GEMINI_IMAGE_MODEL=gemini-3.1-flash-image
GEMINI_TTS_MODEL=gemini-3.1-flash-tts-preview
GEMINI_TTS_VOICE=Kore

LM_STUDIO_ENABLED=true
LM_STUDIO_BASE_URL=http://host.docker.internal:1234/v1
LM_STUDIO_MODEL=
LM_STUDIO_API_KEY=lm-studio
LM_STUDIO_TIMEOUT_SECONDS=90
```

`LM_STUDIO_MODEL` pode ficar vazio. Nesse caso, o backend tenta usar o primeiro modelo carregado no servidor do LM Studio.

## LM Studio

No LM Studio:

1. Carregue um modelo local.
2. Abra a aba de servidor local.
3. Inicie o servidor OpenAI-compatible.
4. Confirme que ele está rodando normalmente em algo como:

```text
http://localhost:1234/v1
```

Quando o projeto roda em Docker, use no `.env`:

```env
LM_STUDIO_BASE_URL=http://host.docker.internal:1234/v1
```

Quando roda sem Docker, pode usar:

```env
LM_STUDIO_BASE_URL=http://localhost:1234/v1
```

## Rodar com Docker

```bash
docker compose up --build
```

Acesse:

```text
http://localhost:8000
```

Swagger:

```text
http://localhost:8000/docs
```

Se aparecer erro parecido com `dockerDesktopLinuxEngine`, o Docker Desktop não está rodando. Abra o Docker Desktop, espere o engine iniciar e rode o comando novamente.

## Rodar sem Docker

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --app-dir src --reload
```

## Endpoints principais

```text
POST /api/chat
POST /api/chat/multimodal
POST /api/generate/image
POST /api/generate/audio
POST /api/evaluate
GET  /api/system/status
POST /api/system/repair
GET  /api/chat/history
DELETE /api/chat/history
```

## Testes

```bash
pytest
```

## Fluxo de LLM

```text
Usuário
  ↓
RAG + histórico
  ↓
Gemini
  ↓ se falhar
LM Studio
```

Geração de imagem e áudio continuam dependendo do Gemini.
