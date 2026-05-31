# BioQuant AI Assistant

Protótipo funcional para a **entrega parcial do Projeto Final Capstone**.

A aplicação é um chatbot específico de domínio para **Quantitative Biology**. O usuário faz uma pergunta pelo front-end web, a API recebe o prompt, consulta a base de conhecimento formada por PDFs do domínio e retorna uma resposta parcial com as fontes recuperadas.

> Nesta entrega parcial, a resposta generativa real ainda não usa Gemini. O sistema faz uma simulação RAG: recupera trechos relevantes no ChromaDB e monta uma resposta explicativa. A integração com Gemini fica como próxima etapa do projeto final.

---

## O que esta entrega parcial demonstra

- Domínio definido: **Quantitative Biology**.
- Interface web visual, sem interação por terminal como produto final.
- API funcional com **FastAPI**.
- Endpoint principal `POST /api/chat`.
- Base de conhecimento com PDFs em `data/raw/`.
- Busca semântica reaproveitando **ChromaDB**.
- Resposta em JSON com texto, domínio, modo de execução e fontes usadas.
- Swagger automático em `/docs`.
- Documento de arquitetura em `docs/arquitetura.pdf`.

---

## Problema escolhido

Estudantes e pesquisadores podem ter dificuldade para explorar rapidamente documentos técnicos de Quantitative Biology. O sistema propõe um assistente especializado capaz de receber perguntas em linguagem natural e responder usando apenas uma base de documentos do domínio.

---

## Caso de uso principal

1. O usuário acessa a interface web.
2. Digita uma pergunta sobre Quantitative Biology.
3. A API recebe o prompt em `POST /api/chat`.
4. O sistema recupera trechos relevantes no ChromaDB.
5. A aplicação retorna uma resposta parcial com evidências e fontes.

Exemplo de pergunta:

```text
How can mathematical models explain epidemic dynamics in biological populations?
```

---

## Arquitetura resumida

```text
Usuário
  ↓
Front-end Web HTML/CSS/JS
  ↓
FastAPI - POST /api/chat
  ↓
DomainChatbotService
  ↓
Semantic Search + ChromaDB
  ↓
PDFs processados do domínio Quantitative Biology
  ↓
Resposta parcial com fontes recuperadas
```

A arquitetura em uma página está em:

```text
docs/arquitetura.pdf
```

---

## Estrutura principal do projeto

```text
grupo-4-main/
├── data/
│   ├── raw/                 # PDFs do domínio: manter para a base de conhecimento
│   ├── processed/           # Chunks gerados pelo pipeline
│   ├── reports/             # Relatórios técnicos gerados
│   └── eval/                # Arquivos de avaliação de busca
├── docs/
│   └── arquitetura.pdf      # Documento de arquitetura de uma página
├── src/
│   ├── app.py               # API FastAPI
│   ├── chatbot_service.py   # Serviço do chatbot da entrega parcial
│   ├── schemas.py           # Modelos de entrada e saída da API
│   ├── semantic_search.py   # Busca semântica reaproveitada
│   ├── chromaDB_function.py # Ingestão ChromaDB reaproveitada
│   ├── file_cleaner.py      # Limpeza e chunking reaproveitados
│   └── templates/
│       └── index.html       # Front-end web
├── storage/                 # Banco vetorial ChromaDB já gerado para demonstração
├── tests/
│   └── test_api.py
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## Como executar localmente

### 1. Criar ambiente virtual

```bash
python -m venv .venv
```

### 2. Ativar ambiente virtual

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### 3. Instalar dependências

```bash
pip install -r requirements.txt
```

### 4. Rodar a aplicação

```bash
uvicorn app:app --app-dir src --reload
```

Depois, acessar no navegador:

```text
http://localhost:8000
```

Swagger da API:

```text
http://localhost:8000/docs
```

---

## Endpoint principal

### `POST /api/chat`

Entrada:

```json
{
  "prompt": "How can mathematical models explain epidemic dynamics in biological populations?",
  "top_k": 4
}
```

Saída esperada:

```json
{
  "answer": "Esta é uma resposta parcial baseada na base de conhecimento...",
  "domain": "Quantitative Biology",
  "mode": "partial_rag_mock",
  "used_sources": true,
  "sources": [
    {
      "title": "Documento recuperado",
      "doc_id": "...",
      "chunk_index": 1,
      "text_preview": "Trecho usado como evidência..."
    }
  ],
  "next_step": "Integrar Gemini para transformar os trechos recuperados em resposta generativa final."
}
```

---

## O que foi reaproveitado do projeto antigo

- Estrutura com FastAPI.
- Busca semântica.
- ChromaDB.
- Pipeline de leitura, limpeza e chunking de documentos.
- PDFs do domínio em `data/raw/`.
- Arquivos processados em `data/processed/`.
- Banco vetorial em `storage/`.
- Dockerfile e docker-compose.

---

## O que ficou fora/comentado nesta entrega parcial

Para manter a entrega lógica e focada, os itens abaixo não são o fluxo principal agora:

- Execução de scripts do pipeline pelo front-end.
- Painel visual de clusters com PCA/KMeans/DBSCAN.
- Tela completa de relatórios técnicos.
- Integração real com Google Gemini.
- Geração real de imagem ou áudio.
- Histórico de conversação persistente.
- Avaliação avançada de qualidade das respostas.

Essas partes devem ser tratadas como evolução para as próximas semanas do Capstone. O código original de análise, chunk audit, vector analysis e search evaluation foi mantido para reaproveitamento futuro, mas o front-end principal da entrega parcial ficou focado no chatbot.

---

## Sobre os PDFs em `data/raw/`

Os PDFs devem ser mantidos, pois eles formam a base de conhecimento do domínio. Sem esses documentos, o assistente deixa de ser especializado em Quantitative Biology.

Caso o repositório fique pesado, é possível manter apenas uma amostra representativa dos PDFs ou adicionar `data/raw/` ao `.gitignore`. Para a demonstração da entrega parcial, é melhor manter os PDFs e o `storage/` já gerado.

---

## Próximos passos para a entrega final

- Integrar Google Gemini ou outra API generativa gratuita.
- Enviar os trechos recuperados como contexto para o modelo.
- Melhorar a regra de bloqueio para perguntas fora do domínio.
- Adicionar histórico de conversa.
- Criar testes unitários e testes de integração mais completos.
- Documentar ética, limitações e riscos.
- Opcionalmente adicionar geração de imagem ou áudio.
