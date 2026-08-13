# FaunaRAG Brasil

Pipeline de ingestão e retrieval para uma plataforma RAG sobre a fauna brasileira. O repositório
segue o [PRD](PRD_FaunaRAG_Brasil.md) por marcos e, neste momento, entrega descoberta, download
confiável, extração incremental, chunking determinístico, embeddings, índice FAISS e busca semântica
dos PDFs oficiais.

```text
página oficial cadastrada
        │
        ├─ discover: Scrapling → fallback Patchright quando necessário
        ▼
documents-discovered.jsonl
        │
        ├─ download: streaming + validação + SHA-256/CRC32C
        ▼
ArtifactStorage
        ├─ S3 compatível (MinIO local agora; AWS S3 sem trocar o pipeline)
        └─ Google Cloud Storage
        ▼
PDF por hash + manifesto imutável + latest.json + snapshot JSONL local
        │
        ├─ extract: cache validado + PyMuPDF, uma página por vez
        ▼
pages.jsonl imutável + manifesto de extração + latest.json + checkpoint local
        │
        ├─ chunk: limites por tokens estimados, overlap e metadados citáveis
        ▼
chunks.jsonl imutável + manifesto de chunking + latest.json + checkpoint local
        │
        ├─ embed: batches REST + Vertex AI + retry transitório
        ▼
embeddings.jsonl imutável + manifesto de embeddings + latest.json + checkpoint local
        │
        ├─ index: validação alinhada + normalização em batches + FAISS exato
        ▼
knowledge.index + chunks.jsonl + vector-map.jsonl + manifesto versionado + latest.json
        │
        ├─ backend: cache local validado + RETRIEVAL_QUERY + busca cosseno
        ▼
GET /health + POST /api/retrieval/search
```

O scraper não recebe URLs arbitrárias. A página inicial, os PDFs, os recursos do navegador e cada
redirecionamento precisam pertencer à allowlist da fonte em
[`config/sources.yaml`](config/sources.yaml).

## Estado atual

| Marco | Estado | Entrega |
| --- | --- | --- |
| 0 — Fundação | Parcial | workspace Python/uv, configuração, logs, lint, type checking, testes e infraestrutura local |
| 1 — Descoberta | Implementado | Scrapling, fallback Patchright conservador, allowlist, sondagem de links, JSONL atômico e CLI |
| 2 — Download | Implementado | streaming, validação de PDF, SHA-256/CRC32C, HTTP condicional, deduplicação e manifestos |
| 2 — Storage | Implementado | contrato plug-and-play, MinIO/S3 e GCS, criação condicional e CAS de `latest.json` |
| 3 — Extração incremental | Implementado | PyMuPDF por página, cache validado, checkpoint local, retomada e artefatos versionados |
| 3 — Base vetorial | Infra pronta | PostgreSQL 17 + pgvector 0.8.5 no Compose, ainda sem uso pelo pipeline |
| 4 — Chunking | Implementado | chunks por página, limites/overlap, espécies, IDs determinísticos, retomada e artefatos versionados |
| 5 — Embeddings | Implementado | Vertex AI REST, batches, retry transitório, dimensão validada, retomada e artefatos versionados |
| 6 — Índice | Implementado | FAISS exato por cosseno, corpus versionado, mapa vetorial e publicação validada |
| 7 — Backend retrieval | Implementado | FastAPI, startup validado, `RETRIEVAL_QUERY`, filtros e busca FAISS |
| 8 a 13 — Geração, cache, frontend e deploy | Não iniciado | Gemini, cache, React, avaliação e Cloud Run |

“Scraper implementado” aqui significa que o fluxo e suas garantias estão no código e possuem
testes unitários. A validação real do MinIO é opt-in e está descrita abaixo. O adapter GCS está
pronto para receber credenciais via ADC, mas não deve ser considerado validado no projeto do
Google Cloud até esse smoke test ser executado.

### Validação executada neste workspace

Em 12 de agosto de 2026:

- a suíte comum coletou 551 testes: 548 passaram e os 3 testes MinIO opt-in foram ignorados;
- os 3 testes de integração passaram separadamente contra o MinIO real, incluindo download,
  extração, chunking, embeddings com cliente Vertex falso, índice FAISS, retrieval após download,
  reexecução e `--force` convergente sem nova versão dos artefatos imutáveis;
- `uv sync`, Ruff, o check de formatação, Pyright e `docker compose config --quiet` passaram;
- a descoberta real do ICMBio respondeu 200 e encontrou os 7 volumes sem fallback de browser;
- o smoke real baixou os 6.546.815 bytes do Volume V — Anfíbios e extraiu suas 131 páginas em
  sequência: 131 `ok`, nenhuma vazia e nenhuma com falha;
- a segunda extração do mesmo hash terminou com `extracted_count=0` e `unchanged_count=1`, sem
  reprocessar páginas;
- o chunking real desse volume gerou 137 chunks para as 131 páginas, sem páginas ignoradas; a
  segunda execução terminou com `chunked_count=0` e `unchanged_count=1`;
- o contrato Vertex AI foi validado por transporte HTTP falso. Nenhuma chamada real cobrada foi
executada sem projeto e ADC explicitamente preparados; por isso, não há snapshot real
`documents-embedded.jsonl` nem smoke CLI de um índice do corpus oficial neste workspace.

A página oficial atual funcionou pelo Scrapling estático. O Patchright permanece como fallback e o
Chromium real passou no smoke local. Sites externos podem mudar; repita os comandos de descoberta,
download, extração, chunking, embeddings e indexação quando quiser validar novamente o corpus.

O corpus configurado neste momento é a página oficial do Livro Vermelho do ICMBio. Portanto,
“coleta completa” significa os 7 volumes descobertos nessa página; o scraper não percorre todo o
portal do ICMBio. Novas coleções devem ser cadastradas explicitamente em `config/sources.yaml`.
A fonte atual também define `expected_min_documents: 7`: se o site devolver menos documentos, o
comando falha e preserva o último snapshot válido.

## Por onde começar a ler o código

Esta ordem acompanha a execução real:

1. [`cli.py`](scraper/src/fauna_rag_scraper/cli.py) — comandos `discover`, `download`, `extract`,
   `chunk`, `embed` e `index`, composição dos serviços e escrita dos snapshots.
2. [`config.py`](scraper/src/fauna_rag_scraper/config.py) e
   [`sources.yaml`](config/sources.yaml) — envs, limites e allowlists.
3. [`discovery/service.py`](scraper/src/fauna_rag_scraper/discovery/service.py) — orquestração da
   descoberta.
4. [`discovery/clients.py`](scraper/src/fauna_rag_scraper/discovery/clients.py) — fetch estático
   com Scrapling e fallback dinâmico feito diretamente com Patchright.
5. [`discovery/extractor.py`](scraper/src/fauna_rag_scraper/discovery/extractor.py) e
   [`discovery/urls.py`](scraper/src/fauna_rag_scraper/discovery/urls.py) — extração, canonicalização
   e política de URL.
6. [`downloading/service.py`](scraper/src/fauna_rag_scraper/downloading/service.py) e
   [`downloading/client.py`](scraper/src/fauna_rag_scraper/downloading/client.py) — idempotência,
   requisição condicional, streaming e validação do PDF.
7. [`storage/base.py`](scraper/src/fauna_rag_scraper/storage/base.py) e
   [`storage/factory.py`](scraper/src/fauna_rag_scraper/storage/factory.py) — contrato comum e único
   ponto de seleção do provider.
8. [`storage/s3.py`](scraper/src/fauna_rag_scraper/storage/s3.py) e
   [`storage/gcs.py`](scraper/src/fauna_rag_scraper/storage/gcs.py) — detalhes de MinIO/S3 e GCS.
9. [`extraction/service.py`](scraper/src/fauna_rag_scraper/extraction/service.py) — extração
   sequencial, reconciliação, retomada e publicação.
10. [`extraction/cache.py`](scraper/src/fauna_rag_scraper/extraction/cache.py),
    [`extraction/extractor.py`](scraper/src/fauna_rag_scraper/extraction/extractor.py) e
    [`extraction/io.py`](scraper/src/fauna_rag_scraper/extraction/io.py) — cache, PyMuPDF e estado
    incremental local.
11. [`chunking/service.py`](scraper/src/fauna_rag_scraper/chunking/service.py) e
    [`chunking/chunker.py`](scraper/src/fauna_rag_scraper/chunking/chunker.py) — retomada,
    publicação e divisão determinística dentro das páginas físicas.
12. [`chunking/models.py`](scraper/src/fauna_rag_scraper/chunking/models.py),
    [`chunking/cache.py`](scraper/src/fauna_rag_scraper/chunking/cache.py) e
    [`chunking/io.py`](scraper/src/fauna_rag_scraper/chunking/io.py) — contratos, cache da entrada e
    persistência incremental local.
13. [`embeddings/service.py`](scraper/src/fauna_rag_scraper/embeddings/service.py) e
    [`embeddings/client.py`](scraper/src/fauna_rag_scraper/embeddings/client.py) — batches,
    retry transitório, retomada e contrato REST do Vertex AI.
14. [`embeddings/models.py`](scraper/src/fauna_rag_scraper/embeddings/models.py),
    [`embeddings/cache.py`](scraper/src/fauna_rag_scraper/embeddings/cache.py) e
    [`embeddings/io.py`](scraper/src/fauna_rag_scraper/embeddings/io.py) — vetores, cache dos chunks
    e estado incremental local.
15. [`indexing/service.py`](scraper/src/fauna_rag_scraper/indexing/service.py) e
    [`indexing/builder.py`](scraper/src/fauna_rag_scraper/indexing/builder.py) — identidade do corpus,
    FAISS, validação por download e publicação.
16. [`indexing/models.py`](scraper/src/fauna_rag_scraper/indexing/models.py) e
    [`indexing/cache.py`](scraper/src/fauna_rag_scraper/indexing/cache.py) — contrato versionado,
    mapa vetorial e entradas locais validadas.
17. [`retrieval/loader.py`](backend/src/fauna_rag_api/retrieval/loader.py) e
    [`retrieval/service.py`](backend/src/fauna_rag_api/retrieval/service.py) — carregamento seguro,
    embedding da pergunta e busca exata no corpus.
18. [`main.py`](backend/src/fauna_rag_api/main.py) e [`schemas.py`](backend/src/fauna_rag_api/schemas.py)
    — lifespan, health check e contrato HTTP do backend.
19. [`backend/tests`](backend/tests) e [`scraper/tests`](scraper/tests) — exemplos executáveis das
    garantias e dos casos de falha.

Sim: a parte dinâmica está feita com Patchright. Ela só é acionada quando o HTML estático parece
ser um shell JavaScript e a fonte permite fallback. O navegador bloqueia service workers, recursos
fora da allowlist e respostas de redirecionamento; não tenta contornar CAPTCHA, login ou bloqueio
explícito.

## Pré-requisitos

- Python 3.12 ou superior;
- [uv](https://docs.astral.sh/uv/) para dependências e comandos Python;
- internet para instalar dependências e acessar as fontes oficiais;
- Docker Desktop com o engine Linux apenas para MinIO/pgvector;
- Chromium do Patchright apenas quando uma fonte realmente acionar o fallback JavaScript.

GCP não é necessário até o comando `chunk` quando o storage local é MinIO. `embed` sempre requer
um projeto com Vertex AI habilitado e ADC; o storage dos resultados ainda pode ser MinIO ou GCS.
PostgreSQL/pgvector não é usado pelo pipeline atual.

## Preciso ativar o Docker Compose?

| Operação | Compose necessário? | Motivo |
| --- | --- | --- |
| `uv sync`, Ruff, Pyright e testes comuns | não | não dependem de MinIO/PostgreSQL |
| `discover` | não | acessa somente as páginas oficiais |
| fallback Patchright | não | precisa do Chromium, não de containers |
| `download` com backend padrão `s3` | sim | publica PDFs e manifestos no MinIO local |
| `extract` com backend padrão `s3` | sim | lê o PDF e publica páginas/manifestos no MinIO local |
| `chunk` com backend padrão `s3` | sim | lê páginas e publica chunks/manifestos no MinIO local |
| `embed` com backend padrão `s3` | sim | publica no MinIO; também acessa Vertex AI pela internet |
| testes `test_minio_integration.py` | sim | exercitam o MinIO real |
| conferir ou usar pgvector local | sim | PostgreSQL roda no Compose |
| `download` com backend `gcs` | não | usa bucket e credenciais ADC do Google Cloud |

Em resumo: você pode descobrir documentos com o Compose desligado. Antes do `download` local,
execute `.\scripts\dev-up.ps1`. A interface web do MinIO é opcional; ela não precisa ficar
aberta no navegador. O script sobe também o PostgreSQL, embora o scraper ainda não o consuma.

## Início rápido local

Execute a partir da raiz do repositório. A ordem abaixo é a que funciona para um teste do zero.

### 1. Prepare o `.env`

Se ainda não existir, crie a partir do exemplo:

```powershell
Copy-Item .env.example .env
```

As credenciais do exemplo servem para desenvolvimento local. Não publique esse arquivo.

### 2. Instale as dependências

```powershell
uv sync --locked
```

Esse comando instala o workspace Python com o lock já versionado. Use `uv sync` sem `--locked` apenas quando estiver atualizando dependências de propósito.

### 3. Suba o ambiente local do MinIO e do PostgreSQL

Faça isso antes do `download` com backend padrão `s3` e antes dos testes de integração com MinIO:

```powershell
.\scripts\dev-up.ps1
```

Se quiser executar manualmente, os comandos equivalentes são:

```powershell
docker compose config --quiet
docker compose up -d
docker compose ps -a
```

O que você deve ver:

- MinIO saudável em `http://127.0.0.1:9000`;
- console do MinIO em `http://127.0.0.1:9001`;
- PostgreSQL saudável em `127.0.0.1:5432`;
- `minio-init` com `Exited (0)`.

O bucket `fauna-rag` é criado automaticamente.

### 4. Opcional: instale Chromium para o fallback de browser

A descoberta funciona só com HTTP estático na maioria dos casos. Se uma fonte exigir JavaScript, ou se você quiser testar o fallback, instale o Chromium do Patchright:

```powershell
uv run patchright install chromium
```

### 5. Rode a descoberta

A descoberta não depende do Compose e pode rodar com ele desligado.

```powershell
uv run fauna-rag-scraper discover `
  --config config/sources.yaml `
  --source icmbio-livro-vermelho `
  --output data/discoveries/documents-discovered.jsonl
```

Isso gera um snapshot JSONL com os PDFs encontrados.

### 6. Inspecione o que foi descoberto

```powershell
$docs = Get-Content data/discoveries/documents-discovered.jsonl | ForEach-Object { $_ | ConvertFrom-Json }
$docs | Select-Object document_id, title, volume, pdf_url | Format-Table -AutoSize
```

Se quiser testar só um documento, escolha um item da lista e guarde em `$doc`.

### 7. Rode um download de smoke test

Com o backend padrão `s3`, o Compose precisa estar saudável antes deste passo.

```powershell
$doc = $docs | Where-Object { $_.volume -eq 'anfibios' } | Select-Object -First 1

uv run fauna-rag-scraper download `
  --config config/sources.yaml `
  --input data/discoveries/documents-discovered.jsonl `
  --document-id $doc.document_id `
  --output data/manifests/documents-downloaded.jsonl
```

Esse comando baixa o PDF, calcula checksums e publica o arquivo no MinIO.

### 8. Rode o download completo

Depois do smoke test, você pode processar todos os documentos descobertos:

```powershell
uv run fauna-rag-scraper download `
  --config config/sources.yaml `
  --input data/discoveries/documents-discovered.jsonl `
  --output data/manifests/documents-downloaded.jsonl
```

### 9. Verifique no MinIO

Abra o console em `http://127.0.0.1:9001` com as credenciais do `.env`:

- usuário: `MINIO_ROOT_USER`
- senha: `MINIO_ROOT_PASSWORD`

Os objetos esperados ficam em:

- `raw/pdfs/<document_id>/<sha256>.pdf`
- `manifests/downloads/<document_id>/<sha256>.json`
- `manifests/downloads/<document_id>/latest.json`

### 10. Extraia um documento

O comando usa o manifesto produzido pelo download para obter exatamente a versão identificada pelo
SHA-256. Escolha um `document_id` do snapshot ou omita a opção para processar todos:

```powershell
uv run fauna-rag-scraper extract `
  --input data/manifests/documents-downloaded.jsonl `
  --document-id $doc.document_id `
  --output data/manifests/documents-extracted.jsonl
```

Cada página física gera imediatamente uma linha local, seguida por um checkpoint atômico. Uma
interrupção retoma automaticamente do primeiro índice ainda não confirmado. Repita o mesmo comando:
ele deve concluir com `unchanged_count=1`, sem abrir o PDF nem reprocessar páginas.

`--force` apaga somente `pages.jsonl`, `checkpoint.json` e temporários do progresso local dessa
versão. O PDF validado continua no cache. A extração recomeça na página zero, mas os artefatos
versionados remotos nunca são sobrescritos:

```powershell
uv run fauna-rag-scraper extract `
  --input data/manifests/documents-downloaded.jsonl `
  --document-id $doc.document_id `
  --output data/manifests/documents-extracted.jsonl `
  --force
```

Se o novo `pages.jsonl` tiver o mesmo SHA-256 e tamanho, o resultado converge e o manifesto remoto
original é reutilizado, inclusive seus timestamps. Se páginas, contadores ou identidade do PDF
divergirem, o comando falha: uma alteração real do algoritmo exige incrementar
`extraction_version` no código.

### 11. Gere chunks citáveis

O comando consome o snapshot da extração. Cada chunk fica contido em uma única página física e
mantém a identidade do PDF, o índice de página e o URL de origem:

```powershell
uv run fauna-rag-scraper chunk `
  --input data/manifests/documents-extracted.jsonl `
  --document-id $doc.document_id `
  --output data/manifests/documents-chunked.jsonl
```

O progresso é salvo depois de cada página. Um checkpoint válido é retomado automaticamente e os
chunks já confirmados não são recriados. Repita o comando para confirmar
`unchanged_count=1`. Com `--force`, somente `chunks.jsonl`, `checkpoint.json` e temporários locais
da versão são removidos; o cache validado de `pages.jsonl` e os artefatos remotos permanecem.

Uma reexecução forçada converge quando o `chunks.jsonl` possui o mesmo SHA-256 e tamanho e os
campos determinísticos do manifesto coincidem. Os timestamps originais do manifesto remoto são
reutilizados. Divergência exige incrementar `chunking_version`; objetos versionados nunca são
sobrescritos e `latest.json` é sempre a última escrita remota.

### 12. Gere embeddings no Vertex AI

Habilite a API Vertex AI no projeto e configure Application Default Credentials. Para o corpus em
português, o padrão é `text-multilingual-embedding-002`, com 768 dimensões e task type
`RETRIEVAL_DOCUMENT`:

```powershell
$env:GOOGLE_CLOUD_PROJECT = "seu-projeto-gcp"
gcloud auth application-default login

uv run fauna-rag-scraper embed `
  --input data/manifests/documents-chunked.jsonl `
  --document-id $doc.document_id `
  --output data/manifests/documents-embedded.jsonl
```

O comando envia batches sequenciais de até cinco chunks e mantém somente o lote atual em memória.
`autoTruncate=false`: um chunk que exceda o limite do modelo falha em vez de gerar um vetor parcial.
Timeout, falha de transporte, HTTP 408/429 e 5xx usam backoff exponencial; erros permanentes não são
repetidos. O texto e os vetores nunca aparecem nos logs.

Depois de cada batch, `embeddings.jsonl` é sincronizado e o checkpoint local é atualizado
atomicamente. Repetir o comando retorna `unchanged` sem resolver ADC ou chamar o Vertex AI. Com
`--force`, apenas o progresso local do modelo/versão é removido; o cache de chunks e os artefatos
remotos permanecem. Divergência de vetor exige incrementar `embedding_version`.

### 13. Construa o índice FAISS do corpus

O comando consome os manifestos de embeddings, exige modelo, dimensão e versões homogêneas e gera
um índice exato por similaridade de cosseno:

```powershell
uv run fauna-rag-scraper index `
  --input data/manifests/documents-embedded.jsonl `
  --output data/manifests/knowledge-index.json
```

Use `--document-id` apenas para construir deliberadamente um corpus parcial. Os documentos são
ordenados por ID e a identidade `corpus-<hash>` deriva dos hashes e versões das entradas, portanto
a ordem do snapshot não muda o resultado. Os vetores são normalizados em batches e adicionados a
um `IndexFlatIP`; o scraper não mantém uma matriz Python com todo o corpus.

Depois de publicar `knowledge.index`, `chunks.jsonl` e `vector-map.jsonl` imutáveis, o comando baixa
o índice novamente, valida SHA-256/tamanho e o reconstrói com FAISS. Só então publica o manifesto
versionado e atualiza `latest.json` por último. Uma repetição retorna `unchanged`; `--force` remove
somente o build local, mantém as entradas cacheadas e deve convergir para os artefatos remotos já
existentes. Divergência exige incrementar `index_version`.

### 14. Inicie e consulte o backend de retrieval

O backend lê `indexes/knowledge/latest.json` no startup, valida e materializa os três artefatos em
cache local, reconstrói o FAISS e confere o alinhamento integral entre posição vetorial,
`vector-map.jsonl` e `TextChunk`. Ele só responde como pronto depois que o índice e o cliente de
embedding são compatíveis em modelo e dimensão.

```powershell
uv run fauna-rag-api
```

Em outro terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health

Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:8000/api/retrieval/search `
  -ContentType "application/json" `
  -Body '{"question":"Quais são as ameaças à onça-pintada?","top_k":5}'
```

A busca usa o mesmo modelo e dimensão registrados no manifesto, mas envia a pergunta com
`task_type=RETRIEVAL_QUERY`, normaliza o vetor para L2 e consulta o `IndexFlatIP`. Cada hit contém
score, posição FAISS e o chunk citável completo. `filters.document_ids` é opcional; IDs ausentes do
corpus são rejeitados. Perguntas e textos recuperados não são incluídos nos logs.

O Marco 7 não chama Gemini, não monta resposta, não implementa cache exato/semântico e não seleciona
o contexto final de geração. Essas responsabilidades começam nos marcos seguintes.

### 15. Rode os testes

```powershell
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest
```

Se quiser validar o MinIO real, habilite o teste de integração explicitamente:

```powershell
$env:RUN_MINIO_INTEGRATION = "1"
uv run pytest scraper/tests/test_minio_integration.py -q
Remove-Item Env:RUN_MINIO_INTEGRATION
```

A suíte comum não acessa internet, Chromium, Vertex AI, MinIO nem GCS.

## Contrato da extração

O `pages.jsonl` contém uma linha por página, na ordem física do PDF:

```json
{
  "document_id": "livro-vermelho-mamiferos",
  "document_sha256": "...",
  "pdf_page_index": 311,
  "page_number": 312,
  "printed_page_label": "298",
  "text": "Texto extraído...",
  "character_count": 2451,
  "extraction_status": "ok",
  "extraction_version": "v1"
}
```

- `pdf_page_index`: índice físico zero-based usado pelo PyMuPDF; nunca é renumerado.
- `page_number`: posição física one-based, sempre `pdf_page_index + 1`.
- `printed_page_label`: valor opcional retornado exclusivamente por `Page.get_label()`; é `null`
  quando o PDF não declara um rótulo seguro.
- `extraction_status`: `ok` para texto extraído, `possible_scanned_page` para página sem texto e
  `failed` para exceção isolada. Uma falha registra apenas `error_code` e não interrompe o documento.
- `extraction_version`: identidade do algoritmo e do contrato; mudanças capazes de alterar o
  conteúdo exigem uma nova versão.

A leitura usa `Page.get_text("blocks", sort=True)` e mantém somente blocos textuais. A normalização
uniformiza quebras de linha, aplica NFC, remove controles inválidos e espaços no fim das linhas sem
remover hifens, cabeçalhos, rodapés ou conteúdo útil para citações. A extração não executa OCR;
chunking e embeddings são estágios separados.

O checkpoint é exclusivamente local. `pages.jsonl` é sincronizado antes de avançar
`next_page_index`; se uma queda deixar a última linha parcial, somente essa linha não confirmada é
descartada. Na retomada, o JSONL é validado do início ao fim e prevalece quando está à frente do
checkpoint. Checkpoint à frente, corrompido ou pertencente a outro hash/versão causa erro e pode ser
reiniciado explicitamente com `--force`.

## Contrato do chunking

O `chunks.jsonl` contém os chunks em ordem global. No Marco 4, um chunk nunca atravessa uma página
física, o que mantém a citação inequívoca e evita misturar espécies entre páginas:

```json
{
  "chunk_id": "livro-vermelho-mamiferos-a1b2c3d4e5f6-p0312-c002",
  "chunk_index": 501,
  "page_chunk_index": 2,
  "document_id": "livro-vermelho-mamiferos",
  "document_sha256": "...",
  "title": "Livro Vermelho — Mamíferos",
  "pdf_page_index_start": 311,
  "pdf_page_index_end": 311,
  "page_start": 312,
  "page_end": 312,
  "printed_page_label": "298",
  "text": "Trecho do documento...",
  "text_sha256": "...",
  "character_count": 846,
  "estimated_token_count": 173,
  "source_url": "https://...",
  "common_names": ["onça-pintada"],
  "scientific_names": ["Panthera onca"],
  "section": "AMEAÇAS",
  "extraction_version": "v1",
  "chunking_version": "v1"
}
```

- `chunk_index` ordena todos os chunks do documento; `page_chunk_index` reinicia em zero por página.
- O ID combina documento, prefixo do hash, página física one-based e índice local, por isso é
  determinístico para a mesma entrada, configuração e versão.
- O limite padrão é alvo de 800, máximo de 900 e overlap de 120 tokens estimados. A estimativa usa
  uma expressão regular local e determinística, não o tokenizer de um modelo de embeddings.
- Limites de parágrafo e sentença próximos do alvo são preferidos. O máximo configurado é sempre
  respeitado e o texto é recortado diretamente da página, sem limpeza agressiva.
- Nomes científicos são identificados por um padrão binomial conservador. Nomes comuns só são
  preenchidos quando aparecem em linhas explicitamente rotuladas como nome comum/popular.
  `section` só é preenchida para títulos curtos predominantemente em maiúsculas; campos incertos
  permanecem vazios.
- Páginas `possible_scanned_page` ou `failed` são contabilizadas como ignoradas e não geram chunks.
  Um documento sem nenhum texto utilizável falha sem publicar um artefato vazio. OCR permanece fora
  deste marco.

O `source-pages.jsonl` é cacheado e validado por SHA-256 e tamanho. `chunks.jsonl` é sincronizado
antes de atualizar o checkpoint atômico. Na retomada, uma última linha parcial é removida e chunks
gravados além do checkpoint são truncados; páginas já confirmadas não são processadas novamente.

## Contrato dos embeddings

O `embeddings.jsonl` contém uma linha por chunk e não duplica o texto original:

```json
{
  "chunk_id": "livro-vermelho-mamiferos-a1b2c3d4e5f6-p0312-c002",
  "chunk_index": 501,
  "document_id": "livro-vermelho-mamiferos",
  "document_sha256": "...",
  "text_sha256": "...",
  "embedding": [0.0123, -0.0456, 0.0789],
  "embedding_dimensions": 768,
  "embedding_provider": "vertex_ai",
  "embedding_model": "text-multilingual-embedding-002",
  "embedding_task_type": "RETRIEVAL_DOCUMENT",
  "token_count": 173,
  "truncated": false,
  "extraction_version": "v1",
  "chunking_version": "v1",
  "embedding_version": "v1"
}
```

- `chunk_id`, `chunk_index` e `text_sha256` ligam o vetor ao chunk imutável que o originou.
- Todo vetor deve ter exatamente `embedding_dimensions` valores finitos; `NaN`, infinito, dimensão
  divergente, resposta fora de ordem ou truncamento são rejeitados.
- `embedding_model` identifica o modelo publicado do Vertex AI; `embedding_version` identifica o
  contrato e o algoritmo deste estágio. Modelo, dimensão e ambas as versões participam da
  idempotência.
- O modelo padrão aceita lotes de cinco. Para `gemini-embedding-*`, o cliente reduz automaticamente
  o lote para uma entrada conforme o limite atual da API REST.
- `request_count` no checkpoint e no manifesto conta batches concluídos. Tokens e caracteres de
  entrada são acumulados para observabilidade básica, mas nenhum preço em USD é fixado no código.

O cache local valida `chunks.jsonl` por URI, provider, SHA-256 e tamanho. Se uma interrupção ocorrer
depois do JSONL e antes do checkpoint, as linhas não confirmadas são truncadas na retomada. Um
checkpoint incompatível com hash, modelo, dimensão ou versão falha de forma segura.

O endpoint REST segue a documentação oficial de
[embeddings de texto no Vertex AI](https://cloud.google.com/vertex-ai/generative-ai/docs/embeddings/get-text-embeddings)
e usa ADC com o escopo `cloud-platform`. Para corpus e consultas serem comparáveis, este estágio usa
`RETRIEVAL_DOCUMENT`; o backend futuro deverá usar `RETRIEVAL_QUERY` para perguntas.

## Contrato do índice de conhecimento

O Marco 6 consolida o corpus em quatro artefatos alinhados pela mesma ordem global:

- `knowledge.index`: `IndexFlatIP` com embeddings `float32` normalizados para norma L2 igual a 1;
- `chunks.jsonl`: cópia validada dos `TextChunk`, ordenada por `document_id` e `chunk_index`;
- `vector-map.jsonl`: uma linha por posição FAISS, com `vector_index`, `chunk_id`, documento, hash e
  `text_sha256`;
- `manifest.json`: identidade do corpus, contrato do embedding, contadores e hash/tamanho/URI dos
  três artefatos anteriores.

Com vetores normalizados, inner product equivale à similaridade de cosseno. `IndexFlatIP` mantém
busca exata e dispensa treinamento, uma escolha intencional para o corpus de portfólio. A consulta
e o embedding `RETRIEVAL_QUERY` pertencem ao Marco 7 e não são executados pelo comando `index`.

Durante o build, `chunks.jsonl` e `embeddings.jsonl` são percorridos lado a lado. ID, posição, hash
do texto, documento, versões, modelo e dimensão precisam coincidir; vetor zero, valor não finito,
linha excedente ou lacuna falham antes do manifesto. O FAISS mantém o próprio índice em memória,
mas o scraper materializa apenas um batch de vetores por vez.

`corpus_version` é derivado de um SHA-256 canônico dos documentos e de seus artefatos de entrada.
`index_version=knowledge-v1` identifica o algoritmo e o formato. Os quatro objetos versionados são
imutáveis; timestamps não participam da convergência, e `latest.json` é o único objeto substituível.
Não há checkpoint deste estágio: uma interrupção descarta/reconstrói somente o build local e nunca
regenera embeddings.

## Infraestrutura Docker

O [`compose.yaml`](compose.yaml) fixa:

- `minio/minio:RELEASE.2025-09-07T16-13-09Z`;
- `minio/mc:RELEASE.2025-08-13T08-35-41Z`;
- `pgvector/pgvector:0.8.5-pg17-bookworm`.

As portas estão vinculadas a `127.0.0.1`, e os dados ficam nos volumes nomeados `minio-data` e
`postgres-data`. O scraper usa a API na porta 9000; abrir o console da porta 9001 é opcional.
Desligar o Compose não afeta `discover`, mas faz `download`, `extract`, `chunk` e `embed` com backend
padrão falharem ao acessar o MinIO.

Para parar preservando dados:

```powershell
docker compose down
```

Para apagar deliberadamente todo o MinIO e PostgreSQL local:

```powershell
docker compose down --volumes
```

O último comando é destrutivo. Não o use para “corrigir” um conflito de integridade sem antes
inspecionar os dados.

A edição comunitária usada no Compose é uma imagem histórica adequada apenas a desenvolvimento
local isolado. O projeto comunitário do MinIO foi arquivado e releases posteriores passaram a
orientar build a partir do source; não use essa imagem como decisão de produção. Veja o
[repositório](https://github.com/minio/minio) e as
[releases oficiais](https://github.com/minio/minio/releases).

## Variáveis de ambiente

### Aplicação e scraper

| Variável | Padrão no exemplo | Obrigatória | Uso |
| --- | --- | --- | --- |
| `APP_ENV` | `development` | não | nome do ambiente |
| `LOG_LEVEL` | `INFO` | não | nível dos logs estruturados |
| `SCRAPER_CONCURRENCY` | `2` | não | tarefas simultâneas |
| `SCRAPER_DELAY_SECONDS` | `2` | não | intervalo mínimo por domínio |
| `SCRAPER_TIMEOUT_SECONDS` | `30` | não | timeout HTTP |
| `SCRAPER_MAX_RETRIES` | `3` | não | total de tentativas |
| `PDF_MAX_SIZE_BYTES` | `524288000` | não | limite de 500 MiB |
| `PDF_DOWNLOAD_CHUNK_SIZE_BYTES` | `1048576` | não | chunk de 1 MiB |
| `DOWNLOAD_TEMP_DIRECTORY` | `data/local-cache/downloads` | não | cache temporário |
| `EXTRACTION_CACHE_DIRECTORY` | `data/local-cache/extraction` | não | PDF validado e progresso local |
| `CHUNKING_CACHE_DIRECTORY` | `data/local-cache/chunking` | não | páginas validadas e progresso local do chunking |
| `CHUNK_TARGET_TOKENS` | `800` | não | tamanho preferido de um chunk |
| `CHUNK_MAX_TOKENS` | `900` | não | limite rígido de tokens estimados por chunk |
| `CHUNK_OVERLAP_TOKENS` | `120` | não | tokens estimados repetidos entre chunks adjacentes |
| `EMBEDDING_CACHE_DIRECTORY` | `data/local-cache/embeddings` | não | chunks validados e progresso dos embeddings |
| `VERTEX_AI_LOCATION` | `us-central1` | não | região do endpoint REST |
| `EMBEDDING_MODEL` | `text-multilingual-embedding-002` | não | modelo publicado do Vertex AI |
| `EMBEDDING_DIMENSIONS` | `768` | não | dimensão esperada e solicitada |
| `EMBEDDING_BATCH_SIZE` | `5` | não | máximo de chunks por requisição |
| `EMBEDDING_REQUEST_TIMEOUT_SECONDS` | `60` | não | timeout de cada batch |
| `EMBEDDING_MAX_ATTEMPTS` | `3` | não | tentativas somente para falhas transitórias |
| `EMBEDDING_RETRY_BASE_SECONDS` | `1` | não | base do backoff exponencial |
| `INDEXING_CACHE_DIRECTORY` | `data/local-cache/indexing` | não | entradas validadas e build local do índice |
| `INDEX_BUILD_BATCH_SIZE` | `256` | não | vetores normalizados e adicionados ao FAISS por lote |
| `API_HOST` | `127.0.0.1` | não | interface em que o Uvicorn escuta |
| `API_PORT` | `8000` | não | porta HTTP do backend |
| `RETRIEVAL_CACHE_DIRECTORY` | `data/local-cache/retrieval` | não | cópia validada do corpus carregado pela API |
| `RETRIEVAL_TOP_K` | `20` | não | quantidade padrão de candidatos retornados |
| `MIN_RETRIEVAL_SCORE` | `0.0` | não | menor similaridade cosseno aceita |

### Contrato comum de storage

| Variável | Padrão no exemplo | Obrigatória | Uso |
| --- | --- | --- | --- |
| `ARTIFACT_STORAGE_BACKEND` | `s3` | não | `s3` ou `gcs`; default `s3` |
| `STORAGE_BUCKET` | `fauna-rag` | sim para download | nome puro, sem esquema/caminho |
| `STORAGE_RAW_PREFIX` | `raw` | não | prefixo dos PDFs |
| `STORAGE_DOWNLOAD_MANIFEST_PREFIX` | `manifests/downloads` | não | prefixo dos manifestos |
| `STORAGE_PROCESSED_PREFIX` | `processed` | não | prefixo de páginas, chunks e embeddings |
| `STORAGE_EXTRACTION_MANIFEST_PREFIX` | `manifests/extractions` | não | manifestos da extração |
| `STORAGE_CHUNKING_MANIFEST_PREFIX` | `manifests/chunking` | não | manifestos do chunking |
| `STORAGE_EMBEDDING_MANIFEST_PREFIX` | `manifests/embeddings` | não | manifestos dos embeddings |
| `STORAGE_KNOWLEDGE_INDEX_PREFIX` | `indexes/knowledge` | não | versões imutáveis do índice e seu `latest.json` |
| `STORAGE_TIMEOUT_SECONDS` | `120` | não | timeout por operação |

Os aliases `STORAGE_BACKEND`, `S3_BUCKET`, `GCS_BUCKET`, `GCS_RAW_PREFIX`,
`GCS_DOWNLOAD_MANIFEST_PREFIX`, `GCS_KNOWLEDGE_INDEX_PREFIX` e `GCS_TIMEOUT_SECONDS` continuam
aceitos para compatibilidade, mas novos ambientes devem usar os nomes comuns.

### MinIO/S3

| Variável | Padrão no exemplo | Uso |
| --- | --- | --- |
| `MINIO_ROOT_USER` / `MINIO_ROOT_PASSWORD` | credenciais dev | servidor e inicialização |
| `MINIO_API_PORT` / `MINIO_CONSOLE_PORT` | `9000` / `9001` | portas do host |
| `S3_ENDPOINT_URL` | `http://127.0.0.1:9000` | endpoint MinIO; vazio no AWS S3 |
| `S3_REGION` | `us-east-1` | região de assinatura |
| `S3_ACCESS_KEY_ID` / `S3_SECRET_ACCESS_KEY` | credenciais dev | cliente do scraper |
| `S3_ADDRESSING_STYLE` | `path` | necessário para localhost |
| `S3_VERIFY_TLS` | `true` | verificação TLS quando aplicável |

O adapter usa a interface S3 padrão. Para AWS S3, defina `S3_ENDPOINT_URL=` explicitamente vazio
— apenas remover a variável faria o default voltar para o MinIO local —, use
`S3_ADDRESSING_STYLE=auto` e prefira a cadeia normal de credenciais/IAM em vez de segredos no
arquivo.

### Google Cloud e Vertex AI

| Variável | Padrão no exemplo | Uso |
| --- | --- | --- |
| `GOOGLE_CLOUD_PROJECT` | vazio | projeto obrigatório para `embed` e backend GCS |
| `GOOGLE_APPLICATION_CREDENTIALS` | vazio | caminho opcional; prefira ADC de usuário/workload |

O cliente resolve ADC somente quando um batch precisa ser enviado. Uma execução já concluída pode
retornar `unchanged` sem acessar credenciais ou Vertex AI. A conta precisa da permissão de predição
do Vertex AI e a API deve estar habilitada no projeto.

### PostgreSQL/pgvector

| Variável | Padrão no exemplo | Uso |
| --- | --- | --- |
| `POSTGRES_USER` | `fauna_rag` | usuário local |
| `POSTGRES_PASSWORD` | senha dev | senha local |
| `POSTGRES_DB` | `fauna_rag` | database inicial |
| `POSTGRES_PORT` | `5432` | porta do host |
| `DATABASE_URL` | URL local | conexão dos próximos marcos |

`DATABASE_URL` ainda não é consumida pelo código. O Marco 6 usa FAISS CPU; pgvector permanece
apenas como infraestrutura experimental e não recebe os embeddings deste pipeline.

## Troca futura para GCS

A escolha de provider ocorre somente em
[`storage/factory.py`](scraper/src/fauna_rag_scraper/storage/factory.py). Descoberta, download,
extração, chunking, embeddings e indexação usam o mesmo contrato de artefatos; portanto, não é necessário
reescrever o pipeline.

No `.env`:

```dotenv
ARTIFACT_STORAGE_BACKEND=gcs
STORAGE_BUCKET=seu-bucket-globalmente-unico
GOOGLE_CLOUD_PROJECT=seu-projeto-gcp
```

Para desenvolvimento, o caminho preferido é Application Default Credentials:

```powershell
gcloud auth application-default login
```

Quando houver um JSON de service account, não o cole no código, Compose, frontend, logs ou
repositório. Se for indispensável localmente, mantenha-o fora do Git e aponte por caminho absoluto:

```dotenv
GOOGLE_APPLICATION_CREDENTIALS=C:\caminho\fora-do-repositorio\fauna-rag.json
```

O manifesto de download usa schema v2 e nomes neutros:

```text
storage_provider
storage_uri
storage_version_token
storage_etag
storage_crc32c
```

O token é opaco: generation no GCS, VersionId para o PDF S3 e ETag para o CAS de `latest.json`.
ETag não é usado como hash de integridade; SHA-256 e CRC32C têm essa função. Snapshots GCS v1 são
lidos e migrados em memória, enquanto novas gravações são sempre v2.

## Artefatos

Locais:

```text
data/discoveries/documents-discovered.jsonl
data/manifests/documents-downloaded.jsonl
data/manifests/documents-extracted.jsonl
data/manifests/documents-chunked.jsonl
data/manifests/documents-embedded.jsonl
data/manifests/knowledge-index.json
data/local-cache/downloads/*.pdf.part
data/local-cache/extraction/<document_id>/<sha256>/source.pdf
data/local-cache/extraction/<document_id>/<sha256>/<extraction_version>/pages.jsonl
data/local-cache/extraction/<document_id>/<sha256>/<extraction_version>/checkpoint.json
data/local-cache/chunking/<document_id>/<sha256>/<extraction_version>/source-pages.jsonl
data/local-cache/chunking/<document_id>/<sha256>/<extraction_version>/<chunking_version>/chunks.jsonl
data/local-cache/chunking/<document_id>/<sha256>/<extraction_version>/<chunking_version>/checkpoint.json
data/local-cache/embeddings/<document_id>/<sha256>/<extraction_version>/<chunking_version>/source-chunks.jsonl
data/local-cache/embeddings/<document_id>/<sha256>/<extraction_version>/<chunking_version>/<embedding_version>/<model>/embeddings.jsonl
data/local-cache/embeddings/<document_id>/<sha256>/<extraction_version>/<chunking_version>/<embedding_version>/<model>/checkpoint.json
data/local-cache/indexing/inputs/<document_id>/<sha256>/<extraction_version>/<chunking_version>/<embedding_version>/<model>/source-chunks.jsonl
data/local-cache/indexing/inputs/<document_id>/<sha256>/<extraction_version>/<chunking_version>/<embedding_version>/<model>/source-embeddings.jsonl
data/local-cache/indexing/builds/<corpus_version>/<index_version>/knowledge.index
data/local-cache/indexing/builds/<corpus_version>/<index_version>/chunks.jsonl
data/local-cache/indexing/builds/<corpus_version>/<index_version>/vector-map.jsonl
data/local-cache/retrieval/<corpus_version>/<index_version>/knowledge.index
data/local-cache/retrieval/<corpus_version>/<index_version>/chunks.jsonl
data/local-cache/retrieval/<corpus_version>/<index_version>/vector-map.jsonl
```

No backend, com prefixos padrão:

```text
s3://<bucket>/raw/pdfs/<document_id>/<sha256>.pdf
s3://<bucket>/manifests/downloads/<document_id>/<sha256>.json
s3://<bucket>/manifests/downloads/<document_id>/latest.json
s3://<bucket>/processed/pages/<document_id>/<sha256>/<extraction_version>/pages.jsonl
s3://<bucket>/manifests/extractions/<document_id>/<sha256>/<extraction_version>.json
s3://<bucket>/manifests/extractions/<document_id>/latest.json
s3://<bucket>/processed/chunks/<document_id>/<sha256>/<extraction_version>/<chunking_version>/chunks.jsonl
s3://<bucket>/manifests/chunking/<document_id>/<sha256>/<extraction_version>/<chunking_version>.json
s3://<bucket>/manifests/chunking/<document_id>/latest.json
s3://<bucket>/processed/embeddings/<document_id>/<sha256>/<extraction_version>/<chunking_version>/<embedding_version>/<model>/embeddings.jsonl
s3://<bucket>/manifests/embeddings/<document_id>/<sha256>/<extraction_version>/<chunking_version>/<embedding_version>/<model>.json
s3://<bucket>/manifests/embeddings/<document_id>/latest.json
s3://<bucket>/indexes/knowledge/versions/<corpus_version>/<index_version>/knowledge.index
s3://<bucket>/indexes/knowledge/versions/<corpus_version>/<index_version>/chunks.jsonl
s3://<bucket>/indexes/knowledge/versions/<corpus_version>/<index_version>/vector-map.jsonl
s3://<bucket>/indexes/knowledge/versions/<corpus_version>/<index_version>/manifest.json
s3://<bucket>/indexes/knowledge/latest.json
```

No GCS, a estrutura é igual e o esquema da URI muda para `gs://`.

O PDF, `pages.jsonl`, `chunks.jsonl`, `embeddings.jsonl`, os arquivos do índice e os manifestos
identificados por SHA/versão/modelo são imutáveis. Os ponteiros `latest.json` podem mudar; o de
download mantém o CAS existente, enquanto os demais são gravados somente depois que seus dados e
manifestos versionados foram escritos e validados. Uma colisão versionada só é aceita quando
tamanho e hash, além dos campos determinísticos do manifesto, continuam coerentes.

## Testes

Principais grupos:

```text
test_clients.py              retry e política de rota do fallback com fakes
test_download_client.py      streaming, PDF, limites, hashes e HTTP condicional
test_download_service.py     idempotência e orquestração
test_s3_storage.py           contrato S3/MinIO com fake
test_gcs_storage.py          contrato GCS com fake
test_storage_factory.py      seleção plug-and-play e passagem de configuração
test_extraction_cache.py     cache por hash, CRC32C, tamanho, assinatura e temporários
test_extraction_extractor.py índices físicos, labels, texto, página vazia e normalização
test_extraction_io.py        JSONL incremental, linha parcial, checkpoint e reconciliação
test_extraction_service.py   retomada, falhas isoladas, publicação e idempotência semântica
test_extraction_cli.py       seleção, `--force`, snapshot e códigos de saída
test_chunking_chunker.py     limites, overlap, parágrafos, espécies e determinismo
test_chunking_models.py      invariantes de citação, checkpoint, contadores e configuração
test_chunking_cache.py       cache de páginas por hash/tamanho e temporários
test_chunking_io.py          JSONL incremental, linha parcial, checkpoint e reconciliação
test_chunking_service.py     retomada, páginas ignoradas, publicação e idempotência semântica
test_chunking_cli.py         seleção, `--force`, snapshot e códigos de saída
test_embedding_client.py     contrato REST, autenticação falsa, respostas e falhas transitórias
test_embedding_models.py     dimensão, finitude, progresso e cobertura integral dos chunks
test_embedding_cache.py      cache de chunks por hash/tamanho e temporários
test_embedding_io.py         JSONL incremental, linha parcial, checkpoint e reconciliação
test_embedding_service.py    batches, retry, retomada, truncamento, publicação e idempotência
test_embedding_cli.py        seleção, `--force`, snapshot e códigos de saída
test_indexing_builder.py     alinhamento, normalização, FAISS exato e reconstrução
test_indexing_cache.py       cache de chunks/embeddings por hash/tamanho e temporários
test_indexing_models.py      identidade canônica, ordenação e homogeneidade do corpus
test_indexing_service.py     publicação, `latest`, convergência e integridade remota
test_indexing_cli.py         seleção, `--force`, snapshot e códigos de saída
test_retrieval_loader.py     startup, cache, hashes, alinhamento e reconstrução FAISS
test_retrieval_service.py    embedding de query, scores, filtros, threshold e retry
test_api.py                  health, readiness, schemas HTTP e mapeamento de falhas
test_minio_integration.py    download até retrieval contra container real, opt-in; Vertex falso
test_cli.py                  códigos de saída, seleção e snapshots
```

Para iterar apenas no pipeline e no backend:

```powershell
uv run pytest scraper/tests/test_clients.py `
  scraper/tests/test_download_client.py `
  scraper/tests/test_download_service.py `
  scraper/tests/test_s3_storage.py `
  scraper/tests/test_gcs_storage.py `
  scraper/tests/test_extraction_cache.py `
  scraper/tests/test_extraction_extractor.py `
  scraper/tests/test_extraction_io.py `
  scraper/tests/test_extraction_service.py `
  scraper/tests/test_extraction_cli.py `
  scraper/tests/test_chunking_chunker.py `
  scraper/tests/test_chunking_models.py `
  scraper/tests/test_chunking_cache.py `
  scraper/tests/test_chunking_io.py `
  scraper/tests/test_chunking_service.py `
  scraper/tests/test_chunking_cli.py `
  scraper/tests/test_embedding_client.py `
  scraper/tests/test_embedding_models.py `
  scraper/tests/test_embedding_cache.py `
  scraper/tests/test_embedding_io.py `
  scraper/tests/test_embedding_service.py `
  scraper/tests/test_embedding_cli.py `
  scraper/tests/test_indexing_builder.py `
  scraper/tests/test_indexing_cache.py `
  scraper/tests/test_indexing_models.py `
  scraper/tests/test_indexing_service.py `
  scraper/tests/test_indexing_cli.py `
  scraper/tests/test_cli.py `
  backend/tests
```

`python -m compileall backend/src backend/tests scraper/src scraper/tests` verifica somente sintaxe;
não substitui pytest,
Ruff ou Pyright. A suíte não abre Scrapling/Patchright reais contra a internet; use o comando
`discover` da seção de execução como smoke manual da fonte. O Vertex AI também é sempre falso na
suíte; use `embed` explicitamente para um smoke cobrado. Instale Chromium antes se quiser garantir
que um eventual fallback JavaScript possa abrir.

## Códigos de saída

| Código | Significado |
| ---: | --- |
| `0` | estágio concluído sem falhas |
| `1` | configuração, entrada, filesystem, rede, validação ou storage falhou |
| `2` | argumentos inválidos |
| `130` | interrupção pelo usuário |

O snapshot local só é substituído atomicamente quando o estágio inteiro termina sem falhas.
Artefatos já enviados antes de uma falha são reconciliados de forma idempotente na próxima
execução.

## Troubleshooting

### Docker CLI existe, mas o engine não responde

Inicie o Docker Desktop e espere o engine Linux ficar pronto. Depois rode:

```powershell
docker version
.\scripts\dev-up.ps1
```

Erro envolvendo `DockerDesktopLinuxEngine` ou named pipe inexistente significa que apenas a CLI
está instalada/aberta; o daemon ainda não está disponível.

### `download` não conecta em `127.0.0.1:9000`

O backend padrão é MinIO/S3. Inicie o Docker Desktop e rode:

```powershell
.\scripts\dev-up.ps1
docker compose ps -a
```

MinIO e PostgreSQL devem estar `healthy`, e `minio-init` deve estar em `Exited (0)`. Se você
pretendia usar GCS, confirme `ARTIFACT_STORAGE_BACKEND=gcs` e as credenciais ADC em vez de subir
o Compose.

### `minio-init` falhou

```powershell
docker compose logs minio
docker compose logs minio-init
```

Confirme que `MINIO_ROOT_*` e `S3_*_KEY` representam o mesmo usuário/senha no ambiente local.
Depois de corrigir, execute `docker compose up -d` novamente.

### A extensão `vector` não apareceu

Scripts em `/docker-entrypoint-initdb.d` só executam quando o volume PostgreSQL está vazio. A
migration é idempotente e pode ser aplicada sem apagar dados:

```powershell
docker compose exec -T postgres sh -lc 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "CREATE EXTENSION IF NOT EXISTS vector;"'
```

### Dependências Python não sincronizam

Revise proxy e acesso ao índice Python. Não conclua que a suíte passou apenas porque `compileall`
funcionou.

### Patchright/Chromium não encontrado

```powershell
uv run patchright install chromium
```

O navegador não é necessário para páginas que o Scrapling estático consegue extrair.

### `embed` informa erro de ADC, projeto ou Vertex AI

Confirme o projeto, habilite a API Vertex AI e renove ADC:

```powershell
$env:GOOGLE_CLOUD_PROJECT = "seu-projeto-gcp"
gcloud auth application-default login
gcloud services enable aiplatform.googleapis.com --project $env:GOOGLE_CLOUD_PROJECT
```

HTTP 400/401/403 não é repetido automaticamente. Revise modelo, dimensão, região, API e IAM. HTTP
408/429 e 5xx são repetidos até `EMBEDDING_MAX_ATTEMPTS`. O pipeline nunca inclui o texto do chunk
na mensagem de erro ou nos logs.

### Conflito de integridade

Não remova o objeto automaticamente. Confirme endpoint, bucket, prefixos, document_id, tamanho,
SHA-256, CRC32C, Content-Type e metadata. O pipeline falha de propósito em vez de sobrescrever um
artefato divergente.

## Segurança operacional

- mantenha `.env`, chaves e artefatos locais fora do Git;
- use as credenciais do exemplo somente em localhost;
- não exponha as portas do Compose em `0.0.0.0`;
- não amplie allowlists apenas para fazer uma página renderizar;
- não contorne CAPTCHA, autenticação ou bloqueio explícito;
- não registre HTML, PDF, query strings ou credenciais;
- use IAM no menor escopo e credenciais de workload em produção;
- trate os PDFs como entrada não confiável nos próximos marcos.
