# FaunaRAG Brasil

Pipeline de ingestão para uma futura plataforma RAG sobre a fauna brasileira. O repositório segue
o [PRD](PRD_FaunaRAG_Brasil.md) por marcos e, neste momento, entrega a descoberta e o download
confiável de PDFs oficiais.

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
| 3 — Base vetorial | Infra pronta | PostgreSQL 17 + pgvector 0.8.5 no Compose; extração, chunking e embeddings ainda não começaram |
| 3 a 6 — Extração ao índice | Não iniciado | PyMuPDF, checkpoints, chunking e vetorização |
| 7 a 13 — API, frontend e deploy | Não iniciado | retrieval, geração, cache, React, avaliação e Cloud Run |

“Scraper implementado” aqui significa que o fluxo e suas garantias estão no código e possuem
testes unitários. A validação real do MinIO é opt-in e está descrita abaixo. O adapter GCS está
pronto para receber credenciais via ADC, mas não deve ser considerado validado no projeto do
Google Cloud até esse smoke test ser executado.

### Validação executada neste workspace

Em 15 de julho de 2026:

- a suíte coletou 141 testes: 139 passaram e os 2 testes MinIO opt-in foram ignorados na execução
  comum;
- os 2 testes de integração passaram separadamente contra o MinIO real;
- Ruff, o check de formatação e Pyright passaram;
- o Chromium do Patchright abriu e renderizou uma página de smoke;
- a descoberta real do ICMBio respondeu 200 e encontrou os 7 volumes sem fallback de browser;
- os 7 PDFs foram validados e publicados no MinIO, totalizando 147.573.647 bytes;
- o bucket ficou com 7 PDFs, 7 manifestos imutáveis e 7 arquivos `latest.json` coerentes com o
  snapshot local;
- uma segunda execução completa terminou com `downloaded_count=0`, `unchanged_count=7` e
  `manifest_count=7`.

A página oficial atual funcionou pelo Scrapling estático. O Patchright permanece como fallback e o
Chromium real passou no smoke local. Sites externos podem mudar; repita os comandos de descoberta e
download antes de iniciar os próximos estágios de processamento.

O corpus configurado neste momento é a página oficial do Livro Vermelho do ICMBio. Portanto,
“coleta completa” significa os 7 volumes descobertos nessa página; o scraper não percorre todo o
portal do ICMBio. Novas coleções devem ser cadastradas explicitamente em `config/sources.yaml`.
A fonte atual também define `expected_min_documents: 7`: se o site devolver menos documentos, o
comando falha e preserva o último snapshot válido.

## Por onde começar a ler o código

Esta ordem acompanha a execução real:

1. [`cli.py`](scraper/src/fauna_rag_scraper/cli.py) — comandos `discover` e `download`, composição
   dos serviços e escrita dos snapshots.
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
9. [`scraper/tests`](scraper/tests) — exemplos executáveis das garantias e dos casos de falha.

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

GCP não é necessário para o fluxo local com MinIO. PostgreSQL/pgvector já sobe localmente, mas o
scraper atual ainda não grava vetores.

## Preciso ativar o Docker Compose?

| Operação | Compose necessário? | Motivo |
| --- | --- | --- |
| `uv sync`, Ruff, Pyright e testes comuns | não | não dependem de MinIO/PostgreSQL |
| `discover` | não | acessa somente as páginas oficiais |
| fallback Patchright | não | precisa do Chromium, não de containers |
| `download` com backend padrão `s3` | sim | publica PDFs e manifestos no MinIO local |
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

### 10. Rode os testes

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

A suíte comum não acessa internet, Chromium, MinIO nem GCS.

## Infraestrutura Docker

O [`compose.yaml`](compose.yaml) fixa:

- `minio/minio:RELEASE.2025-09-07T16-13-09Z`;
- `minio/mc:RELEASE.2025-08-13T08-35-41Z`;
- `pgvector/pgvector:0.8.5-pg17-bookworm`.

As portas estão vinculadas a `127.0.0.1`, e os dados ficam nos volumes nomeados `minio-data` e
`postgres-data`. O scraper usa a API na porta 9000; abrir o console da porta 9001 é opcional.
Desligar o Compose não afeta `discover`, mas faz o `download` padrão falhar ao publicar no MinIO.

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

### Contrato comum de storage

| Variável | Padrão no exemplo | Obrigatória | Uso |
| --- | --- | --- | --- |
| `ARTIFACT_STORAGE_BACKEND` | `s3` | não | `s3` ou `gcs`; default `s3` |
| `STORAGE_BUCKET` | `fauna-rag` | sim para download | nome puro, sem esquema/caminho |
| `STORAGE_RAW_PREFIX` | `raw` | não | prefixo dos PDFs |
| `STORAGE_DOWNLOAD_MANIFEST_PREFIX` | `manifests/downloads` | não | prefixo dos manifestos |
| `STORAGE_TIMEOUT_SECONDS` | `120` | não | timeout por operação |

Os aliases `STORAGE_BACKEND`, `S3_BUCKET`, `GCS_BUCKET`, `GCS_RAW_PREFIX`,
`GCS_DOWNLOAD_MANIFEST_PREFIX` e `GCS_TIMEOUT_SECONDS` continuam aceitos para compatibilidade,
mas novos ambientes devem usar os nomes comuns.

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

### PostgreSQL/pgvector

| Variável | Padrão no exemplo | Uso |
| --- | --- | --- |
| `POSTGRES_USER` | `fauna_rag` | usuário local |
| `POSTGRES_PASSWORD` | senha dev | senha local |
| `POSTGRES_DB` | `fauna_rag` | database inicial |
| `POSTGRES_PORT` | `5432` | porta do host |
| `DATABASE_URL` | URL local | conexão dos próximos marcos |

`DATABASE_URL` ainda não é consumida pelo código. Ela já está reservada para a implementação de
extração/indexação.

## Troca futura para GCS

A escolha de provider ocorre somente em
[`storage/factory.py`](scraper/src/fauna_rag_scraper/storage/factory.py). O serviço, os modelos de
execução e a CLI usam `ArtifactStorage`; portanto, não é necessário reescrever o scraper.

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
data/local-cache/downloads/*.pdf.part
```

No backend, com prefixos padrão:

```text
s3://<bucket>/raw/pdfs/<document_id>/<sha256>.pdf
s3://<bucket>/manifests/downloads/<document_id>/<sha256>.json
s3://<bucket>/manifests/downloads/<document_id>/latest.json
```

No GCS, a estrutura é igual e o esquema da URI muda para `gs://`.

O PDF e o manifesto por SHA são imutáveis. `latest.json` pode mudar, mas apenas com um token CAS
obtido na leitura anterior. Uma colisão só é aceita quando tamanho, tipo, hash/CRC e metadados do
artefato continuam coerentes.

## Testes

Principais grupos:

```text
test_clients.py              retry e política de rota do fallback com fakes
test_download_client.py      streaming, PDF, limites, hashes e HTTP condicional
test_download_service.py     idempotência e orquestração
test_s3_storage.py           contrato S3/MinIO com fake
test_gcs_storage.py          contrato GCS com fake
test_storage_factory.py      seleção plug-and-play e passagem de configuração
test_minio_integration.py    contrato contra container real, opt-in
test_cli.py                  códigos de saída, seleção e snapshots
```

Para iterar apenas no scraper/storage:

```powershell
uv run pytest scraper/tests/test_clients.py `
  scraper/tests/test_download_client.py `
  scraper/tests/test_download_service.py `
  scraper/tests/test_s3_storage.py `
  scraper/tests/test_gcs_storage.py `
  scraper/tests/test_cli.py
```

`python -m compileall scraper/src scraper/tests` verifica somente sintaxe; não substitui pytest,
Ruff ou Pyright. A suíte não abre Scrapling/Patchright reais contra a internet; use o comando
`discover` da seção de execução como smoke manual da fonte. Instale Chromium antes se quiser
garantir que um eventual fallback JavaScript possa abrir.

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
