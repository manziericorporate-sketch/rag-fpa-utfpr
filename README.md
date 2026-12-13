# Assistente RAG para Consulta a Documento PDF — UTFPR

Projeto Final da disciplina **Técnicas de Adaptação de LLMs: RAG e Fine-Tuning**
(Especialização em IA Generativa Aplicada — UTFPR). Aluno: Paulo.

Esta versão é o **esqueleto da interface em Streamlit** pedido no Anexo I do enunciado:
chat com turnos independentes, barra lateral, cache do pipeline, tratamento de erros,
indicadores de carregamento e seções expansíveis para trechos e métricas.
Os requisitos **R1 a R6** estão como *stubs* (funções com retorno fictício) marcados
com `IMPLEMENTAR Rx` no `app.py`.

## Documento-base

- **FP&A na Prática — 50 KPIs** (guia dos 50 principais indicadores financeiros), em português, 59 páginas.
- O PDF original era uma impressão em imagem, sem texto extraível. Ele foi transcrito para
  `FPA_na_Pratica_50_KPIs.pdf`: texto real, fórmulas com "÷" e "×", colunas em ordem
  e as mesmas 59 páginas do original (a numeração de páginas serve como metadado no R3).
- O link do PDF fica na constante `PDF_URL`, no topo do `app.py`.

## Estrutura

```
app.py                       # aplicação Streamlit (esqueleto + stubs R1–R6)
requirements.txt             # dependências da estrutura
utfpr_logo.png               # logo exibido no canto superior esquerdo
FPA_na_Pratica_50_KPIs.pdf   # documento-base (texto transcrito)
```

## Pré-requisitos e instalação

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Credenciais (nunca no código-fonte)

Local:

```bash
export GEMINI_API_KEY="sua-chave"        # Windows PowerShell: $env:GEMINI_API_KEY="sua-chave"
```

Streamlit Community Cloud: em *App settings → Secrets*:

```toml
GEMINI_API_KEY = "sua-chave"
```

O `app.py` copia o valor de `st.secrets` para `os.environ`, que é onde o cliente
`genai.Client()` (R5) vai buscá-lo.

## Execução

```bash
streamlit run app.py
```

## Onde implementar cada requisito (`app.py`)

| Requisito | Função / constante |
|---|---|
| R1 — Modelo de embedding | `carregar_modelo_embedding()` |
| R2 — Chunking (janelamento) e parâmetros | `gerar_chunks()` |
| R3 — Pinecone + metadados | `indice_vetorial_existe()`, `conectar_indice_vetorial()`, `indexar_chunks()` |
| R4 — Top-k | `TOP_K` e `recuperar_contexto()` |
| R5 — Prompt e geração com Gemini | `gerar_resposta_fundamentada()` |
| R6 — Avaliação (TruLens ou Ragas) | `avaliar_resposta()` |

A preparação do documento (download e extração de texto) está em `carregar_texto_pdf()`.
O cache fica em `inicializar_pipeline()` (`st.cache_resource`) e a execução de cada
turno, isolada, em `executar_pipeline_rag()`.
