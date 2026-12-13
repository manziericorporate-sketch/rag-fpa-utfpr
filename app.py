"""
===============================================================================
 UTFPR — Especialização em Inteligência Artificial Generativa Aplicada
 Disciplina: Técnicas de Adaptação de LLMs: RAG e Fine-Tuning
 Projeto Final: Sistema Conversacional com RAG sobre Documento PDF em Streamlit
 Aluno: Paulo
===============================================================================

ESTRUTURA (ESQUELETO) DA APLICAÇÃO — conforme o ANEXO I do enunciado.

Este arquivo entrega SOMENTE a interface em Streamlit e o fluxo modular da
aplicação. Os requisitos R1 a R6 do pipeline RAG NÃO estão implementados aqui:
cada um tem uma função própria (stub) com assinatura tipada, retorno fictício
(placeholder) e um bloco de comentários "IMPLEMENTAR Rx" indicando o ponto
exato onde o aluno fará a implementação.

    R1 -> carregar_modelo_embedding()
    R2 -> gerar_chunks()
    R3 -> indice_vetorial_existe(), conectar_indice_vetorial(), indexar_chunks()
    R4 -> TOP_K + recuperar_contexto()
    R5 -> gerar_resposta_fundamentada()
    R6 -> avaliar_resposta()

Fluxo de dados de cada turno (sem histórico conversacional):
    Pergunta do usuário (string isolada)
      -> executar_pipeline_rag(pergunta)            [execução independente]
         -> recuperar_contexto()  (R4)
         -> gerar_resposta_fundamentada()  (R5)
         -> avaliar_resposta()  (R6)
      -> resposta (string com referências) + metadados dos trechos + métricas
      -> anexação ao st.session_state APENAS para renderização visual.

Execução:  streamlit run app.py
===============================================================================
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import streamlit as st

# =============================================================================
# 0. CONFIGURAÇÕES GERAIS (constantes no topo do código)
# =============================================================================

# Link (URL) do documento PDF escolhido pelo aluno.
# Documento-base: "FP&A na Prática — 50 KPIs" (guia dos 50 principais indicadores
# financeiros, em português). O PDF fica na raiz do repositório no GitHub e o
# link abaixo é o endereço "raw" (público) do arquivo.
PDF_URL: str = (
    "https://raw.githubusercontent.com/manziericorporate-sketch/"
    "rag-fpa-utfpr/main/FPA_na_Pratica_50_KPIs.pdf"
)

# Logo da UTFPR exibido no canto superior esquerdo da aplicação.
LOGO_UTFPR: Path = Path(__file__).parent / "utfpr_logo.png"

# Estratégia de chunking escolhida pelo aluno para o R2 (apenas o rótulo; a
# implementação e os parâmetros ficam a cargo do aluno — ver gerar_chunks()).
ESTRATEGIA_CHUNKING: str = "janelamento"

# -----------------------------------------------------------------------------
# R4 — Número de chunks recuperados a cada consulta (top-k).
# IMPLEMENTAR R4: defina aqui o valor de top-k escolhido e justifique-o
# (tamanho dos chunks do R2 x janela de contexto do Gemini x precisão).
# O valor abaixo é apenas um placeholder para a interface rodar.
# -----------------------------------------------------------------------------
TOP_K: int = 2  # placeholder — substituir pela escolha do aluno (R4)

# Nome da variável de ambiente com a chave do Gemini (SDK google-genai).
# A chave NUNCA deve ser escrita no código-fonte.
NOME_VARIAVEL_CHAVE: str = "GEMINI_API_KEY"


# =============================================================================
# 1. ESTRUTURAS DE DADOS (contratos entre as etapas do pipeline)
# =============================================================================

@dataclass
class Trecho:
    """Um chunk do documento recuperado como contexto para a resposta."""

    id: str                      # identificador do chunk (ex.: "chunk_01")
    texto: str                   # conteúdo textual do chunk
    similaridade: float          # score devolvido pelo banco vetorial
    metadados: dict[str, Any] = field(default_factory=dict)  # página, seção, fonte...


@dataclass
class Avaliacao:
    """Métricas de avaliação da resposta (R6 — TruLens ou Ragas)."""

    fidelidade: float | None = None            # faithfulness / groundedness
    pertinencia_busca: float | None = None     # context relevance
    pertinencia_resposta: float | None = None  # answer relevance
    alucinacao: float | None = None            # ex.: 1 - fidelidade
    framework: str = "não implementado"        # "TruLens" ou "Ragas"
    observacao: str = ""


@dataclass
class ResultadoRAG:
    """Saída completa de um turno do pipeline RAG."""

    resposta: str
    trechos: list[Trecho]
    avaliacao: Avaliacao
    tempo_segundos: float = 0.0


@dataclass
class PipelineRAG:
    """Recursos carregados UMA única vez e reaproveitados entre as perguntas."""

    pdf_url: str
    modelo_embedding: Any          # objeto do modelo de embedding (R1)
    indice_vetorial: Any           # referência ao índice no Pinecone (R3)
    total_chunks: int = 0
    status: str = ""


# =============================================================================
# 2. CREDENCIAIS
# =============================================================================

def carregar_credenciais() -> bool:
    """
    Copia a GEMINI_API_KEY de st.secrets (Streamlit Community Cloud) para a
    variável de ambiente, caso ainda não exista. O cliente genai.Client(),
    a ser criado pelo aluno no R5, lerá a chave via
    os.environ.get("GEMINI_API_KEY").

    Retorna True se a chave estiver disponível no ambiente.
    """
    if not os.environ.get(NOME_VARIAVEL_CHAVE):
        try:
            if NOME_VARIAVEL_CHAVE in st.secrets:
                os.environ[NOME_VARIAVEL_CHAVE] = str(st.secrets[NOME_VARIAVEL_CHAVE])
        except Exception:
            # Sem arquivo secrets.toml: segue sem a chave (tratado na interface).
            pass
    return bool(os.environ.get(NOME_VARIAVEL_CHAVE))


# =============================================================================
# 3. STUBS DO PIPELINE RAG (R1 a R6) — espaços reservados para o aluno
# =============================================================================

def carregar_modelo_embedding() -> Any:
    """
    ===================================================================
    IMPLEMENTAR R1 — Escolha e carregamento do modelo de embedding
    ===================================================================
    - Escolher um modelo adequado ao IDIOMA (português) e ao DOMÍNIO
      (finanças / FP&A) do documento PDF.
    - Carregar/configurar o modelo e retornar o objeto que gera os vetores.
    - A dimensão do vetor desse modelo define a dimensão do índice (R3).
    - Justificar a escolha no vídeo.

    Retorno atual: placeholder (None).
    """
    return None  # placeholder R1


def carregar_texto_pdf(pdf_url: str) -> tuple[str, list[dict[str, Any]]]:
    """
    Preparação do documento: baixar o PDF a partir de PDF_URL e extrair o
    texto, mantendo um mapa de páginas/seções para os metadados do R3.

    OBSERVAÇÃO: o PDF publicado no repositório já tem texto real (transcrito do
    original em imagem), com 59 páginas na mesma numeração do original.

    Retorno atual: placeholder (texto vazio e mapa vazio).
    """
    return "", []  # placeholder — leitura do PDF a ser implementada pelo aluno


def gerar_chunks(texto: str, mapa_paginas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    ===================================================================
    IMPLEMENTAR R2 — Estratégia de chunking e parâmetros
    ===================================================================
    Estratégia escolhida pelo aluno: JANELAMENTO (janela deslizante).
    - Definir os parâmetros da estratégia (tamanho do chunk e
      sobreposição/overlap) e justificá-los em função do modelo de
      embedding do R1 (limite de tokens de entrada) e da estrutura do PDF
      (um indicador por página: "O que mede", "Fórmula", "Exemplo de
      Cálculo", "Interpretação Gerencial").
    - Cada chunk deve carregar os dados necessários para os metadados do
      R3 (ex.: id do chunk, página, seção/indicador, intervalo de
      caracteres, origem).
    - Informar no vídeo o número de chunks e o tamanho médio obtidos.

    Retorno atual: placeholder (lista vazia).
    """
    return []  # placeholder R2


def indice_vetorial_existe() -> bool:
    """
    ===================================================================
    IMPLEMENTAR R3 (parte 1) — Verificar se o índice já existe no Pinecone
    ===================================================================
    - Verificar se o índice/namespace já existe e já contém vetores, para
      REAPROVEITÁ-LO e não reindexar o PDF a cada execução.

    Retorno atual: placeholder (False).
    """
    return False  # placeholder R3


def conectar_indice_vetorial() -> Any:
    """
    ===================================================================
    IMPLEMENTAR R3 (parte 2) — Conectar ao índice do banco vetorial Pinecone
    ===================================================================
    - Criar (se necessário) e conectar ao índice no Pinecone, com a
      dimensão do modelo de embedding (R1) e a métrica de similaridade
      escolhida. A chave do Pinecone deve vir de variável de ambiente /
      st.secrets, nunca do código-fonte.

    Retorno atual: placeholder (None).
    """
    return None  # placeholder R3


def indexar_chunks(
    chunks: list[dict[str, Any]],
    modelo_embedding: Any,
    indice_vetorial: Any,
) -> int:
    """
    ===================================================================
    IMPLEMENTAR R3 (parte 3) — Armazenar chunks + vetores + METADADOS
    ===================================================================
    - Gerar os vetores dos chunks com o modelo do R1.
    - Fazer o upsert no Pinecone preservando os metadados necessários
      para referenciar os trechos na resposta (ex.: id do chunk, número
      da página, seção/indicador, texto e origem/URL do PDF).

    Retorno atual: placeholder (quantidade de chunks recebida).
    """
    return len(chunks)  # placeholder R3


def recuperar_contexto(pergunta: str, pipeline: PipelineRAG, top_k: int = TOP_K) -> list[Trecho]:
    """
    ===================================================================
    IMPLEMENTAR R4 — Recuperação de contexto (top-k)
    ===================================================================
    - Vetorizar a pergunta com o MESMO modelo do R1.
    - Consultar o índice do Pinecone (R3) retornando os top_k chunks mais
      similares, com seus metadados.
    - Converter cada resultado em um objeto Trecho.

    Retorno atual: trechos FICTÍCIOS apenas para testar a interface.
    """
    fonte = pipeline.pdf_url
    ficticios = [
        Trecho(
            id="chunk_01",
            texto=f"[Placeholder R4] Trecho fictício recuperado para a consulta: '{pergunta}'.",
            similaridade=0.91,
            metadados={"pagina": 1, "secao": "Introdução (simulado)", "fonte": fonte},
        ),
        Trecho(
            id="chunk_02",
            texto="[Placeholder R4] Segundo trecho fictício com metadados de "
                  "localização no PDF para teste da área expansível de referências.",
            similaridade=0.84,
            metadados={"pagina": 4, "secao": "Indicadores (simulado)", "fonte": fonte},
        ),
    ]
    return ficticios[:top_k]  # placeholder R4


def gerar_resposta_fundamentada(pergunta: str, trechos: list[Trecho]) -> str:
    """
    ===================================================================
    IMPLEMENTAR R5 — Engenharia de prompt e geração com o LLM Gemini
    ===================================================================
    - SDK previsto: google-genai, com cliente genai.Client() autenticado
      pela variável de ambiente os.environ.get("GEMINI_API_KEY").
    - Definir o prompt que obrigue o modelo a responder EXCLUSIVAMENTE com
      base nos `trechos` recebidos, a recusar/sinalizar quando a
      informação não constar no contexto e a citar explicitamente os
      trechos usados (ex.: [chunk_01, pág. 1]).

    GARANTIA DE INDEPENDÊNCIA ENTRE CHAMADAS:
    - Esta função recebe SOMENTE a pergunta atual e os trechos recuperados
      para ela. NÃO recebe st.session_state nem mensagens anteriores.
    - Cada chamada ao Gemini deve ser única e isolada (generate_content
      com um único conteúdo); não usar objetos de chat com histórico.

    Retorno atual: texto SIMULADO apenas para testar a interface.
    """
    referencias = ", ".join(
        f"[{t.id}, pág. {t.metadados.get('pagina', '?')}]" for t in trechos
    )
    return (
        "**[Resposta Simulada — Espaço Reservado para R5]**\n\n"
        f"Pergunta processada de forma independente (sem histórico): *\"{pergunta}\"*\n\n"
        "Após a implementação de **R5**, esta resposta será gerada pelo LLM Gemini "
        "exclusivamente a partir do contexto recuperado em **R4**, incluindo citações "
        f"explícitas aos trechos do documento PDF (ex.: `{referencias or '[chunk_01, pág. 1]'}`)."
    )  # placeholder R5


def avaliar_resposta(pergunta: str, resposta: str, trechos: list[Trecho]) -> Avaliacao:
    """
    ===================================================================
    IMPLEMENTAR R6 — Avaliação da resposta (TruLens ou Ragas)
    ===================================================================
    - Integrar o framework TruLens OU Ragas para medir, a cada resposta:
        * fidelidade (faithfulness / groundedness);
        * pertinência da busca (context relevance);
        * pertinência da resposta (answer relevance);
        * alucinação.
    - Opcional: definir gabaritos (ground truth) para perguntas de teste.
    - Recebe apenas os dados do turno atual (pergunta, resposta, trechos).

    Retorno atual: métricas FICTÍCIAS (None) apenas para a interface.
    """
    return Avaliacao(
        framework="não implementado (placeholder R6)",
        observacao="As métricas serão calculadas após a implementação do R6.",
    )  # placeholder R6


# =============================================================================
# 4. INICIALIZAÇÃO DO PIPELINE COM CACHE (executa UMA vez por processo)
# =============================================================================

@st.cache_resource(show_spinner=False)
def inicializar_pipeline(pdf_url: str) -> PipelineRAG:
    """
    Prepara os recursos pesados uma única vez (st.cache_resource): modelo de
    embedding (R1) e índice vetorial (R3). Se o índice já existir no
    Pinecone, ele é REAPROVEITADO e o PDF não é reprocessado.

    O cache é indexado pelo argumento pdf_url: trocar o PDF_URL no código
    gera um novo cache automaticamente.
    """
    modelo = carregar_modelo_embedding()          # R1
    indice = conectar_indice_vetorial()            # R3

    if indice_vetorial_existe():                   # R3 — reaproveita
        return PipelineRAG(pdf_url, modelo, indice, status="Índice existente reaproveitado.")

    texto, mapa = carregar_texto_pdf(pdf_url)      # leitura do PDF
    chunks = gerar_chunks(texto, mapa)             # R2
    total = indexar_chunks(chunks, modelo, indice)  # R3
    return PipelineRAG(
        pdf_url, modelo, indice, total_chunks=total,
        status="Base vetorial inicializada nesta sessão.",
    )


# =============================================================================
# 5. EXECUÇÃO DE UM TURNO (independente, sem histórico)
# =============================================================================

def executar_pipeline_rag(pergunta: str, pipeline: PipelineRAG) -> ResultadoRAG:
    """
    Executa o pipeline RAG para UMA pergunta isolada.

    Recebe apenas a string da pergunta atual e os recursos em cache.
    Nenhuma mensagem anterior (st.session_state) é lida ou repassada ao LLM:
    cada turno é totalmente independente.
    """
    inicio = time.perf_counter()
    trechos = recuperar_contexto(pergunta, pipeline, top_k=TOP_K)   # R4
    resposta = gerar_resposta_fundamentada(pergunta, trechos)       # R5
    avaliacao = avaliar_resposta(pergunta, resposta, trechos)       # R6
    return ResultadoRAG(resposta, trechos, avaliacao, time.perf_counter() - inicio)


# =============================================================================
# 6. COMPONENTES DE INTERFACE
# =============================================================================

def formatar_metrica(valor: float | None) -> str:
    return "—" if valor is None else f"{valor:.2f}"


def renderizar_trechos(trechos: list[dict[str, Any]]) -> None:
    """Expander com os trechos/referências que compuseram o contexto."""
    with st.expander("Trechos e referências do documento (Contexto recuperado)"):
        if not trechos:
            st.caption("Nenhum trecho recuperado.")
        for i, t in enumerate(trechos, start=1):
            st.markdown(
                f"**Trecho {i} — ID** `{t['id']}` | **Similaridade:** `{t['similaridade']:.4f}`"
            )
            st.write(t["texto"])
            st.caption(f"Metadados: {t['metadados']}")
            if i < len(trechos):
                st.divider()


def renderizar_avaliacao(avaliacao: dict[str, Any]) -> None:
    """Expander com os resultados numéricos da avaliação (R6)."""
    with st.expander("Métricas de avaliação da resposta (TruLens / Ragas)"):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Fidelidade", formatar_metrica(avaliacao.get("fidelidade")))
        c2.metric("Pertinência da busca", formatar_metrica(avaliacao.get("pertinencia_busca")))
        c3.metric("Pertinência da resposta", formatar_metrica(avaliacao.get("pertinencia_resposta")))
        c4.metric("Alucinação", formatar_metrica(avaliacao.get("alucinacao")))
        st.caption(f"Framework: {avaliacao.get('framework', '—')}")
        if avaliacao.get("observacao"):
            st.caption(avaliacao["observacao"])


def renderizar_mensagem(msg: dict[str, Any]) -> None:
    """Desenha uma mensagem do histórico VISUAL (não é enviada ao LLM)."""
    with st.chat_message(msg["role"]):
        if msg.get("erro"):
            st.error(msg["content"])
            return
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            renderizar_trechos(msg.get("trechos", []))
            renderizar_avaliacao(msg.get("avaliacao", {}))
            if msg.get("tempo") is not None:
                st.caption(f"Tempo de processamento: {msg['tempo']:.2f} s")


def renderizar_sidebar(pipeline: PipelineRAG | None, chave_ok: bool) -> None:
    with st.sidebar:
        st.header("Configuração do Sistema RAG")
        st.subheader("Documento PDF configurado")
        st.code(PDF_URL, language=None, wrap_lines=True)
        st.caption(f"Status da indexação: {pipeline.status if pipeline else 'não inicializada'}")
        st.caption(f"Estratégia de chunking (R2): **{ESTRATEGIA_CHUNKING}** · top-k (R4): **{TOP_K}**")

        if not chave_ok:
            st.warning(
                f"Variável `{NOME_VARIAVEL_CHAVE}` não definida no ambiente "
                "(será necessária ao implementar R5)."
            )

        st.divider()
        st.caption(
            "Modo de execução: **turnos independentes** "
            "(sem envio de histórico conversacional ao LLM)."
        )
        if st.button("Limpar histórico visual", width="stretch"):
            st.session_state.mensagens = []
            st.rerun()


# =============================================================================
# 7. APLICAÇÃO PRINCIPAL
# =============================================================================

def main() -> None:
    st.set_page_config(page_title="Assistente RAG — UTFPR", page_icon="📄", layout="wide")

    # Logo da UTFPR no canto superior esquerdo.
    if LOGO_UTFPR.exists():
        st.logo(str(LOGO_UTFPR), size="large")

    # Histórico usado SOMENTE para renderização visual na tela.
    if "mensagens" not in st.session_state:
        st.session_state.mensagens = []

    chave_ok = carregar_credenciais()

    # Preparação do documento (executada uma vez graças ao cache).
    pipeline: PipelineRAG | None = None
    try:
        with st.spinner("Preparando o documento e a base vetorial..."):
            pipeline = inicializar_pipeline(PDF_URL)
    except Exception as erro:  # falha de download, de conexão com o Pinecone etc.
        st.error(f"Não foi possível preparar o documento: {erro}")

    renderizar_sidebar(pipeline, chave_ok)

    st.title("Assistente RAG para Consulta a Documento PDF")
    st.caption(
        "Interface conversacional com consultas independentes (stateless) sobre o "
        "documento PDF definido no código-fonte — FP&A na Prática: 50 KPIs."
    )

    for msg in st.session_state.mensagens:
        renderizar_mensagem(msg)

    pergunta = st.chat_input("Digite sua pergunta sobre o documento PDF...")
    if not pergunta:
        return

    usuario = {"role": "user", "content": pergunta}
    st.session_state.mensagens.append(usuario)
    renderizar_mensagem(usuario)

    if pipeline is None:
        msg = {"role": "assistant", "erro": True,
               "content": "A base do documento não está disponível. Verifique o PDF_URL e as credenciais."}
    else:
        try:
            with st.spinner("Recuperando trechos, gerando e avaliando a resposta..."):
                # Apenas a string da pergunta atual é enviada ao pipeline.
                resultado = executar_pipeline_rag(pergunta, pipeline)
            msg = {
                "role": "assistant",
                "content": resultado.resposta,
                "trechos": [vars(t) for t in resultado.trechos],
                "avaliacao": vars(resultado.avaliacao),
                "tempo": resultado.tempo_segundos,
            }
        except (ConnectionError, TimeoutError) as erro:
            msg = {"role": "assistant", "erro": True,
                   "content": f"Falha transitória de conexão. Tente novamente em instantes. ({erro})"}
        except PermissionError as erro:
            msg = {"role": "assistant", "erro": True,
                   "content": f"Credencial ausente ou inválida (verifique {NOME_VARIAVEL_CHAVE}). ({erro})"}
        except Exception as erro:
            texto = str(erro)
            if "429" in texto or "RESOURCE_EXHAUSTED" in texto.upper():
                aviso = "Limite de requisições da API atingido. Aguarde alguns segundos e tente novamente."
            else:
                aviso = f"Erro inesperado ao processar a pergunta: {texto}"
            msg = {"role": "assistant", "erro": True, "content": aviso}

    st.session_state.mensagens.append(msg)
    renderizar_mensagem(msg)


if __name__ == "__main__":
    main()
