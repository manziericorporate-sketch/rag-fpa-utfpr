# RAG FP&A — UTFPR | v2.0
Paulo Roberto Manzieri — Técnicas de Adaptação de LLMs: RAG e Fine-Tuning.

## Instalação (Windows PowerShell, Python 3.11 recomendado)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python test_local.py
.\.venv\Scripts\python -m streamlit run app.py
```
Copie `.streamlit/secrets.toml.example` para `.streamlit/secrets.toml` e preencha as duas chaves. Alternativamente configure variáveis de ambiente. Nunca envie chaves ao GitHub. No Streamlit Cloud, Settings > Secrets, configure GEMINI_API_KEY, PINECONE_API_KEY e, se necessário, GEMINI_MODEL, GEMINI_JUDGE_MODEL, PINECONE_INDEX. Use Python 3.11. O modelo padrão de geração segue o notebook 01.2; confirme disponibilidade e cota na sua conta. O índice novo é `rag-fpa-v2-768` (AWS us-east-1, cosseno); não reutilize um índice de dimensão incompatível.

## Requisitos
- R1: Gemini embedding-001, 768 dimensões normalizadas, tarefas RETRIEVAL_DOCUMENT e RETRIEVAL_QUERY. Alternativa ao MiniLM sugerido no slide original; evita carregar PyTorch no Streamlit, mas usa API externa.
- R2: janelamento por página, máximo 900 caracteres, overlap 200, quebra preferencial em espaço. Seção é incluída na entrada do embedding. 59 páginas, 79.990 caracteres extraídos, 119 chunks, média 772,5 caracteres, medidos localmente. Não se alega contagem exata de tokens.
- R3: Pinecone com metadados, namespace derivado do conteúdo e configuração; reaproveitamento quando a contagem esperada coincide; IDs determinísticos. Cache por processo. A extração ocorre uma vez por inicialização, não a cada pergunta.
- R4: top-k=4, cosseno, compromisso inicial entre cobertura e custo; não otimizado empiricamente.
- R5: Gemini recebe apenas pergunta atual e contexto recuperado; instrução de recusa, citações verificadas contra IDs e páginas; a validação não prova que cada afirmação é verdadeira.
- R6: TruLens via LiteLLM (notebook 01.2): média da relevância dos trechos, groundedness, relevância da resposta; alucinação = 1 − groundedness (proxy). Falha de API ou recusa pode produzir métricas indisponíveis, nunca notas fictícias. Avaliação pode consumir múltiplas chamadas e não equivale a auditoria humana.

## Teste de aceitação ao publicar
1. Abrir app; confirmar logo, URL, 119 chunks e top-k 4.
2. Perguntar fórmula da Liquidez Seca: gabarito `(Ativo Circulante - Estoques) ÷ Passivo Circulante`, página 5.
3. Perguntar faixas do ROE: acima de 20%, 15–20%, 10–15%, abaixo de 10%, com ressalva setorial, página 31.
4. Perguntar qual a previsão do tempo amanhã: esperar recusa; não deve inventar resposta.
5. Perguntar “E qual é a fórmula?” sem identificar KPI: não deve usar histórico anterior.
6. Abrir expanders e conferir IDs, páginas, scores, métricas e tempo. Limpar histórico e confirmar tela vazia. Reabrir app e confirmar índice reaproveitado.
7. Registrar respostas efetivas, notas e latência no vídeo; gabaritos acima não são resultados reais do LLM.

## Publicação
Preserve backup do main. Envie app.py, requirements.txt e README.md ao GitHub, além do logo PNG e PDF se ainda não existirem. Não publique secrets. Configure as duas chaves no Streamlit Cloud e reinicie. A interface anterior foi preservada. Este pacote não altera automaticamente o repositório remoto.

## Consultoria
Use apenas materiais autorizados e revisados. Para cliente, troque PDF_URL, documento local (ou remova o local), logo e título conforme necessidade; mantenha um app privado por cliente, credenciais e índices separados, controle de acesso e política de retenção. O PDF e as perguntas são enviados a serviços externos. Não use informação sigilosa em app público. Não houve fine-tuning: RAG não altera pesos. Verifique fórmulas do documento com a controladoria antes de usá-las em decisão financeira.

## Validação
Compilação Python e três testes offline aprovados. Não foram instalados/testados os SDKs externos nesta sessão, nem executadas chamadas reais ao Gemini, Pinecone ou TruLens. Homologação integrada e deploy pendentes. Nenhuma nota de avaliação foi fabricada.
