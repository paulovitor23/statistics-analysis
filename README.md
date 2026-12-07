# statistics-analysis

Projeto final de **COE241 / COS868 — Probabilidade e Estatística** (2026/2): análise das medições de Internet do **M-Lab NDT**. Inclui:

- análise exploratória (EDA);
- ajuste dos modelos por Máxima Verossimilhança (MLE);
- inferência Bayesiana com priors conjugadas;
- testes de razão de verossimilhança (LRT).

## Estrutura

```
.
├── analise.py          # script único: EDA → MLE → Bayes → LRT
├── relatorio.tex       # relatório final em LaTeX (partes 1 e 2) — gera o PDF
├── relatorio.pdf       # relatório compilado (24 páginas)
├── requirements.txt    # dependências Python
├── data/
│   └── ndt_tests_corrigido.csv   # dataset (7087 testes, 13 clientes, 7 servidores, ago/2025)
├── figuras/            # gráficos gerados pelo script
└── tabelas/            # tabelas geradas pelo script (.tex para o relatório, .md para leitura)
                        # e numeros.tex: os números citados no texto, como macros LaTeX
```

## Como rodar

Requer Python 3.9 ou mais recente.

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/python analise.py
```

Os resultados são determinísticos: a única parte aleatória é a divisão treino/teste aleatória, que usa `random_state=42`. Rodar de novo gera as mesmas figuras e tabelas.

## Gerar o PDF

Rode o script antes: o `relatorio.tex` inclui as tabelas de `tabelas/*.tex` e os números de `tabelas/numeros.tex` com `\input{}`, e as imagens de `figuras/`.

- **Overleaf:** envie `relatorio.tex` junto com as pastas `figuras/` e `tabelas/` e compile com pdfLaTeX (o padrão).
- **Local:** com uma distribuição LaTeX instalada (MacTeX, TeX Live ou Tectonic):

```bash
pdflatex relatorio.tex && pdflatex relatorio.tex
```

A segunda execução resolve as referências cruzadas. Pacotes usados: babel, booktabs, adjustbox, float, amsmath e hyperref (todos vêm no TeX Live completo).

## O que o script faz

| Etapa | Saída |
|---|---|
| **Pré-processamento:** remove as 7 linhas com −1 (marcador de teste que falhou) e registra o período de cada cliente | `tabelas/preproc_*.{tex,md}` |
| **EDA:** média, mediana, variância, desvio e quantis 0,9/0,95/0,99 por cliente e por servidor; quantis baixos (0,01/0,05/0,1) de throughput | `tabelas/eda_*.{tex,md}`; `figuras/eda_*.png` (histogramas, boxplots, scatters, série temporal) |
| **MLE:** Gamma (throughput), Normal (RTT) e Binomial com nₜ=1000 (perda) para client01 e client08; comparação por AIC com log-normal, mistura de 2 log-normais (EM) e Beta-Binomial | `tabelas/mle_parametros.{tex,md}`, `tabelas/comparacao_modelos.{tex,md}`; `figuras/mle_ajuste_<cliente>.png` (histograma + densidade, QQ-plot) |
| **Bayes:** Gamma–Gamma, Normal–Normal e Beta–Binomial com divisão 70/30 (cronológica e aleatória), σ² e k da Seção 3.2 como pede o enunciado; preditiva posterior comparada com o teste; variante com σ² e k só do treino; sensibilidade à prior e a nₜ; intervalos de credibilidade de 95% | `tabelas/bayes_resultados.{tex,md}`, `tabelas/bayes_param_conhecido.{tex,md}`, `tabelas/bayes_sensibilidade_prior.{tex,md}`, `tabelas/bayes_verificacao_mc.{tex,md}` (checagem por Monte Carlo da preditiva); `figuras/bayes_preditiva_vs_teste.png` |
| **LRT:** throughput (Gamma, k conhecido) e RTT (Normal, σ² conhecida), client01 vs client08, α = 0,05; reporta ℓ₀, ℓ₁, log Λ, W, p-valor com Bonferroni e Mann–Whitney; W corrigido pela autocorrelação | `tabelas/lrt_resultados.{tex,md}`, `tabelas/lrt_dependencia.{tex,md}` |
| **Robustez:** RTT mediano por par cliente–servidor; LRT por grupo de servidor (próximos/distantes), no período comum aos dois clientes e após a troca de regime do client08; k da Gamma sob H₁; autocorrelação e tamanho de amostra efetivo; efeito de nₜ na perda | `tabelas/lrt_por_grupo_servidor.*`, `tabelas/rtt_acima_200ms*.*`, `tabelas/rtt_mediano_cliente_servidor.*`, `tabelas/autocorrelacao.*`, `tabelas/bayes_sensibilidade_nt.*` |

As tabelas `tabelas/corpo_*.tex` são versões compactas usadas no corpo do `relatorio.tex`, e `tabelas/numeros.tex` define uma macro LaTeX (`\numXxx`) para cada número citado no texto. Assim, nenhum número estatístico do relatório é digitado à mão: rodar o script de novo atualiza tabelas e texto juntos.

### Verificações automáticas

O script para com erro (`assert`) se alguma conferência falhar:

- **LRT:** a fórmula fechada de W precisa ser igual a −2(ℓ₀ − ℓ₁) calculado direto das densidades, nos dados reais.
- **Preditiva Bayesiana:** a média e a variância das fórmulas fechadas precisam bater com uma simulação de Monte Carlo (4·10⁵ amostras).
- **Gamma–Gamma:** aₙ > 2, condição para a média e a variância preditivas existirem.
- **Dados:** nenhum valor negativo depois da limpeza.
- **Afirmações do texto:** as conclusões qualitativas do relatório (por exemplo, "o throughput difere em todos os recortes", "a diferença de RTT de upload nos servidores próximos é menor que 1 ms") também são checadas por `assert`.

As constantes ficam no topo de `analise.py`: os clientes `A` e `B`, `N_T` (pacotes por teste) e `ALPHA` (nível de significância). O texto do relatório foi escrito para client01 vs client08; se você trocar os clientes, os `assert` avisam quando uma afirmação do texto deixa de valer.

## Unidades

O script converte o throughput de bit/s para **Mbps**, o RTT de segundos para **ms** e a perda de percentual para **fração em [0,1]**. Os parâmetros estimados (por exemplo, β da Gamma) estão nessas unidades.
