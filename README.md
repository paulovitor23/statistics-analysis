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
├── relatorio.pdf       # relatório compilado e revisado visualmente
├── test_analise.py     # regressões numéricas e verificação da saída UTF-8
├── requirements.txt    # dependências Python
├── data/
│   └── ndt_tests_corrigido.csv   # dataset (7087 testes, 13 clientes, 7 servidores, ago/2025)
├── figuras/            # gráficos gerados pelo script
└── tabelas/            # tabelas geradas pelo script (.tex para o relatório, .md para leitura)
                        # e numeros.tex: os números citados no texto, como macros LaTeX
```

## Como rodar

Requer Python 3.9 ou mais recente.

Execute os comandos dentro da pasta `statistics-analysis`.

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe analise.py
.\.venv\Scripts\python.exe -m unittest discover -p test_analise.py -v
```

**Linux/macOS:**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python analise.py
.venv/bin/python -m unittest discover -p test_analise.py -v
```

As saídas de texto são gravadas explicitamente em UTF-8, inclusive no Windows. As sementes são fixas:
42 na divisão aleatória e nas inicializações do EM; 1 na verificação por Monte Carlo. Com as mesmas
versões das dependências, os cálculos são reproduzíveis. Versões diferentes podem produzir pequenas
diferenças numéricas, especialmente nas simulações; a aparência dos gráficos também depende das fontes instaladas.

## Gerar o PDF

Rode o script antes: o `relatorio.tex` inclui as tabelas de `tabelas/*.tex` e os números de `tabelas/numeros.tex` com `\input{}`, e as imagens de `figuras/`.

- **Overleaf:** envie `relatorio.tex` junto com as pastas `figuras/` e `tabelas/` e compile com pdfLaTeX (o padrão).
- **Local:** com uma distribuição LaTeX instalada (MacTeX, TeX Live ou Tectonic):

```bash
pdflatex -interaction=nonstopmode -halt-on-error relatorio.tex
pdflatex -interaction=nonstopmode -halt-on-error relatorio.tex
```

A segunda execução resolve as referências cruzadas. Como alternativa, execute `tectonic relatorio.tex`,
que gerencia as passagens necessárias. Pacotes usados incluem babel, lmodern, geometry, booktabs,
adjustbox, float, amsmath, pdflscape e hyperref.

## O que o script faz

| Etapa | Saída |
|---|---|
| **Pré-processamento:** remove as 7 linhas com −1 (marcador de teste que falhou) e registra o período de cada cliente | `tabelas/preproc_*.{tex,md}` |
| **EDA:** média, mediana, variância, desvio e quantis 0,9/0,95/0,99 por cliente e por servidor; quantis baixos (0,01/0,05/0,1) de throughput | `tabelas/eda_*.{tex,md}`; `figuras/eda_*.png` (histogramas, boxplots, scatters, série temporal) |
| **MLE:** Gamma (throughput), Normal (RTT) e Binomial com nₜ=1000 (perda) para client01 e client08; comparação complementar por AIC com log-normal, mistura de 2 log-normais (EM) e Beta-Binomial | `tabelas/mle_parametros.{tex,md}`, `tabelas/comparacao_modelos.{tex,md}`; `figuras/mle_ajuste_<cliente>_<grupo>.png` (histograma + densidade/massa, QQ-plot) |
| **Bayes:** Gamma–Gamma, Normal–Normal e Beta–Binomial com divisão 70/30 (cronológica e aleatória), σ² e k da Seção 3.2 como pede o enunciado; preditiva posterior comparada com o teste; variante com σ² e k só do treino; sensibilidade à prior e a nₜ; intervalos de credibilidade de 95% | `tabelas/bayes_resultados.{tex,md}`, `tabelas/bayes_param_conhecido.{tex,md}`, `tabelas/bayes_sensibilidade_prior.{tex,md}`, `tabelas/bayes_verificacao_mc.{tex,md}` (checagem por Monte Carlo da preditiva); `figuras/bayes_preditiva_vs_teste.png` |
| **LRT:** throughput (Gamma, k conhecido) e RTT (Normal, σ² conhecida), client01 vs client08, α = 0,05; reporta ℓ₀, ℓ₁, log Λ, W e p-valores brutos e com Bonferroni | `tabelas/lrt_resultados.{tex,md}`; comparação com o LRT completo e sensibilidade heurística AR(1) nos apêndices |
| **Robustez exploratória:** seis recortes por servidor, período e regime; intervalos e teste de Welch; Mann–Whitney; Bonferroni separado para os 24 testes de cada método; autocorrelação e efeito de nₜ na perda | `tabelas/lrt_por_grupo_servidor.*`, `tabelas/robustez_bonferroni.*`, `tabelas/rtt_acima_200ms*.*`, `tabelas/rtt_mediano_cliente_servidor.*`, `tabelas/autocorrelacao.*`, `tabelas/bayes_sensibilidade_nt.*` |

As tabelas `tabelas/corpo_*.tex` são versões compactas usadas no corpo do `relatorio.tex`, e `tabelas/numeros.tex` define uma macro LaTeX (`\numXxx`) para cada número citado no texto. Assim, nenhum número estatístico do relatório é digitado à mão: rodar o script de novo atualiza tabelas e texto juntos.

Os grupos de figuras são `throughput`, `rtt` e `perda`, com até duas variáveis por grupo. As imagens
completas de cinco variáveis também são geradas para inspeção fora do PDF. Para contagens de perda,
os histogramas usam classes de largura 1, compatíveis com a escala das massas de probabilidade.

O EM usa 12 inicializações e seleciona a maior log-verossimilhança convergente, em escala original.
Um piso de 0,001 no desvio padrão dos componentes em `log(x)` evita colapso numérico; não há garantia
de máximo global. As análises AR(1), Mann–Whitney e os recortes são complementares: não eliminam
a dependência temporal nem demonstram equivalência ou causalidade.

### Verificações automáticas

O script para com erro (`assert`) se alguma conferência falhar:

- **LRT:** a fórmula fechada de W precisa ser igual a −2(ℓ₀ − ℓ₁) calculado direto das densidades, nos dados reais.
- **Preditiva Bayesiana:** a média e a variância das fórmulas fechadas precisam bater com uma simulação de Monte Carlo (4·10⁵ amostras).
- **Gamma–Gamma:** aₙ > 2, condição para a média e a variância preditivas existirem.
- **Dados:** nenhum valor negativo depois da limpeza.
- **Otimização:** verificações de convergência para EM, Beta-Binomial e perfil Gamma.
- **Afirmações do texto:** números e decisões citados, incluindo a não rejeição no download após a mudança de regime, são conferidos por `assert`. Essas checagens não demonstram a validade das hipóteses estatísticas.

Os testes de regressão conferem o ótimo anteriormente perdido pelo EM, a repetibilidade do ajuste,
o erro quando não há convergência, a escrita UTF-8 e propriedades do LRT Normal.

As constantes ficam no topo de `analise.py`: os clientes `A` e `B`, `N_T` (pacotes por teste) e `ALPHA` (nível de significância). O texto do relatório foi escrito para client01 vs client08; se você trocar os clientes, os `assert` avisam quando uma afirmação do texto deixa de valer.

## Unidades

O script converte o throughput de bit/s para **Mbps**, o RTT de segundos para **ms** e a perda de percentual para **fração em [0,1]**. Os parâmetros estimados (por exemplo, β da Gamma) estão nessas unidades.
