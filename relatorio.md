# Projeto COE241/COS868 — Análise estatística de medições M-Lab NDT

**Autores:** Paulo Vitor Doederlein e Erik Queiroz

Todos os números deste relatório são gerados por `analise.py` (`python3 analise.py`). As tabelas completas ficam em `tabelas/` e as figuras em `figuras/`.

---

## 1. Introdução

O objetivo é aplicar estatística descritiva, Máxima Verossimilhança (MLE), inferência Bayesiana com priors conjugadas e testes de razão de verossimilhança (LRT) a medições reais de desempenho de Internet (throughput, RTT e perda de pacotes).

**Hipóteses iniciais**

- O throughput é positivo e assimétrico, então a Gamma deve ser uma família razoável.
- O RTT depende muito da distância até o servidor. Esperamos grupos de servidores "próximos" e "distantes".
- A perda de pacotes é quase sempre próxima de zero, com uma cauda longa.
- Clientes com plano/acesso diferente devem diferir sobretudo em throughput e perda, e não em RTT.

## 2. Descrição do dataset

| Variável | Coluna original | Unidade original | Unidade usada |
|---|---|---|---|
| Throughput download | `download_throughput_bps` | bit/s | Mbps (÷10⁶) |
| Throughput upload | `upload_throughput_bps` | bit/s | Mbps |
| RTT download | `rtt_download_sec` | s | ms (×10³) |
| RTT upload | `rtt_upload_sec` | s | ms |
| Perda | `packet_loss_percent` | % | fração em [0,1] (÷100) |

- **7087 testes** entre 01/08/2025 e 30/08/2025, vindos de **13 clientes** e **7 servidores**. O server07 concentra 3746 testes; os demais servidores têm cerca de 550 cada.
- **Pré-processamento:** o arquivo não tem valores ausentes. Fizemos apenas as conversões de unidade da tabela acima. Elas não mudam a forma das distribuições, só deixam os parâmetros legíveis (um rate da Gamma em bit/s seria da ordem de 10⁻⁹). 20,8% dos testes têm perda exatamente 0.

## 3. Análise exploratória (EDA)

### 3.1 Estatísticas descritivas e escolha dos quantis

Para cada variável calculamos, por cliente e por servidor, média, mediana, variância, desvio padrão e os quantis **0,9; 0,95; 0,99**. As tabelas estão em `tabelas/eda_<variável>_por_client.md` e `tabelas/eda_<variável>_por_server.md`.

**Por que esses quantis:**

- Para **RTT e perda**, o que prejudica a experiência é a cauda superior: um RTT ou uma perda alta, mesmo raros, travam videochamadas e jogos. Por isso usamos q0,9 / q0,95 / q0,99, os mesmos percentis usados em SLAs de latência (p95, p99).
- Para **throughput**, a cauda ruim fica à esquerda (vazão baixa). Por isso também calculamos q0,01 / q0,05 / q0,1 (`tabelas/eda_*_mbps_quantis_baixos.md`).
- A **mediana** acompanha a média porque as distribuições são muito assimétricas e multimodais. A média sozinha engana: para o client01, média de 650 Mbps contra mediana de 893 Mbps.

**Resumo por servidor (download)**

| servidor | média thr. (Mbps) | mediana thr. | mediana RTT (ms) | q0,99 RTT (ms) | média perda |
|---|---|---|---|---|---|
| server01–03 | ≈ 640 | ≈ 765 | 11 | ≈ 18 | ≈ 2,1% |
| server04–06 | ≈ 200 | ≈ 169 | ≈ 118,5 | ≈ 242 | ≈ 2,2% |
| server07 | 585 | 709 | 9 | 230 | 1,7% |

Os servidores formam **dois grupos geográficos**:

- **01–03 e 07** são próximos (RTT mediano em torno de 10 ms).
- **04–06** são distantes (RTT em torno de 118 ms) e entregam cerca de 3,5× menos vazão. Isso é coerente com o TCP: com mais RTT, a janela leva mais tempo para crescer.

A perda média é parecida entre servidores. Mas nos servidores 04–06 a mediana da perda é 0, com uma cauda maior (q0,99 em torno de 19%).

**Resumo por cliente (download)**

| cliente | média thr. | mediana thr. | q0,05 thr. | mediana RTT | q0,99 RTT | média perda | q0,99 perda |
|---|---|---|---|---|---|---|---|
| client01 | 650 | 893 | 158 | 11 | 126 | 0,52% | 8,5% |
| client05 | 310 | 107 | 98 | 10 | 219 | 6,3% | 15% |
| client08 | 234 | 96 | 69 | 10 | 221 | 5,1% | 20,9% |
| client10 | 232 | 221 | 20 | 15 | 246 | 1,5% | 10,9% |
| client12 | 465 | 636 | 80 | 15 | 243 | 0,06% | 0,28% |
| client13 | 594 | 596 | 588 | 12 | 20 | 5,3% | 7,4% |

Principais diferenças entre clientes:

- **Throughput:**
  - Os clientes 01, 02, 03, 04, 06, 07 e 09 chegam perto de 900 Mbps de mediana, o que sugere um acesso gigabit.
  - Os clientes 05, 08 e 10 ficam em torno de 100–220 Mbps.
  - O client13 é quase constante (desvio de apenas 22 Mbps): um plano limitado a 600 Mbps.
- **RTT:** a mediana é quase igual para todos (10–15 ms). A cauda depende de quantos testes cada cliente fez contra servidores distantes. Os clientes 10 e 12 têm q0,99 acima de 240 ms. Os clientes 11 e 13 quase só usaram servidores próximos (q0,99 em torno de 20 ms).
- **Perda:** os clientes 05, 08 e 13 têm perda média acima de 5%. O client12 quase não perde pacotes (q0,99 de 0,28%).

### 3.2 Clientes escolhidos: client01 vs client08

Escolhemos o **client01**, o melhor perfil (gigabit, perda de 0,5%), e o **client08**, o pior (mediana de 96 Mbps e perda média de 5%, com q0,99 de 21%).

Os dois usam misturas de servidores parecidas. O server07 recebe 53% dos testes de cada um (254 e 334), e os servidores distantes 04–06 recebem 21% (client01) e 26% (client08). Assim, as diferenças de throughput e perda refletem principalmente o acesso do cliente e não o servidor escolhido.

![EDA](figuras/eda_hist_box.png)

O que os histogramas e boxplots mostram:

- **Throughput:** as distribuições são multimodais.
  - client01: modo principal em 880–930 Mbps e um modo em torno de 170 Mbps, que corresponde aos testes contra servidores distantes.
  - client08: modo em torno de 90 Mbps, outro em torno de 170 Mbps e um grupo em 800–930 Mbps.
- **RTT:** é trimodal, com picos em ~10 ms, ~118 ms e ~220 ms, iguais nos dois clientes. O RTT é uma propriedade do caminho até o servidor.
- **Perda:** o client01 concentra-se em 0. O client08 tem um modo em torno de 3–4% e outro em torno de 18–20%.

![Scatter RTT x throughput](figuras/eda_scatter_rtt_throughput.png)

O scatter de RTT × throughput, colorido por servidor, mostra **aglomerados bem separados**:

- servidores próximos: RTT baixo e throughput alto;
- servidores 04–06: RTT de 118 ms e throughput de cerca de 170 Mbps;
- RTT de ~220 ms: throughput ainda menor.

A relação é inversa e não linear, como prevê o TCP (vazão ∝ janela/RTT).

![Série temporal](figuras/eda_serie_temporal.png)

A série temporal revela uma **mudança de regime no client08 em 21/08** (primeiro teste rápido às 19h53). O throughput sobe de ~90 para ~550 Mbps e a perda cai de ~8% para <1%, provavelmente por troca de plano ou de equipamento. O client01 fica estável o mês todo. Isso é importante para a divisão treino/teste (Seção 4.2).

### 3.3 Modelos candidatos

| Variável | Modelo | Justificativa |
|---|---|---|
| Throughput down/up | **Gamma(k, β)** | Contínua, positiva e com assimetria à direita. Tem conjugada Gamma para β. |
| RTT down/up | **Normal(μ, σ²)** | Sugerida pelo enunciado (TLC para médias). Permite o par conjugado Normal–Normal. |
| Perda | **Binomial(nₜ=1000, p)** | Proporção em [0,1]. Convertemos em contagem xₜ = round(1000·fração). Tem conjugada Beta. |

A EDA já mostra que **nenhuma família unimodal descreve bem** os dados, porque eles são misturas induzidas pelo servidor e pelo regime. Mantemos os modelos acima porque o enunciado os exige para a parte Bayesiana e para o LRT, e discutimos as limitações na Seção 5.

## 4. Modelagem e inferência

### 4.1 Máxima Verossimilhança

**Estimadores:**

- **Gamma** (shape k, rate β): o MLE de k não tem forma fechada. Ele resolve log k − ψ(k) = log ȳ − (1/n)Σlog yᵢ, e daí β̂ = k̂/ȳ. Resolvido numericamente com `scipy.stats.gamma.fit(floc=0)`.
- **Normal:** μ̂ = ȳ e σ̂² = (1/n)Σ(yᵢ−ȳ)², com divisor n e não n−1.
- **Binomial(1000, p):** p̂ = Σxₜ / (n·1000), ou seja, a média das frações de perda.

| cliente | variável | modelo | θ̂_MLE |
|---|---|---|---|
| client01 | Throughput down | Gamma | k̂ = 2,079; β̂ = 0,003197 Mbps⁻¹ (média k/β = 650,3) |
| client01 | Throughput up | Gamma | k̂ = 3,450; β̂ = 0,004831 (média 714,1) |
| client01 | RTT down | Normal | μ̂ = 44,90 ms; σ̂² = 2880,5 ms² |
| client01 | RTT up | Normal | μ̂ = 31,31 ms; σ̂² = 2165,5 ms² |
| client01 | Perda | Binomial | p̂ = 0,005241 |
| client08 | Throughput down | Gamma | k̂ = 1,138; β̂ = 0,004868 (média 233,9) |
| client08 | Throughput up | Gamma | k̂ = 1,299; β̂ = 0,005752 (média 225,9) |
| client08 | RTT down | Normal | μ̂ = 54,42 ms; σ̂² = 4531,3 ms² |
| client08 | RTT up | Normal | μ̂ = 40,78 ms; σ̂² = 3854,8 ms² |
| client08 | Perda | Binomial | p̂ = 0,05061 |

As log-verossimilhanças estão em `tabelas/mle_parametros.md`.

**Diagnóstico de ajuste** (histograma com a densidade ajustada, mais QQ-plot):

![MLE client01](figuras/mle_ajuste_client01.png)
![MLE client08](figuras/mle_ajuste_client08.png)

- **Throughput / Gamma:**
  - k̂ fica perto de 1–2, então a Gamma se aproxima de uma exponencial que espalha massa entre 0 e 1000 Mbps e não captura nenhum modo.
  - O QQ-plot tem forma de escada: patamares nos modos (~90, ~170, ~900 Mbps) e uma cauda teórica bem mais longa que a real, porque o throughput é limitado pela capacidade do enlace (~940 Mbps) e a Gamma não tem esse teto.
  - A média é bem estimada, que é o que o MLE da Gamma garante (k̂/β̂ = ȳ). A forma não é.
- **RTT / Normal:**
  - A Normal ajustada é larga (σ ≈ 54–67 ms) e põe massa em RTT negativo, o que é fisicamente impossível.
  - O QQ-plot mostra três patamares (10 / 118 / 220 ms). O ajuste é ruim nas duas caudas.
- **Perda / Binomial:**
  - A Binomial(1000, p̂) tem variância 1000·p(1−p), cerca de 5 para o client01 e 48 para o client08.
  - A variância real das contagens é cerca de 280 e 3700: há **sobredispersão** de 50–75×.
  - A pmf é um pico estreito em 1000·p̂, enquanto os dados têm massa em 0 e cauda até 220. O QQ-plot é quase vertical.
  - Isso indica que p varia de teste para teste e não é constante.

### 4.2 Inferência Bayesiana

**Divisão treino/teste:** 70% / 30% em **ordem cronológica** dentro de cada cliente (client01: 333/143; client08: 437/188), porque o enunciado fala em prever o "período de teste". Os parâmetros "conhecidos" da likelihood (σ² na Normal, k na Gamma) são os MLE do treino, para não vazar informação do teste. **Isso difere do enunciado**, que manda usar o σ̂² e o k̂ da Seção 3.2 (estimados com todos os dados). Escolhemos o treino porque, com os dados completos, o parâmetro fixo já "conhece" o período de teste e a comparação preditiva deixa de ser uma previsão de verdade. Para o client01 a diferença é pequena (k do download: 2,08 com todos os dados contra 2,03 no treino); para o client08 é grande (1,14 contra 52,1), porque o conjunto completo mistura os dois regimes. Como comparação, repetimos tudo com uma **divisão aleatória** (semente 42).

**Priors (fracamente informativas):**

| Modelo | Prior | Hiperparâmetros | Justificativa |
|---|---|---|---|
| Normal–Normal (RTT) | μ ~ N(μ₀, τ₀²) | μ₀ = 50 ms, τ₀ = 100 ms | RTTs de Internet ficam tipicamente entre 0 e 300 ms. Um desvio de 100 ms cobre essa faixa sem favorecer valores. A precisão da prior (10⁻⁴) é desprezível frente à dos dados (n/σ² ≈ 0,1). |
| Gamma–Gamma (throughput) | β ~ Gamma(a₀, b₀) | a₀ = 1, b₀ = 1 | Equivale a ~1 pseudo-observação contra n·k ≈ 400–1100 dos dados. É uma exponencial de cauda longa em β. |
| Beta–Binomial (perda) | p ~ Beta(a₀, b₀) | a₀ = b₀ = 1 | Uniforme em [0,1], não informativa. |

**Likelihoods:** rᵢ | μ ~ N(μ, σ̂²); yᵢ | β ~ Gamma(k̂, β); xₜ | p ~ Binomial(1000, p), com n_tot = 1000·n_treino (333 000 e 437 000 pacotes).

**Posteriors e preditivas:**

- **Normal:**
  - posterior: τₙ² = (1/τ₀² + n/σ²)⁻¹ e μₙ = τₙ²(μ₀/τ₀² + n r̄/σ²);
  - preditiva: R_novo | r ~ N(μₙ, σ² + τₙ²), logo E[R_novo | r] = μₙ.
- **Gamma:**
  - posterior: aₙ = a₀ + n k e bₙ = b₀ + Σyᵢ, com E[β | y] = aₙ/bₙ;
  - preditiva: Beta-prime escalada (eq. 23), com E[Y_novo | y] = k bₙ/(aₙ−1) e Var = k(k+aₙ−1)bₙ²/((aₙ−1)²(aₙ−2)).
- **Beta:**
  - posterior: aₙ = a₀ + x_tot e bₙ = b₀ + n_tot − x_tot;
  - preditiva: Beta-Binomial(n⋆=1000, aₙ, bₙ), com E[X_novo/n⋆] = aₙ/(aₙ+bₙ). A variância é a da eq. (14) dividida por n⋆².

**Resultados — divisão cronológica** (completo em `tabelas/bayes_resultados.md`):

| cliente | variável | parâmetros da posterior | E[pred] | Var[pred] | média teste | var teste |
|---|---|---|---|---|---|---|
| client01 | Thr. down | aₙ=677,8; bₙ=215 345 | 646,7 | 206 677 | 658,8 | 117 315 |
| client01 | Thr. up | aₙ=1176,8; bₙ=238 936 | 717,5 | 146 377 | 706,0 | 87 468 |
| client01 | RTT down | μₙ=45,85; τₙ²=9,02 | 45,85 | 3014 | 42,69 | 2601 |
| client01 | RTT up | μₙ=30,77; τₙ²=6,45 | 30,77 | 2155 | 32,58 | 2219 |
| client01 | Perda | aₙ=1931; bₙ=331 071 | 0,00580 | 5,8·10⁻⁶ | 0,00394 | 8,7·10⁻⁵ |
| client08 | Thr. down | aₙ=22 763; bₙ=39 210 | **89,7** | 155 | **569,0** | 123 437 |
| client08 | Thr. up | aₙ=17 572; bₙ=40 091 | **91,7** | 210 | **537,7** | 67 969 |
| client08 | RTT down | μₙ=55,59; τₙ²=11,98 | 55,59 | 5255 | 51,69 | 2881 |
| client08 | RTT up | μₙ=41,32; τₙ²=10,04 | 41,32 | 4404 | 39,52 | 2614 |
| client08 | Perda | aₙ=30 557; bₙ=406 445 | **0,0699** | 6,5·10⁻⁵ | **0,0057** | 3,2·10⁻⁴ |

![Preditiva vs teste](figuras/bayes_preditiva_vs_teste.png)

**Verificação das fórmulas:** para cada caso, o script simula 4·10⁵ valores de θ da posterior e, para cada um, uma nova observação da likelihood. A média e a variância simuladas coincidem com as fórmulas fechadas da preditiva, com erro relativo < 0,2% (`tabelas/bayes_verificacao_mc.md`). O código também exige aₙ > 2 na Gamma–Gamma, condição para a média e a variância preditivas existirem (eqs. 24–25).

**Comparação com o teste:**

- **client01 (estacionário):**
  - As médias preditivas acertam o teste com erro de até ~7% em throughput e RTT.
  - A variância preditiva de throughput superestima a real (206 677 contra 117 315), porque a Gamma com k pequeno tem cauda mais pesada que os dados.
  - Para a perda, a média preditiva (0,58%) fica próxima da observada (0,39%). Mas a variância preditiva Beta-Binomial é ~15× menor que a real, reflexo direto da sobredispersão.
- **client08 (mudança de regime):** a previsão de throughput e perda falha. O treino (01–21/08) é todo do regime "lento" (nenhum teste acima de 400 Mbps), com ~90 Mbps e 7% de perda; o teste é do regime "rápido", com ~560 Mbps e 0,6% de perda. Há dois problemas:
  1. O k estimado no treino é alto (52,1 no download e 40,2 no upload), porque o treino é quase unimodal em ~90 Mbps. Com esse k fixo, a preditiva fica muito concentrada (variância 155) e não cobre o teste.
  2. Nenhum modelo IID prevê uma quebra estrutural.
  
  O RTT, que não depende do plano, continua bem previsto (55,6 contra 51,7 ms).
- **Divisão aleatória** (mesma tabela, linhas "aleatória"): para o client08 a preditiva acerta a média de throughput (232,8 contra 236,4 Mbps) e de perda (5,3% contra 4,6%). Isso confirma que a falha anterior vem da não-estacionariedade e não da conjugação.

### 4.3 MLE vs Bayes e efeito da prior

Com as priors fracas, **E[θ | dados] ≈ θ̂_MLE até a 3ª–4ª casa decimal**:

- client01, RTT down: 45,849 contra 45,846;
- client01, β down: 0,0031476 contra 0,0031430;
- client01, perda: 0,005799 contra 0,005801.

Isso é esperado: a média da posterior é uma média ponderada pelas precisões (eq. 5), e o peso dos dados (n = 333–437) esmaga o da prior.

Para tornar o efeito da prior visível, repetimos o cálculo com só as **n = 5** primeiras observações do treino e com uma **prior forte e propositalmente errada** (`tabelas/bayes_sensibilidade_prior.md`). Para manter a comparação coerente, o parâmetro "conhecido" (σ² ou k) também é reestimado com as mesmas n observações:

| caso (client01) | θ̂_MLE | E[θ\|dados] prior fraca | E[θ\|dados] prior forte |
|---|---|---|---|
| RTT down, n=5 | 159,2 | 145,7 | 200,0 (prior N(200, 1)) |
| RTT down, n=333 | 45,85 | 45,85 | 184,6 |
| perda, n=5 | 0,00158 | 0,00180 | 0,0847 (prior Beta(500,500)) |
| perda, n=333 | 0,00580 | 0,00580 | 0,00728 |

- Com prior fraca, mesmo n = 5 fica perto do MLE (RTT down: 145,7 contra 159,2). A diferença é maior que com n grande porque, com 5 pontos, a precisão dos dados é baixa e a prior centrada em 50 ms ainda puxa a média.
- Com prior forte, a posterior é dominada pela prior quando n é pequeno.
- Com n grande, a prior Beta forte é "lavada" pelos dados: 333 000 pacotes contra 1000 pseudo-pacotes.
- A prior Normal com τ₀ = 1 ms continua dominando mesmo com n = 333, porque sua precisão (1) é maior que a dos dados (333/2880 ≈ 0,12).

## 5. Discussão e conclusão (parte 1)

- **Os dados são misturas.** Throughput e RTT são determinados principalmente por (i) qual servidor foi usado (perto ou longe) e (ii) o regime de acesso do cliente. Distribuições unimodais (Gamma, Normal) acertam a média, que é o que o MLE dessas famílias iguala, mas não a forma.
- **Limitações:**
  - A Normal admite RTT negativo e ignora a multimodalidade.
  - A Gamma não tem o teto de capacidade do enlace.
  - A Binomial com p constante não explica a sobredispersão nem o excesso de zeros da perda.
  - Fixar k e σ² no MLE subestima a incerteza preditiva.
  - O pressuposto IID falha no client08, que muda de regime.
- **Melhorias possíveis:**
  - modelar por grupo de servidor (perto/longe) ou usar mistura de Gammas/Normais;
  - usar log-normal para RTT;
  - usar Beta-Binomial ou zero-inflated para a perda;
  - tratar o tempo explicitamente (ponto de mudança).
- **MLE vs Bayes:** com centenas de observações e priors fracas, os dois coincidem. A prior só importa com poucos dados ou quando é muito concentrada.

---

## 6. Parte 2 — Testes de razão de verossimilhança

**Escolha:** client01 (A, nA = 476) vs client08 (B, nB = 625). Pela EDA, o throughput parece muito diferente (médias de 650 e 234 Mbps). O RTT parece semelhante (medianas de 11 e 10 ms), pois as misturas de servidores são parecidas. Então esperamos rejeitar H₀ com folga para throughput e ter um teste mais interessante para RTT.

### 6.1 LRT Gamma (throughput), k conhecido

Seja ℓ(β) = log L = Σᵢ [k log β − log Γ(k) + (k−1) log yᵢ − β yᵢ] = n k log β − β Σyᵢ + C, onde C não depende de β. Derivando, β̂ = k/ȳ.

1. **Sob H₀** (βA = βB = β, amostra conjunta de tamanho n = nA+nB):
   L₀(β̂) = ∏ᵢ (β̂ᵏ/Γ(k)) yᵢ^(k−1) e^(−β̂ yᵢ), com β̂ = k/Ȳ, e
   ℓ₀ = n k log(k/Ȳ) − n k + C.
2. **Sob H₁** (βA ≠ βB): β̂A = k/ȲA e β̂B = k/ȲB, e
   ℓ₁ = nA k log(k/ȲA) − nA k + nB k log(k/ȲB) − nB k + C.
3. Como n = nA + nB, os termos −nk e C se cancelam:
   −2 log Λ = −2(ℓ₀ − ℓ₁) = −2k[nA log(ȲA/Ȳ) + nB log(ȲB/Ȳ)] = **2k[nA log(Ȳ/ȲA) + nB log(Ȳ/ȲB)]**. ∎
4. **Resultado.** k̂ é o MLE da Gamma na amostra conjunta. Os valores numéricos estão na seção 6.3.

### 6.2 LRT Normal (RTT), σ² conhecido

ℓ(μ) = −(n/2) log(2πσ²) − Σ(yᵢ − μ)²/(2σ²), e μ̂ = ȳ.

1. **Sob H₀:** L₀(μ̂) = (2πσ²)^(−n/2) exp(−Σᵢ(yᵢ−Ȳ)²/(2σ²)).
2. **Sob H₁:** L₁(μ̂A, μ̂B) = (2πσ²)^(−n/2) exp(−[Σ_A(yᵢ−ȲA)² + Σ_B(yᵢ−ȲB)²]/(2σ²)).
3. Decompondo a soma de quadrados total: Σ(yᵢ−Ȳ)² = Σ_A(yᵢ−ȲA)² + Σ_B(yᵢ−ȲB)² + nA(ȲA−Ȳ)² + nB(ȲB−Ȳ)². Daí
   W = −2(ℓ₀−ℓ₁) = [nA(ȲA−Ȳ)² + nB(ȲB−Ȳ)²]/σ².
   Usando Ȳ = (nAȲA + nBȲB)/n, temos ȲA−Ȳ = nB(ȲA−ȲB)/n e ȲB−Ȳ = −nA(ȲA−ȲB)/n. Portanto
   nA(ȲA−Ȳ)² + nB(ȲB−Ȳ)² = (nA nB² + nB nA²)(ȲA−ȲB)²/n² = (nA nB/n)(ȲA−ȲB)², e
   **W = (1/σ²) · nA nB/(nA+nB) · (ȲA − ȲB)²**. ∎
4. **Resultado.** σ̂² é o MLE da variância comum: os desvios de cada grupo em torno da própria média, divididos por n. Os valores numéricos estão na seção 6.3.

### 6.3 Resultados numéricos dos dois testes

ℓ₀ e ℓ₁ são as log-verossimilhanças maximizadas sob H₀ e H₁; log Λ = ℓ₀ − ℓ₁ e W = −2 log Λ. Λ aparece em escala log porque e⁻¹⁵⁴ não é representável de forma útil. α = 0,05 e χ²₁;0,95 = 3,841. Tabela completa em `tabelas/lrt_resultados.md`.

| variável | ȲA | ȲB | k̂ ou σ̂² | ℓ₀ | ℓ₁ | log Λ | W_obs | p-valor | decisão |
|---|---|---|---|---|---|---|---|---|---|
| Throughput down | 650,3 | 233,9 | 1,090 | −7732,8 | −7578,3 | −154,5 | **308,9** | 4·10⁻⁶⁹ | **rejeita H₀** |
| Throughput up | 714,1 | 225,9 | 1,196 | −7784,3 | −7570,7 | −213,6 | **427,2** | 7·10⁻⁹⁵ | **rejeita H₀** |
| RTT down | 44,90 | 54,42 | 3817,6 | −6105,6 | −6102,4 | −3,21 | **6,42** | 0,011 | **rejeita H₀** |
| RTT up | 31,31 | 40,78 | 3124,4 | −5996,0 | −5992,1 | −3,88 | **7,76** | 0,0053 | **rejeita H₀** |

O código calcula ℓ₀ e ℓ₁ diretamente das log-densidades (`scipy.stats`) e verifica, com um `assert`, que a fórmula fechada de W coincide com −2(ℓ₀ − ℓ₁) nos próprios dados (função `lrt` em `analise.py`).

### 6.4 Discussão e conclusão (parte 2)

- **Throughput:** a rejeição é esmagadora (W ≈ 300–430 contra o limiar de 3,84). O client08 tem uma vazão média ~2,8× menor, o que confirma a EDA.
- **RTT:** H₀ também é rejeitada a 5%, mas com margem pequena (p ≈ 0,01). A diferença de ~10 ms nas médias não vem de uma latência de acesso diferente, já que as medianas são iguais (10–11 ms). Ela vem de o client08 ter mais testes em caminhos longos: 26% dos testes em servidores distantes contra 21%, e mais testes no modo de ~220 ms (q0,95 de 219 ms contra 122 ms). Ou seja, o teste detecta uma diferença na **mistura de caminhos**, não na "latência do cliente". A 1% de significância, o RTT de download não seria rejeitado.
- **Limitações:**
  - O LRT supõe observações IID e o modelo correto. Com dados multimodais e sobredispersos, a aproximação χ²₁ de Wilks pode ser imprecisa, e os p-valores devem ser lidos de forma qualitativa.
  - Tratar k e σ² como conhecidos (iguais ao MLE) ignora a incerteza desses parâmetros.
  - A Normal com variância comum ignora que os dois grupos têm dispersões diferentes (σ² de 2880 contra 4531).
  - A mudança de regime do client08 viola o "mesmo β" dentro do próprio grupo.
  - Uma comparação mais justa de RTT seria feita por servidor (ou só com servidores próximos), ou com um teste não paramétrico (Mann–Whitney) sobre as medianas.

## 7. Uso de ferramentas de IA e link para o código

Usamos o **Claude Code** (Anthropic) como assistente de programação para:

- ler o enunciado e organizar o pipeline de análise;
- escrever o script `analise.py` em Python (pandas, numpy, scipy, matplotlib);
- gerar as tabelas e figuras;
- montar o rascunho deste relatório.

Os resultados numéricos vêm da execução do script, e as derivações das estatísticas de teste foram verificadas numericamente no código. A interpretação e as conclusões foram revisadas pelos autores.

**Código:** <https://github.com/paulovitor23/statistics-analysis> (arquivo `analise.py`, que gera todas as tabelas em `tabelas/` e figuras em `figuras/`).
