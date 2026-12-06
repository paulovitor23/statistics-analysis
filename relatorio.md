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

- O arquivo tem **7087 testes** entre 01/08/2025 e 30/08/2025, vindos de **13 clientes** e **7 servidores**. Após a limpeza abaixo, restam **7080**. O server07 concentra 3744 testes; os demais servidores têm cerca de 550 cada.
- **Os clientes não cobrem o mesmo período.** Cinco clientes (entre eles o client08) têm dados desde 01/08; os demais começam entre 05 e 07/08 (o client01, em 07/08). Isso importa na Parte 2 (`tabelas/preproc_periodo_por_cliente.md`).
- **Pré-processamento:**
  - **Valores inválidos.** O arquivo não tem células vazias, mas usa −1 como marcador de teste que falhou: 7 linhas têm throughput −1 bit/s, RTT de −1 ou −0,001 s e/ou perda de −1% (clientes 03, 04, 06 e 07; nenhuma do client01 ou do client08). Como nenhuma dessas grandezas pode ser negativa, removemos as 7 linhas inteiras (`tabelas/preproc_linhas_removidas.md`). Com 7 de 7087 linhas, o efeito é desprezível.
  - **Unidades.** Convertemos as unidades conforme a tabela acima. Isso não muda a forma das distribuições, só deixa os parâmetros legíveis (um rate da Gamma em bit/s seria da ordem de 10⁻⁹).
  - O código verifica (`assert`) que nenhum valor negativo sobra após a limpeza.
- 20,8% dos testes têm perda exatamente 0.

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

Os servidores formam **dois grupos**, mas a distância é uma propriedade do **par cliente–servidor**, e não só do servidor (`tabelas/rtt_mediano_cliente_servidor.md`):

- **01–03 e 07** são próximos de todos os clientes (RTT mediano entre 4 e 15 ms).
- **04–06** ficam a ~118 ms de 9 clientes, a ~225 ms dos clientes 10 e 12 e a ~10 ms dos clientes 11 e 13. No agregado, entregam cerca de 3,5× menos vazão, o que é coerente com o TCP: com mais RTT, a janela leva mais tempo para crescer.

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
  - Os clientes 01, 02, 03, 04, 06, 07 e 09 têm mediana entre 800 e 894 Mbps, o que sugere um acesso gigabit.
  - Os clientes 05, 08 e 10 ficam em torno de 100–220 Mbps.
  - O client13 é quase constante (desvio de apenas 22 Mbps): um plano limitado a 600 Mbps.
- **RTT:** a mediana é quase igual para todos (10–15 ms). A cauda depende de onde o cliente está em relação aos servidores 04–06. Os clientes 10 e 12 têm q0,99 acima de 240 ms porque esses servidores ficam a ~225 ms deles. Os clientes 11 e 13 têm q0,99 em torno de 20 ms porque, para eles, os servidores 04–06 também são próximos. Além disso, na primeira semana (01–07/08) os testes contra 04–06 de quase todos os clientes subiram de ~118 para ~220 ms, um evento de rede daquele período (`tabelas/rtt_acima_200ms_todos.md`).
- **Perda:** os clientes 05, 08 e 13 têm perda média acima de 5%. O client12 quase não perde pacotes (q0,99 de 0,28%).

### 3.2 Clientes escolhidos: client01 vs client08

Escolhemos o **client01**, o melhor perfil (gigabit, perda de 0,5%), e o **client08**, o pior (mediana de 96 Mbps e perda média de 5%, com q0,99 de 21%).

Os dois usam misturas de servidores parecidas. O server07 recebe 53% dos testes de cada um (254 e 334), e os servidores distantes 04–06 recebem 21% (client01) e 26% (client08). Assim, as diferenças de throughput e perda refletem principalmente o acesso do cliente e não o servidor escolhido. Uma diferença importante: o client08 tem dados desde 01/08, e o client01 só a partir de 07/08.

![EDA](figuras/eda_hist_box.png)

O que os histogramas e boxplots mostram:

- **Throughput:** as distribuições são multimodais.
  - client01: modo principal em 880–930 Mbps e um modo em torno de 170 Mbps, que corresponde aos testes contra servidores distantes.
  - client08: modo em torno de 90 Mbps, outro em torno de 170 Mbps e um grupo em 800–930 Mbps.
- **RTT:** é trimodal, com picos em ~10 ms, ~118 ms e ~220 ms. Os dois primeiros são os servidores próximos e distantes, iguais nos dois clientes. Entre estes dois clientes, o modo de ~220 ms é quase exclusivo do client08: 45 testes, **todos entre 01 e 07/08**, antes de o client01 começar a medir (`tabelas/rtt_acima_200ms.md`). É o evento de rede da primeira semana, que atingiu quase todos os clientes, e não uma característica do client08.
- **Perda:** o client01 concentra-se em 0. O client08 tem um modo em torno de 3–4% e outro em torno de 18–20%.

![Scatter RTT x throughput](figuras/eda_scatter_rtt_throughput.png)

O scatter de RTT × throughput, colorido por servidor, mostra **aglomerados bem separados**:

- servidores próximos: RTT baixo e throughput alto;
- servidores 04–06: RTT de 118 ms e throughput de cerca de 170 Mbps;
- RTT de ~220 ms: throughput ainda menor.

A relação é inversa e não linear, como prevê o TCP (vazão ∝ janela/RTT).

![Série temporal](figuras/eda_serie_temporal.png)

A série temporal revela uma **mudança de regime no client08 em 21/08** (primeiro teste rápido às 19h53). O throughput sobe de ~90 para ~550 Mbps e a perda cai de ~8% para <1%, provavelmente por troca de plano ou de equipamento. O client01 fica estável desde 07/08, quando começam seus testes. Isso é importante para a divisão treino/teste (Seção 4.2).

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
  - k̂ fica entre 1,1 e 3,5, então a Gamma se aproxima de uma exponencial que espalha massa entre 0 e 1000 Mbps e não captura nenhum modo.
  - O QQ-plot tem forma de escada: patamares nos modos (~90, ~170, ~900 Mbps) e uma cauda teórica bem mais longa que a real, porque o throughput é limitado pela capacidade do enlace (~940 Mbps) e a Gamma não tem esse teto.
  - A média é bem estimada, que é o que o MLE da Gamma garante (k̂/β̂ = ȳ). A forma não é.
- **RTT / Normal:**
  - A Normal ajustada é larga (σ ≈ 47–67 ms) e põe massa em RTT negativo, o que é fisicamente impossível.
  - O QQ-plot mostra três patamares (10 / 118 / 220 ms). O ajuste é ruim nas duas caudas.
- **Perda / Binomial:**
  - A Binomial(1000, p̂) tem variância 1000·p(1−p), cerca de 5 para o client01 e 48 para o client08.
  - A variância real das contagens é cerca de 280 e 3700: há **sobredispersão** de 50–77×.
  - A pmf é um pico estreito em 1000·p̂, enquanto os dados têm massa em 0 e cauda até 220. O QQ-plot é quase vertical.
  - Isso indica que p varia de teste para teste e não é constante.

### 4.2 Inferência Bayesiana

**Divisão treino/teste:** 70% / 30% em **ordem cronológica** dentro de cada cliente (client01: 333/143; client08: 437/188), porque o enunciado fala em prever o "período de teste". Os parâmetros "conhecidos" da likelihood (σ² na Normal, k na Gamma) são os MLE do treino, para não vazar informação do teste. **Isso difere do enunciado**, que manda usar o σ̂² e o k̂ da Seção 3.2 (estimados com todos os dados). Escolhemos o treino porque, com os dados completos, o parâmetro fixo já "conhece" o período de teste e a comparação preditiva deixa de ser uma previsão de verdade. Para o client01 a diferença é pequena (k do download: 2,08 com todos os dados contra 2,03 no treino); para o client08 é grande (1,14 contra 52,1), porque o conjunto completo mistura os dois regimes. Como comparação, repetimos tudo com uma **divisão aleatória** (semente 42).

**Priors (fracamente informativas):**

| Modelo | Prior | Hiperparâmetros | Justificativa |
|---|---|---|---|
| Normal–Normal (RTT) | μ ~ N(μ₀, τ₀²) | μ₀ = 50 ms, τ₀ = 100 ms | RTTs de Internet ficam tipicamente entre 0 e 300 ms. Um desvio de 100 ms cobre essa faixa sem favorecer valores. A precisão da prior (10⁻⁴) é desprezível frente à dos dados (n/σ² ≈ 0,1). |
| Gamma–Gamma (throughput) | β ~ Gamma(a₀, b₀) | a₀ = 1, b₀ = 1 | Equivale a ~1 pseudo-observação contra n·k ≈ 680–1200 dos dados no client01 (e ~17 000–23 000 no client08). É uma exponencial de cauda longa em β. |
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
  - Para a perda, a média preditiva (0,58%) fica próxima da observada (0,39%). Mas a variância preditiva Beta-Binomial é ~15× menor que a real. Parte disso é sobredispersão, mas boa parte é efeito da escolha de nₜ (ver abaixo).
- **client08 (mudança de regime):** a previsão de throughput e perda falha. O treino (01–21/08) é todo do regime "lento" (nenhum teste acima de 400 Mbps), com ~90 Mbps e 7% de perda; o teste é do regime "rápido", com ~560 Mbps e 0,6% de perda. Há dois problemas:
  1. O k estimado no treino é alto (52,1 no download e 40,2 no upload), porque o treino é quase unimodal em ~90 Mbps. Com esse k fixo, a preditiva fica muito concentrada (variância 155) e não cobre o teste.
  2. Nenhum modelo IID prevê uma quebra estrutural.
  
  O RTT, que não depende do plano, continua bem previsto (55,6 contra 51,7 ms).
- **Divisão aleatória** (mesma tabela, linhas "aleatória"): para o client08 a preditiva acerta a média de throughput (232,8 contra 236,4 Mbps) e de perda (5,3% contra 4,6%). Isso confirma que a falha anterior vem da não-estacionariedade e não da conjugação.

**Efeito da escolha de nₜ.** O enunciado pede fixar um número de pacotes por teste (nₜ = 1000) para usar a Binomial. Esse número é arbitrário e controla quase toda a incerteza do modelo: a posterior de p tem variância ≈ p(1−p)/n_tot e a variância preditiva da fração é ≈ p(1−p)/n⋆. Repetimos a análise com nₜ ∈ {100, 1000, 10000} (`tabelas/bayes_sensibilidade_nt.md`):

| cliente | nₜ | E[p \| dados] | IC 95% | Var pred. | var. teste |
|---|---|---|---|---|---|
| client01 | 100 | 0,00604 | [0,00523; 0,00690] | 6,0·10⁻⁵ | 8,7·10⁻⁵ |
| client01 | 1000 | 0,00580 | [0,00554; 0,00606] | 5,8·10⁻⁶ | 8,7·10⁻⁵ |
| client01 | 10000 | 0,00580 | [0,00572; 0,00588] | 5,8·10⁻⁷ | 8,7·10⁻⁵ |

- A média da posterior quase não muda, mas a largura do intervalo de 95% cai ~3× a cada fator 10 em nₜ. A precisão da posterior é, em boa parte, um efeito da escolha de nₜ.
- Com nₜ = 100, a variância preditiva do client01 fica próxima da real do teste; com nₜ = 1000, fica 15× menor. Logo, a "sobredispersão" medida depende de nₜ, e o modelo Binomial não identifica nₜ: ele teria de ser medido (a partir do throughput e da duração do teste), não fixado.

A tabela completa da parte Bayesiana (`tabelas/bayes_resultados.md`) também traz o intervalo de credibilidade de 95% de cada parâmetro.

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

- **Os dados são misturas.** Throughput e RTT são determinados principalmente por (i) qual servidor foi usado e a distância do par cliente–servidor, (ii) o regime de acesso do cliente e (iii) eventos de rede no tempo, como a primeira semana de agosto. Distribuições unimodais (Gamma, Normal) acertam a média, que é o que o MLE dessas famílias iguala, mas não a forma.
- **Limitações:**
  - A Normal admite RTT negativo e ignora a multimodalidade.
  - A Gamma não tem o teto de capacidade do enlace.
  - A Binomial com p constante não explica a sobredispersão nem o excesso de zeros da perda.
  - Fixar k e σ² no MLE subestima a incerteza preditiva.
  - O pressuposto IID falha. A autocorrelação entre testes consecutivos (lag 1) é baixa no throughput e no RTT do client01 (≤ 0,09), mas é ≈ 0,3 na perda dos dois clientes e 0,61–0,70 no throughput do client08, por causa da mudança de regime. Pela aproximação AR(1), n_ef = n(1−ρ₁)/(1+ρ₁), o throughput do client08 equivale a só ~110–150 observações independentes, e não a 625 (`tabelas/autocorrelacao.md`). Intervalos e p-valores calculados com n ficam, portanto, otimistas.
- **Melhorias possíveis:**
  - modelar por grupo de servidor (perto/longe) ou usar mistura de Gammas/Normais;
  - usar log-normal para RTT;
  - usar Beta-Binomial ou zero-inflated para a perda;
  - tratar o tempo explicitamente (ponto de mudança).
- **MLE vs Bayes:** com centenas de observações e priors fracas, os dois coincidem. A prior só importa com poucos dados ou quando é muito concentrada.

---

## 6. Parte 2 — Testes de razão de verossimilhança

**Escolha:** client01 (A, nA = 476) vs client08 (B, nB = 625). Pela EDA, o throughput parece muito diferente (médias de 650 e 234 Mbps). O RTT parece semelhante (medianas de 11 e 10 ms), pois as misturas de servidores são parecidas. Então esperamos rejeitar H₀ com folga para throughput e ter um teste mais interessante para RTT. Fizemos o teste para download e upload, ou seja, **4 testes** no total.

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

ℓ₀ e ℓ₁ são as log-verossimilhanças maximizadas sob H₀ e H₁; log Λ = ℓ₀ − ℓ₁ e W = −2 log Λ. Λ aparece em escala log porque e⁻¹⁵⁴ não é representável de forma útil. α = 0,05 e χ²₁;0,95 = 3,841. Como são 4 testes, a coluna "p Bonferroni" traz o p-valor multiplicado por 4. Tabela completa, com o p-valor de Mann–Whitney, em `tabelas/lrt_resultados.md`.

| variável | ȲA | ȲB | k̂ ou σ̂² | ℓ₀ | ℓ₁ | log Λ | W_obs | p-valor | decisão | p Bonferroni |
|---|---|---|---|---|---|---|---|---|---|---|
| Throughput down | 650,3 | 233,9 | 1,090 | −7732,8 | −7578,3 | −154,5 | **308,9** | 4·10⁻⁶⁹ | **rejeita H₀** | 1,5·10⁻⁶⁸ |
| Throughput up | 714,1 | 225,9 | 1,196 | −7784,3 | −7570,7 | −213,6 | **427,2** | 7·10⁻⁹⁵ | **rejeita H₀** | 3·10⁻⁹⁴ |
| RTT down | 44,90 | 54,42 | 3817,6 | −6105,6 | −6102,4 | −3,21 | **6,42** | 0,011 | **rejeita H₀** | 0,045 |
| RTT up | 31,31 | 40,78 | 3124,4 | −5996,0 | −5992,1 | −3,88 | **7,76** | 0,0053 | **rejeita H₀** | 0,021 |

O código calcula ℓ₀ e ℓ₁ diretamente das log-densidades (`scipy.stats`) e verifica, com um `assert`, que a fórmula fechada de W coincide com −2(ℓ₀ − ℓ₁) nos próprios dados (função `lrt` em `analise.py`).

### 6.4 Robustez: grupo de servidor e período comum

Para separar o efeito do cliente de efeitos de confusão, repetimos os 4 testes em três recortes: só servidores próximos, só servidores distantes e só o **período comum** (a partir de 07/08, quando os dois clientes têm dados). A divisão próximos (01–03, 07) / distantes (04–06) vale para este par: os dois veem os servidores 04–06 a ~118 ms (fora da primeira semana). Tabela completa em `tabelas/lrt_por_grupo_servidor.md`.

| recorte | variável | ȲA | ȲB | W_obs | p-valor | decisão |
|---|---|---|---|---|---|---|
| próximos | Throughput down | 782,0 | 277,9 | 252,3 | 8·10⁻⁵⁷ | rejeita H₀ |
| próximos | RTT down | 24,48 | 24,86 | 0,015 | 0,90 | não rejeita H₀ |
| próximos | RTT up | 7,18 | 6,32 | 16,1 | 6·10⁻⁵ | rejeita H₀ |
| distantes | Throughput down | 167,5 | 108,1 | 73,4 | 1·10⁻¹⁷ | rejeita H₀ |
| distantes | RTT down | 119,7 | 138,9 | 20,5 | 6·10⁻⁶ | rejeita H₀ |
| período comum | Throughput down | 650,3 | 275,2 | 204,5 | 2·10⁻⁴⁶ | rejeita H₀ |
| período comum | RTT down | 44,90 | 47,43 | 0,55 | 0,46 | **não rejeita H₀** |
| período comum | RTT up | 31,30 | 35,10 | 1,52 | 0,22 | **não rejeita H₀** |

### 6.5 Discussão e conclusão (parte 2)

- **Throughput:** a rejeição é esmagadora (W ≈ 300–430 contra o limiar de 3,84). O client08 tem uma vazão média ~2,8× menor, o que confirma a EDA.
- **Throughput (robustez):** a diferença se mantém em todos os recortes, com Bonferroni e com Mann–Whitney. É uma diferença real de acesso entre os clientes.
- **RTT:** com todos os dados, H₀ é rejeitada a 5% (p = 0,011 no download e 0,005 no upload), e continua rejeitada com Bonferroni (0,045 e 0,021). Mas a análise de robustez mostra que essa diferença **não é do cliente**:
  - No **período comum** (a partir de 07/08), o RTT **não difere** (p = 0,46 no download e 0,22 no upload).
  - A diferença vem dos 45 testes do client08 com RTT de ~220 ms, todos entre 01 e 07/08, semana em que o client01 ainda não media. Nos servidores distantes, 34 dos 36 testes do client08 nessa semana estão nesse modo; depois de 07/08, nenhum.
  - Nos servidores próximos, o RTT de download também não difere (p = 0,90). O RTT de upload difere (p < 0,001), mas em menos de 1 ms (7,2 contra 6,3 ms): estatisticamente significativo e irrelevante na prática, típico de amostras grandes com variância pequena.
  
  Conclusão: o LRT de RTT detectou um **evento temporal** (a primeira semana de agosto, observada só no client08 porque o client01 ainda não media), e não uma diferença de latência entre os clientes. A explicação "mistura de servidores", que considerávamos antes, não se sustenta: nos servidores distantes a diferença continua (p < 0,001) enquanto o período não é controlado, e desaparece quando ele é.
- **Limitações:**
  - O LRT supõe observações IID e o modelo correto. Com dados multimodais, sobredispersos e autocorrelacionados (seção 5), a aproximação χ²₁ de Wilks pode ser imprecisa e os p-valores ficam otimistas; eles devem ser lidos de forma qualitativa. O Mann–Whitney, que não depende do modelo, concorda com o LRT nos 4 testes, mas também supõe independência.
  - Tratar k e σ² como conhecidos (iguais ao MLE) ignora a incerteza desses parâmetros.
  - A Normal com variância comum ignora que os dois grupos têm dispersões diferentes (σ² de 2880 contra 4531).
  - A mudança de regime do client08 viola o "mesmo β" dentro do próprio grupo.
  - Comparar clientes medidos em períodos diferentes mistura o efeito do cliente com o do tempo. A comparação justa usa o período comum, como na seção 6.4.

## 7. Uso de ferramentas de IA e link para o código

Usamos o **Claude Code** (Anthropic) como assistente de programação para:

- ler o enunciado e organizar o pipeline de análise;
- escrever o script `analise.py` em Python (pandas, numpy, scipy, matplotlib);
- gerar as tabelas e figuras;
- montar o rascunho deste relatório.

Os resultados numéricos vêm da execução do script, e as derivações das estatísticas de teste foram verificadas numericamente no código. A interpretação e as conclusões foram revisadas pelos autores.

**Código:** <https://github.com/paulovitor23/statistics-analysis> (arquivo `analise.py`, que gera todas as tabelas em `tabelas/` e figuras em `figuras/`).
