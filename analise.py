"""Projeto COE241/COS868 — EDA, MLE, Inferência Bayesiana e LRT sobre o dataset M-Lab NDT.

Uso:  python3 analise.py    (gera figuras/ e tabelas/)
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).parent
FIG, TAB = ROOT / "figuras", ROOT / "tabelas"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

A, B = "client01", "client08"   # clientes escolhidos (ver relatório, seção 3)
N_T = 1000                      # pacotes fixos por teste (modelo Binomial)
ALPHA = 0.05

# ---------------------------------------------------------------- dados
df = pd.read_csv(ROOT / "data" / "ndt_tests_corrigido.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])
# Mbps e ms deixam os parâmetros em escala legível (β em bps seria ~1e-9)
df["dl_mbps"] = df.download_throughput_bps / 1e6
df["ul_mbps"] = df.upload_throughput_bps / 1e6
df["rtt_dl_ms"] = df.rtt_download_sec * 1e3
df["rtt_ul_ms"] = df.rtt_upload_sec * 1e3
df["loss"] = df.packet_loss_percent / 100  # fração em [0,1]

VARS = {  # coluna: (rótulo, modelo)
    "dl_mbps": ("Throughput download (Mbps)", "gamma"),
    "ul_mbps": ("Throughput upload (Mbps)", "gamma"),
    "rtt_dl_ms": ("RTT download (ms)", "normal"),
    "rtt_ul_ms": ("RTT upload (ms)", "normal"),
    "loss": ("Fração de perda", "binom"),
}


TEX_HEAD = {  # cabeçalhos com símbolos matemáticos -> LaTeX
    "θ_MLE": r"$\hat\theta_{\mathrm{MLE}}$", "E[theta|r]": r"$E[\theta\mid r]$", "E[θ|dados]": r"$E[\theta\mid \mathrm{dados}]$",
    "k̂ ou σ̂²": r"$\hat k$ ou $\hat\sigma^2$", "χ²_1;0.95": r"$\chi^2_{1;0{,}95}$", "W_obs": r"$W_{\mathrm{obs}}$",
    "a_n": "$a_n$", "b_n": "$b_n$", "mu_n": r"$\mu_n$", "tau2_n": r"$\tau_n^2$", "mu": r"$\hat\mu$", "sigma2": r"$\hat\sigma^2$",
    "k": r"$\hat k$", "beta": r"$\hat\beta$", "p": r"$\hat p$", "E_pred": r"$E[\mathrm{pred}]$", "Var_pred": r"$\mathrm{Var}[\mathrm{pred}]$",
    "n_A": "$n_A$", "n_B": "$n_B$", "n_treino": r"$n_{\mathrm{treino}}$", "n_teste": r"$n_{\mathrm{teste}}$",
    "ℓ0": r"$\ell_0$", "ℓ1": r"$\ell_1$", "log Λ": r"$\log\Lambda$", "média_A": r"$\bar Y_A$", "média_B": r"$\bar Y_B$",
    "média_conjunta": r"$\bar Y$", "média_teste": "média teste", "var_teste": "var.\\ teste", "rejeita H0": "rejeita $H_0$",
    "não rejeita H0": "não rejeita $H_0$","erro_rel_média": r"erro rel.\ $E$", "erro_rel_var": r"erro rel.\ Var",
}


def _tex(s: str) -> str:
    if s in TEX_HEAD:
        return TEX_HEAD[s]
    if s == "nan":
        return "--"
    s = re.sub(r"([-\d.]+)e([+-])0*(\d+)", lambda m: rf"${m[1]}\times10^{{{'-' if m[2] == '-' else ''}{m[3]}}}$", s)
    s = re.sub(r"(\d)\.(\d)", r"\1{,}\2", s)  # vírgula decimal (pt-BR); {,} funciona em texto e em modo matemático
    parts = s.split("$")  # partes ímpares estão em modo matemático: lá "_" é subscrito e não pode ser escapado
    for i in range(0, len(parts), 2):
        parts[i] = parts[i].replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")
    return "$".join(parts)


def salvar_tabela(d: pd.DataFrame, path: str, fmt="{:.4g}", so_tex=False):
    """Salva DataFrame em tabelas/ como LaTeX (.tex, para \\input{} no relatório) e, se so_tex=False, Markdown."""
    d = d.reset_index()
    cells = [[fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in row] for row in d.values]
    if not so_tex:
        lines = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
        lines += ["| " + " | ".join(r) + " |" for r in cells]
        (TAB / path).write_text("\n".join(lines) + "\n")
    # adjustbox só reduz tabelas largas (até 15 colunas); as estreitas ficam no tamanho normal
    tex = [r"\begin{adjustbox}{max width=\linewidth}", r"\begin{tabular}{" + "l" * len(d.columns) + "}", r"\toprule",
           " & ".join(_tex(str(c)) for c in d.columns) + r" \\", r"\midrule"]
    tex += [" & ".join(_tex(c) for c in r) + r" \\" for r in cells]
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}"]
    (TAB / path).with_suffix(".tex").write_text("\n".join(tex) + "\n")


# ---------------------------------------------------------------- 3.1 EDA
QS = [0.5, 0.9, 0.95, 0.99]


def describe(s: pd.Series) -> pd.Series:
    out = {"n": len(s), "média": s.mean(), "mediana": s.median(), "variância": s.var(ddof=1), "desvio": s.std(ddof=1)}
    out |= {f"q{q:g}": s.quantile(q) for q in QS if q != 0.5}
    return pd.Series(out)


for col, (label, _) in VARS.items():
    for by in ("client", "server"):
        t = df.groupby(by)[col].apply(describe).unstack()
        t["n"] = t["n"].astype(int)
        salvar_tabela(t, f"eda_{col}_por_{by}.md")
    # quantis baixos de throughput: a "cauda ruim" de vazão está à esquerda
    if col.endswith("mbps"):
        salvar_tabela(df.groupby("client")[col].quantile([0.01, 0.05, 0.1]).unstack(), f"eda_{col}_quantis_baixos.md")

sel = df[df.client.isin([A, B])]

# histogramas + boxplots das 5 variáveis para os dois clientes
fig, axs = plt.subplots(2, 5, figsize=(22, 8))
for j, (col, (label, _)) in enumerate(VARS.items()):
    for c, color in ((A, "tab:blue"), (B, "tab:orange")):
        axs[0, j].hist(sel.loc[sel.client == c, col], bins=40, alpha=0.6, color=color, label=c, density=True)
    axs[0, j].set_title(label)
    axs[0, j].legend()
    axs[1, j].boxplot([sel.loc[sel.client == c, col] for c in (A, B)], tick_labels=[A, B])
    axs[1, j].set_title(label)
fig.suptitle(f"Histogramas e boxplots — {A} vs {B}")
fig.tight_layout()
fig.savefig(FIG / "eda_hist_box.png", dpi=120)
plt.close(fig)

# scatter: throughput download x RTT download, colorido por servidor
fig, axs = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
for ax, c in zip(axs, (A, B)):
    s = sel[sel.client == c]
    for srv, g in s.groupby("server"):
        ax.scatter(g.rtt_dl_ms, g.dl_mbps, s=10, alpha=0.6, label=srv)
    ax.set(title=c, xlabel="RTT download (ms)", ylabel="Throughput download (Mbps)")
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "eda_scatter_rtt_throughput.png", dpi=120)
plt.close(fig)

# scatter extra: perda x throughput download
fig, ax = plt.subplots(figsize=(7, 5))
for c in (A, B):
    s = sel[sel.client == c]
    ax.scatter(s.loss * 100, s.dl_mbps, s=10, alpha=0.5, label=c)
ax.set(xlabel="Perda (%)", ylabel="Throughput download (Mbps)", title="Perda x throughput")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "eda_scatter_perda_throughput.png", dpi=120)
plt.close(fig)

# série temporal: mostra a mudança de regime do client08 (relevante para a divisão treino/teste)
fig, axs = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
for c in (A, B):
    s = sel[sel.client == c].sort_values("timestamp")
    axs[0].plot(s.timestamp, s.dl_mbps.rolling(20).median(), label=c)
    axs[1].plot(s.timestamp, (s.loss * 100).rolling(20).median(), label=c)
axs[0].set(ylabel="Throughput down (Mbps)", title="Mediana móvel (20 testes) ao longo de agosto/2025")
axs[1].set(ylabel="Perda (%)")
axs[0].legend()
fig.tight_layout()
fig.savefig(FIG / "eda_serie_temporal.png", dpi=120)
plt.close(fig)

# boxplots de RTT por servidor (explica a bimodalidade)
fig, ax = plt.subplots(figsize=(10, 4.5))
srvs = sorted(df.server.unique())
ax.boxplot([df.loc[df.server == s, "rtt_dl_ms"] for s in srvs], tick_labels=srvs)
ax.set(ylabel="RTT download (ms)", title="RTT download por servidor (todos os clientes)")
fig.tight_layout()
fig.savefig(FIG / "eda_rtt_por_servidor.png", dpi=120)
plt.close(fig)


# ---------------------------------------------------------------- 3.2 MLE
def mle(x: np.ndarray, model: str) -> dict:
    if model == "gamma":
        k, _, scale = stats.gamma.fit(x, floc=0)
        return {"k": k, "beta": 1 / scale}
    if model == "normal":
        return {"mu": x.mean(), "sigma2": x.var(ddof=0)}  # MLE usa 1/n
    return {"p": x.mean()}  # Binomial(N_T, p): p̂ = Σx / (n·N_T) = média das frações


def dist(model: str, th: dict):
    if model == "gamma":
        return stats.gamma(th["k"], scale=1 / th["beta"])
    if model == "normal":
        return stats.norm(th["mu"], np.sqrt(th["sigma2"]))
    return stats.binom(N_T, th["p"])


rows, theta = [], {}
for c in (A, B):
    s = sel[sel.client == c]
    fig, axs = plt.subplots(2, 5, figsize=(24, 9))
    for j, (col, (label, model)) in enumerate(VARS.items()):
        x = s[col].to_numpy()
        th = theta[c, col] = mle(x, model)
        d = dist(model, th)
        rows.append({"cliente": c, "variável": label, "modelo": model, **{k: v for k, v in th.items()},
                     "loglik": (d.logpmf(np.round(x * N_T)) if model == "binom" else d.logpdf(x)).sum()})
        ax = axs[0, j]
        if model == "binom":
            cnt = np.round(x * N_T)
            ax.hist(cnt, bins=40, density=True, alpha=0.6, label="dados (contagem x=1000·fração)")
            ks = np.arange(0, cnt.max() + 1)
            ax.plot(ks, d.pmf(ks), "r-", label=f"Binomial(1000, p̂={th['p']:.4f})")
            ax.set_xlabel("perdas em 1000 pacotes")
            qq_x, qq_t = np.sort(cnt), d.ppf((np.arange(1, len(cnt) + 1) - 0.5) / len(cnt))
        else:
            ax.hist(x, bins=40, density=True, alpha=0.6, label="dados")
            g = np.linspace(x.min(), x.max(), 400)
            ax.plot(g, d.pdf(g), "r-", label=f"{model} MLE")
            qq_x, qq_t = np.sort(x), d.ppf((np.arange(1, len(x) + 1) - 0.5) / len(x))
        ax.set_title(f"{c} — {label}")
        ax.legend(fontsize=8)
        ax = axs[1, j]
        ax.scatter(qq_t, qq_x, s=8)
        lim = [min(qq_t.min(), qq_x.min()), max(qq_t.max(), qq_x.max())]
        ax.plot(lim, lim, "r--")
        ax.set(xlabel="quantis teóricos", ylabel="quantis amostrais", title=f"QQ plot — {label}")
    fig.tight_layout()
    fig.savefig(FIG / f"mle_ajuste_{c}.png", dpi=110)
    plt.close(fig)
salvar_tabela(pd.DataFrame(rows).set_index("cliente"), "mle_parametros.md", fmt="{:.6g}")


def fmt_param(model: str, th: dict) -> str:
    if model == "gamma":
        return rf"$\hat k={th['k']:.4g}$; $\hat\beta={th['beta']:.4g}$ (média {th['k'] / th['beta']:.1f})"
    if model == "normal":
        return rf"$\hat\mu={th['mu']:.2f}$; $\hat\sigma^2={th['sigma2']:.1f}$"
    return rf"$\hat p={th['p']:.4g}$"


# tabela compacta para o corpo do relatório (os números do texto vêm daqui, não são digitados)
salvar_tabela(pd.DataFrame({c: {f"{label} ({model})": fmt_param(model, theta[c, col]) for col, (label, model) in VARS.items()}
                            for c in (A, B)}).rename_axis("variável"), "corpo_mle.tex", so_tex=True)


# ---------------------------------------------------------------- 3.3 Bayes
def chrono_split(s: pd.DataFrame, frac=0.7, shuffle=False):
    s = s.sample(frac=1, random_state=42) if shuffle else s.sort_values("timestamp")
    cut = int(len(s) * frac)
    return s.iloc[:cut], s.iloc[cut:]


def bayes(x_tr: np.ndarray, model: str, th: dict, prior: dict) -> dict:
    n = len(x_tr)
    if model == "normal":  # σ² conhecido = σ̂²_MLE
        s2 = th["sigma2"]
        tau2n = 1 / (1 / prior["tau0_2"] + n / s2)
        mun = tau2n * (prior["mu0"] / prior["tau0_2"] + n * x_tr.mean() / s2)
        return {"mu_n": mun, "tau2_n": tau2n, "E[theta|r]": mun,
                "E_pred": mun, "Var_pred": s2 + tau2n}
    if model == "gamma":  # k conhecido = k̂_MLE
        k = th["k"]
        an, bn = prior["a0"] + n * k, prior["b0"] + x_tr.sum()
        assert an > 2, f"a_n={an:.3g}: média (a_n>1) e variância (a_n>2) preditivas não existem"  # eqs. 24-25
        return {"a_n": an, "b_n": bn, "E[theta|r]": an / bn,
                "E_pred": k * bn / (an - 1), "Var_pred": k * (k + an - 1) * bn**2 / ((an - 1) ** 2 * (an - 2))}
    x = np.round(x_tr * N_T)  # contagens de perda por teste
    an, bn = prior["a0"] + x.sum(), prior["b0"] + n * N_T - x.sum()
    var_cnt = N_T * an * bn * (an + bn + N_T) / ((an + bn) ** 2 * (an + bn + 1))
    return {"a_n": an, "b_n": bn, "E[theta|r]": an / (an + bn),
            "E_pred": an / (an + bn), "Var_pred": var_cnt / N_T**2}  # em fração (contagem / n*)


PRIORS = {  # fracamente informativas (ver relatório)
    "normal": {"mu0": 50.0, "tau0_2": 100.0**2},  # RTT ~ 50 ms ± 100 ms
    "gamma": {"a0": 1.0, "b0": 1.0},             # β ~ Gamma(1,1): exponencial, cauda longa
    "binom": {"a0": 1.0, "b0": 1.0},             # uniforme em [0,1]
}
PRIORS_FORTES = {  # prior forte e "errada", só para mostrar o efeito da prior
    "normal": {"mu0": 200.0, "tau0_2": 1.0},
    "gamma": {"a0": 5000.0, "b0": 5000.0},
    "binom": {"a0": 500.0, "b0": 500.0},
}

def mc_check(model: str, th: dict, post: dict, n=400_000) -> tuple:
    """Confere E e Var da preditiva fechada simulando θ ~ posterior e depois y ~ likelihood(θ)."""
    rng = np.random.default_rng(1)
    if model == "normal":
        y = rng.normal(rng.normal(post["mu_n"], np.sqrt(post["tau2_n"]), n), np.sqrt(th["sigma2"]))
    elif model == "gamma":
        y = rng.gamma(th["k"], 1 / rng.gamma(post["a_n"], 1 / post["b_n"], n))  # numpy usa scale = 1/rate
    else:
        y = rng.binomial(N_T, rng.beta(post["a_n"], post["b_n"], n)) / N_T
    em, ev = abs(y.mean() / post["E_pred"] - 1), abs(y.var() / post["Var_pred"] - 1)
    assert em < 0.01 and ev < 0.05, (model, em, ev)  # erro de Monte Carlo com 4e5 amostras fica bem abaixo disso
    return em, ev


THETA_KEY = {"normal": "mu", "gamma": "beta", "binom": "p"}  # parâmetro que a prior conjugada atualiza
brows, srows, mrows = [], [], []
for c, shuffle in ((A, False), (B, False), (A, True), (B, True)):
    s = sel[sel.client == c]
    tr, te = chrono_split(s, shuffle=shuffle)
    for col, (label, model) in VARS.items():
        x_tr = tr[col].to_numpy()
        th_tr = mle(x_tr, model)  # MLE no treino, para usar como parâmetro "conhecido"
        post = bayes(x_tr, model, th_tr, PRIORS[model])
        brows.append({"cliente": c, "divisão": "aleatória" if shuffle else "cronológica", "variável": label, "n_treino": len(tr), "n_teste": len(te),
                      "θ_MLE": th_tr[THETA_KEY[model]], **post,
                      "média_teste": te[col].mean(), "var_teste": te[col].var(ddof=1)})
        if shuffle:
            continue
        em, ev = mc_check(model, th_tr, post)
        mrows.append({"cliente": c, "variável": label, "E_pred": post["E_pred"], "erro_rel_média": em,
                      "Var_pred": post["Var_pred"], "erro_rel_var": ev})
        for n in (5, len(tr)):
            th_n = mle(x_tr[:n], model)  # σ² e k reestimados com as mesmas n observações
            row = {"cliente": c, "variável": label, "n": n, "θ_MLE": th_n[THETA_KEY[model]]}
            for name, pr in (("fraca", PRIORS[model]), ("forte", PRIORS_FORTES[model])):
                row[f"prior {name}"] = bayes(x_tr[:n], model, th_n, pr)["E[theta|r]"]
            srows.append(row)
bt = pd.DataFrame(brows).set_index("cliente")
salvar_tabela(bt, "bayes_resultados.md", fmt="{:.6g}")
st = pd.DataFrame(srows).set_index("cliente")
salvar_tabela(st, "bayes_sensibilidade_prior.md", fmt="{:.6g}")
salvar_tabela(pd.DataFrame(mrows).set_index("cliente"), "bayes_verificacao_mc.md", fmt="{:.4g}")

# tabelas compactas para o corpo do relatório
fmt_post = {"normal": lambda r: rf"$\mu_n={r.mu_n:.2f}$; $\tau_n^2={r.tau2_n:.2f}$",
            "gamma": lambda r: rf"$a_n={r.a_n:.1f}$; $b_n={r.b_n:.0f}$",
            "binom": lambda r: rf"$a_n={r.a_n:.0f}$; $b_n={r.b_n:.0f}$"}
crono = bt[bt["divisão"] == "cronológica"].reset_index()
crono["posterior"] = [fmt_post[VARS[col][1]](r) for r, col in zip(crono.itertuples(), list(VARS) * 2)]
salvar_tabela(crono.set_index("cliente")[["variável", "posterior", "E_pred", "Var_pred", "média_teste", "var_teste"]],
              "corpo_bayes.tex", so_tex=True)
salvar_tabela(st.loc[[A], ["variável", "n", "θ_MLE", "prior fraca", "prior forte"]], "corpo_sensibilidade.tex", so_tex=True)

# gráfico: preditiva posterior vs histograma do teste
fig, axs = plt.subplots(2, 5, figsize=(24, 8))
for i, c in enumerate((A, B)):
    s = sel[sel.client == c]
    tr, te = chrono_split(s)
    for j, (col, (label, model)) in enumerate(VARS.items()):
        ax = axs[i, j]
        th_tr = mle(tr[col].to_numpy(), model)
        post = bayes(tr[col].to_numpy(), model, th_tr, PRIORS[model])
        if model == "binom":
            cnt = np.round(te[col].to_numpy() * N_T)
            ax.hist(cnt, bins=40, density=True, alpha=0.6, label="teste")
            ks = np.arange(0, cnt.max() + 1)
            ax.plot(ks, stats.betabinom(N_T, post["a_n"], post["b_n"]).pmf(ks), "r-", label="Beta-Binomial pred.")
        else:
            x = te[col].to_numpy()
            ax.hist(x, bins=40, density=True, alpha=0.6, label="teste")
            g = np.linspace(x.min(), x.max(), 400)
            if model == "normal":
                pdf = stats.norm(post["E_pred"], np.sqrt(post["Var_pred"])).pdf(g)
            else:  # BetaPrime(k, a_n) escalada por b_n (eq. 23)
                pdf = stats.betaprime(th_tr["k"], post["a_n"], scale=post["b_n"]).pdf(g)
            ax.plot(g, pdf, "r-", label="preditiva posterior")
        ax.set_title(f"{c} — {label}", fontsize=9)
        ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "bayes_preditiva_vs_teste.png", dpi=110)
plt.close(fig)


# ---------------------------------------------------------------- 6 LRT
def lrt(ya: np.ndarray, yb: np.ndarray, model: str) -> dict:
    """LRT com parâmetro de forma/variância comum e conhecido.

    Calcula ℓ0 e ℓ1 direto das densidades e confere que a fórmula fechada de W (enunciado, itens 6.1.3 e 6.2.3)
    é igual a -2(ℓ0 - ℓ1) nos próprios dados.
    """
    y = np.concatenate([ya, yb])
    if model == "gamma":
        par = stats.gamma.fit(y, floc=0)[0]  # k comum: MLE na amostra conjunta
        ll = lambda x, m: stats.gamma(par, scale=m / par).logpdf(x).sum()  # β̂ = k/ȳ  <=>  scale = ȳ/k
        w = 2 * par * (len(ya) * np.log(y.mean() / ya.mean()) + len(yb) * np.log(y.mean() / yb.mean()))
    else:
        # σ² comum: MLE sob H1 (desvios em torno da média de cada grupo, divididos por n)
        par = (((ya - ya.mean()) ** 2).sum() + ((yb - yb.mean()) ** 2).sum()) / len(y)
        ll = lambda x, m: stats.norm(m, np.sqrt(par)).logpdf(x).sum()
        w = len(ya) * len(yb) / len(y) * (ya.mean() - yb.mean()) ** 2 / par
    l0 = ll(y, y.mean())
    l1 = ll(ya, ya.mean()) + ll(yb, yb.mean())
    assert np.isclose(w, -2 * (l0 - l1)), (model, w, -2 * (l0 - l1))
    return {"par": par, "ℓ0": l0, "ℓ1": l1, "log Λ": l0 - l1, "W_obs": w}


crit = stats.chi2.ppf(1 - ALPHA, df=1)
lrows = []
for col, (label, model) in VARS.items():
    if model == "binom":
        continue
    ya, yb = (sel.loc[sel.client == c, col].to_numpy() for c in (A, B))
    r = lrt(ya, yb, model)
    lrows.append({"variável": label, "n_A": len(ya), "n_B": len(yb),
                  "média_A": ya.mean(), "média_B": yb.mean(), "média_conjunta": np.concatenate([ya, yb]).mean(),
                  "k̂ ou σ̂²": r["par"], "ℓ0": r["ℓ0"], "ℓ1": r["ℓ1"], "log Λ": r["log Λ"], "W_obs": r["W_obs"],
                  "p-valor": stats.chi2.sf(r["W_obs"], 1), "decisão": "rejeita H0" if r["W_obs"] > crit else "não rejeita H0"})
lt = pd.DataFrame(lrows).set_index("variável")
salvar_tabela(lt, "lrt_resultados.md", fmt="{:.6g}")
salvar_tabela(lt.drop(columns=["n_A", "n_B", "média_conjunta"]), "corpo_lrt.tex", so_tex=True)

print("ok — figuras em", FIG, "e tabelas em", TAB)
