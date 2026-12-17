"""Projeto COE241/COS868 — EDA, MLE, Inferência Bayesiana e LRT sobre o dataset M-Lab NDT.

Uso:  python3 analise.py

Gera figuras/ (PNG), tabelas/ (Markdown + LaTeX) e tabelas/numeros.tex, com os números citados no texto do
relatório como macros LaTeX (\\numXxx). Assim nenhum número do relatorio.tex é digitado à mão.
O script para com erro (assert) se alguma verificação falhar.
"""
import locale
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, special, stats

ROOT = Path(__file__).parent
FIG, TAB = ROOT / "figuras", ROOT / "tabelas"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

A, B = "client01", "client08"   # clientes escolhidos (relatório, Seção 3.2)
N_T = 1000                      # pacotes fixos por teste (modelo Binomial, sugestão do enunciado)
ALPHA = 0.05
FIM_SEMANA1 = "2025-08-08"      # evento de rede da primeira semana (01-07/08)
PROX, DIST = ["server01", "server02", "server03", "server07"], ["server04", "server05", "server06"]

try:  # vírgula decimal nos eixos dos gráficos (pt-BR); sem o locale, fica o ponto
    locale.setlocale(locale.LC_NUMERIC, "pt_BR.UTF-8")
    plt.rcParams["axes.formatter.use_locale"] = True
except locale.Error:
    pass


# ================================================================ saída: tabelas, figuras e números do texto
TEX_HEAD = {  # cabeçalhos com símbolos matemáticos -> LaTeX
    "θ_MLE": r"$\hat\theta_{\mathrm{MLE}}$", "E[θ|dados]": r"$E[\theta\mid \mathrm{dados}]$",
    "k̂ ou σ̂²": r"$\hat k$ ou $\hat\sigma^2$", "W_obs": r"$W_{\mathrm{obs}}$", "W_ef": r"$W_{\mathrm{ef}}$",
    "a_n": "$a_n$", "b_n": "$b_n$", "mu_n": r"$\mu_n$", "tau2_n": r"$\tau_n^2$", "mu": r"$\hat\mu$", "sigma2": r"$\hat\sigma^2$",
    "k": r"$\hat k$", "beta": r"$\hat\beta$", "p": r"$\hat p$", "E_pred": r"$E[\mathrm{pred}]$", "Var_pred": r"$\mathrm{Var}[\mathrm{pred}]$",
    "n_A": "$n_A$", "n_B": "$n_B$", "n_treino": r"$n_{\mathrm{treino}}$", "n_teste": r"$n_{\mathrm{teste}}$",
    "ℓ0": r"$\ell_0$", "ℓ1": r"$\ell_1$", "log Λ": r"$\log\Lambda$", "média_A": r"$\bar Y_A$", "média_B": r"$\bar Y_B$",
    "média_conjunta": r"$\bar Y$", "média_teste": "média teste", "var_teste": r"var.\ teste", "rejeita H0": "rejeita $H_0$",
    "não rejeita H0": "não rejeita $H_0$", "erro_rel_média": r"erro rel.\ $E$", "erro_rel_var": r"erro rel.\ Var",
    "IC 95% de θ": r"IC 95\% de $\theta$", "ρ1": r"$\rho_1$", "ρ_A": r"$\rho_A$", "ρ_B": r"$\rho_B$",
    "n_efetivo": r"$n_{\mathrm{ef}}$", "n_t": "$n_t$", "p_ef": r"p-valor$_{\mathrm{ef}}$",
    "IC95_inf": r"IC 95\% inf.", "IC95_sup": r"IC 95\% sup.", "E[p|dados]": r"$E[p\mid\mathrm{dados}]$",
    "com_rtt_acima_200ms": "RTT $>$ 200 ms", "mediana_A": r"mediana$_A$", "mediana_B": r"mediana$_B$",
    "par_3.2": r"$k$/$\sigma^2$ (3.2)", "par_treino": r"$k$/$\sigma^2$ (treino)", "E_pred_3.2": r"$E[\mathrm{pred}]$",
    "Var_pred_3.2": r"Var (3.2)", "k_H1": r"$\hat k_{H_1}$", "W_kH1": r"$W$ ($\hat k_{H_1}$)",
    "p Mann-Whitney": "p Mann--Whitney", "IC 95% de μA−μB": r"IC 95\% de $\mu_A-\mu_B$", "W_completo": r"$W$ completo", "p_completo": "p-valor completo",
    "decisão_completo": "decisão (completo)", "n_par": "parâmetros", "ΔAIC": r"$\Delta$AIC", "E_pred_treino": r"$E[\mathrm{pred}]$ (treino)", "Var_pred_treino": r"Var (treino)",
}


CURTO = {  # rótulos curtos nas tabelas LaTeX, para as tabelas largas caberem na página com letra legível
    "Throughput download (Mbps)": "Thr. down (Mbps)", "Throughput upload (Mbps)": "Thr. up (Mbps)",
    "RTT download (ms)": "RTT down (ms)", "RTT upload (ms)": "RTT up (ms)", "Fração de perda": "Perda (fração)",
    "download_throughput_bps": "thr. down (bit/s)", "upload_throughput_bps": "thr. up (bit/s)",
    "rtt_download_sec": "RTT down (s)", "rtt_upload_sec": "RTT up (s)", "packet_loss_percent": "perda (%)",
}


def _tex(s: str) -> str:
    """Converte uma célula/número em LaTeX: notação científica, vírgula decimal e escape fora do modo matemático."""
    if s in TEX_HEAD:
        return TEX_HEAD[s]
    s = CURTO.get(s, s)
    if s == "nan":
        return "--"
    s = re.sub(r"([-\d.]+)e([+-])0*(\d+)", lambda m: rf"${m[1]}\times10^{{{'-' if m[2] == '-' else ''}{m[3]}}}$", s)
    s = re.sub(r"(\d)\.(\d)", r"\1{,}\2", s)  # vírgula decimal; {,} funciona em texto e em modo matemático
    parts = s.split("$")  # partes ímpares estão em modo matemático: lá "_" é subscrito e não pode ser escapado
    for i in range(0, len(parts), 2):
        parts[i] = parts[i].replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")
    return "$".join(parts)


def salvar_tabela(d: pd.DataFrame, nome: str, fmt="{:.4g}", so_tex=False):
    """Salva em tabelas/<nome>.tex (para \\input{} no relatório) e, se so_tex=False, também .md."""
    d = d.reset_index()
    cells = [[fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in row] for row in d.values]
    if not so_tex:
        lines = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
        lines += ["| " + " | ".join(r) + " |" for r in cells]
        (TAB / f"{nome}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # adjustbox só reduz tabelas largas; as estreitas ficam no tamanho normal
    # 1% de folga na largura evita aviso de "overfull" por arredondamento
    tex = [r"\noindent", r"\begin{adjustbox}{max width=0.99\linewidth}", r"\begin{tabular}{" + "l" * len(d.columns) + "}", r"\toprule",
           " & ".join(_tex(str(c)) for c in d.columns) + r" \\", r"\midrule"]
    tex += [" & ".join(_tex(c) for c in r) + r" \\" for r in cells]
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}"]
    (TAB / f"{nome}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def salvar_fig(fig, nome: str, dpi=180):
    fig.tight_layout()
    fig.savefig(FIG / f"{nome}.png", dpi=dpi)
    plt.close(fig)


def salvar_paineis(fig, nome: str):
    """Exporta grupos de até duas variáveis, mantendo fontes legíveis no relatório."""
    fig.tight_layout()
    fig.canvas.draw()
    grupos = (("throughput", (0, 1)), ("rtt", (2, 3)), ("perda", (4,)))
    for sufixo, indices in grupos:
        selecionados = [fig.axes[linha * 5 + j] for linha in range(2) for j in indices]
        for ax in fig.axes:
            ax.set_visible(ax in selecionados)
        caixas = [fig.axes[linha * 5 + j].get_tightbbox(fig.canvas.get_renderer())
                  for linha in range(2) for j in indices]
        bbox = matplotlib.transforms.Bbox.union(caixas).transformed(fig.dpi_scale_trans.inverted())
        fig.savefig(FIG / f"{nome}_{sufixo}.png", dpi=180, bbox_inches=bbox.expanded(1.03, 1.04))
    # Visão completa mantida para inspeção fora do PDF.
    for ax in fig.axes:
        ax.set_visible(True)
    fig.savefig(FIG / f"{nome}.png", dpi=180)
    plt.close(fig)


NUM: dict = {}


def num(nome: str, x, fmt: str = ".3g"):
    """Registra um número citado no texto; vira a macro \\num<nome> em tabelas/numeros.tex."""
    assert re.fullmatch(r"[A-Za-z]+", nome) and nome not in NUM, nome
    s = format(x, fmt) if not isinstance(x, str) else x
    NUM[nome] = _tex(s.replace(",", r"\,"))  # separador de milhar do Python vira espaço fino


def br(x: float, fmt: str = ".4g") -> str:
    """Número com vírgula decimal, para legendas dos gráficos."""
    return format(x, fmt).replace(".", ",")


# ================================================================ dados e pré-processamento
RAW_COLS = ["download_throughput_bps", "rtt_download_sec", "upload_throughput_bps", "rtt_upload_sec", "packet_loss_percent"]
df = pd.read_csv(ROOT / "data" / "ndt_tests_corrigido.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])
# o dataset marca testes que falharam com -1 (ou RTT -0,001 s): nenhuma dessas grandezas pode ser negativa
invalid = (df[RAW_COLS] < 0).any(axis=1)
removidas = df.loc[invalid, ["timestamp", *RAW_COLS, "client", "server"]].assign(
    timestamp=lambda d: d.timestamp.dt.strftime("%d/%m %H:%M")).set_index("timestamp")
N_BRUTO = len(df)
num("Bruto", N_BRUTO, ",d")
num("Removidas", int(invalid.sum()), "d")
df = df[~invalid].copy()
assert (df[RAW_COLS] >= 0).all().all()
num("Analisadas", len(df), ",d")
# Mbps e ms deixam os parâmetros em escala legível (β em bps seria ~1e-9)
df["dl_mbps"] = df.download_throughput_bps / 1e6
df["ul_mbps"] = df.upload_throughput_bps / 1e6
df["rtt_dl_ms"] = df.rtt_download_sec * 1e3
df["rtt_ul_ms"] = df.rtt_upload_sec * 1e3
df["loss"] = df.packet_loss_percent / 100  # fração em [0,1]
df["dist"] = df.server.isin(DIST)
df["semana1"] = df.timestamp < FIM_SEMANA1

VARS = {  # coluna: (rótulo, modelo)
    "dl_mbps": ("Throughput download (Mbps)", "gamma"),
    "ul_mbps": ("Throughput upload (Mbps)", "gamma"),
    "rtt_dl_ms": ("RTT download (ms)", "normal"),
    "rtt_ul_ms": ("RTT upload (ms)", "normal"),
    "loss": ("Fração de perda", "binom"),
}
THETA_KEY = {"normal": "mu", "gamma": "beta", "binom": "p"}  # parâmetro que a prior conjugada atualiza

periodo = df.groupby("client").timestamp.agg(["min", "max", "size"])
salvar_tabela(removidas, "preproc_linhas_removidas", fmt="{:.6g}")
salvar_tabela(pd.DataFrame({"linhas no arquivo": [N_BRUTO], "removidas": [len(removidas)],
                            "analisadas": [len(df)], "perda exatamente 0 (%)": [100 * (df.loss == 0).mean()],
                            "início": [df.timestamp.min().strftime("%d/%m/%Y")], "fim": [df.timestamp.max().strftime("%d/%m/%Y")]}
                           ).set_index("linhas no arquivo"), "preproc_resumo", fmt="{:.3g}")
salvar_tabela(periodo.assign(primeiro=periodo["min"].dt.strftime("%d/%m"), último=periodo["max"].dt.strftime("%d/%m"))
              [["primeiro", "último", "size"]].rename(columns={"size": "testes"}), "preproc_periodo_por_cliente")
num("PerdaZero", 100 * (df.loss == 0).mean(), ".1f")
num("PerdaMediana", 100 * df.loss.median(), ".2f"); num("PerdaAbaixoUm", 100 * (df.loss < 0.01).mean(), ".0f")
num("PerdaQNoveNove", 100 * df.loss.quantile(0.99), ".0f")
assert df.loss.median() < 0.01 < df.loss.quantile(0.99)  # texto: tipicamente perto de 0, com cauda longa
num("ClientesDesdeUm", int((periodo["min"] < "2025-08-02").sum()), "d")
num("InicioClienteA", periodo.loc[A, "min"].strftime("%d/%m"))
num("InicioMaisTarde", periodo["min"].max().strftime("%d/%m"))
num("InicioOutrosMin", periodo.loc[periodo["min"] >= "2025-08-02", "min"].min().strftime("%d/%m"))
num("TestesServerSete", int((df.server == "server07").sum()), ",d")

# ================================================================ 3.1 EDA
QS = [0.9, 0.95, 0.99]


def describe(s: pd.Series) -> pd.Series:
    out = {"n": len(s), "média": s.mean(), "mediana": s.median(), "variância": s.var(ddof=1), "desvio": s.std(ddof=1)}
    return pd.Series(out | {f"q{q:g}": s.quantile(q) for q in QS})


for col in VARS:
    for by in ("client", "server"):
        t = df.groupby(by)[col].apply(describe).unstack()
        t["n"] = t["n"].astype(int)
        salvar_tabela(t, f"eda_{col}_por_{by}")
    if col.endswith("mbps"):  # quantis baixos de throughput: a "cauda ruim" de vazão está à esquerda
        salvar_tabela(df.groupby("client")[col].quantile([0.01, 0.05, 0.1]).unstack(), f"eda_{col}_quantis_baixos")

g_cli, g_srv = df.groupby("client"), df.groupby("server")
# resumos para o corpo do relatório
salvar_tabela(pd.DataFrame({"média thr.": g_srv.dl_mbps.mean(), "mediana thr.": g_srv.dl_mbps.median(),
                            "mediana RTT (ms)": g_srv.rtt_dl_ms.median(), "q0.99 RTT (ms)": g_srv.rtt_dl_ms.quantile(.99),
                            "média perda (%)": 100 * g_srv.loss.mean(), "mediana perda (%)": 100 * g_srv.loss.median(),
                            "q0.99 perda (%)": 100 * g_srv.loss.quantile(.99)}).rename_axis("servidor"),
              "corpo_eda_servidor", fmt="{:.3g}", so_tex=True)
DESTAQUES = ["client01", "client05", "client08", "client10", "client11", "client12", "client13"]
salvar_tabela(pd.DataFrame({"média thr.": g_cli.dl_mbps.mean(), "mediana thr.": g_cli.dl_mbps.median(),
                            "q0.05 thr.": g_cli.dl_mbps.quantile(.05), "desvio thr.": g_cli.dl_mbps.std(),
                            "mediana RTT": g_cli.rtt_dl_ms.median(), "q0.99 RTT": g_cli.rtt_dl_ms.quantile(.99),
                            "média perda (%)": 100 * g_cli.loss.mean(), "q0.99 perda (%)": 100 * g_cli.loss.quantile(.99)})
              .loc[DESTAQUES].rename_axis("cliente"), "corpo_eda_cliente", fmt="{:.3g}", so_tex=True)

med_dl = g_cli.dl_mbps.median()
GIGA = ["client01", "client02", "client03", "client04", "client06", "client07", "client09"]
num("GigaMin", med_dl[GIGA].min(), ".0f"); num("GigaMax", med_dl[GIGA].max(), ".0f")
num("LentoMin", med_dl[["client05", "client08", "client10"]].min(), ".0f")
num("LentoMax", med_dl[["client05", "client08", "client10"]].max(), ".0f")
num("TrezeDesvio", g_cli.dl_mbps.std()["client13"], ".0f")
num("TrezeMediana", med_dl["client13"], ".0f")
num("RttMedMin", g_cli.rtt_dl_ms.median().min(), ".0f"); num("RttMedMax", g_cli.rtt_dl_ms.median().max(), ".0f")
num("RazaoVazaoDist", g_srv.dl_mbps.mean()[PROX].mean() / g_srv.dl_mbps.mean()[DIST].mean(), ".1f")
num("PerdaQNoveNoveDist", 100 * df[df.dist].loss.quantile(.99), ".0f")
num("MediaA", g_cli.dl_mbps.mean()[A], ".0f"); num("MedianaA", med_dl[A], ".0f")
num("PerdaA", 100 * g_cli.loss.mean()[A], ".1f"); num("PerdaB", 100 * g_cli.loss.mean()[B], ".1f")
num("MedianaB", med_dl[B], ".0f"); num("PerdaQBNoveNove", 100 * g_cli.loss.quantile(.99)[B], ".0f")

# distância é propriedade do par cliente x servidor
rtt_par = df.pivot_table(index="client", columns="server", values="rtt_dl_ms", aggfunc="median")
salvar_tabela(rtt_par, "rtt_mediano_cliente_servidor", fmt="{:.0f}")
fora = df[~df.semana1]
rtt_dist = fora[fora.dist].groupby("client").rtt_dl_ms.median()
num("ProxMin", rtt_par[PROX].min().min(), ".0f"); num("ProxMax", rtt_par[PROX].max().max(), ".0f")
num("DistNormal", rtt_dist.drop(["client10", "client11", "client12", "client13"]).median(), ".0f")
num("DistDezDoze", rtt_dist[["client10", "client12"]].median(), ".0f")
num("DistOnzeTreze", rtt_dist[["client11", "client13"]].median(), ".0f")
num("NClientesNormal", len(rtt_dist) - 4, "d")
sem1 = df[df.semana1 & df.dist & ~df.client.isin(["client10", "client12"])]
num("SemanaUmPct", 100 * (sem1.rtt_dl_ms > 200).mean(), ".0f")
num("DepoisPct", 100 * (fora[fora.dist & ~fora.client.isin(["client10", "client12"])].rtt_dl_ms > 200).mean(), ".0f")

sel = df[df.client.isin([A, B])]
num("NA", int((sel.client == A).sum()), "d"); num("NB", int((sel.client == B).sum()), "d")
for c, nome in ((A, "A"), (B, "B")):
    s = sel[sel.client == c]
    num(f"ServerSetePct{nome}", 100 * (s.server == "server07").mean(), ".0f")
    num(f"ServerSete{nome}", int((s.server == "server07").sum()), "d")
    num(f"DistPct{nome}", 100 * s.dist.mean(), ".0f")
num("AltoB", int(((sel.client == B) & (sel.rtt_dl_ms > 200)).sum()), "d")
num("TestesASemanaUm", int((sel[sel.client == A].semana1).sum()), "d")
assert not (sel[(sel.client == B) & (sel.rtt_dl_ms > 200)].timestamp >= FIM_SEMANA1).any()  # todos na 1ª semana
# o client01 começa em 07/08, último dia do evento: seus testes nesse dia também têm RTT ~220 ms
a_sem1 = sel[(sel.client == A) & sel.semana1]
num("AltoASemanaUm", int((a_sem1.rtt_dl_ms > 200).sum()), "d")
assert (a_sem1.rtt_dl_ms > 200).mean() > 0.5  # texto: a maioria dos testes do client01 na 1ª semana pegou o evento

# --- figuras da EDA
fig, axs = plt.subplots(2, 5, figsize=(18, 5))
for j, (col, (label, _)) in enumerate(VARS.items()):
    for c, color in ((A, "tab:blue"), (B, "tab:orange")):
        axs[0, j].hist(sel.loc[sel.client == c, col], bins=40, alpha=0.6, color=color, label=c, density=True)
    axs[0, j].set(title=label, xlabel=label, ylabel="densidade")
    axs[0, j].legend()
    axs[1, j].boxplot([sel.loc[sel.client == c, col] for c in (A, B)], tick_labels=[A, B])
    axs[1, j].set(title=label, ylabel=label)
salvar_paineis(fig, "eda_hist_box")

fig, axs = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
for ax, c in zip(axs, (A, B)):
    for srv, g in sel[sel.client == c].groupby("server"):
        ax.scatter(g.rtt_dl_ms, g.dl_mbps, s=10, alpha=0.6, label=srv)
    ax.set(title=c, xlabel="RTT download (ms)", ylabel="Throughput download (Mbps)")
    ax.legend(fontsize=8)
salvar_fig(fig, "eda_scatter_rtt_throughput")

fig, ax = plt.subplots(figsize=(7, 5))
for c in (A, B):
    s = sel[sel.client == c]
    ax.scatter(s.loss * 100, s.dl_mbps, s=10, alpha=0.5, label=c)
ax.set(xlabel="Perda (%)", ylabel="Throughput download (Mbps)", title="Perda x throughput")
ax.legend()
salvar_fig(fig, "eda_scatter_perda_throughput")

fig, axs = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
for c in (A, B):
    s = sel[sel.client == c].sort_values("timestamp")
    axs[0].plot(s.timestamp, s.dl_mbps.rolling(20).median(), label=c)
    axs[1].plot(s.timestamp, (s.loss * 100).rolling(20).median(), label=c)
axs[0].set(ylabel="Throughput down (Mbps)", title="Mediana móvel (20 testes) ao longo de agosto/2025")
axs[1].set(ylabel="Perda (%)")
axs[0].legend()
salvar_fig(fig, "eda_serie_temporal")

fig, ax = plt.subplots(figsize=(10, 4.5))
srvs = sorted(df.server.unique())
ax.boxplot([df.loc[df.server == s, "rtt_dl_ms"] for s in srvs], tick_labels=srvs)
ax.set(ylabel="RTT download (ms)", title="RTT download por servidor (todos os clientes)")
salvar_fig(fig, "eda_rtt_por_servidor")

# mudança de regime do client08
sB = sel[sel.client == B].sort_values("timestamp")
primeiro_rapido = sB[sB.dl_mbps > 400].timestamp.min()
num("RegimeData", primeiro_rapido.strftime("%d/%m")); num("RegimeHora", primeiro_rapido.strftime("%Hh%M"))
num("LentoThr", sB[sB.timestamp < primeiro_rapido].dl_mbps.median(), ".0f")
num("RapidoThr", sB[sB.timestamp >= primeiro_rapido].dl_mbps.mean(), ".0f")
num("LentoPerda", 100 * sB[sB.timestamp < primeiro_rapido].loss.mean(), ".1f")
num("RapidoPerda", 100 * sB[sB.timestamp >= primeiro_rapido].loss.mean(), ".1f")


# ================================================================ 3.2 MLE
def contagens(x: np.ndarray, nt: int = N_T) -> np.ndarray:
    """Fração de perda -> número de pacotes perdidos em nt (modelo Binomial)."""
    return np.round(x * nt)


def mle(x: np.ndarray, model: str) -> dict:
    if model == "gamma":
        k, _, scale = stats.gamma.fit(x, floc=0)
        return {"k": k, "beta": 1 / scale}
    if model == "normal":
        return {"mu": x.mean(), "sigma2": x.var(ddof=0)}  # MLE usa 1/n
    return {"p": contagens(x).sum() / (len(x) * N_T)}  # p̂ = Σx_t / (n·N_T), com as mesmas contagens da likelihood


def dist(model: str, th: dict):
    if model == "gamma":
        return stats.gamma(th["k"], scale=1 / th["beta"])
    if model == "normal":
        return stats.norm(th["mu"], np.sqrt(th["sigma2"]))
    return stats.binom(N_T, th["p"])


rows, theta = [], {}
for c in (A, B):
    s = sel[sel.client == c]
    fig, axs = plt.subplots(2, 5, figsize=(18, 5))
    for j, (col, (label, model)) in enumerate(VARS.items()):
        x = s[col].to_numpy()
        th = theta[c, col] = mle(x, model)
        d = dist(model, th)
        dados = contagens(x) if model == "binom" else x
        rows.append({"cliente": c, "variável": label, "modelo": model, **th,
                     "loglik": (d.logpmf(dados) if model == "binom" else d.logpdf(dados)).sum()})
        ax = axs[0, j]
        bins = np.arange(-0.5, dados.max() + 1.5) if model == "binom" else 40
        ax.hist(dados, bins=bins, density=True, alpha=0.6, label="dados")
        if model == "binom":
            ks = np.arange(0, dados.max() + 1)
            ax.plot(ks, d.pmf(ks), "r-", label=f"Binomial(1000; p̂={br(th['p'])})")
            ax.set(xlabel="perdas em 1000 pacotes", ylabel="densidade / probabilidade")
        else:
            g = np.linspace(x.min(), x.max(), 400)
            ax.plot(g, d.pdf(g), "r-", label=f"{model} MLE")
            ax.set(xlabel=label, ylabel="densidade")
        ax.set_title(f"{c} — {label}")
        ax.legend(fontsize=8)
        qq_x, qq_t = np.sort(dados), d.ppf((np.arange(1, len(dados) + 1) - 0.5) / len(dados))
        ax = axs[1, j]
        ax.scatter(qq_t, qq_x, s=8)
        lim = [min(qq_t.min(), qq_x.min()), max(qq_t.max(), qq_x.max())]
        ax.plot(lim, lim, "r--")
        ax.set(xlabel="quantis teóricos", ylabel="quantis amostrais", title=f"QQ plot — {label}")
    salvar_paineis(fig, f"mle_ajuste_{c}")
salvar_tabela(pd.DataFrame(rows).set_index("cliente"), "mle_parametros", fmt="{:.6g}")


def fmt_param(model: str, th: dict) -> str:
    if model == "gamma":
        return rf"$\hat k={th['k']:.4g}$; $\hat\beta={th['beta']:.4g}$ (média {th['k'] / th['beta']:.1f})"
    if model == "normal":
        return rf"$\hat\mu={th['mu']:.2f}$; $\hat\sigma^2={th['sigma2']:.1f}$"
    return rf"$\hat p={th['p']:.4g}$"


salvar_tabela(pd.DataFrame({c: {f"{label} ({model})": fmt_param(model, theta[c, col]) for col, (label, model) in VARS.items()}
                            for c in (A, B)}).rename_axis("variável"), "corpo_mle", so_tex=True)
ks_ = [theta[c, col]["k"] for c in (A, B) for col in ("dl_mbps", "ul_mbps")]
sig = [np.sqrt(theta[c, col]["sigma2"]) for c in (A, B) for col in ("rtt_dl_ms", "rtt_ul_ms")]
num("KMin", min(ks_), ".1f"); num("KMax", max(ks_), ".1f")
num("SigMin", min(sig), ".0f"); num("SigMax", max(sig), ".0f")
sobre = {}
for c, nome in ((A, "A"), (B, "B")):
    p_, cnt = theta[c, "loss"]["p"], contagens(sel.loc[sel.client == c, "loss"].to_numpy())
    num(f"VarBinom{nome}", N_T * p_ * (1 - p_), ".0f"); num(f"VarCont{nome}", cnt.var(ddof=1), ".0f")
    sobre[c] = cnt.var(ddof=1) / (N_T * p_ * (1 - p_))
num("SobreMin", min(sobre.values()), ".0f"); num("SobreMax", max(sobre.values()), ".0f")
num("CaudaPerda", contagens(sel.loss.to_numpy()).max(), ".0f")


# --- comparação quantitativa com alternativas (AIC = 2·parâmetros − 2·log-verossimilhança; menor é melhor)
def mistura_lognormal(x: np.ndarray, iters: int = 2000, n_init: int = 12) -> float:
    """Melhor log-verossimilhança convergente de EM com inicializações reproduzíveis."""
    if n_init < 1 or iters < 1 or np.any(x <= 0) or not np.isfinite(x).all():
        raise ValueError("EM requer dados positivos finitos e limites de execução positivos")
    z = np.log(x)
    rng = np.random.default_rng(42)
    melhor = -np.inf
    for inicio in range(n_init):
        w = np.array([0.5, 0.5])
        mu = np.quantile(z, [0.25, 0.75]) if inicio == 0 else rng.choice(z, 2, replace=False)
        sd = np.full(2, max(z.std() / 2, 1e-3))
        ll_ant = -np.inf
        for _ in range(iters):
            log_dens = np.log(w) + stats.norm.logpdf(z[:, None], mu, sd)
            log_total = special.logsumexp(log_dens, axis=1)
            ll = log_total.sum()
            if not np.isfinite(ll):
                break
            assert ll >= ll_ant - 1e-6, "EM não pode diminuir a verossimilhança"
            if ll - ll_ant < 1e-8:
                melhor = max(melhor, ll)
                break
            ll_ant = ll
            r = np.exp(log_dens - log_total[:, None])
            massa = r.sum(0)
            if np.any(massa <= np.finfo(float).eps):
                break
            w = massa / len(z)
            mu = (r * z[:, None]).sum(0) / massa
            # Piso explícito evita colapso da variância de um componente.
            sd = np.maximum(np.sqrt((r * (z[:, None] - mu) ** 2).sum(0) / massa), 1e-3)
    if not np.isfinite(melhor):
        raise RuntimeError("Nenhuma inicialização do EM convergiu")
    return melhor - z.sum()  # jacobiano para a escala original


def betabinom_ll(cnt: np.ndarray, nt: int = N_T) -> float:
    """Log-verossimilhança máxima da Beta-Binomial(nt, a, b): permite que p varie entre testes."""
    m, v = cnt.mean() / nt, cnt.var() / nt**2
    rho = max((v / (m * (1 - m)) - 1 / nt) / (1 - 1 / nt), 1e-3)  # correlação intra-teste (método dos momentos)
    x0 = np.log([m * (1 / rho - 1), (1 - m) * (1 / rho - 1)])
    res = optimize.minimize(lambda t: -stats.betabinom.logpmf(cnt, nt, *np.exp(t)).sum(), x0, method="Nelder-Mead")
    if not res.success or not np.isfinite(res.fun):
        raise RuntimeError(f"Ajuste Beta-Binomial falhou: {res.message}")
    return -res.fun


crows = []
for c in (A, B):
    s = sel[sel.client == c]
    for col, (label, model) in VARS.items():
        x = s[col].to_numpy()
        if model == "binom":
            cnt = contagens(x)
            lls = {"Binomial": (1, stats.binom(N_T, theta[c, col]["p"]).logpmf(cnt).sum()),
                   "Beta-Binomial": (2, betabinom_ll(cnt))}
        else:
            lls = {"Gamma": (2, stats.gamma(*stats.gamma.fit(x, floc=0)).logpdf(x).sum()),
                   "Normal": (2, stats.norm(*stats.norm.fit(x)).logpdf(x).sum()),
                   "Log-normal": (2, stats.lognorm(*stats.lognorm.fit(x, floc=0)).logpdf(x).sum()),
                   "Mistura 2 log-normais": (5, mistura_lognormal(x))}
        for nome, (k_, ll) in lls.items():
            crows.append({"cliente": c, "variável": label, "modelo": nome, "n_par": k_, "loglik": ll, "AIC": 2 * k_ - 2 * ll})
ct = pd.DataFrame(crows)
ct["ΔAIC"] = ct.AIC - ct.groupby(["cliente", "variável"]).AIC.transform("min")
salvar_tabela(ct.set_index("cliente"), "comparacao_modelos", fmt="{:.6g}")
cpiv = ct.pivot_table(index=["cliente", "variável"], columns="modelo", values="ΔAIC", sort=False)
salvar_tabela(cpiv.reset_index("variável")[["variável", "Gamma", "Normal", "Log-normal", "Mistura 2 log-normais",
                                             "Binomial", "Beta-Binomial"]], "corpo_comparacao_modelos", fmt="{:.0f}", so_tex=True)
melhor = ct.loc[ct.groupby(["cliente", "variável"]).AIC.idxmin()]
cont = melhor[melhor.variável != VARS["loss"][0]]
assert (cont.modelo == "Mistura 2 log-normais").all()  # texto: a mistura vence em todas as variáveis contínuas
assert (melhor[melhor.variável == VARS["loss"][0]].modelo == "Beta-Binomial").all()  # texto: Beta-Binomial vence na perda
esc = ct[ct.modelo.isin(["Gamma", "Normal"]) & ct.apply(lambda r: VARS[[k for k, v in VARS.items() if v[0] == r.variável][0]][1].capitalize() == r.modelo, axis=1)]
num("DAicEscolhidoMin", esc["ΔAIC"].min(), ",.0f"); num("DAicEscolhidoMax", esc["ΔAIC"].max(), ",.0f")
rtt = ct[ct.variável.str.startswith("RTT")]
assert (rtt.loc[rtt.groupby(["cliente", "variável"]).AIC.idxmax()].modelo == "Normal").all()  # texto: Normal é o pior no RTT
bb = ct[ct.modelo == "Binomial"]["ΔAIC"]
num("DAicBinomMin", bb.min(), ",.0f"); num("DAicBinomMax", bb.max(), ",.0f")
# a Gamma foi justificada por assimetria à direita: vale para o client08, não para o client01 (moda perto do teto)
D = ct.set_index(["cliente", "variável", "modelo"])["ΔAIC"]
for col, nome in (("dl_mbps", "Dl"), ("ul_mbps", "Ul")):
    skA, skB = (stats.skew(sel.loc[sel.client == c, col]) for c in (A, B))
    assert skA < 0 < skB and D[A, VARS[col][0], "Normal"] < D[A, VARS[col][0], "Gamma"]
    num(f"Skew{nome}A", skA, ".2f"); num(f"Skew{nome}B", skB, ".2f")
    num(f"AicNormal{nome}A", D[A, VARS[col][0], "Normal"], ",.0f"); num(f"AicGamma{nome}A", D[A, VARS[col][0], "Gamma"], ",.0f")


# ================================================================ 3.3 Bayes
def split(s: pd.DataFrame, frac=0.7, aleatorio=False):
    """70% treino / 30% teste, em ordem cronológica (padrão) ou aleatória."""
    s = s.sample(frac=1, random_state=42) if aleatorio else s.sort_values("timestamp")
    cut = int(len(s) * frac)
    return s.iloc[:cut], s.iloc[cut:]


def bayes(x_tr: np.ndarray, model: str, th: dict, prior: dict, nt: int = N_T) -> dict:
    """Posterior e preditiva conjugadas (Seção 4 do enunciado). th traz o parâmetro conhecido: σ² ou k."""
    n = len(x_tr)
    if model == "normal":  # eqs. 4-6
        s2 = th["sigma2"]
        tau2n = 1 / (1 / prior["tau0_2"] + n / s2)
        mun = tau2n * (prior["mu0"] / prior["tau0_2"] + n * x_tr.mean() / s2)
        return {"mu_n": mun, "tau2_n": tau2n, "E[θ|dados]": mun, "E_pred": mun, "Var_pred": s2 + tau2n}
    if model == "gamma":  # eqs. 20-25
        k = th["k"]
        an, bn = prior["a0"] + n * k, prior["b0"] + x_tr.sum()
        assert an > 2, f"a_n={an:.3g}: média (a_n>1) e variância (a_n>2) preditivas não existem"
        return {"a_n": an, "b_n": bn, "E[θ|dados]": an / bn,
                "E_pred": k * bn / (an - 1), "Var_pred": k * (k + an - 1) * bn**2 / ((an - 1) ** 2 * (an - 2))}
    x = contagens(x_tr, nt)  # eqs. 10-15
    an, bn = prior["a0"] + x.sum(), prior["b0"] + n * nt - x.sum()
    var_cnt = nt * an * bn * (an + bn + nt) / ((an + bn) ** 2 * (an + bn + 1))
    return {"a_n": an, "b_n": bn, "E[θ|dados]": an / (an + bn), "E_pred": an / (an + bn), "Var_pred": var_cnt / nt**2}


def posterior(model: str, post: dict):
    return {"normal": lambda: stats.norm(post["mu_n"], np.sqrt(post["tau2_n"])),
            "gamma": lambda: stats.gamma(post["a_n"], scale=1 / post["b_n"]),
            "binom": lambda: stats.beta(post["a_n"], post["b_n"])}[model]()


def preditiva_pdf(model: str, th: dict, post: dict, g: np.ndarray, nt: int = N_T) -> np.ndarray:
    if model == "normal":
        return stats.norm(post["E_pred"], np.sqrt(post["Var_pred"])).pdf(g)
    if model == "gamma":  # BetaPrime(k, a_n) escalada por b_n (eq. 23)
        return stats.betaprime(th["k"], post["a_n"], scale=post["b_n"]).pdf(g)
    return stats.betabinom(nt, post["a_n"], post["b_n"]).pmf(g)  # eq. 12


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
    assert em < 0.01 and ev < 0.05, (model, em, ev)  # erro de Monte Carlo com 4e5 amostras fica bem abaixo
    return em, ev


def mle_conhecido(x: np.ndarray, model: str, th: dict) -> float:
    """MLE do parâmetro atualizado pela prior, com o mesmo k/σ² conhecido usado na posterior (β̂ = k/ȳ)."""
    return th["k"] / x.mean() if model == "gamma" else mle(x, model)[THETA_KEY[model]]


PRIORS = {  # fracamente informativas (relatório, Seção 4.2)
    "normal": {"mu0": 50.0, "tau0_2": 100.0**2},  # RTT ~ 50 ms ± 100 ms
    "gamma": {"a0": 1.0, "b0": 1.0},             # β ~ Gamma(1,1): exponencial, cauda longa
    "binom": {"a0": 1.0, "b0": 1.0},             # uniforme em [0,1]
}
PRIORS_FORTES = {  # prior forte e "errada", só para mostrar o efeito da prior
    "normal": {"mu0": 200.0, "tau0_2": 1.0},
    "gamma": {"a0": 5000.0, "b0": 5000.0},
    "binom": {"a0": 500.0, "b0": 500.0},
}

POST, brows, mrows, prows = {}, [], [], []
for c in (A, B):
    for aleatorio in (False, True):
        tr, te = split(sel[sel.client == c], aleatorio=aleatorio)
        for col, (label, model) in VARS.items():
            x_tr = tr[col].to_numpy()
            # parâmetro conhecido (σ² ou k) = MLE da Seção 3.2, como pede o enunciado (Seções 4.1 e 4.3)
            th = theta[c, col]
            post = POST[c, col, aleatorio] = bayes(x_tr, model, th, PRIORS[model])
            lo, hi = posterior(model, post).ppf([0.025, 0.975])
            brows.append({"cliente": c, "divisão": "aleatória" if aleatorio else "cronológica", "variável": label,
                          "n_treino": len(tr), "n_teste": len(te), "θ_MLE": mle_conhecido(x_tr, model, th), **post,
                          "IC95_inf": lo, "IC95_sup": hi, "média_teste": te[col].mean(), "var_teste": te[col].var(ddof=1)})
            if aleatorio:
                continue
            em, ev = mc_check(model, th, post)
            mrows.append({"cliente": c, "variável": label, "E_pred": post["E_pred"], "erro_rel_média": em,
                          "Var_pred": post["Var_pred"], "erro_rel_var": ev})
            if model != "binom":  # variante sem vazamento: parâmetro conhecido estimado só no treino
                th_tr = mle(x_tr, model)
                post_tr = bayes(x_tr, model, th_tr, PRIORS[model])
                key = "k" if model == "gamma" else "sigma2"
                prows.append({"cliente": c, "variável": label, "par_3.2": th[key], "par_treino": th_tr[key],
                              "E_pred_3.2": post["E_pred"], "E_pred_treino": post_tr["E_pred"],
                              "Var_pred_3.2": post["Var_pred"], "Var_pred_treino": post_tr["Var_pred"],
                              "média_teste": te[col].mean(), "var_teste": te[col].var(ddof=1)})
bt = pd.DataFrame(brows).set_index("cliente")
salvar_tabela(bt, "bayes_resultados", fmt="{:.6g}")
salvar_tabela(pd.DataFrame(mrows).set_index("cliente"), "bayes_verificacao_mc", fmt="{:.4g}")
pt = pd.DataFrame(prows).set_index("cliente")
salvar_tabela(pt.drop(columns="E_pred_treino"), "bayes_param_conhecido", fmt="{:.4g}")  # E_pred não muda (texto)
assert np.allclose(pt["E_pred_3.2"], pt["E_pred_treino"], rtol=1e-3)
num("ErroMC", 100 * max(max(r["erro_rel_média"], r["erro_rel_var"]) for r in mrows), ".1f")

fmt_post = {"normal": lambda r: rf"$\mu_n={r.mu_n:.2f}$; $\tau_n^2={r.tau2_n:.2f}$",
            "gamma": lambda r: rf"$a_n={r.a_n:.1f}$; $b_n={r.b_n:.0f}$",
            "binom": lambda r: rf"$a_n={r.a_n:.0f}$; $b_n={r.b_n:.0f}$"}
crono = bt[bt["divisão"] == "cronológica"].reset_index()
crono["posterior"] = [fmt_post[VARS[col][1]](r) for r, col in zip(crono.itertuples(), list(VARS) * 2)]
crono["IC 95% de θ"] = [f"[{lo:.4g}; {hi:.4g}]" for lo, hi in zip(crono.IC95_inf, crono.IC95_sup)]
salvar_tabela(crono.set_index("cliente")[["variável", "posterior", "IC 95% de θ", "E_pred", "Var_pred", "média_teste", "var_teste"]],
              "corpo_bayes", so_tex=True)
completo = bt.reset_index()
completo["posterior"] = [fmt_post[VARS[col][1]](r) for r, col in zip(completo.itertuples(), list(VARS) * 4)]
completo["IC 95% de θ"] = [f"[{lo:.4g}; {hi:.4g}]" for lo, hi in zip(completo.IC95_inf, completo.IC95_sup)]
salvar_tabela(completo.set_index("cliente")[["divisão", "variável", "n_treino", "n_teste", "posterior", "θ_MLE", "E[θ|dados]", "IC 95% de θ"]],
              "bayes_posteriores", so_tex=True)
salvar_tabela(bt[["divisão", "variável", "E_pred", "Var_pred", "média_teste", "var_teste"]], "bayes_preditivas", so_tex=True)


def linha(c, col, aleatorio=False):
    return bt[(bt.index == c) & (bt["divisão"] == ("aleatória" if aleatorio else "cronológica")) & (bt["variável"] == VARS[col][0])].iloc[0]


for c, nome in ((A, "A"), (B, "B")):
    tr, te = split(sel[sel.client == c])
    num(f"Treino{nome}", len(tr), "d"); num(f"Teste{nome}", len(te), "d")
    num(f"NTot{nome}", len(tr) * N_T, ",d")
    if c == B:  # o treino do client08 é todo do regime lento
        num("FimTreinoB", tr.timestamp.max().strftime("%d/%m"))
        num("TreinoRapidosB", int((tr.dl_mbps > 400).sum()), "d")
        num("TesteRegimeRapidoB", int((te.timestamp >= primeiro_rapido).sum()), "d")
        num("TesteRegimeLentoB", int((te.timestamp < primeiro_rapido).sum()), "d")
num("PrecDados", linha(A, "rtt_dl_ms").n_treino / theta[A, "rtt_dl_ms"]["sigma2"], ".2f")
r, s2 = linha(A, "rtt_dl_ms"), theta[A, "rtt_dl_ms"]["sigma2"]
assert np.isclose(r.Var_pred, s2 + r.tau2_n)
num("ExMuN", r.mu_n, ".2f"); num("ExTauN", r.tau2_n, ".2f"); num("ExSigma", s2, ".1f"); num("ExVarPred", r.Var_pred, ".1f")
num("ExN", int(r.n_treino), "d"); num("ExRBar", split(sel[sel.client == A])[0].rtt_dl_ms.mean(), ".2f")
num("ExPctAleat", 100 * s2 / r.Var_pred, ".1f")
num("ExLo", r.mu_n - 1.96 * np.sqrt(r.Var_pred), ".0f"); num("ExHi", r.mu_n + 1.96 * np.sqrt(r.Var_pred), ".0f")
nk = {c: [linha(c, col).n_treino * theta[c, col]["k"] for col in ("dl_mbps", "ul_mbps")] for c in (A, B)}
num("NkMinA", min(nk[A]), ",.0f"); num("NkMaxA", max(nk[A]), ",.0f")
num("NkMinB", min(nk[B]), ",.0f"); num("NkMaxB", max(nk[B]), ",.0f")
erro_a = [abs(linha(A, col).E_pred / linha(A, col).média_teste - 1) for col in ("dl_mbps", "ul_mbps", "rtt_dl_ms", "rtt_ul_ms")]
num("ErroPredA", 100 * max(erro_a), ".0f")
r = linha(A, "dl_mbps"); num("VarPredDlA", r.Var_pred, ",.0f"); num("VarTesteDlA", r.var_teste, ",.0f")
r = linha(A, "loss"); num("PredPerdaA", 100 * r.E_pred, ".2f"); num("TestePerdaA", 100 * r.média_teste, ".2f")
num("RazaoVarPerdaA", r.var_teste / r.Var_pred, ".0f")
r = linha(B, "dl_mbps"); num("PredDlB", r.E_pred, ".0f"); num("TesteDlB", r.média_teste, ".0f")
num("VarPredDlB", r.Var_pred, ",.0f"); num("VarTesteDlB", r.var_teste, ",.0f")
r = linha(B, "loss"); num("PredPerdaB", 100 * r.E_pred, ".1f"); num("TestePerdaB", 100 * r.média_teste, ".1f")
r = linha(B, "rtt_dl_ms"); num("PredRttB", r.E_pred, ".1f"); num("TesteRttB", r.média_teste, ".1f")
r = linha(B, "dl_mbps", True); num("AleatPredDlB", r.E_pred, ".1f"); num("AleatTesteDlB", r.média_teste, ".1f")
r = linha(B, "loss", True); num("AleatPredPerdaB", 100 * r.E_pred, ".1f"); num("AleatTestePerdaB", 100 * r.média_teste, ".1f")
q = pt.loc[B].set_index("variável").loc[VARS["dl_mbps"][0]]
num("KTresDoisB", q["par_3.2"], ".2f"); num("KTreinoB", q["par_treino"], ".1f")
num("VarTreinoDlB", q["Var_pred_treino"], ",.0f")
q = pt.loc[A].set_index("variável").loc[VARS["dl_mbps"][0]]
num("KTresDoisA", q["par_3.2"], ".2f"); num("KTreinoA", q["par_treino"], ".2f")
r = linha(A, "rtt_dl_ms"); num("PostRttA", r["E[θ|dados]"], ".3f"); num("MleRttA", r.θ_MLE, ".3f")
r = linha(A, "dl_mbps"); num("PostBetaA", r["E[θ|dados]"], ".7f"); num("MleBetaA", r.θ_MLE, ".7f")
r = linha(A, "loss"); num("PostPerdaA", r["E[θ|dados]"], ".6f"); num("MlePerdaA", r.θ_MLE, ".6f")

# --- gráfico: preditiva posterior (cronológica) vs histograma do teste; reaproveita POST
fig, axs = plt.subplots(2, 5, figsize=(18, 5))
for i, c in enumerate((A, B)):
    _, te = split(sel[sel.client == c])
    for j, (col, (label, model)) in enumerate(VARS.items()):
        ax, post = axs[i, j], POST[c, col, False]
        x = contagens(te[col].to_numpy()) if model == "binom" else te[col].to_numpy()
        bins = np.arange(-0.5, x.max() + 1.5) if model == "binom" else 40
        ax.hist(x, bins=bins, density=True, alpha=0.6, label="teste")
        g = np.arange(0, x.max() + 1) if model == "binom" else np.linspace(x.min(), x.max(), 400)
        ax.plot(g, preditiva_pdf(model, theta[c, col], post, g), "r-",
                label="Beta-Binomial pred." if model == "binom" else "preditiva posterior")
        ax.set(xlabel="perdas em 1000 pacotes" if model == "binom" else label,
               ylabel="densidade / probabilidade" if model == "binom" else "densidade")
        ax.set_title(f"{c} — {label}", fontsize=9)
        ax.legend(fontsize=8)
salvar_paineis(fig, "bayes_preditiva_vs_teste")

# --- sensibilidade à prior: n=5 vs treino inteiro, prior fraca vs forte (σ²/k reestimados com as mesmas n obs.)
srows = []
for c in (A, B):
    tr, _ = split(sel[sel.client == c])
    for col, (label, model) in VARS.items():
        x_tr = tr[col].to_numpy()
        for n in (5, len(tr)):
            th_n = mle(x_tr[:n], model)
            row = {"cliente": c, "variável": label, "n": n, "θ_MLE": th_n[THETA_KEY[model]]}
            for nome, pr in (("fraca", PRIORS[model]), ("forte", PRIORS_FORTES[model])):
                row[f"prior {nome}"] = bayes(x_tr[:n], model, th_n, pr)["E[θ|dados]"]
            srows.append(row)
st = pd.DataFrame(srows).set_index("cliente")
salvar_tabela(st, "bayes_sensibilidade_prior", fmt="{:.6g}")
salvar_tabela(st.loc[[A], ["variável", "n", "θ_MLE", "prior fraca", "prior forte"]], "corpo_sensibilidade", so_tex=True)
r = st.loc[A].set_index(["variável", "n"]).loc[(VARS["rtt_dl_ms"][0], 5)]
num("SensFracaRtt", r["prior fraca"], ".1f"); num("SensMleRtt", r["θ_MLE"], ".1f")

# --- efeito da escolha arbitrária de n_t na perda
nrows = []
for c in (A, B):
    tr, te = split(sel[sel.client == c])
    for nt in (100, 1000, 10000):
        post = bayes(tr.loss.to_numpy(), "binom", {}, PRIORS["binom"], nt=nt)
        lo, hi = posterior("binom", post).ppf([0.025, 0.975])
        nrows.append({"cliente": c, "n_t": nt, "E[p|dados]": post["E[θ|dados]"], "IC95_inf": lo, "IC95_sup": hi,
                      "largura IC": hi - lo, "Var_pred": post["Var_pred"], "var_teste": te.loss.var(ddof=1)})
ntab = pd.DataFrame(nrows).set_index("cliente")
salvar_tabela(ntab, "bayes_sensibilidade_nt", fmt="{:.4g}")
na = ntab.loc[A].set_index("n_t")
num("NtMediaCem", 100 * na.loc[100, "E[p|dados]"], ".2f"); num("NtMediaMil", 100 * na.loc[1000, "E[p|dados]"], ".2f")
num("NtLarg", na.loc[100, "largura IC"] / na.loc[1000, "largura IC"], ".1f")
num("NtVarCem", na.loc[100, "Var_pred"], ".2g"); num("NtVarTeste", na.loc[100, "var_teste"], ".2g")
num("NtRazaoMil", na.loc[1000, "var_teste"] / na.loc[1000, "Var_pred"], ".0f")

# --- dependência temporal: autocorrelação de lag 1 e tamanho de amostra efetivo (aproximação AR(1))
arows, RHO = [], {}
for c in (A, B):
    s = sel[sel.client == c].sort_values("timestamp")
    for col, (label, _) in VARS.items():
        rho = RHO[c, col] = s[col].autocorr(1)
        arows.append({"cliente": c, "variável": label, "n": len(s), "ρ1": rho,
                      "n_efetivo": len(s) * (1 - rho) / (1 + rho) if rho > 0 else len(s)})
at = pd.DataFrame(arows)
salvar_tabela(at.set_index("cliente"), "autocorrelacao", fmt="{:.3g}")
num("RhoMaxA", max(RHO[A, col] for col in ("dl_mbps", "ul_mbps", "rtt_dl_ms", "rtt_ul_ms")), ".2f")
num("RhoPerdaMin", min(RHO[c, "loss"] for c in (A, B)), ".2f"); num("RhoPerdaMax", max(RHO[c, "loss"] for c in (A, B)), ".2f")
num("RhoThrBMin", min(RHO[B, c] for c in ("dl_mbps", "ul_mbps")), ".2f")
num("RhoThrBMax", max(RHO[B, c] for c in ("dl_mbps", "ul_mbps")), ".2f")
nef = at[(at.cliente == B) & at.variável.str.startswith("Throughput")].n_efetivo
num("NefMinB", nef.min(), ".0f"); num("NefMaxB", nef.max(), ".0f")


# ================================================================ 6 LRT
def lrt(ya: np.ndarray, yb: np.ndarray, model: str) -> dict:
    """LRT com k (Gamma) ou σ² (Normal) comum e conhecido.

    Calcula ℓ0 e ℓ1 direto das densidades e confere que a fórmula fechada de W (enunciado, itens 6.1.3 e 6.2.3)
    é igual a -2(ℓ0 - ℓ1) nos próprios dados.
    """
    y = np.concatenate([ya, yb])
    if model == "gamma":
        par = stats.gamma.fit(y, floc=0)[0]  # k comum: MLE na amostra conjunta
        ll = lambda x, m: stats.gamma(par, scale=m / par).logpdf(x).sum()  # β̂ = k/ȳ  <=>  scale = ȳ/k
        w = 2 * par * (len(ya) * np.log(y.mean() / ya.mean()) + len(yb) * np.log(y.mean() / yb.mean()))
    else:  # σ² comum: MLE sob H1 (desvios em torno da média de cada grupo, divididos por n)
        par = (((ya - ya.mean()) ** 2).sum() + ((yb - yb.mean()) ** 2).sum()) / len(y)
        ll = lambda x, m: stats.norm(m, np.sqrt(par)).logpdf(x).sum()
        w = len(ya) * len(yb) / len(y) * (ya.mean() - yb.mean()) ** 2 / par
    l0, l1 = ll(y, y.mean()), ll(ya, ya.mean()) + ll(yb, yb.mean())
    assert np.isclose(w, -2 * (l0 - l1)), (model, w, -2 * (l0 - l1))
    return {"par": par, "ℓ0": l0, "ℓ1": l1, "log Λ": l0 - l1, "W_obs": w}


def nll_perfil(k: float, grupos) -> float:
    """−ℓ(k) da Gamma com β̂_g = k/ȳ_g em cada grupo (um grupo = H0, dois grupos = H1)."""
    return -sum(len(y) * (k * np.log(k / y.mean()) - special.gammaln(k) - k) + (k - 1) * np.log(y).sum() for y in grupos)


def k_comum_h1(ya: np.ndarray, yb: np.ndarray) -> float:
    """MLE de k comum sob H1 (β separados): maximiza o perfil ℓ(k)."""
    res = optimize.minimize_scalar(lambda k: nll_perfil(k, (ya, yb)), bounds=(1e-3, 1e3), method="bounded")
    if not res.success or not np.isfinite(res.fun):
        raise RuntimeError(f"Perfil Gamma não convergiu: {res.message}")
    return res.x


def w_efetivo(w: float, na: int, nb: int, rho_a: float, rho_b: float) -> float:
    """Sensibilidade heurística de W, sem garantia de calibração dos p-valores.

    Sob AR(1), Var(ȳ) é inflada por f=(1+ρ)/(1−ρ). Para Gamma a expressão
    quadrática em diferenças de médias é apenas uma aproximação local sob H0.
    """
    f = lambda r: (1 + r) / (1 - r) if r > 0 else 1.0
    return w * (1 / na + 1 / nb) / (f(rho_a) / na + f(rho_b) / nb)


crit = stats.chi2.ppf(1 - ALPHA, df=1)
num("Crit", crit, ".3f")
TESTES = [(col, label, model) for col, (label, model) in VARS.items() if model != "binom"]
M = len(TESTES)  # número de testes: Bonferroni usa α/M
num("NTestes", M, "d")
decide = lambda w: "rejeita H0" if w > crit else "não rejeita H0"
lrows, drows = [], []
for col, label, model in TESTES:
    ya, yb = (sel.loc[sel.client == c, col].to_numpy() for c in (A, B))
    r = lrt(ya, yb, model)
    pv = stats.chi2.sf(r["W_obs"], 1)
    lrows.append({"variável": label, "n_A": len(ya), "n_B": len(yb),
                  "média_A": ya.mean(), "média_B": yb.mean(), "média_conjunta": np.concatenate([ya, yb]).mean(),
                  "k̂ ou σ̂²": r["par"], "ℓ0": r["ℓ0"], "ℓ1": r["ℓ1"], "log Λ": r["log Λ"], "W_obs": r["W_obs"],
                  "p-valor": pv, "decisão": decide(r["W_obs"]),
                  "p Bonferroni": min(1.0, M * pv), "p Mann-Whitney": stats.mannwhitneyu(ya, yb).pvalue})
    if model == "gamma":  # mesmo W com o k estimado sob H1, em vez do k da amostra conjunta (H0)
        kh1 = k_comum_h1(ya, yb)
        y = np.concatenate([ya, yb])
        lrows[-1] |= {"k_H1": kh1, "W_kH1": 2 * kh1 * (len(ya) * np.log(y.mean() / ya.mean()) + len(yb) * np.log(y.mean() / yb.mean()))}
        # LRT completo: k estimado sob cada hipótese (k̂_H0 no numerador, k̂_H1 no denominador)
        wc = 2 * (nll_perfil(r["par"], (y,)) - nll_perfil(kh1, (ya, yb)))
    else:  # LRT completo com σ² estimado sob cada hipótese: W = n·log(σ̂0²/σ̂1²) = n·log(1 + W_plugin/n)
        y = np.concatenate([ya, yb])
        wc = len(y) * np.log(y.var() / r["par"])
        assert np.isclose(wc, len(y) * np.log1p(r["W_obs"] / len(y)))
    lrows[-1] |= {"W_completo": wc, "p_completo": stats.chi2.sf(wc, 1), "decisão_completo": decide(wc)}
    wef = w_efetivo(r["W_obs"], len(ya), len(yb), RHO[A, col], RHO[B, col])
    drows.append({"variável": label, "ρ_A": RHO[A, col], "ρ_B": RHO[B, col], "W_obs": r["W_obs"], "W_ef": wef,
                  "p_ef": stats.chi2.sf(wef, 1), "decisão": decide(wef)})
lt = pd.DataFrame(lrows).set_index("variável")
salvar_tabela(lt, "lrt_resultados", fmt="{:.6g}")
salvar_tabela(lt[["n_A", "n_B", "média_conjunta", "k̂ ou σ̂²", "ℓ0", "ℓ1", "log Λ"]], "lrt_likelihoods", so_tex=True)
salvar_tabela(lt.drop(columns=["n_A", "n_B", "média_conjunta", "p Mann-Whitney", "k_H1", "W_kH1", "W_completo",
                              "p_completo", "decisão_completo"]), "corpo_lrt", so_tex=True)
salvar_tabela(lt[["W_obs", "p-valor", "W_completo", "p_completo", "decisão_completo"]], "lrt_completo", fmt="{:.4g}", so_tex=True)
assert (lt["decisão"] == lt["decisão_completo"]).all()  # texto: plug-in e completo levam às mesmas decisões
g_ = lt["W_kH1"].notna()  # texto: no throughput, W completo fica entre o plug-in com k̂_H0 e o plug-in com k̂_H1
assert ((lt.loc[g_, "W_obs"] < lt.loc[g_, "W_completo"]) & (lt.loc[g_, "W_completo"] < lt.loc[g_, "W_kH1"])).all()
dt = pd.DataFrame(drows).set_index("variável")
dt["p_ef Bonferroni"] = np.minimum(1.0, M * dt["p_ef"])
salvar_tabela(dt, "lrt_dependencia", fmt="{:.4g}")
assert (lt["p Mann-Whitney"] < ALPHA).all() == (lt["p-valor"] < ALPHA).all()  # texto: os dois testes concordam
L = {col: lt.loc[label] for col, label, _ in TESTES}
num("WMin", min(L[c]["W_obs"] for c in ("dl_mbps", "ul_mbps")), ".0f")
num("WMax", max(L[c]["W_obs"] for c in ("dl_mbps", "ul_mbps")), ".0f")
num("RazaoThr", L["dl_mbps"]["média_A"] / L["dl_mbps"]["média_B"], ".1f")
num("PRttDl", L["rtt_dl_ms"]["p-valor"], ".2g"); num("PRttUl", L["rtt_ul_ms"]["p-valor"], ".2g")
num("BonfRttDl", L["rtt_dl_ms"]["p Bonferroni"], ".2g"); num("BonfRttUl", L["rtt_ul_ms"]["p Bonferroni"], ".2g")
num("SigRttA", theta[A, "rtt_dl_ms"]["sigma2"], ".0f"); num("SigRttB", theta[B, "rtt_dl_ms"]["sigma2"], ".0f")
num("PefRttDl", dt.loc[VARS["rtt_dl_ms"][0], "p_ef"], ".2g"); num("PefRttUl", dt.loc[VARS["rtt_ul_ms"][0], "p_ef"], ".2g")
num("BonfPefRttDl", dt.loc[VARS["rtt_dl_ms"][0], "p_ef Bonferroni"], ".3f")
num("BonfPefRttUl", dt.loc[VARS["rtt_ul_ms"][0], "p_ef Bonferroni"], ".3f")
kk = lt.loc[VARS["dl_mbps"][0]]
num("WCompletoDl", kk["W_completo"], ".0f"); num("WCompletoUl", lt.loc[VARS["ul_mbps"][0], "W_completo"], ".0f")
num("WUl", lt.loc[VARS["ul_mbps"][0], "W_obs"], ".0f")
num("WCompletoRttDl", lt.loc[VARS["rtt_dl_ms"][0], "W_completo"], ".2f"); num("WRttDl", lt.loc[VARS["rtt_dl_ms"][0], "W_obs"], ".2f")
num("NTotal", int(lt.loc[VARS["rtt_dl_ms"][0], "n_A"] + lt.loc[VARS["rtt_dl_ms"][0], "n_B"]), ",d")
num("WDl", kk["W_obs"], ".0f"); num("LogLambdaDl", kk["log Λ"], ".0f"); num("KHZeroDl", kk["k̂ ou σ̂²"], ".2f"); num("KHUmDl", kk["k_H1"], ".2f"); num("WKHUmDl", kk["W_kH1"], ".0f")
assert (lt["W_kH1"].dropna() > lt.loc[lt["W_kH1"].notna(), "W_obs"]).all()  # texto: k de H0 é conservador
num("WefThrMin", dt.loc[[VARS[c][0] for c in ("dl_mbps", "ul_mbps")], "W_ef"].min(), ".0f")

# --- robustez: mesmo LRT por grupo de servidor e no período comum aos dois clientes
INICIO_COMUM = sel.groupby("client").timestamp.min().max()
GRUPOS = {"próximos": ~sel.dist, "distantes": sel.dist, "período comum": sel.timestamp >= INICIO_COMUM,
          "após troca": sel.timestamp >= primeiro_rapido,  # só o regime rápido do client08
          "após troca, próximos": (sel.timestamp >= primeiro_rapido) & ~sel.dist,
          "distantes, período comum": sel.dist & (sel.timestamp >= INICIO_COMUM)}
grows = []
for gname, mask in GRUPOS.items():
    g = sel[mask]
    for col, label, model in TESTES:
        ya, yb = (g.loc[g.client == c, col].to_numpy() for c in (A, B))
        r = lrt(ya, yb, model)
        welch = stats.ttest_ind(ya, yb, equal_var=False)
        grows.append({"grupo": gname, "variável": label, "n_A": len(ya), "n_B": len(yb),
                      "média_A": ya.mean(), "média_B": yb.mean(), "mediana_A": np.median(ya), "mediana_B": np.median(yb),
                      "W_obs": r["W_obs"], "p-valor": stats.chi2.sf(r["W_obs"], 1), "decisão": decide(r["W_obs"]),
                      "p Mann-Whitney": stats.mannwhitneyu(ya, yb).pvalue,
                      # IC 95% de Welch para μA − μB: "não rejeitar" não é "iguais"; o IC mostra o tamanho plausível
                      **dict(zip(("IC_inf", "IC_sup"), welch.confidence_interval(0.95))),
                      "p Welch": welch.pvalue})
gt = pd.DataFrame(grows).set_index(["grupo", "variável"])
M_ROB = len(GRUPOS) * len(TESTES)
for origem, destino in (("p-valor", "p LRT Bonferroni"), ("p Mann-Whitney", "p MW Bonferroni"), ("p Welch", "p Welch Bonferroni")):
    gt[destino] = np.minimum(1.0, M_ROB * gt[origem])
salvar_tabela(gt.reset_index("variável"), "lrt_por_grupo_servidor", fmt="{:.4g}")  # completa (apêndice)
salvar_tabela(gt[["n_A", "n_B", "mediana_A", "mediana_B", "p Welch"]].reset_index("variável"),
              "robustez_detalhes", so_tex=True)
salvar_tabela(gt[["p LRT Bonferroni", "p MW Bonferroni", "p Welch Bonferroni"]].reset_index("variável"),
              "robustez_bonferroni", fmt="{:.4g}")
gt["IC 95% de μA−μB"] = [f"$[{lo:.3g};\\ {hi:.3g}]$" for lo, hi in zip(gt.IC_inf, gt.IC_sup)]
# corpo do relatório: uma tabela para throughput e outra para RTT, com "down/up" no lugar do nome longo (cabe com letra legível)
for nome, prefixo in (("thr", "Throughput"), ("rtt", "RTT")):
    t_ = gt.reset_index("variável")
    t_ = t_[t_.variável.str.startswith(prefixo)].assign(sentido=lambda d: np.where(d.variável.str.contains("download"), "down", "up"))
    salvar_tabela(t_[["sentido", "média_A", "média_B", "IC 95% de μA−μB", "W_obs", "p-valor", "p Mann-Whitney"]].rename_axis("recorte"),
                  f"corpo_lrt_grupo_{nome}", fmt="{:.3g}", so_tex=True)
G = lambda grupo, col: gt.loc[(grupo, VARS[col][0])]
num("PComumDl", G("período comum", "rtt_dl_ms")["p-valor"], ".2f")
num("PComumUl", G("período comum", "rtt_ul_ms")["p-valor"], ".2f")
for col, nome in (("rtt_dl_ms", "Dl"), ("rtt_ul_ms", "Ul")):
    r = G("período comum", col)
    num(f"MwComum{nome}", r["p Mann-Whitney"], ".1g")
    num(f"MedComum{nome}A", r["mediana_A"], ".1f"); num(f"MedComum{nome}B", r["mediana_B"], ".1f")
    assert r["p-valor"] > ALPHA and r["p Mann-Whitney"] < ALPHA and 0 < r["mediana_A"] - r["mediana_B"] < 1.5
num("PProxDl", G("próximos", "rtt_dl_ms")["p-valor"], ".2f")
r = G("próximos", "rtt_ul_ms"); num("ProxUlA", r["média_A"], ".1f"); num("ProxUlB", r["média_B"], ".1f")
assert r["p-valor"] < 0.001 and abs(r["média_A"] - r["média_B"]) < 1  # texto: significativo, mas < 1 ms
assert G("distantes", "rtt_dl_ms")["p-valor"] < 0.001
r = G("próximos", "rtt_dl_ms")  # médias inconclusivas e medianas observadas próximas; MW usa postos
assert r["p-valor"] > ALPHA and r["p Mann-Whitney"] < ALPHA and abs(r["mediana_A"] - r["mediana_B"]) < 1
ANTES_TROCA = ["próximos", "distantes", "período comum"]
assert all((G(g, c)["p-valor"] < ALPHA) for g in ANTES_TROCA for c in ("dl_mbps", "ul_mbps"))  # incluem o regime lento
# texto: depois da mudança, LRT de download não rejeita; MW detecta diferença de postos; upload rejeita
for g in ("após troca", "após troca, próximos"):
    assert G(g, "dl_mbps")["p-valor"] > ALPHA and G(g, "dl_mbps")["p Mann-Whitney"] < ALPHA
    assert G(g, "ul_mbps")["p-valor"] < ALPHA
num("NAposA", int(G("após troca", "dl_mbps")["n_A"]), "d"); num("NAposB", int(G("após troca", "dl_mbps")["n_B"]), "d")
r = G("após troca", "dl_mbps")
num("AposDlA", r["média_A"], ".0f"); num("AposDlB", r["média_B"], ".0f"); num("AposDlP", r["p-valor"], ".2f")
num("AposDlMw", r["p Mann-Whitney"], ".1e")
num("AposDlMedA", r["mediana_A"], ".0f"); num("AposDlMedB", r["mediana_B"], ".0f")
num("AposProxDlP", G("após troca, próximos", "dl_mbps")["p-valor"], ".2f")
r = G("após troca", "ul_mbps")
num("AposUlA", r["média_A"], ".0f"); num("AposUlB", r["média_B"], ".0f"); num("AposUlP", r["p-valor"], ".1e")
# Bonferroni sobre os testes de robustez: as rejeições citadas no texto precisam sobreviver a α/M_rob
num("MRob", M_ROB, "d"); num("AlfaRob", ALPHA / M_ROB, ".4f")
CITADAS = [(g, c) for g in ANTES_TROCA for c in ("dl_mbps", "ul_mbps")] + [
    ("após troca", "ul_mbps"), ("distantes", "rtt_dl_ms"), ("próximos", "rtt_ul_ms")]
assert all(G(g, c)["p-valor"] < ALPHA / M_ROB for g, c in CITADAS)
r = G("após troca, próximos", "rtt_ul_ms")  # rejeição a 5% que não sobrevive ao Bonferroni (< 1 ms, client08 menor)
assert ALPHA / M_ROB < r["p-valor"] < ALPHA and 0 < r["média_A"] - r["média_B"] < 1
num("AposProxUlP", r["p-valor"], ".3f"); num("AposProxUlA", r["média_A"], ".2f"); num("AposProxUlB", r["média_B"], ".2f")
# servidores 04-06 no período comum: a diferença de +19 ms some, sobra ~2 ms a favor do client08 (não sobrevive a Bonferroni)
for col, nome in (("rtt_dl_ms", "Dl"), ("rtt_ul_ms", "Ul")):
    r = G("distantes, período comum", col)
    assert ALPHA / M_ROB < r["p-valor"] < ALPHA and 0 < r["média_A"] - r["média_B"] < 3
    num(f"DistComumP{nome}", r["p-valor"], ".3f")
    if col == "rtt_dl_ms":  # o texto cita as médias só do download
        num("DistComumADl", r["média_A"], ".1f"); num("DistComumBDl", r["média_B"], ".1f")
        num("DistComumDifDl", r["média_A"] - r["média_B"], ".0f")
r = G("distantes", "rtt_dl_ms"); num("DistDifDl", r["média_B"] - r["média_A"], ".0f")
# intervalos citados no texto
IC = lambda g, col, d=".0f": f"$[{format(G(g, col)['IC_inf'], d)};\\ {format(G(g, col)['IC_sup'], d)}]$"
r = G("após troca", "dl_mbps"); num("AposDlDif", r["média_A"] - r["média_B"], ".0f")
num("AposDlPWelch", r["p Welch"], ".3f")
assert ALPHA < r["p Welch"] < r["p-valor"]  # texto: Welch dá p menor, ambos > 5%
# por quê: a Gamma com k̂ comum impõe dp = média/√k̂, maior que o dp observado; trocar k̂_H0 por k̂_H1 quase não muda p
g_ = sel[GRUPOS["após troca"]]
ya, yb = (g_.loc[g_.client == c, "dl_mbps"].to_numpy() for c in (A, B))
k0, kh1 = lrt(ya, yb, "gamma")["par"], k_comum_h1(ya, yb)
y = np.concatenate([ya, yb])
p_kh1 = stats.chi2.sf(2 * kh1 * (len(ya) * np.log(y.mean() / ya.mean()) + len(yb) * np.log(y.mean() / yb.mean())), 1)
dp_gamma, dp_obs = (ya.mean() / np.sqrt(k0), yb.mean() / np.sqrt(k0)), (ya.std(), yb.std())
assert abs(p_kh1 - r["p-valor"]) < 0.01 and min(dp_gamma) > max(dp_obs)
num("AposDlK", k0, ".1f"); num("AposDlPKHUm", p_kh1, ".2f")
num("AposDlDpGammaMin", min(dp_gamma), ".0f"); num("AposDlDpGammaMax", max(dp_gamma), ".0f")
num("AposDlDpObsMin", min(dp_obs), ".0f"); num("AposDlDpObsMax", max(dp_obs), ".0f")
assert r["IC_inf"] < 0 < r["IC_sup"] and r["IC_sup"] > 100  # texto: inconclusivo, não "iguais"
num("AposDlIC", IC("após troca", "dl_mbps")); num("AposProxDlIC", IC("após troca, próximos", "dl_mbps"))
num("ComumDlIC", IC("período comum", "rtt_dl_ms")); num("ComumUlIC", IC("período comum", "rtt_ul_ms"))
num("ProxDlIC", IC("próximos", "rtt_dl_ms"))
assert all(abs(G(g, c)[k]) < 10 for g, c in (("período comum", "rtt_dl_ms"), ("período comum", "rtt_ul_ms"), ("próximos", "rtt_dl_ms"))
           for k in ("IC_inf", "IC_sup"))  # texto: qualquer diferença real de RTT é de poucos ms
num("NRecortes", len(GRUPOS), "d")
num("MwComumDlBonf", G("período comum", "rtt_dl_ms")["p MW Bonferroni"], ".3f")
num("MwComumUlBonf", G("período comum", "rtt_ul_ms")["p MW Bonferroni"], ".4f")

per = np.where(sel.timestamp >= INICIO_COMUM, "período comum", "antes do client01")
tab200 = (sel.assign(grupo=np.where(sel.dist, "distantes", "próximos"), período=per, rtt_alto=sel.rtt_dl_ms > 200)
          .groupby(["client", "período", "grupo"]).rtt_alto.agg(testes="size", com_rtt_acima_200ms="sum"))
salvar_tabela(tab200.reset_index().set_index("client"), "rtt_acima_200ms")
r = tab200.loc[(B, "antes do client01", "distantes")]
num("AltoDistB", int(r.com_rtt_acima_200ms), "d"); num("DistSemanaB", int(r.testes), "d")
rt = (df.assign(período=np.where(df.semana1, "01-07/08", "08-30/08"), grupo=np.where(df.dist, "distantes", "próximos"),
                alto=df.rtt_dl_ms > 200)
        .groupby(["client", "período", "grupo"]).alto.mean().mul(100).unstack(["período", "grupo"]))
rt.columns = [f"% >200 ms {g} {p}" for p, g in rt.columns]
salvar_tabela(rt[sorted(rt.columns)], "rtt_acima_200ms_todos", fmt="{:.0f}")

# ================================================================ números do texto
(TAB / "numeros.tex").write_text("% gerado por analise.py — não editar à mão\n"
                                 + "".join(f"\\newcommand{{\\num{k}}}{{{v}}}\n" for k, v in NUM.items()), encoding="utf-8")
print(f"ok — {len(NUM)} números, figuras em {FIG} e tabelas em {TAB}")
