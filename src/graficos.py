"""Gráficos del proyecto (se guardan en img/)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

COLORES = {
    "observada": "#1f2933",
    "ajustada": "#2f6fb0",
    "optimista": "#2e9e6b",
    "base": "#2f6fb0",
    "pesimista": "#c8553d",
    "ponderada": "#7a4fb5",
    "ttc": "#8a949e",
}


def _estilo(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e3e7eb", linewidth=0.8)
    ax.set_axisbelow(True)


def _formato_pct(ax):
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=1))


def ajuste_historico(historico: pd.DataFrame, pd_ajustada, oot: pd.DataFrame, pd_ttc: float, ruta: Path):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = range(len(historico))
    ax.plot(x, historico["odr"], color=COLORES["observada"], lw=2, label="ODR observada")
    ax.plot(x, pd_ajustada, color=COLORES["ajustada"], lw=2, ls="--", label="PD del modelo satélite (muestra completa)")
    inicio_oot = historico.index[historico["trimestre"] == oot["trimestre"].iloc[0]][0]
    ax.plot(range(inicio_oot, inicio_oot + len(oot)), oot["pd_predicha"], "o", color=COLORES["pesimista"],
            ms=5, label="Predicción fuera de tiempo (entrena hasta 2023T4)")
    ax.axhline(pd_ttc, color=COLORES["ttc"], lw=1, ls=":", label=f"PD TTC (promedio del ciclo) {pd_ttc:.2%}")
    etiquetas = historico["trimestre"].tolist()
    ax.set_xticks(list(x)[::4], etiquetas[::4], rotation=45, ha="right")
    _formato_pct(ax)
    _estilo(ax)
    ax.set_title("Tasa de default a 12 meses: observada vs modelo satélite", loc="left", fontsize=13)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def pd_por_escenario(historico: pd.DataFrame, pd_trimestral: pd.DataFrame, ponderada_trimestral: pd.Series,
                     pd_ttc: float, ruta: Path):
    ultimos = historico.tail(12)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    n_hist = len(ultimos)
    ax.plot(range(n_hist), ultimos["odr"], color=COLORES["observada"], lw=2, label="ODR observada")
    for esc in ["optimista", "base", "pesimista"]:
        serie = pd_trimestral[pd_trimestral["escenario"] == esc]
        peso = serie["peso"].iloc[0]
        y = [ultimos["odr"].iloc[-1]] + serie["pd_12m"].tolist()
        ax.plot(range(n_hist - 1, n_hist + len(serie)), y, color=COLORES[esc], lw=2,
                label=f"{esc.capitalize()} (peso {peso:.0%})")
    y = [ultimos["odr"].iloc[-1]] + ponderada_trimestral.tolist()
    ax.plot(range(n_hist - 1, n_hist + len(ponderada_trimestral)), y, color=COLORES["ponderada"], lw=2.5,
            ls="--", label="PD ponderada")
    ax.axhline(pd_ttc, color=COLORES["ttc"], lw=1, ls=":", label=f"PD TTC {pd_ttc:.2%}")
    ax.axvline(n_hist - 0.5, color="#c4cbd2", lw=1)
    ax.text(n_hist - 0.3, ax.get_ylim()[1] * 0.97, "proyección", color="#6b7680", fontsize=9, va="top")
    etiquetas = ultimos["trimestre"].tolist() + pd_trimestral[pd_trimestral["escenario"] == "base"]["trimestre"].tolist()
    ax.set_xticks(range(len(etiquetas))[::2], etiquetas[::2], rotation=45, ha="right")
    _formato_pct(ax)
    _estilo(ax)
    ax.set_title("PD a 12 meses del portafolio por escenario macroeconómico", loc="left", fontsize=13)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def ecl_por_escenario(totales: pd.Series, ruta: Path):
    fig, ax = plt.subplots(figsize=(8, 4.4))
    nombres = ["optimista", "base", "pesimista", "ponderada"]
    valores = [totales[n] / 1e6 for n in nombres]
    barras = ax.bar([n.capitalize() for n in nombres], valores, color=[COLORES[n] for n in nombres], width=0.6)
    for barra, v in zip(barras, valores):
        ax.text(barra.get_x() + barra.get_width() / 2, v, f"S/ {v:.2f} M", ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("ECL de vida completa (millones de S/)")
    _estilo(ax)
    ax.set_title("Pérdida esperada de vida completa de la cartera", loc="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
