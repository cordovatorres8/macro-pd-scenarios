"""Genera los datos sintéticos del proyecto.

Crea dos archivos en data/:

- historico_trimestral.csv: 56 trimestres (2012T1 a 2025T4) con el crecimiento
  del PBI, la tasa de desempleo, el número de clientes vigentes y los clientes que
  entraron en default en los 12 meses que terminan en ese trimestre.
- escenarios_macro.csv: 12 trimestres proyectados (2026T1 a 2028T4) para tres
  escenarios (base, optimista y pesimista) con su peso de probabilidad.
- cartera.csv: una cartera de ejemplo con cinco ratings, su PD TTC, EAD, LGD y
  plazo remanente.

Todos los números son ficticios. La relación "verdadera" entre la tasa de default
y la economía está escrita aquí abajo para que puedas comprobar si el modelo
satélite la recupera.
"""

from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
DATA = RAIZ / "data"
SEMILLA = 2026

# Relación verdadera (desconocida para el modelo):
# logit(ODR) = B0 + B_PBI * pbi + B_DESEMPLEO * desempleo + ruido
# El ruido es AR(1): dos trimestres seguidos comparten 9 de sus 12 meses de
# defaults, así que los errores de trimestres vecinos se parecen.
B0 = -4.70
B_PBI = -0.10
B_DESEMPLEO = 0.17
RUIDO_LOGIT = 0.05
RHO_RUIDO = 0.6


def _trimestres(inicio: str, n: int) -> list[str]:
    periodos = pd.period_range(inicio, periods=n, freq="Q")
    return [f"{p.year}T{p.quarter}" for p in periodos]


def generar_macro_historico(rng: np.random.Generator) -> pd.DataFrame:
    """Crecimiento del PBI (% anual) y desempleo (%) con un ciclo y un choque en 2020."""
    n = 56
    trimestres = _trimestres("2012Q1", n)
    t = np.arange(n)

    # Ciclo suave de unos 6 años alrededor de un crecimiento de 3.2 %
    pbi = 3.2 + 1.4 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.45, n)
    desempleo = 6.8 - 0.6 * np.sin(2 * np.pi * (t - 2) / 24) + rng.normal(0, 0.20, n)

    # Choque sintético tipo 2020 y rebote en 2021
    choque = {
        "2020T1": (-1.5, 1.0),
        "2020T2": (-7.0, 3.5),
        "2020T3": (-4.5, 3.0),
        "2020T4": (-2.5, 2.5),
        "2021T1": (2.0, 1.5),
        "2021T2": (8.0, 1.0),
        "2021T3": (5.0, 0.6),
        "2021T4": (3.0, 0.3),
    }
    for trimestre, (d_pbi, d_desempleo) in choque.items():
        i = trimestres.index(trimestre)
        pbi[i] = 3.0 + d_pbi
        desempleo[i] += d_desempleo

    return pd.DataFrame(
        {
            "trimestre": trimestres,
            "pbi": pbi.round(2),
            "desempleo": desempleo.round(2),
        }
    )


def agregar_defaults(macro: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Simula clientes y defaults con la relación verdadera y ruido binomial."""
    n = len(macro)
    ruido = np.zeros(n)
    choques = rng.normal(0, RUIDO_LOGIT, n)
    ruido[0] = choques[0]
    for i in range(1, n):
        ruido[i] = RHO_RUIDO * ruido[i - 1] + choques[i]
    eta = (
        B0
        + B_PBI * macro["pbi"].to_numpy()
        + B_DESEMPLEO * macro["desempleo"].to_numpy()
        + ruido
    )
    pd_verdadera = 1 / (1 + np.exp(-eta))
    clientes = (25_000 + 120 * np.arange(n) + rng.integers(-400, 400, n)).astype(int)
    defaults = rng.binomial(clientes, pd_verdadera)

    datos = macro.copy()
    datos["clientes"] = clientes
    datos["defaults_12m"] = defaults
    datos["odr"] = (defaults / clientes).round(6)
    return datos


def _camino(inicio: float, puntos: list[tuple[int, float]], n: int = 12) -> np.ndarray:
    """Interpola linealmente entre puntos (trimestre, valor) partiendo de `inicio`."""
    x = [0] + [p[0] for p in puntos]
    y = [inicio] + [p[1] for p in puntos]
    return np.interp(np.arange(1, n + 1), x, y)


def generar_escenarios(ultimo: pd.Series) -> pd.DataFrame:
    """Tres escenarios a 12 trimestres que parten del último dato observado."""
    trimestres = _trimestres("2026Q1", 12)
    pbi0, des0 = float(ultimo["pbi"]), float(ultimo["desempleo"])

    definicion = {
        "base": (0.50, [(4, 3.0), (12, 3.2)], [(4, 6.6), (12, 6.5)]),
        "optimista": (0.20, [(4, 4.3), (12, 4.0)], [(4, 6.0), (12, 5.8)]),
        "pesimista": (0.30, [(4, -1.5), (8, 1.0), (12, 2.5)], [(4, 9.0), (8, 8.5), (12, 7.4)]),
    }
    filas = []
    for escenario, (peso, puntos_pbi, puntos_des) in definicion.items():
        pbi = _camino(pbi0, puntos_pbi)
        des = _camino(des0, puntos_des)
        for i, trimestre in enumerate(trimestres):
            filas.append(
                {
                    "escenario": escenario,
                    "peso": peso,
                    "trimestre": trimestre,
                    "pbi": round(float(pbi[i]), 2),
                    "desempleo": round(float(des[i]), 2),
                }
            )
    return pd.DataFrame(filas)


def generar_cartera() -> pd.DataFrame:
    """Cartera de ejemplo: PD TTC por rating, exposición (S/), LGD y plazo remanente."""
    return pd.DataFrame(
        {
            "rating": ["A", "B", "C", "D", "E"],
            "pd_ttc": [0.004, 0.010, 0.022, 0.050, 0.120],
            "ead": [12_000_000, 18_000_000, 15_000_000, 7_000_000, 3_000_000],
            "lgd": [0.40, 0.42, 0.45, 0.48, 0.55],
            "plazo_anios": [5, 4, 4, 3, 2],
        }
    )


def main() -> None:
    rng = np.random.default_rng(SEMILLA)
    DATA.mkdir(exist_ok=True)

    historico = agregar_defaults(generar_macro_historico(rng), rng)
    historico.to_csv(DATA / "historico_trimestral.csv", index=False)

    escenarios = generar_escenarios(historico.iloc[-1])
    escenarios.to_csv(DATA / "escenarios_macro.csv", index=False)

    generar_cartera().to_csv(DATA / "cartera.csv", index=False)

    print(f"Histórico: {len(historico)} trimestres -> data/historico_trimestral.csv")
    print(f"ODR promedio: {historico['odr'].mean():.2%} "
          f"(mín {historico['odr'].min():.2%}, máx {historico['odr'].max():.2%})")
    print(f"Escenarios: {escenarios['escenario'].nunique()} x 12 trimestres -> data/escenarios_macro.csv")
    print("Cartera: 5 ratings -> data/cartera.csv")


if __name__ == "__main__":
    main()
