"""PD forward-looking por escenario, PD ponderada, escalamiento por rating y ECL.

Pasos:

1. Con el modelo satélite se proyecta la PD a 12 meses del portafolio en cada
   trimestre de cada escenario.
2. La PD del año 1, 2 y 3 es la del cuarto trimestre de cada año (la ventana de 12
   meses que termina en 2026T4, 2027T4 y 2028T4). Después del horizonte de
   proyección la PD vuelve a su promedio de ciclo (TTC).
3. Para cada rating se desplaza su PD TTC en escala logit con el mismo desplazamiento
   que tuvo el portafolio (escalamiento en odds).
4. Se calcula la pérdida esperada (ECL) a 12 meses y de vida completa por escenario y
   se pondera por la probabilidad de cada escenario.
"""

import numpy as np
import pandas as pd

from satelite import ModeloSatelite, logistica, logit

ANIOS_PROYECCION = 3
ANIOS_VIDA = 5


def pd_portafolio_por_escenario(modelo: ModeloSatelite, escenarios: pd.DataFrame) -> pd.DataFrame:
    """PD a 12 meses del portafolio en cada trimestre proyectado de cada escenario."""
    salida = escenarios.copy()
    salida["pd_12m"] = modelo.predecir_pd(escenarios)
    return salida


def pd_anual(pd_trimestral: pd.DataFrame, pd_ttc: float) -> pd.DataFrame:
    """Tabla escenario x año con la PD anual. Años fuera del horizonte = PD TTC."""
    cierre = pd_trimestral[pd_trimestral["trimestre"].str.endswith("T4")].copy()
    cierre["anio"] = cierre.groupby("escenario").cumcount() + 1
    tabla = cierre.pivot(index="anio", columns="escenario", values="pd_12m")
    for anio in range(ANIOS_PROYECCION + 1, ANIOS_VIDA + 1):
        tabla.loc[anio] = pd_ttc
    return tabla.sort_index()[["optimista", "base", "pesimista"]]


def ponderar(tabla: pd.DataFrame, pesos: dict) -> pd.Series:
    """Promedio de las columnas de `tabla` usando los pesos de cada escenario."""
    if not np.isclose(sum(pesos.values()), 1.0):
        raise ValueError("Los pesos de los escenarios deben sumar 1")
    return sum(tabla[esc] * peso for esc, peso in pesos.items())


def pd_acumulada(pd_anual_marginal) -> np.ndarray:
    """PD acumulada a partir de PD anuales condicionales: 1 - prod(1 - PD_y)."""
    p = np.asarray(pd_anual_marginal, dtype=float)
    return 1 - np.cumprod(1 - p)


def desplazar_pd(pd_ttc_rating, pd_ttc_portafolio: float, pd_pit_portafolio: float):
    """Escalamiento en odds: logit(PD_r) + [logit(PD_pit) - logit(PD_ttc)]."""
    delta = logit(pd_pit_portafolio) - logit(pd_ttc_portafolio)
    return logistica(logit(pd_ttc_rating) + delta)


def ecl_rating(pd_anuales, ead: float, lgd: float, tasa_descuento: float, anios: int) -> float:
    """ECL con EAD constante (sin amortización), pagos al cierre de cada año.

    ECL = sum_y  S_{y-1} * PD_y * LGD * EAD / (1 + r)^y
    donde S_{y-1} es la probabilidad de llegar sin default al inicio del año y.
    """
    p = np.asarray(pd_anuales, dtype=float)[:anios]
    supervivencia_previa = np.concatenate([[1.0], np.cumprod(1 - p)[:-1]])
    descuento = (1 + tasa_descuento) ** -np.arange(1, anios + 1)
    return float(np.sum(supervivencia_previa * p * lgd * ead * descuento))


def ecl_cartera(
    cartera: pd.DataFrame,
    tabla_pd: pd.DataFrame,
    pd_ttc: float,
    pesos: dict,
    tasa_descuento: float,
) -> pd.DataFrame:
    """ECL a 12 meses y de vida completa por rating y escenario, más la ponderada."""
    filas = []
    for _, r in cartera.iterrows():
        anios = int(r["plazo_anios"])
        fila = {"rating": r["rating"], "ead": r["ead"], "pd_ttc": r["pd_ttc"], "plazo_anios": anios}
        for esc in tabla_pd.columns:
            pd_r = desplazar_pd(r["pd_ttc"], pd_ttc, tabla_pd[esc].to_numpy())
            fila[f"pd12_{esc}"] = float(pd_r[0])
            fila[f"ecl12_{esc}"] = ecl_rating(pd_r, r["ead"], r["lgd"], tasa_descuento, 1)
            fila[f"eclvida_{esc}"] = ecl_rating(pd_r, r["ead"], r["lgd"], tasa_descuento, anios)
        fila["ecl12_ponderada"] = sum(fila[f"ecl12_{e}"] * w for e, w in pesos.items())
        fila["eclvida_ponderada"] = sum(fila[f"eclvida_{e}"] * w for e, w in pesos.items())
        filas.append(fila)
    return pd.DataFrame(filas)
