"""Modelo satélite: explica la tasa de default observada (ODR) con variables macro.

Se modela el logit de la ODR con una regresión lineal:

    logit(ODR_t) = b0 + b1 * pbi_t + b2 * desempleo_t + e_t

La ODR de cada trimestre cuenta los defaults de los 12 meses que terminan en ese
trimestre, así que dos trimestres seguidos comparten 9 meses de información. Eso
crea autocorrelación en los residuos; por eso los errores estándar se calculan con
Newey-West (HAC), que la corrige.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson

VARIABLES = ["pbi", "desempleo"]
SIGNO_ESPERADO = {"pbi": -1, "desempleo": 1}
REZAGOS_HAC = 4


def logit(p):
    p = np.asarray(p, dtype=float)
    return np.log(p / (1 - p))


def logistica(x):
    return 1 / (1 + np.exp(-np.asarray(x, dtype=float)))


@dataclass
class ModeloSatelite:
    resultado: object  # ajuste con errores Newey-West (HAC)
    resultado_ols: object  # mismo ajuste con errores OLS clásicos, solo para comparar

    @property
    def coeficientes(self) -> pd.Series:
        return self.resultado.params

    def predecir_pd(self, macro: pd.DataFrame) -> np.ndarray:
        """PD a 12 meses predicha para cada fila de `macro`."""
        x = sm.add_constant(macro[VARIABLES], has_constant="add")
        return logistica(self.resultado.predict(x))

    def tabla(self) -> pd.DataFrame:
        r = self.resultado
        tabla = pd.DataFrame(
            {
                "coeficiente": r.params,
                "error_ols": self.resultado_ols.bse,
                "error_hac": r.bse,
                "t": r.tvalues,
                "p_valor": r.pvalues,
            }
        )
        tabla["signo_esperado"] = [
            "" if v == "const" else ("negativo" if SIGNO_ESPERADO[v] < 0 else "positivo")
            for v in tabla.index
        ]
        tabla["signo_ok"] = [
            "" if v == "const" else ("sí" if np.sign(c) == SIGNO_ESPERADO[v] else "no")
            for v, c in zip(tabla.index, tabla["coeficiente"])
        ]
        return tabla


def ajustar(historico: pd.DataFrame) -> ModeloSatelite:
    y = logit(historico["odr"])
    x = sm.add_constant(historico[VARIABLES])
    resultado = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": REZAGOS_HAC})
    return ModeloSatelite(resultado, sm.OLS(y, x).fit())


def diagnostico(modelo: ModeloSatelite, historico: pd.DataFrame) -> dict:
    """Bondad de ajuste en escala de logit y error en escala de PD."""
    pd_ajustada = modelo.predecir_pd(historico)
    odr = historico["odr"].to_numpy()
    return {
        "r2": float(modelo.resultado.rsquared),
        "durbin_watson": float(durbin_watson(modelo.resultado.resid)),
        "mape": float(np.mean(np.abs(pd_ajustada - odr) / odr)),
        "n": int(modelo.resultado.nobs),
    }


def backtest_fuera_de_tiempo(historico: pd.DataFrame, corte: str = "2023T4") -> pd.DataFrame:
    """Ajusta hasta `corte` y compara la PD predicha con la ODR de los trimestres siguientes."""
    posicion = historico.index[historico["trimestre"] == corte][0]
    entrenamiento = historico.loc[:posicion]
    prueba = historico.loc[posicion + 1:].copy()
    modelo = ajustar(entrenamiento)
    prueba["pd_predicha"] = modelo.predecir_pd(prueba)
    prueba["error_relativo"] = (prueba["pd_predicha"] - prueba["odr"]) / prueba["odr"]
    return prueba[["trimestre", "pbi", "desempleo", "odr", "pd_predicha", "error_relativo"]]
