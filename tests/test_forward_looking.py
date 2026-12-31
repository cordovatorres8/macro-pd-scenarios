import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import forward_looking as fl  # noqa: E402
import generar_datos  # noqa: E402
import satelite  # noqa: E402


@pytest.fixture(scope="module")
def historico():
    rng = np.random.default_rng(generar_datos.SEMILLA)
    return generar_datos.agregar_defaults(generar_datos.generar_macro_historico(rng), rng)


def test_logit_y_logistica_son_inversas():
    p = np.array([0.001, 0.02, 0.5, 0.97])
    assert np.allclose(satelite.logistica(satelite.logit(p)), p)


def test_modelo_recupera_signos_y_coeficientes(historico):
    modelo = satelite.ajustar(historico)
    c = modelo.coeficientes
    assert c["pbi"] < 0 < c["desempleo"]
    assert abs(c["pbi"] - generar_datos.B_PBI) < 0.03
    assert abs(c["desempleo"] - generar_datos.B_DESEMPLEO) < 0.05


def test_pd_acumulada_crece_y_coincide_con_formula():
    acum = fl.pd_acumulada([0.02, 0.03, 0.01])
    assert np.all(np.diff(acum) > 0)
    assert acum[-1] == pytest.approx(1 - 0.98 * 0.97 * 0.99)


def test_desplazamiento_cero_devuelve_pd_ttc():
    pd_ttc = np.array([0.004, 0.05, 0.12])
    assert np.allclose(fl.desplazar_pd(pd_ttc, 0.022, 0.022), pd_ttc)


def test_desplazamiento_respeta_el_orden_de_los_ratings():
    pd_ttc = np.array([0.004, 0.01, 0.05, 0.12])
    estres = fl.desplazar_pd(pd_ttc, 0.022, 0.045)
    assert np.all(np.diff(estres) > 0)
    assert np.all(estres > pd_ttc)


def test_pesos_deben_sumar_uno():
    tabla = pd.DataFrame({"base": [0.02], "pesimista": [0.04]})
    with pytest.raises(ValueError):
        fl.ponderar(tabla, {"base": 0.5, "pesimista": 0.4})


def test_ecl_un_anio_es_pd_por_lgd_por_ead_descontado():
    ecl = fl.ecl_rating([0.02, 0.03], ead=1_000, lgd=0.45, tasa_descuento=0.10, anios=1)
    assert ecl == pytest.approx(0.02 * 0.45 * 1_000 / 1.10)


def test_ecl_vida_mayor_que_ecl_12_meses():
    pds = [0.02, 0.025, 0.03]
    ecl12 = fl.ecl_rating(pds, 1_000, 0.45, 0.10, 1)
    eclvida = fl.ecl_rating(pds, 1_000, 0.45, 0.10, 3)
    assert eclvida > ecl12
