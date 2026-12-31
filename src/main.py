"""Flujo completo: modelo satélite, escenarios, PD forward-looking y ECL ponderada."""

from pathlib import Path

import pandas as pd

import forward_looking as fl
import graficos
import satelite

RAIZ = Path(__file__).resolve().parents[1]
DATA = RAIZ / "data"
OUT = RAIZ / "outputs"
IMG = RAIZ / "img"
TASA_DESCUENTO = 0.10  # tasa efectiva anual usada para descontar la pérdida


def _pct(x: float, d: int = 2) -> str:
    return f"{x * 100:.{d}f} %"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    IMG.mkdir(exist_ok=True)

    historico = pd.read_csv(DATA / "historico_trimestral.csv")
    escenarios = pd.read_csv(DATA / "escenarios_macro.csv")
    cartera = pd.read_csv(DATA / "cartera.csv")
    pesos = escenarios.groupby("escenario")["peso"].first().to_dict()

    # 1. Modelo satélite
    modelo = satelite.ajustar(historico)
    tabla_coef = modelo.tabla()
    diag = satelite.diagnostico(modelo, historico)
    oot = satelite.backtest_fuera_de_tiempo(historico)
    pd_ttc = float(historico["odr"].mean())
    tabla_coef.to_csv(OUT / "coeficientes.csv", float_format="%.6f")
    oot.to_csv(OUT / "backtest_fuera_de_tiempo.csv", index=False, float_format="%.6f")

    # 2. PD por escenario y ponderada
    pd_trim = fl.pd_portafolio_por_escenario(modelo, escenarios)
    tabla_trim = pd_trim.pivot(index="trimestre", columns="escenario", values="pd_12m")
    ponderada_trim = fl.ponderar(tabla_trim, pesos)
    pd_trim.to_csv(OUT / "pd_trimestral_por_escenario.csv", index=False, float_format="%.6f")

    tabla_pd = fl.pd_anual(pd_trim, pd_ttc)
    tabla_pd["ponderada"] = fl.ponderar(tabla_pd, pesos)
    escenarios_ord = ["optimista", "base", "pesimista"]
    acumulada = pd.DataFrame({c: fl.pd_acumulada(tabla_pd[c]) for c in escenarios_ord}, index=tabla_pd.index)
    # La acumulada ponderada es el promedio de las acumuladas, no la acumulada del promedio
    acumulada["ponderada"] = fl.ponderar(acumulada, pesos)
    tabla_pd.to_csv(OUT / "pd_anual_por_escenario.csv", float_format="%.6f")
    acumulada.to_csv(OUT / "pd_acumulada_por_escenario.csv", float_format="%.6f")

    # Efecto de la no linealidad: PD del escenario "promedio" vs promedio de las PD
    macro_promedio = (
        escenarios.assign(pbi=escenarios["pbi"] * escenarios["peso"],
                          desempleo=escenarios["desempleo"] * escenarios["peso"])
        .groupby("trimestre")[["pbi", "desempleo"]].sum().reset_index()
    )
    pd_macro_promedio = modelo.predecir_pd(macro_promedio[macro_promedio["trimestre"] == "2026T4"])[0]
    pd_ponderada_a1 = float(tabla_pd.loc[1, "ponderada"])

    # 3. ECL de la cartera
    ecl = fl.ecl_cartera(cartera, tabla_pd[escenarios_ord], pd_ttc, pesos, TASA_DESCUENTO)
    redondeo = {c: (6 if c.startswith("pd") else 2) for c in ecl.columns if c != "rating"}
    ecl.round(redondeo).to_csv(OUT / "ecl_por_rating.csv", index=False)
    tot = {c.replace("eclvida_", ""): ecl[c].sum() for c in ecl.columns if c.startswith("eclvida_")}
    tot12 = {c.replace("ecl12_", ""): ecl[c].sum() for c in ecl.columns if c.startswith("ecl12_")}
    ead_total = cartera["ead"].sum()

    # 4. Gráficos
    graficos.ajuste_historico(historico, modelo.predecir_pd(historico), oot, pd_ttc, IMG / "ajuste_historico.png")
    graficos.pd_por_escenario(historico, pd_trim, ponderada_trim, pd_ttc, IMG / "pd_por_escenario.png")
    graficos.ecl_por_escenario(pd.Series(tot), IMG / "ecl_por_escenario.png")

    # 5. Resumen en consola y en Markdown
    c = modelo.coeficientes
    lineas = [
        "# Resumen de resultados",
        "",
        "## Modelo satélite",
        "",
        f"logit(ODR) = {c['const']:.3f} {c['pbi']:+.3f} x PBI {c['desempleo']:+.3f} x desempleo",
        "",
        "| Variable | Coeficiente | Error OLS | Error HAC | p-valor (HAC) | Signo esperado | ¿Cumple? |",
        "|---|---|---|---|---|---|---|",
    ]
    for v, r in tabla_coef.iterrows():
        lineas.append(f"| {v} | {r['coeficiente']:.4f} | {r['error_ols']:.4f} | {r['error_hac']:.4f} | {r['p_valor']:.4f} | "
                      f"{r['signo_esperado'] or '-'} | {r['signo_ok'] or '-'} |")
    lineas += [
        "",
        f"- R² (escala logit): {diag['r2']:.3f}",
        f"- Durbin-Watson: {diag['durbin_watson']:.2f}",
        f"- Error relativo medio absoluto (escala PD): {_pct(diag['mape'], 1)}",
        f"- Error relativo medio absoluto fuera de tiempo (2024T1-2025T4): "
        f"{_pct(oot['error_relativo'].abs().mean(), 1)}; sesgo medio {_pct(oot['error_relativo'].mean(), 1)} "
        f"(negativo = el modelo predice menos default del observado)",
        f"- PD TTC (promedio de la ODR 2012T1-2025T4): {_pct(pd_ttc)}",
        "",
        "## PD anual del portafolio por escenario",
        "",
        "| Año | Optimista | Base | Pesimista | Ponderada |",
        "|---|---|---|---|---|",
    ]
    for anio, r in tabla_pd.iterrows():
        lineas.append(f"| {anio} | {_pct(r['optimista'])} | {_pct(r['base'])} | "
                      f"{_pct(r['pesimista'])} | {_pct(r['ponderada'])} |")
    lineas += [
        "",
        f"PD acumulada a 5 años: optimista {_pct(acumulada.loc[5, 'optimista'])}, "
        f"base {_pct(acumulada.loc[5, 'base'])}, pesimista {_pct(acumulada.loc[5, 'pesimista'])}, "
        f"ponderada {_pct(acumulada.loc[5, 'ponderada'])}.",
        "",
        f"No linealidad (año 1): la PD del escenario macro promedio es {_pct(pd_macro_promedio)}, "
        f"pero el promedio ponderado de las PD es {_pct(pd_ponderada_a1)}.",
        "",
        "## ECL de la cartera (S/)",
        "",
        "| Escenario | ECL 12 meses | ECL vida completa | ECL vida / EAD |",
        "|---|---|---|---|",
    ]
    for esc in ["optimista", "base", "pesimista", "ponderada"]:
        lineas.append(f"| {esc.capitalize()} | {tot12[esc]:,.0f} | {tot[esc]:,.0f} | {_pct(tot[esc] / ead_total)} |")
    lineas += [
        "",
        f"EAD total: S/ {ead_total:,.0f}. Tasa de descuento: {_pct(TASA_DESCUENTO, 0)}.",
        "",
    ]
    (OUT / "resumen.md").write_text("\n".join(lineas), encoding="utf-8")
    print("\n".join(lineas))


if __name__ == "__main__":
    main()
