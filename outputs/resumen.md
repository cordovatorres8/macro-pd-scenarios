# Resumen de resultados

## Modelo satélite

logit(ODR) = -4.699 -0.094 x PBI +0.169 x desempleo

| Variable | Coeficiente | Error OLS | Error HAC | p-valor (HAC) | Signo esperado | ¿Cumple? |
|---|---|---|---|---|---|---|
| const | -4.6986 | 0.1437 | 0.1844 | 0.0000 | - | - |
| pbi | -0.0939 | 0.0067 | 0.0054 | 0.0000 | negativo | sí |
| desempleo | 0.1690 | 0.0185 | 0.0255 | 0.0000 | positivo | sí |

- R² (escala logit): 0.921
- Durbin-Watson: 0.97
- Error relativo medio absoluto (escala PD): 6.8 %
- Error relativo medio absoluto fuera de tiempo (2024T1-2025T4): 6.6 %; sesgo medio -5.3 % (negativo = el modelo predice menos default del observado)
- PD TTC (promedio de la ODR 2012T1-2025T4): 2.21 %

## PD anual del portafolio por escenario

| Año | Optimista | Base | Pesimista | Ponderada |
|---|---|---|---|---|
| 1 | 1.65 % | 2.05 % | 4.58 % | 2.73 % |
| 2 | 1.64 % | 2.02 % | 3.37 % | 2.35 % |
| 3 | 1.64 % | 1.98 % | 2.45 % | 2.06 % |
| 4 | 2.21 % | 2.21 % | 2.21 % | 2.21 % |
| 5 | 2.21 % | 2.21 % | 2.21 % | 2.21 % |

PD acumulada a 5 años: optimista 9.01 %, base 10.04 %, pesimista 13.99 %, ponderada 11.02 %.

No linealidad (año 1): la PD del escenario macro promedio es 2.51 %, pero el promedio ponderado de las PD es 2.73 %.

## ECL de la cartera (S/)

| Escenario | ECL 12 meses | ECL vida completa | ECL vida / EAD |
|---|---|---|---|
| Optimista | 417,217 | 1,169,413 | 2.13 % |
| Base | 515,847 | 1,383,761 | 2.52 % |
| Pesimista | 1,104,471 | 2,244,436 | 4.08 % |
| Ponderada | 672,708 | 1,599,094 | 2.91 % |

EAD total: S/ 55,000,000. Tasa de descuento: 10 %.
