# macro-pd-scenarios

Modelo de **PD forward-looking** en Python: un modelo satélite que relaciona la tasa de default de un portafolio con el crecimiento del PBI y el desempleo, tres escenarios macroeconómicos con su probabilidad, la PD de cada rating ajustada al ciclo y la pérdida esperada (ECL) ponderada por escenarios, como pide la norma IFRS 9.

Es un proyecto de **Riesgo de Crédito** pensado para quien empieza en modelos de riesgo y quiere entender, con un ejemplo que corre en su computadora, cómo se pasa de "la economía se va a desacelerar" a "la provisión sube tanto".

> Todos los datos son **sintéticos**: los genera `src/generar_datos.py` con una relación conocida entre la economía y el default, así puedes comprobar si el modelo la recupera.

## Objetivo

IFRS 9 pide que la pérdida esperada no mire solo el pasado: debe incorporar información razonable sobre el futuro y considerar varios escenarios posibles. Este proyecto muestra los pasos con un portafolio de ejemplo:

1. Ajusta un **modelo satélite**: el logit de la tasa de default observada (ODR) explicado por el PBI y el desempleo.
2. Valida el modelo: signos esperados, errores estándar robustos a autocorrelación y una prueba **fuera de tiempo**.
3. Proyecta la PD del portafolio en tres escenarios (base, optimista y pesimista) para 2026-2028.
4. Lleva el ajuste del portafolio a cada **rating** con un desplazamiento en escala logit.
5. Calcula la **ECL a 12 meses y de vida completa** por escenario y la **ECL ponderada** por la probabilidad de cada escenario.

## Flujo

```mermaid
flowchart LR
    A[("Histórico trimestral<br/>ODR, PBI, desempleo")] --> B["Modelo satélite<br/>logit(ODR) ~ PBI + desempleo"]
    B --> C{"Validación<br/>signos, HAC,<br/>fuera de tiempo"}
    D[("Escenarios macro<br/>base 50 %, optimista 20 %,<br/>pesimista 30 %")] --> E["PD del portafolio<br/>por escenario"]
    C --> E
    E --> F["PD anual año 1 a 3<br/>y vuelta a la PD TTC"]
    F --> G["Desplazamiento logit<br/>por rating"]
    H[("Cartera<br/>PD TTC, EAD, LGD, plazo")] --> G
    G --> I["ECL 12 meses y vida<br/>por escenario"]
    I --> J["ECL ponderada"]
```

## Estructura

```
macro-pd-scenarios/
├── src/
│   ├── generar_datos.py     # histórico 2012T1-2025T4, escenarios 2026-2028 y cartera
│   ├── satelite.py          # modelo satélite, diagnóstico y prueba fuera de tiempo
│   ├── forward_looking.py   # PD por escenario, PD acumulada, desplazamiento logit y ECL
│   ├── graficos.py          # los tres gráficos de img/
│   └── main.py              # flujo completo y resumen
├── data/                    # CSV sintéticos (los genera generar_datos.py)
├── outputs/                 # coeficientes, PD por escenario, ECL por rating y resumen.md
├── img/                     # gráficos PNG
└── tests/                   # 8 pruebas con pytest
```

## Cómo replicarlo

Necesitas Python 3.10 o superior.

```bash
git clone https://github.com/cordovatorres8/macro-pd-scenarios.git
cd macro-pd-scenarios

python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

pip install -r requirements.txt

python src/generar_datos.py   # 1. crea los CSV sintéticos en data/
python src/main.py            # 2. ajusta el modelo, proyecta escenarios y calcula la ECL
python -m pytest -q           # 3. corre las pruebas
```

`generar_datos.py` usa una semilla fija, así que obtendrás exactamente los mismos números de este README. `main.py` imprime el resumen y lo guarda en [`outputs/resumen.md`](outputs/resumen.md).

## Los datos

| Archivo | Contenido |
|---|---|
| `data/historico_trimestral.csv` | 56 trimestres con crecimiento del PBI (% anual), desempleo (%), clientes vigentes, defaults en la ventana de 12 meses que termina en el trimestre y la ODR |
| `data/escenarios_macro.csv` | 12 trimestres por escenario (2026T1 a 2028T4) con PBI, desempleo y el peso del escenario |
| `data/cartera.csv` | 5 ratings con PD TTC, EAD en soles, LGD y plazo remanente en años |

La ODR de un trimestre es la proporción de clientes vigentes al inicio de la ventana que entraron en default en los 12 meses que terminan en ese trimestre. El histórico incluye un choque sintético en 2020 (caída del PBI y salto del desempleo) para que el modelo vea al menos una recesión.

## Metodología

### 1. Modelo satélite

La ODR está entre 0 y 1, así que no se modela directamente: se modela su logit, que puede tomar cualquier valor.

$$
\text{logit}(\text{ODR}_t) = \ln\left(\frac{\text{ODR}_t}{1 - \text{ODR}_t}\right) = \beta_0 + \beta_1 \, \text{PBI}_t + \beta_2 \, \text{Desempleo}_t + \varepsilon_t
$$

Y para volver a probabilidad se aplica la función logística:

$$
\text{PD}_t = \frac{1}{1 + e^{-(\beta_0 + \beta_1 \, \text{PBI}_t + \beta_2 \, \text{Desempleo}_t)}}
$$

Lo que se revisa del modelo:

- **Signos**: más crecimiento debe bajar el default ($\beta_1 \lt 0$) y más desempleo debe subirlo ($\beta_2 \gt 0$). Un modelo con el signo al revés no se usa aunque ajuste bien.
- **Errores estándar Newey-West (HAC)**: dos trimestres seguidos comparten 9 de sus 12 meses de defaults, así que sus errores se parecen (autocorrelación). Los errores estándar clásicos de MCO asumen que no la hay y pueden quedar mal estimados; Newey-West los corrige.
- **Prueba fuera de tiempo**: se ajusta el modelo solo con datos hasta 2023T4 y se predicen los 8 trimestres de 2024 y 2025, que el modelo no vio.

### 2. PD por escenario y PD TTC

Con los coeficientes se proyecta la PD a 12 meses en cada trimestre de cada escenario. La PD del año 1, 2 y 3 es la de la ventana que cierra en 2026T4, 2027T4 y 2028T4. Desde el año 4 la PD vuelve a la **PD TTC** (through the cycle), que aquí es el promedio de la ODR de todo el histórico.

La PD acumulada a $n$ años se arma con las PD anuales condicionales (la probabilidad de caer en default en el año $y$ si llegaste vivo al inicio de ese año):

$$
\text{PD}^{\text{acum}}_n = 1 - \prod_{y=1}^{n} \left(1 - \text{PD}_y\right)
$$

### 3. De la PD del portafolio a la PD de cada rating

El modelo satélite da la PD del portafolio completo, pero la cartera tiene ratings con PD muy distintas. Se aplica a cada rating $r$ el mismo desplazamiento en logit que tuvo el portafolio respecto a su PD TTC:

$$
\text{logit}\left(\text{PD}_{r,y}^{s}\right) = \text{logit}\left(\text{PD}_{r}^{\text{TTC}}\right) + \left[\text{logit}\left(\text{PD}_{y}^{s}\right) - \text{logit}\left(\text{PD}^{\text{TTC}}\right)\right]
$$

donde $s$ es el escenario. Así los ratings conservan su orden y ninguna PD pasa de 1.

### 4. Pérdida esperada por escenario y ponderada

Para cada rating, con exposición constante (sin amortización) y descuento a una tasa anual $r = 10$ por ciento:

$$
\text{ECL}^{s} = \sum_{y=1}^{T} S_{y-1}^{s} \cdot \text{PD}_{y}^{s} \cdot \text{LGD} \cdot \text{EAD} \cdot (1 + r)^{-y}, \qquad S_{y-1}^{s} = \prod_{k=1}^{y-1} \left(1 - \text{PD}_{k}^{s}\right)
$$

La ECL a 12 meses usa $T = 1$ y la de vida completa usa $T$ igual al plazo remanente. La ECL que se reporta es el promedio ponderado por la probabilidad $w_s$ de cada escenario:

$$
\text{ECL} = \sum_{s} w_s \, \text{ECL}^{s}
$$

## Resultados del ejemplo

### Modelo satélite

$$
\text{logit}(\text{ODR}) = -4.699 - 0.094 \, \text{PBI} + 0.169 \, \text{Desempleo}
$$

| Variable | Coeficiente | Error MCO | Error HAC | p-valor (HAC) | ¿Signo esperado? |
|---|---|---|---|---|---|
| Constante | -4.6986 | 0.1437 | 0.1844 | 0.0000 | - |
| PBI | -0.0939 | 0.0067 | 0.0054 | 0.0000 | sí (negativo) |
| Desempleo | 0.1690 | 0.0185 | 0.0255 | 0.0000 | sí (positivo) |

Los coeficientes verdaderos con los que se generaron los datos son -4.70, -0.10 y 0.17, así que el modelo los recupera bien. El Durbin-Watson de 0.97 (lejos de 2) confirma la autocorrelación de los residuos: con Newey-West el error estándar del desempleo sube de 0.0185 a 0.0255, y si no lo corriges confías más de la cuenta en ese coeficiente.

| Diagnóstico | Valor |
|---|---|
| R² (escala logit) | 0.921 |
| Error relativo medio absoluto, muestra completa | 6.8 % |
| Error relativo medio absoluto, fuera de tiempo (2024-2025) | 6.6 % |
| Sesgo medio fuera de tiempo | -5.3 % (predice algo menos default del observado) |
| PD TTC (promedio de la ODR 2012T1-2025T4) | 2.21 % |

![Ajuste del modelo satélite](img/ajuste_historico.png)

El modelo sigue bien el ciclo, incluido el choque de 2020. Los puntos rojos son la prueba fuera de tiempo: el error se mantiene parecido al de la muestra completa, aunque en 2024 el modelo queda por debajo de la ODR. Ese sesgo es el tipo de hallazgo que se documenta y se vigila en el monitoreo.

### PD del portafolio por escenario

| Escenario | Peso | PBI al cierre de 2026 | Desempleo al cierre de 2026 |
|---|---|---|---|
| Optimista | 20 % | 4.3 % | 6.0 % |
| Base | 50 % | 3.0 % | 6.6 % |
| Pesimista | 30 % | -1.5 % | 9.0 % |

| Año | Optimista | Base | Pesimista | Ponderada |
|---|---|---|---|---|
| 1 (2026) | 1.65 % | 2.05 % | 4.58 % | 2.73 % |
| 2 (2027) | 1.64 % | 2.02 % | 3.37 % | 2.35 % |
| 3 (2028) | 1.64 % | 1.98 % | 2.45 % | 2.06 % |
| 4 | 2.21 % | 2.21 % | 2.21 % | 2.21 % |
| 5 | 2.21 % | 2.21 % | 2.21 % | 2.21 % |

PD acumulada a 5 años: optimista 9.01 %, base 10.04 %, pesimista 13.99 % y ponderada 11.02 %.

![PD por escenario](img/pd_por_escenario.png)

**Por qué hay que ponderar las PD y no los escenarios.** Si promedias primero el PBI y el desempleo de los tres escenarios y luego calculas una sola PD, el año 1 da 2.51 %. Si calculas la PD de cada escenario y luego las promedias, da 2.73 %. La diferencia viene de que la curva logística no es lineal: el escenario pesimista sube la PD mucho más de lo que el optimista la baja. Por eso IFRS 9 pide ponderar los resultados de cada escenario y no usar un único escenario "promedio".

### PD por rating y ECL de la cartera

| Rating | PD TTC | PD 12m optimista | PD 12m base | PD 12m pesimista | ECL 12m ponderada (S/) | ECL vida ponderada (S/) |
|---|---|---|---|---|---|---|
| A | 0.40 % | 0.30 % | 0.37 % | 0.85 % | 21,751 | 76,494 |
| B | 1.00 % | 0.74 % | 0.93 % | 2.10 % | 85,385 | 252,431 |
| C | 2.20 % | 1.64 % | 2.04 % | 4.56 % | 166,720 | 485,802 |
| D | 5.00 % | 3.76 % | 4.65 % | 10.05 % | 186,100 | 426,921 |
| E | 12.00 % | 9.18 % | 11.22 % | 22.45 % | 212,751 | 357,446 |

| Escenario | ECL 12 meses (S/) | ECL vida completa (S/) | ECL vida / EAD |
|---|---|---|---|
| Optimista | 417,217 | 1,169,413 | 2.13 % |
| Base | 515,847 | 1,383,761 | 2.52 % |
| Pesimista | 1,104,471 | 2,244,436 | 4.08 % |
| **Ponderada** | **672,708** | **1,599,094** | **2.91 %** |

![ECL por escenario](img/ecl_por_escenario.png)

Con una EAD total de S/ 55 millones, la ECL de vida completa ponderada es 16 % mayor que la del escenario base. Esa diferencia es el costo de reconocer que la economía puede empeorar con 30 % de probabilidad.

## Simplificaciones que conviene saber

- La PD salta a la PD TTC en el año 4. En la práctica se suele usar una vuelta gradual (por ejemplo, lineal en 2 o 3 años).
- La EAD es constante. Un préstamo que amortiza tendría menos exposición cada año y una ECL de vida menor.
- La LGD no depende del escenario. Muchos bancos también la estresan en el escenario pesimista.
- La cartera no se separa en etapas (stage 1, 2 y 3): se muestran la ECL a 12 meses (la que aplica a stage 1) y la de vida completa (stage 2) para toda la cartera. Para separar etapas se necesita un criterio de incremento significativo del riesgo (SICR).
- Con solo dos variables y 56 trimestres el modelo es fácil de leer. Con datos reales se prueban más variables y rezagos, y se eligen por signo, significancia, estabilidad y desempeño fuera de tiempo.

## Cómo adaptarlo a tus datos

1. Reemplaza `data/historico_trimestral.csv` por tu serie de ODR y tus variables macro (por ejemplo, de la web de estadísticas del banco central de tu país). Mantén los nombres de columna o cambia la lista `VARIABLES` en `satelite.py`.
2. Si agregas variables, actualiza `SIGNO_ESPERADO` en `satelite.py` para que el diagnóstico revise sus signos.
3. Escribe tus escenarios en `data/escenarios_macro.csv` con su peso. Los pesos deben sumar 1; si no, `ponderar` avisa con un error.
4. Pon tu cartera en `data/cartera.csv` y ajusta `TASA_DESCUENTO` en `main.py`.

## Licencia

MIT
