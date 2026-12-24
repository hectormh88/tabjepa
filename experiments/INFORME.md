# Más allá de XGBoost: líneas de mejora para tabjepa

Base de tabjepa 0.3.0, 22 de diciembre de 2026.

## Conclusiones

Las cifras principales son la media de **cinco particiones aleatorias nuevas** por dataset. El criterio de victoria se fijó antes de ver los resultados: gana quien tenga todo el intervalo del 95% a su favor.

1. **La red nueva mezclada con XGBoost (`readout="masked_blend"`) es el resultado más sólido:** gana a XGBoost ajustado en 7 de 8 datasets con datos completos (empata en Adult) y en los 8 con un 40% de celdas vacías.
2. **La red sola (`readout="masked_auto"`) gana en 5 de 8 con datos completos y en 7 de 8 con celdas vacías.** Con datos completos empata en Credit Default y California y pierde un 1,4% en Adult.
3. **Frente a la v0.2, el gran salto está en los datos incompletos:** mejora en las 40 comparaciones (8 datasets × 5 particiones). En Jannis pasa del 60,1% al 70,0% de acierto. Con datos completos apenas cambia: gana en 3, empata en 4 y pierde un 1,4% en Jannis.
4. **JEPA no ayuda siempre.** Aporta entre un 1% y un 4% en las dos tablas numéricas anchas, es neutro en casi todas las demás y perjudica un poco en Adult. Esta parte solo se midió en la partición original.
5. **La afirmación «9/9 con 40% de valores vacíos» del README no se sostiene** frente a un XGBoost entrenado con huecos: la v0.2 pierde en las 40 comparaciones.

> **Corrección del 24 de diciembre de 2026.** Con celdas vacías, `masked_blend` gana en 6 de 8 datasets, no en 8, y empata en Adult y California. El XGBoost de este informe vio una sola copia con huecos de cada fila. Con diez copias de huecos distintos, su pérdida baja un 8,8% en California, un 5,7% en Diamonds y entre un 0,2% y un 1,2% en el resto. La red sola pasa de 7 a 5. Esto corrige las conclusiones 1 y 2; el resto del informe conserva las cifras originales.

## Qué hay de nuevo en la librería

Cuatro readouts opcionales. `readout="auto"` y el resto de valores por defecto no cambian.

| Readout | Qué hace | Cuándo conviene |
| --- | --- | --- |
| `masked_tabm` | Entrena encoder y cabeza juntos, ocultando columnas al azar | Tablas compactas o con categóricas. Funciona también con `pretrain_epochs=0` |
| `masked_tabm_gentle` | Igual, pero casi sin mover el encoder JEPA y sin el atajo PLE | Tablas numéricas anchas |
| `masked_auto` | Entrena los dos y se queda con el mejor en validación | Si no quieres depender de XGBoost |
| `masked_blend` | Mezcla `masked_auto` con un XGBoost entrenado con celdas vacías | Opción recomendada. Necesita `tabjepa[xgb]` |

```python
from tabjepa import TabJEPAClassifier

clf = TabJEPAClassifier(readout="masked_blend").fit(X_train, y_train)
clf.predict_proba(X_con_nan)   # admite celdas vacías sin imputar ni reentrenar
```

La receta tiene tres piezas:

1. **Ocultar columnas al entrenar.** En cada lote, la mitad de las filas pierde entre un 0% y un 70% de sus columnas. Cada celda oculta se sustituye por un token aprendido, de modo que el valor imputado nunca llega al modelo. Un test lo comprueba.
2. **Promediar los pesos (EMA)** durante el entrenamiento.
3. **Elegir el punto de parada** con la media de la pérdida en validación completa y en validación con un 40% de celdas ocultas.

## Resultados frente a XGBoost

Pérdida en test, media de cinco particiones: logloss en clasificación (exactitud entre paréntesis) y RMSE en regresión. Menos es mejor. Cada partición repite todo el proceso: ajuste de XGBoost, preentrenamiento, entrenamiento, calibración y celdas vacías.

- **XGB ajustado:** búsqueda aleatoria en validación, con 31 configuraciones por dataset (13 en Jannis y 9 en Helena).
- **XGB + NaN:** otra búsqueda del mismo tamaño, entrenando con los datos y una copia con 40% de celdas vacías.
- **Mezcla:** media ponderada de `masked_auto` y XGBoost, con el peso elegido en validación. Con celdas vacías usa XGB + NaN.

### Datos completos

| Dataset | XGB ajustado | XGB + NaN | tabjepa v0.2 | `masked_auto` | Mezcla |
| --- | --- | --- | --- | --- | --- |
| Adult | 0,2764 (87,17%) | 0,2757 (87,30%) | 0,2788 (86,88%) | 0,2803 (86,97%) | 0,2757 (87,19%) |
| Bank Marketing | 0,1963 (90,86%) | 0,1966 (90,89%) | 0,1907 (91,07%) | 0,1885 (91,20%) | 0,1880 (91,17%) |
| Credit Default | 0,4282 (82,12%) | 0,4277 (82,04%) | 0,4294 (81,97%) | 0,4275 (81,96%) | 0,4263 (82,08%) |
| California (RMSE) | 0,3855 | 0,3899 | 0,3810 | 0,3748 | 0,3661 |
| Diamonds (RMSE) | 534,1 | 543,6 | 533,4 | 521,2 | 514,4 |
| Higgs | 0,5252 (73,11%) | 0,5255 (73,25%) | 0,5170 (73,72%) | 0,5202 (73,40%) | 0,5170 (73,69%) |
| Jannis | 0,6803 (72,37%) | 0,6844 (72,10%) | 0,6297 (74,86%) | 0,6385 (74,55%) | 0,6358 (74,69%) |
| Helena | 2,5940 (37,87%) | 2,6128 (37,33%) | 2,4455 (41,05%) | 2,4158 (41,22%) | 2,4120 (41,33%) |

### Con un 40% de celdas vacías en test

| Dataset | XGB ajustado | XGB + NaN | tabjepa v0.2 | `masked_auto` | Mezcla |
| --- | --- | --- | --- | --- | --- |
| Adult | 1,1856 (54,60%) | 0,3369 (84,16%) | 0,3498 (83,55%) | 0,3362 (84,18%) | 0,3338 (84,34%) |
| Bank Marketing | 0,8202 (56,17%) | 0,2591 (89,65%) | 0,3291 (88,73%) | 0,2538 (89,81%) | 0,2531 (89,84%) |
| Credit Default | 0,5540 (71,40%) | 0,4479 (81,03%) | 0,4598 (80,52%) | 0,4432 (81,19%) | 0,4427 (81,25%) |
| California (RMSE) | 1,2504 | 0,6361 | 0,9921 | 0,6123 | 0,6079 |
| Diamonds (RMSE) | 7272,5 | 1225,7 | 2691,1 | 1178,5 | 1177,9 |
| Higgs | 0,9905 (54,43%) | 0,5987 (66,96%) | 0,6429 (65,13%) | 0,5941 (67,55%) | 0,5919 (67,63%) |
| Jannis | 1,2345 (46,87%) | 0,7840 (66,48%) | 0,8997 (60,11%) | 0,7223 (69,95%) | 0,7219 (70,05%) |
| Helena | 4,0044 (12,82%) | 2,9763 (29,44%) | 3,1977 (24,70%) | 2,7042 (34,50%) | 2,7021 (34,60%) |

### ¿Son diferencias reales?

Cambio en la pérdida respecto a XGBoost (XGB + NaN cuando faltan celdas), con intervalo del 95% y número de particiones en las que gana la red. En negrita, mejora significativa; en cursiva, empeoramiento significativo. En regresión la pérdida es el error cuadrático, así que el cambio en RMSE es aproximadamente la mitad.

| Dataset | `masked_auto`, completos | Mezcla, completos | `masked_auto`, 40% vacías | Mezcla, 40% vacías | Perfil elegido |
| --- | --- | --- | --- | --- | --- |
| Adult | _+1,4% [+0,0 a +2,8]_ · 0/5 | −0,2% [−0,7 a +0,2] · 4/5 | −0,2% [−1,3 a +0,9] · 4/5 | **−0,9% [−1,3 a −0,5]** · 5/5 | completo |
| Bank Marketing | **−4,0% [−4,8 a −3,2]** · 5/5 | **−4,2% [−4,8 a −3,6]** · 5/5 | **−2,1% [−3,4 a −0,8]** · 5/5 | **−2,3% [−3,3 a −1,4]** · 5/5 | completo |
| Credit Default | −0,2% [−0,6 a +0,3] · 4/5 | **−0,4% [−0,6 a −0,2]** · 5/5 | **−1,0% [−1,6 a −0,5]** · 5/5 | **−1,2% [−1,5 a −0,8]** · 5/5 | suave |
| California | −5,4% [−11,6 a +0,9] · 4/5 | **−9,7% [−13,2 a −6,3]** · 5/5 | **−7,3% [−11,1 a −3,5]** · 5/5 | **−8,7% [−11,5 a −5,8]** · 5/5 | completo |
| Diamonds | **−4,8% [−7,7 a −1,9]** · 5/5 | **−7,3% [−8,7 a −5,9]** · 5/5 | **−7,6% [−9,5 a −5,6]** · 5/5 | **−7,7% [−9,3 a −6,0]** · 5/5 | completo |
| Higgs | **−1,0% [−1,5 a −0,4]** · 5/5 | **−1,6% [−1,9 a −1,3]** · 5/5 | **−0,8% [−1,4 a −0,1]** · 5/5 | **−1,1% [−1,6 a −0,6]** · 5/5 | suave en 4 de 5 |
| Jannis | **−6,1% [−7,1 a −5,2]** · 5/5 | **−6,5% [−7,3 a −5,8]** · 5/5 | **−7,9% [−8,4 a −7,4]** · 5/5 | **−7,9% [−8,3 a −7,5]** · 5/5 | suave |
| Helena | **−6,9% [−7,3 a −6,4]** · 5/5 | **−7,0% [−7,4 a −6,6]** · 5/5 | **−9,1% [−9,7 a −8,6]** · 5/5 | **−9,2% [−9,7 a −8,7]** · 5/5 | suave |

El intervalo usa la corrección de Nadeau y Bengio, que tiene en cuenta que las particiones comparten datos de entrenamiento. No corrige por hacer ocho comparaciones a la vez, así que los casos al límite, como Adult con datos completos, hay que leerlos con cautela.

### Qué cambió respecto a la primera ronda

La primera ronda usó solo la partición original, con tres semillas y menos configuraciones de XGBoost (12 en la mayoría). Sus tablas están en [TABLAS.md](TABLAS.md). Al repetir:

- **Diamonds** baja de −10,9% a −4,8% con datos completos: la primera cifra era demasiado optimista.
- **Credit Default** con datos completos pasa de victoria por poco a empate.
- **Adult** con celdas vacías pasa de derrota (+1,2%) a empate, y la mezcla pasa de empate a victoria.
- **Frente a la v0.2 con datos completos,** Adult pasa de victoria a empate.
- **El resto** mantiene el mismo resultado.

### La mezcla dentro de la librería

La columna «Mezcla» usa un XGBoost ajustado para cada escenario, demasiado costoso para una librería. `readout="masked_blend"` lo simplifica: un solo XGBoost, sin ajustar, entrenado con los datos y una copia con 40% de celdas vacías, y un único peso. El diseño se eligió solo con datos de validación; probar cinco configuraciones de XGBoost mejoraba 0,14 puntos de media y tardaba entre 3 y 8 veces más.

El resultado se mantiene: 7 de 8 con datos completos y 8 de 8 con celdas vacías (6 de 8 frente a un rival más fuerte: ver la corrección tras las conclusiones). Las cifras están en la sección `masked_blend` de [TABLAS.md](TABLAS.md). Salen de combinar las predicciones guardadas de `masked_auto` con el XGBoost que entrena la librería. En cuatro particiones entrenadas de principio a fin con la API pública, la diferencia fue como mucho del 0,06%.

## Frente a la v0.2

Cambio en la pérdida de `masked_auto` respecto a la v0.2, en las mismas cinco particiones. Negativo es mejor.

| Dataset | Datos completos | 40% vacías |
| --- | --- | --- |
| Adult | +0,5% [−0,4 a +1,5] · 1/5 | **−3,9% [−6,3 a −1,5]** · 5/5 |
| Bank Marketing | **−1,2% [−1,9 a −0,4]** · 5/5 | **−22,8% [−28,2 a −17,3]** · 5/5 |
| Credit Default | −0,4% [−1,0 a +0,1] · 5/5 | **−3,6% [−5,6 a −1,6]** · 5/5 |
| California | −3,2% [−8,8 a +2,5] · 4/5 | **−61,8% [−65,7 a −57,8]** · 5/5 |
| Diamonds | **−4,6% [−8,2 a −0,9]** · 5/5 | **−80,7% [−84,8 a −76,5]** · 5/5 |
| Higgs | +0,6% [−0,1 a +1,3] · 0/5 | **−7,6% [−10,7 a −4,5]** · 5/5 |
| Jannis | _+1,4% [+0,4 a +2,4]_ · 0/5 | **−19,6% [−24,3 a −14,9]** · 5/5 |
| Helena | **−1,2% [−2,0 a −0,4]** · 5/5 | **−15,4% [−17,4 a −13,5]** · 5/5 |

Con celdas vacías mejora siempre. Con datos completos la v0.2 sigue siendo mejor en Jannis, y en Higgs queda por delante en las cinco particiones, aunque la diferencia (0,6%) no llega a ser significativa.

El coste es parecido: en Adult, con la GPU libre, 133 s frente a los 129 s de la v0.2. `masked_tabm` sin preentrenar tarda 49 s.

## ¿Aporta algo el preentrenamiento JEPA?

*Esta sección y las de pocas etiquetas, fiabilidad e ideas descartadas usan solo la partición original.*

Sí, pero solo en algunas tablas y solo si se cuida el ajuste fino. La comparación usa la misma arquitectura y el mismo entrenamiento, con el encoder preentrenado o sin preentrenar. Hay una diferencia en el perfil suave: el encoder sin preentrenar usa un lr de 4e-4 en lugar de 5e-5, pensado para pesos aleatorios; no probé otros valores. Negativo favorece a JEPA.

| Dataset | Perfil completo, datos completos | Perfil completo, 40% vacías | Perfil suave, datos completos | Perfil suave, 40% vacías |
| --- | --- | --- | --- | --- |
| Adult | _+1,2% [+0,4 a +1,9]_ | _+0,8% [+0,2 a +1,4]_ | — | — |
| Bank Marketing | -0,8% [-1,9 a +0,2] | -0,1% [-0,8 a +0,5] | — | — |
| Credit Default | -0,0% [-0,4 a +0,4] | -0,5% [-1,0 a +0,0] | — | — |
| California | +4,3% [-0,1 a +9,0] | **-3,1% [-5,3 a -0,8]** | — | — |
| Diamonds | -0,2% [-2,6 a +2,1] | -0,1% [-1,2 a +0,9] | — | — |
| Higgs | +0,2% [-0,5 a +0,8] | -0,1% [-0,6 a +0,3] | — | — |
| Jannis | **-1,5% [-2,1 a -1,0]** | **-2,6% [-3,2 a -2,0]** | **-2,3% [-3,1 a -1,7]** | **-3,6% [-4,3 a -3,0]** |
| Helena | -0,2% [-0,5 a +0,0] | -0,1% [-0,3 a +0,2] | **-1,4% [-1,7 a -1,1]** | **-1,1% [-1,4 a -0,8]** |

- **Jannis y Helena** (54 y 27 columnas numéricas): JEPA mejora de forma significativa en los dos frentes con el perfil suave.
- **Adult:** perjudica alrededor de un 1%.
- **El resto:** sin diferencia clara, salvo una mejora en California cuando faltan datos.

Mi primera receta borraba esta ventaja. En Jannis movía demasiado el encoder y entrenaba la cabeza con un lr demasiado bajo. De corregirlo salió el perfil suave.

### Con pocas etiquetas

Encoder preentrenado con todas las filas sin etiqueta y solo 500 o 2.000 filas etiquetadas para lo demás (tres muestras por caso). Se usó el perfil `masked_tabm`.

| Tablas | Etiquetas | JEPA frente a no preentrenar | JEPA frente a XGB ajustado |
| --- | --- | --- | --- |
| Higgs y Jannis | 500 | −2,1% (gana 5 de 6) | −1,3% (gana 5 de 6) |
| Higgs y Jannis | 2.000 | −2,0% (gana 5 de 6) | −1,1% (gana 4 de 6) |
| Las otras cinco | 500 | +0,1% (gana 6 de 15) | +0,5% (gana 6 de 15) |
| Las otras cinco | 2.000 | +0,1% (gana 7 de 15) | −3,2% (gana 10 de 15) |

El patrón es el mismo: ayuda en tablas numéricas anchas y es neutro en las demás. Agrupé los datasets después de ver los resultados, así que es una hipótesis por confirmar.

## La corrección del README

El README de la v0.2 afirmaba que gana **9 de 9** datasets con un 40% de celdas vacías. La cifra es correcta para la comparación que hace, pero esa comparación usa un XGBoost que nunca vio valores vacíos al entrenar. Basta con entrenarlo también con una copia de los datos con huecos para que el resultado se invierta. Cambio en la pérdida de la **v0.2** respecto a XGBoost ajustado, en las cinco particiones nuevas:

| Dataset | Datos completos | 40% vacías, rival XGB + NaN |
| --- | --- | --- |
| Adult | +0,9% [−0,3 a +2,0] · 1/5 | _+3,8% [+2,2 a +5,5]_ · 0/5 |
| Bank Marketing | **−2,9% [−3,1 a −2,7]** · 5/5 | _+27,0% [+17,3 a +36,6]_ · 0/5 |
| Credit Default | +0,3% [−0,4 a +1,0] · 1/5 | _+2,7% [+0,3 a +5,1]_ · 0/5 |
| California | −2,2% [−7,4 a +3,0] · 4/5 | _+143,5% [+113,7 a +173,3]_ · 0/5 |
| Diamonds | −0,2% [−4,2 a +3,7] · 3/5 | _+384,2% [+266,7 a +501,7]_ · 0/5 |
| Higgs | **−1,6% [−2,1 a −1,0]** · 5/5 | _+7,4% [+3,7 a +11,1]_ · 0/5 |
| Jannis | **−7,4% [−8,1 a −6,7]** · 5/5 | _+14,8% [+7,8 a +21,8]_ · 0/5 |
| Helena | **−5,7% [−6,2 a −5,2]** · 5/5 | _+7,4% [+5,3 a +9,6]_ · 0/5 |

- **Con celdas vacías,** la v0.2 pierde en los ocho datasets y en las cinco particiones de cada uno (ALOI no se ejecutó).
- **Con datos completos** el resultado de la v0.2 sí es bueno: gana en cuatro y empata en cuatro.

El README y el CHANGELOG de `main` ya están corregidos (commit `eada6bc`). La página de la 0.2.0 en PyPI y las notas de su release en GitHub conservan el texto antiguo. Con `masked_auto` sí podría hacerse una afirmación parecida y justa: gana en siete de ocho y empata en Adult.

## Fiabilidad cuando faltan datos

Con un 40% de celdas vacías y todo calibrado solo con datos completos. ECE es el error de calibración (menos es mejor); la cobertura conformal debería ser del 90%.

| Dataset | ECE v0.2 | ECE XGB + NaN | ECE receta | Cobertura v0.2 | Cobertura XGB + NaN | Cobertura receta |
| --- | --- | --- | --- | --- | --- | --- |
| Adult | 2,6% | 1,3% | 1,4% | 85,9% | 87,6% | 87,3% |
| Bank Marketing | 4,3% | 1,3% | 1,0% | 88,0% | 88,8% | 88,5% |
| Credit Default | 4,5% | 1,3% | 1,7% | 85,8% | 88,4% | 88,5% |
| California | — | — | — | 59,1% | 73,7% | 75,7% |
| Diamonds | — | — | — | 51,6% | 75,5% | 76,1% |
| Higgs | 7,4% | 1,5% | 1,2% | 83,2% | 92,4% | 92,5% |
| Jannis | 7,3% | 1,9% | 1,5% | 85,1% | 90,2% | 90,5% |
| Helena | 3,5% | 2,4% | 2,1% | 85,9% | 90,2% | 90,5% |

«Receta» es aquí `masked_tabm` sin preentrenar.

En clasificación, las probabilidades y los conjuntos conformales siguen siendo fiables. En regresión no: los intervalos cubren alrededor del 76% en lugar del 90%, tanto en la red como en XGBoost. Para corregirlo habría que calibrar según cuántas celdas faltan.

## Lo que probé y no funcionó

- **Regularizadores nuevos en el preentrenamiento.** Probé SIGReg por columna, PolarReg y el predictor residual, con una semilla y evaluación lineal. Ninguno mejora de forma consistente a la v0.2: en Jannis todos empeoran (71,6% la v0.2, 71,1% y 71,0% los otros) y las mejoras sueltas no pasan de 0,3 puntos. PolarReg deja la detección de anomalías de Adult al nivel del azar (AUROC 0,52 frente a 0,84).
- **Muon en lugar de AdamW.** Mejora la validación en 7 de 11 comparaciones, pero el test con datos completos solo en 4 de 11.
- **Cabeza sobre embeddings JEPA congelados con pocas etiquetas.** Pierde frente a XGBoost ajustado en 33 de 42 casos.
- **Adult.** Ninguna variante de la red sola supera a XGBoost de forma significativa.

## Qué dice la investigación reciente

Leídos completos o en sus secciones clave:

- [*A JEPA Recipe for Tabular Foundation Models*](https://arxiv.org/pdf/2609.25541) (septiembre de 2026). Su variante JEPA queda **por detrás** de predecir solo valores en 147 datasets: 32 victorias y 70 derrotas en clasificación, 8 y 24 en regresión. Encaja con lo que veo aquí: JEPA no es una ventaja automática en tablas.
- [*Drive vs. Decay*](https://arxiv.org/pdf/2610.02344) (octubre de 2026). Explica el colapso de JEPA y propone un predictor residual. Lo probé.
- [*LeJEPA Features Are Not Isotropic, and Should Not Be*](https://arxiv.org/abs/2611.31216) (noviembre de 2026). Cuestiona la base de SIGReg y propone PolarReg. Lo probé.
- [*Benchmarking Optimizers for MLPs in Tabular Deep Learning*](https://arxiv.org/pdf/2604.15297) (abril de 2026). Recomienda Muon y el promedio de pesos, este último con efecto menos constante. Adopté el promedio; Muon no se confirmó.
- [*Tabular Selective Attention*](https://arxiv.org/abs/2612.02222) (diciembre de 2026), [*λ-JEPA*](https://arxiv.org/abs/2609.35288) (septiembre de 2026) y [*FirePFN*](https://arxiv.org/pdf/2612.05628) (diciembre de 2026). Revisados, sin probar.

Vistos solo en resultados de búsqueda, sin leer: [TabPFN-3.5](https://arxiv.org/pdf/2609.17895), [BeyondArena](https://arxiv.org/pdf/2606.30410), [TabDivER](https://arxiv.org/pdf/2611.37302), [Res-JEPA](https://arxiv.org/abs/2612.30832), [NANO](https://arxiv.org/pdf/2611.29214) y [MIRRAMS](https://arxiv.org/html/2507.08280v2).

El rival a batir en 2026 ya no es solo XGBoost: los modelos fundacionales tabulares como TabPFN lideran los rankings públicos. No he comparado con ellos.

## Limitaciones

- **Las particiones nuevas no son datos nuevos.** Salen de las mismas tablas con las que diseñé la receta, así que confirman que el resultado no depende del reparto, no que se extienda a otras tablas. Cada partición usa una sola semilla.
- **Validación muy usada.** Sirve para parar, elegir perfil, calibrar y fijar el peso de la mezcla. El test nunca decide dentro de un experimento, pero sí vi sus cifras mientras diseñaba el perfil suave en Jannis. Helena es la confirmación más limpia, porque lo apliqué allí sin ajustar nada.
- **XGBoost ajustado con presupuesto moderado:** 31 configuraciones, 13 en Jannis y 9 en Helena. Una búsqueda más larga podría recortar distancias.
- **Los huecos son aleatorios (MCAR).** En datos reales suelen depender de otras variables.
- **XGB + NaN se entrenó justo con el 40% de huecos del test**, una ventaja para él. La red se entrenó con tasas de 0% a 70%.
- **La mezcla compara dos modelos contra uno.** Parte de su mejora viene de promediar.
- **ALOI no se ejecutó** por coste, y no hay comparación con TabPFN, CatBoost ni LightGBM.
- **Coste:** la red tarda minutos en GPU; un modelo de XGBoost, segundos en la mayoría de los datasets.

## Próximos pasos, por impacto esperado

1. **Comparar con TabPFN y CatBoost o LightGBM ajustados,** y probar en tablas que no hayan intervenido en el diseño.
2. **Añadir `masked_auto` a los candidatos de `readout="auto"`,** en lugar de sustituirlos. Con datos completos la v0.2 sigue siendo mejor en Jannis, así que conviene que decida la validación.
3. **Calibración conformal según el número de huecos**, para arreglar los intervalos de regresión.

## Cómo reproducirlo

```bash
cd experiments
python gbdt_baselines.py california                 # XGBoost por defecto, ajustado y con NaN
python run_v02.py california 0 cache                # v0.2 sin cambios; guarda el encoder
python lab.py california 0 cache jepa+aug+ema+lr0.0004 jepa+aug+ema+noskip+lr5e-05+hlr0.008+bs256
python report_tables.py                             # tablas de la partición original
python check_library.py california 0 cache/california_s0.tjepa masked_auto   # la API pública

# Cinco particiones nuevas (resultado principal); repetir por dataset y partición 1-5
python partitions.py xgb california 1 --trials 30   # 12 en jannis y 8 en helena
python partitions.py net california 1 --v02
python blend_budget.py california 1                 # XGBoost de masked_blend
python partitions.py net california 1 --blend       # masked_blend de principio a fin
python partition_tables.py
```

Los resultados en JSON están en `experiments/results/`. `data.py` lee Adult, California, Higgs, Jannis y Helena del repositorio hermano `t-jepa-sadl`, y descarga Bank, Credit y Diamonds de OpenML. Todas las tablas completas están en [TABLAS.md](TABLAS.md).
