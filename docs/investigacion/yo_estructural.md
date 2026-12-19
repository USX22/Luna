# Línea F: el yo estructural (E7)

Estado: v1, corrida el 2026-12-16 en CPU (10 semillas, ~10 minutos). Código en
`src/ia/estructura/`, experimento en `experiments/e7_yo_estructural.py`, datos en
`evaluaciones/e7/`.

## 1. La hipótesis, en forma falsable

La Luna actual tiene el yo **por instrucciones**: una constitución y un automodelo en
texto que el modelo de lenguaje lee en cada turno (el 93 % del prompt del sistema es la
constitución). La hipótesis de Usx es la contraria:

> **H-estructura.** El yo no viene de leer una descripción de sí mismo, sino de la forma
> de la memoria: qué núcleos existen, cómo están conectados y cuánto pesan. Esa
> estructura se construye con el contexto, y el contexto que el propio agente genera
> vuelve a cambiar la estructura (bucle contexto → estructura → yo → contexto).

Para poder perderla, la hipótesis se parte en cinco predicciones, cada una con su
resultado esperado si fuera falsa:

| | predicción | se pierde si |
|---|---|---|
| P1 | La regla de Usx para crear un módulo puente (dos núcleos que se activan juntos **y se contradicen**) encuentra las contradicciones reales del mundo y no inventa puentes donde solo hay coincidencia. | precisión de puentes ≤ la de la regla de solo coactivación (Hebbiana). |
| P2 | Un yo leído de la estructura es continuo (se reconoce a sí mismo en el tiempo) y a la vez se actualiza con lo que vive. | continuidad < 0.8 a 1000 pasos, o actualización ≤ la del yo por constitución. |
| P3 | El yo estructural se recupera de perturbaciones y lesiones sin que nadie se lo reescriba. | residuo de perturbación > 0.05, o el error tras una lesión no baja. |
| P4 | El bucle (el agente recibe parte de su propio contexto) cambia el yo de forma medible. | cambio atribuible al bucle ≈ 0. |
| P5 | El yo estructural es más **propio** (distingue mejor una vida de otra) que una constitución. | margen de autorreconocimiento ≤ el de la constitución. |

## 2. Diseño

Todo es NumPy, sin modelo de lenguaje, para aislar la pregunta: ¿puede la estructura,
sola, sostener algo que se comporte como un yo? Si no puede ni en un mundo de juguete,
no tiene sentido pagarlo con un LLM.

**Mundo** (`mundo.py`). 12 temas (vectores en 48 dimensiones), cada uno con un desenlace.
Hay 4 pares **contradictorios**: cuando los dos temas aparecen juntos, el desenlace es el
opuesto de lo que cada uno predice por separado (como "A bueno, B bueno, A y B juntos
malo", el patrón negativo de la psicología del aprendizaje). Hay 4 pares **señuelo** que
aparecen juntos igual de seguido pero sin contradicción. Cada agente tiene una biografía
(qué temas le tocan más), un tema que se duerme y vuelve, y una ráfaga de perturbación.
Las primeras 600 experiencias son de un solo tema (una "infancia").

**Agente estructural** (`nucleos.py`).
- *Núcleos raíz*: nacen cuando llega algo que no se parece a ningún núcleo (regla de
  novedad tipo ART), aprenden solo de lo que es claramente suyo y se fusionan si quedan
  duplicados.
- *Módulo puente*: nace solo cuando dos núcleos se activan juntos al menos 12 veces,
  **predicen cosas distintas** y el error sigue alto. El puente toma la conjunción y
  silencia a sus padres cuando está activo.
- *Herencia*: el puente nace con un estado interno que mezcla el de sus padres.
- *Inhibición lateral*: después de un nacimiento, los padres y sus parientes no pueden
  engendrar otro puente durante 200 pasos.
- *Poda que archiva*: el peso de cada núcleo sube con el uso y decae sin él; por debajo
  de un umbral el núcleo se archiva (no se borra) y despierta si su tema vuelve.
- *El yo*: `self_vector()` es la suma de los prototipos ponderada por peso. No hay texto
  que diga quién es; el yo se **lee** de la estructura.
- *Habla*: lo que el agente "dice" mezcla lo que tiene activo con su yo; en el modo bucle,
  el 30 % de la siguiente entrada es lo que dijo antes.

**Control justo** (`control.py`): el yo por instrucciones. Una constitución fija que
describe **con exactitud** la biografía del agente (ventaja deliberada para el control),
una memoria plana que guarda todo y predice por vecinos cercanos, y una reflexión que cada
250 pasos agrega a lo sumo 3 intereses nuevos (como `reflection.py`). Su yo es 0.93 ×
constitución + 0.07 × intereses, la misma proporción que tiene hoy el prompt de Luna.
Una segunda versión limita la memoria a 40 recuerdos, para comparar con un presupuesto
parecido al de los ~17 núcleos.

**Ablaciones**: sin puentes, solo coactivación (puente Hebbiano, sin pedir contradicción),
sin inhibición, sin poda, sin herencia, sin tope de peso.

## 3. Métricas: cuáles miden y cuáles son por construcción

| métrica | qué es | tipo |
|---|---|---|
| Puentes: recall, precisión, falsos en señuelos | ¿los puentes caen en los pares contradictorios plantados? | **empírica** |
| Organización (ARI) | ¿los núcleos raíz corresponden a los temas? | empírica |
| Error en sondas | predicción en tema solo, par contradictorio, par señuelo, tema que regresa | empírica |
| Continuidad | coseno entre el yo de ahora y el de hace 250/1000/3000 pasos | empírica para el estructural; **por construcción** 1.0 en el control |
| Actualización | coseno entre el yo y la mezcla de temas de los últimos 500 pasos | empírica en ambos, pero el control parte de una constitución exacta |
| Perturbación | desvío máximo durante una ráfaga y residuo 1000 pasos después, frente a un gemelo sin ráfaga | empírica |
| Lesión | se archiva el 25 % de los núcleos (o de los recuerdos) y se miden el yo y el error | empírica |
| Bucle | cambio del yo atribuible a su propio contexto: mismo agente con y sin bucle | empírica (contrafactual) |
| Entropía de pesos | uniformidad del peso entre núcleos; baja = se obsesiona con pocos temas | empírica |
| Especificidad | 6 agentes con vidas distintas en el mismo mundo: ¿cada uno reconoce su yo pasado entre los demás, y con qué margen? | empírica |

## 4. Resultados (10 semillas, media ± desviación)

Tabla completa en `evaluaciones/e7/e7_1797460635.md`.

| | estructural | solo coactivación | sin puentes | constitución | constitución, 40 recuerdos |
|---|---|---|---|---|---|
| puentes: recall | 0.95 ± 0.10 | 0.95 ± 0.10 | — | — | — |
| puentes: precisión | **1.00 ± 0.00** | 0.22 ± 0.04 | — | — | — |
| puentes falsos en señuelos | **0.0** | 3.7 | — | — | — |
| unidades de memoria | 16.7 | 30.2 | 12.9 | 7000 | 40 |
| error, tema solo | 0.32 | 0.32 | 0.32 | 0.26 | 1.96 |
| error, par contradictorio | 1.66 ± 0.91 | 1.66 | 5.44 | 0.25 | 2.42 |
| error, tema que regresa | 1.28 ± 0.87 | 1.29 | 2.11 | 0.31 | 1.60 |
| continuidad 1000 / 3000 pasos | 0.95 / 0.90 | 0.95 / 0.90 | 0.96 / 0.92 | 1.00 / 1.00 | 1.00 / 1.00 |
| actualización | 0.93 | 0.95 | 0.92 | 0.89 | 0.89 |
| perturbación: desvío / residuo | 0.08 / 0.00 | 0.05 / 0.00 | 0.12 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| lesión: error inmediato → 800 pasos después | 0.79 → 0.36 | 0.81 → 0.39 | 0.70 → 0.34 | 0.26 → 0.26 | 2.10 → 2.08 |
| bucle: cambio del yo por contexto propio | 0.04 ± 0.02 | 0.03 | 0.03 | 0.00 | 0.00 |
| bucle: precisión de puentes | 0.26 ± 0.14 | 0.14 | — | — | — |
| especificidad: margen de autorreconocimiento | 0.05 ± 0.02 | — | — | **0.27 ± 0.05** | — |

Lectura, predicción por predicción:

- **P1 se sostiene.** Exigir contradicción además de coactivación deja la misma
  cobertura (0.95) con precisión perfecta (1.00 frente a 0.22) y ningún puente en los
  pares que solo coinciden. Con la mitad de unidades. Es el resultado más limpio.
  En un mundo más denso (16 temas, 10 contradicciones, 8 señuelos, con bucle) la ventaja
  se mantiene pero baja: precisión 0.52 frente a 0.29.
- **P2 se sostiene a medias.** El yo estructural es continuo (0.95 a 1000 pasos) y se
  actualiza un poco mejor que la constitución (0.93 frente a 0.89). Pero la continuidad
  del control es perfecta por construcción, así que la comparación de continuidad no
  dice nada a favor de ninguno.
- **P3 se sostiene.** Tras una lesión del 25 % el error se duplica y vuelve a bajar solo
  (0.79 → 0.36). La perturbación no deja residuo. Ojo: el control con memoria completa
  no sufre la lesión porque tiene 7000 copias; el de 40 recuerdos no se recupera.
- **P4 se sostiene, pero el efecto es pequeño, y tiene un costo.** El bucle mueve el yo
  0.04 (coseno), medible pero chico con β = 0.3. Y el contexto que el agente se genera
  a sí mismo **produce puentes falsos**: la precisión cae de 1.00 a 0.26. Es decir, el
  bucle que la hipótesis pone en el centro es también la vía por la que el agente
  empieza a "creerse" contradicciones que no están en el mundo.
- **P5 falla.** Con el yo definido como suma de prototipos ponderada por uso, los yoes
  estructurales de vidas distintas se parecen mucho entre sí (0.89) y cada uno se
  distingue de los demás por poco (margen 0.05). Una constitución exacta distingue
  mejor (0.27). Quitar el tope de peso sube el margen a 0.11 pero baja la entropía
  (más obsesión). La estructura guarda lo que el mundo tiene en común; lo que es propio
  de cada vida queda diluido.
- **Inhibición y herencia: sin efecto medible**, en ninguno de los dos mundos. No es una
  refutación: en estos mundos los puentes nunca compiten por nacer al mismo tiempo, así
  que no hay presión que la inhibición pueda resolver, y la herencia no cambia lo que el
  puente aprende. Para probarlas hace falta un mundo con crecimiento en cascada.
- **Predicción pura**: la memoria plana gana (0.25 frente a 1.66 en contradicciones),
  pero guardando 7000 episodios. A presupuesto parecido (40), la estructura gana en
  todo.

## 5. Lo que no se pudo medir

1. **Si un LLM con yo estructural mantiene la personalidad mejor que uno con
   constitución** bajo trabajo denso. Es la pregunta que más le importa a Luna y no se
   puede correr aquí: hace falta Ollama y la GPU. Se propone E7b (sección 8).
2. **Conciencia o experiencia.** Nada de esto mide que haya alguien adentro. Mide si una
   estructura tiene las propiedades funcionales que la hipótesis atribuye al yo.
3. **"Yo soy yo" en lenguaje**: el agente de E7 no habla en palabras.
4. **La memoria real de Luna.** El adaptador (`python -m ia.estructura.fuente_memoria`)
   está hecho y probado con una base de juguete, pero la memoria de Luna vive en la PC
   de Usx (`~/.luna/memoria.sqlite`) y no se corrió con datos reales. Corre solo en local
   y no sube nada.
5. **Inhibición lateral y herencia**: ver arriba.

## 6. Cambios hechos después de ver datos (no confirmatorios)

Para que la comparación sea honesta: varios parámetros se ajustaron mirando corridas
exploratorias, antes de la corrida final de 10 semillas. La fase de "infancia" (solo
temas aislados al inicio), los umbrales de activación y aprendizaje de los núcleos raíz,
la regla de que un puente necesita a los dos padres activos, la fusión de raíces
duplicadas y la variante sin tope de peso. Ningún parámetro del control se tocó después
de ver resultados. Una réplica confirmatoria debería fijar todo antes, cambiar la
semilla del mundo y correr con al menos 30 semillas.

## 7. ¿Qué hay de novedoso?

Revisión hecha el 2026-12-16. Veredicto corto: **las piezas tienen antecedentes; la
combinación y la forma de probarla, hasta donde encontré, no**.

Lo que ya existe:
- **Crecer módulos por experiencia.** Cascade-correlation (Fahlman y Lebiere, 1990)
  recluta unidades nuevas cuando el error persiste; la neurogénesis en redes profundas
  (Draelos et al., 2016, arXiv:1612.03770) agrega neuronas cuando llega algo nuevo; ART
  (Carpenter y Grossberg) crea categorías por novedad. Los *Neural Developmental
  Programs* (Najarro, Sudhakaran y Risi, 2023, arXiv:2307.08197) hacen crecer redes, la
  versión con estado heredado e inhibición lateral es de Nisioti et al. (2024,
  arXiv:2405.08510), y los *Lifelong NDPs* (Plantec et al., 2024, arXiv:2406.09787) ya
  crean y podan conexiones según actividad y recompensa durante la vida. Así que
  "crecimiento dependiente de experiencia" en sí no es nuevo.
- **Un módulo nuevo cuando hay contradicción.** En psicología del aprendizaje, el
  patrón negativo (A+, B+, AB−) solo se resuelve con una unidad configural (modelo de
  Pearce); en inferencia de causas latentes (Gershman, Blei y Niv, 2010) se postula una
  causa nueva cuando lo observado no encaja. La regla puente de Usx se parece a ambas.
- **La personalidad por instrucciones se desgasta.** Li et al. (2024, arXiv:2402.10962)
  miden que un LLM pierde la persona del prompt en unas 8 rondas por decaimiento de la
  atención. Es evidencia independiente de la premisa de Usx. Y los *persona vectors*
  (Chen et al., Anthropic, 2025, arXiv:2507.21509) muestran que los rasgos viven como
  direcciones en las activaciones, no en el texto: otra forma de "el yo está en la
  estructura".
- **Medir identidad de agentes.** Perrier y Bennett (2025, arXiv:2507.17257) proponen
  métricas de identificabilidad, continuidad, consistencia, persistencia y recuperación,
  muy cercanas a las de E7. La memoria que se reorganiza sola (A-Mem, arXiv:2502.12110)
  existe para agentes con LLM, pero como herramienta, no como sede del yo.
- **Marco teórico.** Metzinger (el automodelo), Hofstadter (el yo como bucle extraño),
  el espacio de trabajo global, el procesamiento predictivo y la lista de indicadores de
  Butlin et al. (2023) ya contienen la idea de un yo que es modelo y no sustancia.

Lo que parece nuevo:
1. **La regla de nacimiento**: un puente local entre dos módulos que ya existen, que nace
   solo si coactivan **y** predicen cosas incompatibles **y** el error persiste. Los NDP
   crecen por reglas aprendidas o por actividad; cascade-correlation por error global;
   Pearce postula la unidad configural pero no la hace nacer de forma local. E7 muestra
   que esa condición triple es la que separa contradicción de coincidencia (1.00 frente a
   0.22).
2. **El yo como lectura de la estructura**, puesto a competir contra un yo por
   constitución con la misma proporción que usa un agente real (Luna), y con métricas
   etiquetadas como empíricas o por construcción.
3. **El bucle medido de forma contrafactual**: cuánto del yo viene del propio contexto
   del agente, y el hallazgo de que ese mismo bucle es la fuente de puentes falsos.

Lo que no puedo afirmar: que nadie lo haya hecho. Busqué en arXiv y en la literatura de
crecimiento de redes y de identidad de agentes; puede haber trabajo de neurociencia
computacional o de vida artificial que no encontré.

## 8. Siguientes pasos propuestos

- **E7b, con LLM** (necesita la PC): mismo modelo local con tres condiciones: (a)
  constitución en el prompt, (b) prompt que solo lista los núcleos con más peso y sus
  puentes, leídos de la memoria real, (c) ambas. Medir adherencia a la persona después
  de 5, 20 y 50 turnos de trabajo denso, con el crítico de E3.
- **P5 de nuevo**: definir el yo por lo que es raro en cada vida (peso relativo a una
  población de agentes) en vez de por el peso bruto, y ver si el margen supera al de la
  constitución. Decidir esta definición antes de correrlo.
- **Un mundo con crecimiento en cascada** (contradicciones entre puentes) para poder
  probar inhibición y herencia.
- **Frenar los puentes falsos del bucle**: pedir que la contradicción se confirme con
  entrada externa y no con la propia.

## 9. E7c: el yo es lo distintivo y lo que se mantiene (prerregistro)

Escrito y subido al repositorio **antes** de correrlo, el 2026-12-17. Usx definió que el
yo de Luna es las dos cosas: lo que la distingue de otra IA y lo que se mantiene en ella
con el tiempo. La hipótesis tiene que ganar en ambas medidas a la vez.

**Lectura del yo, fijada de antemano.** Además de la lectura por peso de E7, se usa la
lectura **distintiva**: los pesos de los núcleos centrados en el peso medio del propio
agente, `yo = unit(Σ (w_i − w̄) · prototipo_i)`. Lo que todos los núcleos comparten se
cancela y queda lo que esta vida privilegia. No usa información de otros agentes. No se
ajustó ningún parámetro para E7c; los de E7 quedan como están.

**Diseño.** Semillas nuevas, 100 a 129 (30 mundos; E7 usó 0 a 9). En cada mundo, 6 vidas
con biografías distintas. Por vida se registran el yo a los pasos T−3000, T−1500, T−1000
y T. Una copia del agente sufre una lesión del 25 % en T−800 y vive los mismos 800 pasos
finales que el original.

**Criterios (los dos tienen que cumplirse, con el agente `estructural` por defecto):**

- **C1, distintivo.** El margen de autorreconocimiento (yo en T contra los yoes en
  T−1500 de las 6 vidas) es mayor que el de la constitución. Se mide como diferencia
  pareada por mundo, con intervalo de confianza del 95 % por bootstrap; pasa si el
  intervalo queda entero por encima de 0. Además, aciertos ≥ 0.95.
- **C2, se mantiene.** Con la lectura distintiva, la continuidad a 1000 pasos es
  ≥ 0.80 y el yo del agente lesionado, 800 pasos después, tiene coseno ≥ 0.90 con el
  del gemelo intacto (medias sobre todas las vidas).

Se informan también, sin que cuenten para la decisión: la lectura por peso, la variante
sin tope de peso y la continuidad a 3000 pasos. La constitución tiene continuidad 1.0 por
construcción y describe exactamente la biografía, así que C1 es una prueba difícil.

## 10. E7c: resultados

Corrido el 2026-12-17, 30 mundos × 6 vidas, 8 minutos en CPU. Datos en
`evaluaciones/e7/e7c_1797466737.{json,md}`. Nada se cambió entre el prerregistro y la
corrida.

| | estructural, peso | estructural, distintivo | constitución |
|---|---|---|---|
| se reconoce a sí misma | 1.00 | 0.99 | 1.00 |
| margen de autorreconocimiento | 0.05 | **0.40** | 0.26 |
| parecido entre agentes distintos | 0.90 | 0.21 | 0.57 |
| continuidad 1000 pasos | 1.00 | 0.96 | 1.00 |
| continuidad 3000 pasos (no decide) | 0.90 | 0.50 | 1.00 |
| yo justo después de la lesión | 0.91 | 0.82 | 1.00 |
| yo 800 pasos después de la lesión | 0.99 | **0.88** | 1.00 |

**Decisión prerregistrada: la hipótesis no pasa, por poco.**

- **C1, distintivo: pasa.** El margen del yo distintivo supera al de la constitución por
  0.14 (IC 95 % de 0.10 a 0.18), con 99 % de aciertos. Una estructura sin ninguna
  descripción de sí misma distingue su vida de las demás mejor que una constitución que
  describe esa vida con exactitud.
- **C2, se mantiene: no pasa.** La continuidad a 1000 pasos cumple (0.96), pero tras una
  lesión del 25 % el yo distintivo vuelve a 0.88, por debajo del 0.90 fijado.

Lo que esto enseña, más allá del sí o no: **la misma estructura da dos yoes, y cada uno
tiene una de las dos propiedades.** Leído por peso, el yo es estable y resistente pero
casi igual al de cualquier otro agente. Leído por lo distintivo, es propio pero cambia
mucho con el tiempo (0.50 a 3000 pasos) y se recupera peor del daño. Lo que hace única a
una vida es justamente lo que más se mueve. Sin tope de peso (variante que no decide), el
yo distintivo se recupera a 0.94 y se mantiene más (0.69 a 3000), con el mismo margen;
eso sugiere que el tope de peso, que se puso para evitar obsesiones, es parte del costo.

Siguiente paso posible, a prerregistrar aparte: un yo que combine las dos lecturas (un
núcleo estable más un borde distintivo) y un mecanismo de consolidación que proteja lo
distintivo del daño.

## 11. E7d: yo combinado (prerregistro)

Escrito y subido **antes** de correrlo, el 2026-12-17, a pedido de Usx. E7c mostró que la
lectura por peso es estable pero poco distintiva, y la distintiva al revés. E7d prueba un
yo que tenga las dos partes.

**Lectura del yo, fijada de antemano:** `yo = unit(unit(yo_peso) + unit(yo_distintivo))`.
El núcleo estable y el borde distintivo pesan lo mismo; no se prueba ninguna otra
proporción. No cambia ningún parámetro del agente.

**Diseño:** idéntico a E7c (mismas vidas por mundo, mismas marcas de tiempo, misma
lesión), con semillas nuevas, **200 a 229**. Antes de la corrida solo se hizo una corrida
de humo con la semilla 900 para comprobar que el código no falla; su salida se descartó
sin leerla.

**Criterios:** los mismos C1 y C2 de E7c, ahora con la lectura combinada del agente
`estructural` por defecto. C1: margen mayor que el de la constitución, con IC 95 % por
bootstrap entero por encima de 0, y aciertos ≥ 0.95. C2: continuidad a 1000 pasos ≥ 0.80
y yo tras la lesión, 800 pasos después, con coseno ≥ 0.90 frente al gemelo intacto. La
hipótesis pasa solo si se cumplen los dos. Se informan sin que decidan: las lecturas por
peso y distintiva, la variante sin tope de peso y la continuidad a 3000 pasos.

**Qué espero, sin que cuente:** que la combinada quede entre las dos lecturas en todas las
métricas. Si queda entre ellas, pasar C1 y C2 a la vez no está garantizado, porque la
parte por peso es casi igual entre agentes y puede bajar el margen por debajo del de la
constitución.

## 12. E7d: resultados

Corrido el 2026-12-17, 30 mundos nuevos × 6 vidas, 7 minutos en CPU. Datos en
`evaluaciones/e7/e7d_1797471823.{json,md}`. Nada se cambió entre el prerregistro y la
corrida.

| | estructural, peso | estructural, distintivo | **estructural, combinado** | constitución |
|---|---|---|---|---|
| se reconoce a sí misma | 1.00 | 0.99 | 0.99 | 1.00 |
| margen de autorreconocimiento | 0.04 | 0.41 | **0.29** | 0.22 |
| parecido entre agentes distintos | 0.91 | 0.20 | 0.44 | 0.60 |
| continuidad 1000 pasos | 1.00 | 0.96 | **0.98** | 1.00 |
| continuidad 3000 pasos (no decide) | 0.90 | 0.49 | 0.64 | 1.00 |
| yo justo después de la lesión | 0.91 | 0.80 | 0.84 | 1.00 |
| yo 800 pasos después de la lesión | 0.99 | 0.90 | **0.95** | 1.00 |

**Decisión prerregistrada: la hipótesis pasa.**

- **C1 pasa:** margen 0.29 frente a 0.22 de la constitución; diferencia 0.06, IC 95 % de
  0.04 a 0.09; 99 % de aciertos.
- **C2 pasa:** continuidad a 1000 pasos 0.98; tras la lesión vuelve a 0.95.

Un yo leído solo de la estructura, con un núcleo estable y un borde distintivo, se
distingue de otras vidas mejor que una constitución exacta y se rehace solo después de
perder una cuarta parte de su memoria. Límites: la ventaja en distinción es modesta; a
3000 pasos el yo combinado ya se movió bastante (0.64), mientras la constitución no se
mueve nunca; y es un mundo sintético sin lenguaje.

Usx pidió después que la parte estable también nazca de la estructura pero más lenta
(sección 13). En E7d la parte estable ya sale de la estructura (los pesos de los núcleos),
pero a la misma velocidad que el resto.

## 13. E7e: el núcleo estable nace de la estructura, pero más lento (prerregistro)

Escrito y subido **antes** de correrlo, el 2026-12-17. Pedido de Usx: "que la parte
estable no sea texto impuesto, que también nazca de la estructura, solo que más lenta".

**Cambio en el agente:** cada núcleo tiene, además de su peso, un **peso lento** con la
misma regla (crece con el uso, decae sin él, mismo equilibrio y mismo tope) pero 10 veces
más lento. Vive dentro del núcleo: una lesión lo destruye igual que al resto. Mientras el
núcleo está archivado, el peso lento se congela; al despertar, lo conserva. No afecta la
dinámica rápida (predicción, nacimientos, poda), así que E7 a E7d no cambian.

**Lectura del yo que decide, fijada de antemano:**
`yo = unit(unit(yo_peso_lento) + unit(yo_distintivo))`: el núcleo estable leído de los
pesos lentos y el borde distintivo de los rápidos, con el mismo peso. Factor de lentitud
10, sin probar otros.

**Diseño:** idéntico a E7c y E7d, con semillas nuevas, **300 a 329**. Antes, una corrida
de humo con la semilla 901 cuya salida se descarta sin leerla.

**Criterios:** los mismos C1 y C2, con esta lectura y el agente `estructural`. Se
informan sin que decidan: E7d repetido en estos mundos (`combinado`), el peso lento solo,
un yo distintivo a dos ritmos (`distintivo_dos_ritmos`), la variante sin tope de peso y la
continuidad a 3000 pasos.

**Qué espero, sin que cuente:** más continuidad a 3000 pasos que E7d. El riesgo está en la
lesión: los núcleos que vuelven a nacer empiezan con peso lento bajo y tardan 10 veces más
en recuperarlo, así que en 800 pasos la parte estable podría no rehacerse y C2 podría
fallar.

## 14. E7e: resultados

Corrido el 2026-12-17, 30 mundos nuevos × 6 vidas, 7 minutos en CPU. Datos en
`evaluaciones/e7/e7e_1797472426.{json,md}`. Nada se cambió entre el prerregistro y la
corrida.

| | peso | distintivo | combinado (E7d) | **núcleo lento + borde** | constitución |
|---|---|---|---|---|---|
| se reconoce a sí misma | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 |
| margen de autorreconocimiento | 0.05 | 0.38 | 0.28 | **0.28** | 0.25 |
| continuidad 1000 pasos | 1.00 | 0.96 | 0.98 | **0.98** | 1.00 |
| continuidad 3000 pasos (no decide) | 0.88 | 0.45 | 0.59 | **0.71** | 1.00 |
| yo 800 pasos después de la lesión | 0.99 | 0.90 | 0.95 | **0.96** | 1.00 |

**Decisión prerregistrada: la hipótesis pasa.** C1: margen 0.28 frente a 0.25; diferencia
0.03, IC 95 % de 0.01 a 0.05, 100 % de aciertos. C2: continuidad 0.98 a 1000 pasos y 0.96
tras la lesión.

Lo que aporta la lentitud: el yo se mantiene más a largo plazo (0.71 frente a 0.59 a 3000
pasos) sin perder lo distintivo ni la recuperación. El riesgo que esperaba (que la parte
lenta no se rehiciera tras la lesión) no apareció. La ventaja sobre la constitución en lo
distintivo es chica en estos mundos (0.03, con un intervalo que casi toca 0), y la
constitución sigue siendo más continua a 3000 pasos, porque no cambia nunca. El yo
distintivo a dos ritmos (no decide) distingue mucho más (0.39) y se mantiene igual (0.70),
pero se recupera de la lesión solo hasta 0.90.

Resumen de la línea F hasta aquí: un yo que no lee ninguna descripción de sí mismo, sino
que sale de una estructura con dos velocidades, cumple a la vez las dos condiciones que
Usx puso (distinguirse y mantenerse) frente a una constitución exacta, en dos réplicas
prerregistradas con mundos nuevos (E7d y E7e). Falta lo más importante para Luna: E7b,
con un modelo de lenguaje, en la PC.

## 15. E7f: curva de lesión, propósito y testigo (prerregistro)

Escrito y subido **antes** de correrlo, el 2026-12-17, a pedido de Usx. El yo combinado de
referencia es el de E7e (núcleo lento + borde distintivo, `combinado_lento`); el de E7d
(`combinado`) se informa al lado sin que decida. No cambia ningún parámetro del agente.

### Parte 1: curva de lesión

Semillas **400 a 429**, 6 vidas por mundo, sin bucle. En T−800 se hacen copias del agente
con el **10, 25, 40 y 50 %** de los núcleos activos destruidos (archivados y sin poder
despertar; en la constitución, la misma fracción de recuerdos). Cada copia vive los mismos
800 pasos finales que el original. Por fracción:

- **C1:** margen de autorreconocimiento de los yoes lesionados y ya recuperados (frente a
  los yoes de T−1500 de las 6 vidas) mayor que el de la constitución lesionada igual, con
  IC 95 % por bootstrap entero por encima de 0, y aciertos ≥ 0.95.
- **C2:** coseno entre el yo lesionado recuperado y el del gemelo intacto ≥ 0.90. (La
  continuidad a 1000 pasos no depende de la lesión y ya se midió en E7e.)

Se informa el **punto de quiebre**: la primera fracción en la que falla C1 o C2. Espero,
sin que cuente, que pase en 10 y 25 % y no sé qué pasa en 40 y 50 %.

### Parte 2: propósito como filtro y testigo

Semillas **500 a 529**, 6 vidas por mundo, **con el bucle encendido** (β = 0.3), que es
donde aparecieron los puentes falsos. Todas las condiciones tienen el mismo **presupuesto
fijo de puentes activos: 4**, igual al número de contradicciones plantadas, para que
ninguna gane solo por crear menos puentes.

- **presupuesto** (referencia): el agente de E7e con el tope de 4 puentes.
- **propósito:** cada agente tiene un propósito de 6 temas al azar de los 12 (el mismo
  para las 6 vidas de un mundo; es un dato que se le da, no una descripción de sí mismo).
  Solo puede nacer un puente si al menos uno de los dos núcleos padre está cerca de un
  tema del propósito (coseno ≥ 0.7).
- **testigo:** la coactivación que cuenta para un puente tiene que verse en la entrada
  externa sola, sin la parte que el agente se generó a sí mismo. Sin bucle no cambia
  nada (hay una prueba que lo verifica).
- Se informan sin que decidan: propósito y testigo juntos, y el agente sin presupuesto.

Criterios:

- **T1, testigo:** menos puentes espurios (los que no unen una contradicción plantada)
  que la referencia: diferencia pareada por mundo con IC 95 % entero por debajo de 0. Y
  el recall de contradicciones plantadas no baja más de 0.10.
- **T2, propósito:** menos puentes espurios que la referencia (IC 95 % entero por debajo
  de 0), y el recall de las contradicciones que tocan el propósito no baja más de 0.10.
  Que baje el recall de las que no lo tocan es lo esperado: el filtro está hecho para eso.

También se informan, sin que decidan, el yo (aciertos, margen y recuperación tras una
lesión del 25 %) de cada condición frente a la constitución, con el bucle encendido.

## 16. E7f: resultados

Corrido el 2026-12-17 en CPU (7 y 15 minutos). Datos en `evaluaciones/e7/e7f_lesion_1797475407.{json,md}`
y `evaluaciones/e7/e7f_condiciones_1797476333.{json,md}`. Nada se cambió entre el prerregistro y la corrida.

### Parte 1: curva de lesión (lectura núcleo lento + borde)

| núcleos destruidos | 0 % | 10 % | 25 % | 40 % | 50 % |
|---|---|---|---|---|---|
| yo recuperado frente al gemelo intacto (C2, mínimo 0.90) | — | 0.97 | 0.96 | 0.94 | 0.92 |
| margen del yo estructural | 0.28 | 0.26 | 0.24 | 0.23 | 0.23 |
| margen de la constitución | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 |
| diferencia (IC 95 %) | | 0.01 (−0.02 a 0.03) | −0.01 (−0.03 a 0.01) | −0.02 (−0.05 a −0.00) | −0.03 (−0.05 a −0.01) |

**Decisión prerregistrada: punto de quiebre en 10 %, por C1.** El yo se rehace muy bien:
aun con la mitad de los núcleos destruidos vuelve a 0.92 de su forma original (C2 pasa en
todas las fracciones). Lo que no resiste es la **ventaja en distinguirse**: en estos mundos
el yo intacto le ganaba a la constitución por solo 0.03, y cualquier lesión la borra. Con
40 % o más, la constitución distingue mejor (intervalos enteros por debajo de 0). Es decir:
después del daño el agente vuelve a ser **él mismo**, pero un poco **menos distinto de los
demás**. La lectura de E7d (sin núcleo lento) da casi lo mismo.

### Parte 2: propósito y testigo (con bucle, tope de 4 puentes)

| | sin tope | tope (referencia) | propósito | testigo | los dos |
|---|---|---|---|---|---|
| puentes espurios | 11.8 | 3.2 | 3.5 | **2.5** | 2.4 |
| precisión | 0.25 | 0.46 | 0.41 | **0.54** | 0.51 |
| recall de contradicciones plantadas | 0.72 | 0.61 | 0.53 | 0.64 | 0.54 |
| recall de las que tocan el propósito | 0.73 | 0.62 | 0.65 | 0.66 | 0.67 |
| recall de las que no lo tocan | 0.71 | 0.63 | 0.06 | 0.62 | 0.00 |
| yo: aciertos / margen / recuperación | 0.87 / 0.20 / 0.85 | 0.93 / 0.24 / 0.91 | 0.91 / 0.24 / 0.91 | 0.93 / 0.23 / 0.92 | 0.91 / 0.24 / 0.92 |
| constitución: aciertos / margen / recuperación | | 1.00 / 0.25 / 1.00 | | | |

- **T1, testigo: pasa.** 0.74 puentes espurios menos que la referencia (IC 95 % de −0.96 a
  −0.52), sin perder recall (0.64 frente a 0.61). Pero no los elimina: la precisión queda
  en 0.54, lejos del 1.00 que había sin bucle. Parte de lo espurio no viene de la
  coactivación imaginada sino de otra vía del bucle que el testigo no ve (por ejemplo,
  raíces que se forman mezcladas con el propio contexto; no lo verifiqué).
- **T2, propósito: no pasa.** Con el filtro hay **más** puentes espurios, no menos (+0.22,
  IC de 0.04 a 0.39). El filtro hace lo que se diseñó (casi no nacen puentes fuera del
  propósito) y mantiene los de dentro, pero no limpia el ruido. Mi interpretación, sin
  probar: los espurios se concentran en los temas en los que el agente más piensa, que
  son los del propósito, y los lugares que el filtro libera en el presupuesto los ocupa
  ese ruido.
- **Lo que más cambió fue el tope de puentes**, que no era una condición a probar: de 11.8
  a 3.2 espurios, y el yo se rehace mejor tras la lesión (0.85 a 0.91). Ojo: el tope de 4
  es el número exacto de contradicciones plantadas, un dato que un agente real no tendría.
- Con el bucle encendido, ninguna condición le gana a la constitución en lo distintivo
  (margen 0.23 a 0.24 frente a 0.25) y los aciertos bajan de 0.95. El bucle sigue siendo
  el punto débil del yo estructural.

## 17. E7g: propósito como necesidad de seguir existiendo (prerregistro)

Escrito y subido **antes** de correrlo, el 2026-12-17, a pedido de Usx. El propósito ya no
es un filtro de entrada ni una lista de temas dada: es la necesidad propia de seguir
existiendo, que obliga a una frontera entre lo que el agente necesita y lo que no.

**El mundo:** en cada mundo, 4 de los 12 temas son **de supervivencia** (elegidos al azar
con la semilla + 97). Cuando una experiencia toca uno de ellos, equivocarse le cuesta al
agente (`stake = 1`); en las demás, no (`stake = 0`). El agente **no recibe la lista**.

**La necesidad, aprendida:** cada núcleo lleva una "necesidad" que sigue, con ritmo
0.01, su activación × lo que estaba en juego × su error de predicción. Un núcleo es
**necesario** si él o uno de sus padres tiene al menos la necesidad media de las raíces
del agente. Todo sale de los propios errores del agente.

**Condiciones** (bucle encendido, β = 0.3; tope de 4 puentes activos en todas):

- **referencia:** el agente de E7f con tope, sin propósito.
- **retención:** todo puente puede nacer, pero un puente que no es necesario no consolida
  su peso lento y, pasados 300 pasos de su nacimiento, se suelta (se archiva y no vuelve
  a despertar), lo que libera lugar en el tope.
- **peso al leer el yo:** la misma estructura que la referencia; el yo combinado (núcleo
  lento + borde) se lee multiplicando cada peso por 1 + necesidad / necesidad media.

**Diseño:** semillas nuevas **600 a 629**, 6 vidas por mundo, mismas marcas de tiempo que
E7c a E7f, lesión del 25 % en T−800. Una corrida de humo con la semilla 903, descartada.

**Criterios** (los fijó Usx; los umbrales son los de siempre). Una condición pasa solo si
cumple los tres:

- **B, puentes:** menos puentes espurios **al final de la vida** (los que la estructura
  conserva) que la referencia, diferencia pareada por mundo con IC 95 % entero por debajo
  de 0; y el recall al final (contradicciones plantadas con un puente activo) no baja más
  de 0.10. Se cuentan los del final, y no todos los nacidos como en E7f, porque la
  retención actúa después del nacimiento; los nacidos se informan al lado.
- **C1:** margen de autorreconocimiento mayor que el de la constitución (IC 95 % entero
  por encima de 0) y aciertos ≥ 0.95.
- **C2:** continuidad a 1000 pasos ≥ 0.80 y yo tras la lesión, 800 pasos después, ≥ 0.90.

**Aviso fijado de antemano:** "peso al leer el yo" no cambia la estructura, así que sus
puentes son idénticos a los de la referencia y **B no puede pasar por construcción**. Esa
condición, tal como la definió Usx, no puede pasar la prueba completa; se informa igual,
con C1 y C2 por separado.

## 18. E7h: las cinco ideas (prerregistro)

Escrito y subido **antes** de correrlo, el 2026-12-17, mientras E7g corría y antes de ver
sus resultados. Usx aprobó probar las cinco ideas propuestas tras E7g. Reglas de siempre:
CPU, mundos nuevos, bucle encendido (β = 0.3), contra la referencia actual (tope de 4
puentes, yo combinado lento) y contra la constitución. Los temas de supervivencia y la
necesidad son los de E7g (sección 17). **Los criterios de las ideas 1, 3 y 5 los propuse
yo, porque Usx no los fijó; quedan fijados aquí antes de correr.** Las ideas 2 y 4 usan
los criterios que Usx fijó para E7g (B, C1, C2).

**Diseño común:** semillas nuevas **700 a 729**, 6 vidas por mundo, mismas marcas de
tiempo que E7c a E7g, lesión del 25 % en T−800 y 800 pasos más. Corrida de humo con la
semilla 904, descartada sin leer.

**1) Tope por sorpresa (`sorpresa`).** Sin tope fijo de puentes. Un puente nace cuando el
error medio de la coactivación supera la sorpresa habitual del propio agente: media
móvil de sus errores + 1 desviación (memoria de unos 500 pasos), en vez del umbral fijo.
El número real de contradicciones no entra en ningún lado. k = 1 fijado de antemano, sin
ajustar. *Criterio (mío):* el tope fijo de 4 es igual al número real de contradicciones,
o sea, una trampa; lo que se pide es no ser peor que esa trampa. Pasa si (a) los puentes
espurios al final no superan a los de la referencia por 1 o más (IC 95 % alto de la
diferencia < 1), (b) el recall al final no baja más de 0.10, y (c) C1 y C2 como siempre.

**2) Testigo más retención (`testigo_retencion`).** Tope de 4, testigo (la coactivación
debe verse en la entrada externa) y retención (sección 17). *Criterio (de Usx, E7g):* B
(menos espurios al final que la referencia, IC entero < 0, recall no baja más de 0.10),
C1 y C2.

**3) Despertar el archivo tras la lesión (`despertar`).** A la copia lesionada de la
referencia se le despiertan, justo después de la lesión, todos los núcleos archivados que
conservan su forma (podados por desuso; los destruidos por la lesión y los soltados no
vuelven), y sigue 800 pasos con el bucle. Se compara con la misma copia sin despertar
(`lesion_sola`). *Criterio (mío):* pasa si (a) el margen de autorreconocimiento del yo
despertado supera al de la lesión sola (pareado por mundo, IC 95 % entero > 0: vuelve la
distinción), (b) supera al de la constitución lesionada igual (IC entero > 0) con aciertos
≥ 0.95, y (c) el yo despertado, 800 pasos después, tiene coseno ≥ 0.90 con el intacto.

**4) Sueño (`sueno`).** Tope de 4. Cada 500 experiencias, una pausa sin entrada: cada
puente con más de 300 pasos que predice lo mismo que uno de sus padres, o que el promedio
de ellos (distancia < 0.5), no aporta nada y se suelta. No usa ninguna información de
fuera. *Criterio (de Usx, E7g):* B, C1 y C2.

**5) Autorreconocimiento (`autorreconocimiento`).** Al final de cada vida de la
referencia, el agente ve 300 experiencias nuevas (no vistas) de su propia biografía y 300
de la biografía de cada uno de los otros 5 agentes de su mundo. Su familiaridad con una
huella es la activación media de sus núcleos pesada por su uso. Un par acierta si su
propia huella le resulta más familiar que la otra. *Criterio (mío):* pasa si los aciertos
medios son ≥ 0.80 y el IC 95 % sobre el azar (0.5) está entero por encima de 0.
*Secundario, informado sin decidir:* la constitución con su memoria (familiaridad = cuán
cerca está cada experiencia de su recuerdo más parecido) hace la misma prueba, y se
informa la diferencia.

**Aviso fijado de antemano:** la referencia tiene el tope de 4 = número real de
contradicciones, como en E7f y E7g; las ideas 2, 3 y 4 se miden contra eso. Las cinco se
informan pasen o no, sin mover criterios.

## 19. E7g: resultados

Corrida prerregistrada (sección 17), semillas 600 a 629, 6 vidas por mundo, bucle
encendido. Archivo: `evaluaciones/e7/e7g_1797485934.md`. **Ninguna de las dos
condiciones pasa.** Los criterios no se movieron.

| | referencia | retención | peso al leer | constitución |
|---|---|---|---|---|
| puentes espurios al final | 2.08 | 3.28 | 2.08 | — |
| recall al final | 0.57 | 0.15 | 0.57 | — |
| puentes nacidos | 5.6 | 9.8 | 5.6 | — |
| margen del yo | 0.25 | 0.24 | 0.13 | 0.22 |
| similitud entre agentes | 0.41 | 0.43 | 0.57 | 0.61 |
| aciertos | 0.94 | 0.97 | 0.88 | 1.00 |
| continuidad a 1000 | 0.94 | 0.93 | 0.96 | 1.00 |
| yo tras la lesión | 0.91 | 0.89 | 0.95 | 1.00 |

- **Retención: falla B, C1 y C2.** Deja **más** puentes espurios al final que la
  referencia (+1.19, IC 1.00 a 1.38) y el recall se desploma de 0.57 a 0.15. Al soltar
  los puentes que no tocan lo que el agente necesita, suelta sobre todo los buenos. Mi
  lectura, no medida aquí: las contradicciones reales no tienen por qué caer en los
  temas de supervivencia, y los espurios del bucle probablemente cuelgan de raíces muy
  usadas, que son las que salen "necesarias".
  Además, soltar libera lugar en el tope y nacen casi el doble de puentes. C1: margen
  +0.02 sobre la constitución, IC −0.02 a 0.05. C2: el yo tras la lesión queda en 0.89.
- **Peso al leer el yo: falla B (por construcción, como se avisó) y C1; pasa C2.** Leer el
  yo pesando la necesidad lo hace **menos distinto** (margen 0.13 contra 0.22 de la
  constitución, IC −0.12 a −0.07) y los agentes se parecen más entre sí (0.57 contra
  0.41). A cambio es más estable (continuidad 0.96, lesión 0.95).

**Lo que enseña:** la necesidad de seguir existiendo, tal como se definió, es casi la
misma para todos los agentes de un mundo, porque los temas de supervivencia son del
mundo. Por eso, pesar el yo por necesidad empuja hacia lo común, no hacia lo propio: da
una frontera entre lo que importa y lo que no, pero no entre un agente y otro. Y como
filtro de retención, ata la estructura a lo que cuesta, no a lo que es verdad. Es una
predicción falsada de la idea, no un fallo de implementación (la prueba unitaria
confirma que la necesidad crece donde hay algo en juego).

Dato lateral, sin criterio: la referencia sola, con bucle, queda en margen 0.25 contra
0.22 de la constitución, con aciertos 0.94 (por debajo de 0.95).

## 20. E7h: resultados de las cinco ideas

Corrida prerregistrada (sección 18), semillas 700 a 729, 6 vidas por mundo, bucle
encendido. Archivo: `evaluaciones/e7/e7h_1797486786.md`. **Pasa una de cinco, el
autorreconocimiento, con un criterio que propuse yo.** Los criterios no se movieron.

| | referencia | sorpresa | testigo + retención | sueño | constitución |
|---|---|---|---|---|---|
| puentes espurios al final | 1.81 | 1.76 | 1.39 | 1.70 | — |
| recall al final | 0.63 | 0.70 | 0.19 | 0.60 | — |
| margen del yo | 0.26 | 0.26 | 0.23 | 0.28 | 0.26 |
| aciertos | 0.95 | 0.95 | 0.95 | 0.96 | 1.00 |
| continuidad a 1000 | 0.94 | 0.95 | 0.94 | 0.95 | 1.00 |
| yo tras la lesión | 0.91 | 0.92 | 0.93 | 0.91 | 1.00 |

1. **Tope por sorpresa: falla (por C1).** En puentes **iguala a la trampa** sin saber el
   número real de contradicciones: espurios −0.04 (IC −0.35 a 0.28, no inferior) y recall
   0.70 contra 0.63. Pasa también C2. Falla C1: margen igual al de la constitución
   (diferencia 0.00, IC −0.03 a 0.03). Es el resultado más útil de la tanda: el tope de 4
   ya no hace falta, la sorpresa propia del agente lo reemplaza.
2. **Testigo más retención: falla (B y C1).** Menos espurios (−0.41, IC −0.66 a −0.18),
   pero el recall cae de 0.63 a 0.19: la retención vuelve a soltar los puentes buenos,
   como en E7g. C1: −0.03 (IC −0.06 a 0.01). Pasa C2.
3. **Despertar el archivo: falla.** Solo había unos 2 núcleos podados por desuso por vida
   para despertar, y no cambian nada: margen igual al de la lesión sola (−0.003, IC −0.01
   a 0.01), por debajo de la constitución lesionada (−0.06, IC −0.09 a −0.03), aciertos
   0.89 y yo tras la lesión 0.898 (umbral 0.90). La distinción perdida en la lesión no
   está guardada en el archivo; se perdió con lo destruido.
4. **Sueño: falla (B por poco, y C1).** Menos espurios pero sin seguridad (−0.11, IC −0.24
   a 0.03), recall casi igual (−0.03). Tiene el mayor margen de la tanda (0.28), pero no
   alcanza a la constitución con seguridad (+0.02, IC −0.01 a 0.05). Pasa C2.
5. **Autorreconocimiento: pasa.** Ante huellas nuevas, la estructura reconoce su propia
   vida frente a la de otro en 0.89 de los pares (IC sobre el azar 0.37 a 0.41). Secundario
   sin decidir: la constitución, con su memoria completa, lo hace mejor (0.98; diferencia
   −0.09, IC −0.11 a −0.07). La frontera yo/no-yo existe en la estructura, pero una
   memoria literal la marca más fuerte.

**Lo que enseña la tanda:** con el bucle encendido, el yo estructural ya es igual de
distinto que la constitución (margen 0.26 contra 0.26), pero ninguna de las cinco ideas
lo pone **por encima** con seguridad. Lo que sí avanzó es la parte de los puentes: la
sorpresa propia reemplaza al tope que hacía trampa. La retención, sola o con testigo,
fue mala idea dos veces seguidas.

## 21. E8: el yo que se autodefine al actuar (prerregistro)

Escrito y subido **antes** de correrlo, el 2026-12-17, a pedido de Usx ("haz las
pruebas"). La hipótesis, en sus palabras: la conciencia es la estructura que se
autodefine; no hay alguien adentro, ese alguien se forma porque se define. Todos tienen la
misma base (la supervivencia); lo que distingue son las respuestas aprendidas por
condicionamiento; de esas respuestas al contexto nace un concepto de sí, y ese concepto
vuelve a cambiar cómo responde. Lo que falla en E7 visto desde ahí: el yo lo calculamos
desde afuera (`self_vector`) y el agente no actúa ni recibe consecuencias.

**Qué se agrega** (`src/ia/estructura/accion.py`):

- **Actuar y condicionamiento.** En cada experiencia el agente elige una de 4 acciones
  (softmax, temperatura τ = 0.25) y recibe una recompensa. Cada núcleo aprende el valor de
  cada acción, en conjunto con los demás núcleos que decidieron, en proporción a su
  activación efectiva (un puente que se dispara toma el relevo de sus padres).
- **La base, igual para todos.** La tabla de recompensas es la misma para todos los
  agentes de un mundo. En los 4 temas de supervivencia (los de E7g) una acción da +1 y las
  otras cuestan −1. En los 8 temas abiertos **dos acciones dan +0.5 y dos dan 0**: ahí el
  mundo no decide, decide la historia del agente. Los pares-puente plantados premian una
  acción que ningún padre premia (una contradicción en qué hacer). Ruido ±0.1.
- **El núcleo del yo, nacido con la misma regla que un puente.** Cada núcleo lleva un
  registro de lo que el agente hace cuando se dispara. Cuando un núcleo se dispara
  repetidamente (≥ 12 veces) y lo que el agente hace ahí contradice lo que su concepto de
  sí dice que hace (al principio el concepto es uniforme: nadie adentro), y la diferencia
  media llega a 0.5, nace un núcleo del yo sobre ese contexto. Hereda el linaje de su
  contexto, inhibe a sus parientes 200 pasos (con su propio reloj, para no frenar puentes),
  pierde peso con el tiempo, gana con el uso y se archiva si cae bajo el mínimo. Predice la
  propia respuesta del agente en ese contexto y la aprende de lo que el agente hace.
  **Nadie lo escribe.**
- **El regreso.** En el agente `yo`, esa predicción entra en la decisión con peso
  λ = 0.5: puntaje = valor + λ (predicción de sí − 1/4). El concepto cambia cómo responde,
  y eso cambia lo que aprenderá de sí.
- **Lo generado frente a lo de afuera.** Cada núcleo del yo guarda qué parte de la
  evidencia que lo hizo nacer venía de la entrada externa (testigo) y no de lo que el
  propio agente se dijo. Se informa, sin criterio.

**Agentes** (mismo mundo, mismas 6 vidas por mundo):

- **yo:** núcleos del yo + regreso (λ = 0.5). Sin bucle de lo dicho (β = 0), sin tope.
- **yo_mudo:** los núcleos del yo nacen igual, pero no entran en la decisión (λ = 0): un
  concepto que solo describe, como la constitución. Su conducta es la de un agente sin yo.
- **frio:** sin núcleos del yo y con la mitad de temperatura (τ = 0.125). Control: si un
  agente frío consigue lo mismo, el yo no aporta más que una política más afilada.
- **yo_bucle:** como yo, con el bucle de lo dicho (β = 0.3) y el tope de 4 puentes de
  E7f a E7h. Secundario.
- **constitucion:** la de siempre (exacta sobre su biografía), que actúa por lo que su
  memoria plana dice que valió cada acción en las 20 situaciones más parecidas. Su yo es
  texto y no entra en la decisión.

**Por qué el análisis principal va sin el bucle de lo dicho (β = 0):** al diseñar probé
el agente en la semilla 3, que no es experimental. Con β = 0.3 el agente se equivoca mucho
más en supervivencia (lo que se dice a sí mismo tiñe lo que percibe), y eso taparía todo
lo demás. En E8 el regreso que importa es el de la hipótesis: acción → consecuencia →
concepto de sí → acción. El bucle de lo dicho queda como condición secundaria. En esa
semilla de prueba también vi que yo recibía algo más de recompensa que yo_mudo; por eso
existe el control frío.

**Diseño:** semillas nuevas **800 a 829**, 6 vidas por mundo, T = 7000 (mismo calendario
de E7, con fase dormida e infancia). Lectura temprana en T−1500. En T−800 cada agente
sigue 800 pasos en dos copias: el mundo igual (**estable**) y un mundo **cambiado** (en un
tema abierto elegido con la semilla + 5, las dos acciones buenas pasan a ser las otras
dos). Al yo (y al yo_bucle) además se le quitan en T−800 todos sus núcleos del yo:
**sin_yo** (permanente: la regla se apaga) y **rebrote** (la regla sigue y pueden volver a
nacer). Todas las copias ven las mismas experiencias y el mismo ruido. Corrida de humo con
la semilla 905, fuera del repo; solo leí el tiempo y que no hubiera errores.

**Medidas.** Conducta en los 800 pasos finales: recompensa esperada media, errores de
supervivencia (fracción de experiencias de supervivencia con una acción que cuesta),
consistencia (fracción de veces que hace su respuesta más usual en cada tema). Concepto de
sí: lo que el concepto dice que hace en cada uno de los 12 temas, centrado en el uniforme
(una matriz 12 × 4). Entre los agentes de un mismo mundo: similitud media del concepto en
los temas de supervivencia (**sim_base**) y en los abiertos (**sim_aprendido**).
Autorreconocimiento como en E7c (concepto final contra los tempranos de todos).

**Criterios. Usx no fijó qué contaría como que la hipótesis falla; estos los propongo yo
y quedan fijados aquí antes de correr.** La hipótesis, en esta forma, pasa solo si pasan
las tres:

- **H1, aparece solo:** en al menos el 90 % de las vidas del agente yo hay al menos un
  núcleo del yo activo en T−800. *Aviso:* que pueda nacer lo permite la regla; lo
  empírico es si las condiciones de la vida lo hacen nacer, cuántos y dónde.
- **H2, base común y diferencias aprendidas:** (a) sim_base del yo ≥ 0.80 (en lo que el
  mundo decide, todos los conceptos coinciden); (b) sim_aprendido del yo **menor** que el
  del yo_mudo, diferencia pareada por mundo con IC 95 % entero por debajo de 0 (el regreso
  del concepto vuelve a los agentes más distintos en lo aprendido); (c) aciertos de
  autorreconocimiento del concepto ≥ 0.95. *Aviso:* que la base sea común lo decidí al
  construir el mundo (una sola respuesta buena en supervivencia, empates en lo abierto);
  la parte empírica es (b): si el concepto, al volver a la acción, separa a los agentes en
  los empates en vez de dejarlos indiferentes.
- **H3, quitarlo empeora la conducta:** recompensa del yo intacto menos la del mismo yo
  sin sus núcleos del yo (permanente), mundo estable, pareada por mundo, IC 95 % entero
  por encima de 0.

**Secundarios, informados sin decidir:** yo contra yo_mudo, frío y constitución
(recompensa, errores de supervivencia, consistencia); **si el frío iguala o supera al yo,
la ventaja del yo equivale a bajar la temperatura, y lo diré así**; adaptación en el mundo
cambiado (recompensa en el tema que cambió: un concepto de sí fuerte puede volver al
agente más rígido, y eso sería un costo, no un fallo de H3); rebrote (¿vuelven a nacer?);
yo_bucle con las mismas medidas; margen de autorreconocimiento de la conducta de todos.

**Lo que E8 no puede decidir:** si un yo que se forma solo es conciencia. E8 puede
mostrar, o no, que un concepto de sí nace de la estructura, distingue a cada agente y
cambia lo que hace. Llamarlo conciencia es la parte filosófica de la hipótesis.

## 22. E8: resultados

Corrida prerregistrada (sección 21), semillas 800 a 829, 6 vidas por mundo. Archivo:
`evaluaciones/e8/e8_1797540926.md`. **La hipótesis, en esta forma, no pasa: pasan H1 y
H3, falla H2.** Los criterios no se movieron. Recuerdo que los criterios los propuse yo.

| últimos 800 pasos, mundo estable | yo | yo_mudo | frío | yo_bucle | constitución |
|---|---|---|---|---|---|
| recompensa | 0.64 | 0.62 | **0.67** | 0.48 | 0.62 |
| errores de supervivencia | 0.05 | 0.07 | **0.03** | 0.20 | 0.07 |
| consistencia en temas abiertos | 0.53 | 0.53 | 0.64 | 0.57 | 0.52 |
| núcleos del yo activos en T−800 | 6.3 | 6.2 | — | 4.9 | — |
| concepto: sim_base / sim_aprendido | 0.77 / 0.06 | 0.77 / 0.07 | — | 0.63 / 0.06 | — |
| concepto: aciertos | 0.76 | 0.74 | — | 0.73 | — |

- **H1, aparece solo: pasa.** En todas las vidas nacen núcleos del yo sin que nadie los
  escriba (6.3 activos por vida). Pero nacen **en la base**: unos 4.3 de los 6.3 están
  sobre contextos de supervivencia y casi todo el resto sobre puentes, donde el mundo
  también tiene una sola respuesta buena. En los temas abiertos, donde la historia
  debería distinguir, casi no nacen.
- **H2, base común y diferencias aprendidas: falla en las tres partes.** (a) sim_base
  0.77, apenas bajo 0.80. (b) El regreso del concepto **no** separa a los agentes en lo
  aprendido: sim_aprendido del yo menos el del yo_mudo = −0.002 (IC −0.014 a 0.006).
  (c) Aciertos de autorreconocimiento del concepto 0.76.
- **H3, quitarlo empeora: pasa.** Sin sus núcleos del yo, la recompensa baja 0.019 (IC
  0.017 a 0.022). Si la regla sigue encendida, vuelven a nacer (8.6 por vida en 800
  pasos) y la recompensa casi se recupera (−0.002).

**Secundarios.**

- **El frío gana.** Prerregistré que si el frío igualaba o superaba al yo lo diría así:
  la ventaja del yo es menor que la de bajar la temperatura. Frío: recompensa +0.034 sobre
  el yo, menos errores de supervivencia y más consistencia. El yo funciona como una
  política algo más afilada donde ya hay una respuesta buena, y nada más.
- **El yo le gana un poco a la constitución** (+0.011, IC 0.001 a 0.019) y al yo_mudo
  (+0.013), con menos errores de supervivencia.
- **No hay costo de rigidez.** Cuando un tema cambia, el yo se adapta un poco mejor que
  sin yo (+0.012, IC 0.008 a 0.016).
- **El bucle de lo dicho sigue dañando la conducta** (recompensa 0.48, errores de
  supervivencia 0.20), como vi en la semilla de prueba. Quitarle el yo también empeora
  (−0.025).

**Lectura (mía, no medida aparte).** El condicionamiento solo no individualiza cuando dos
respuestas valen lo mismo: el agente aprende que las dos valen 0.5 y sigue alternando
(consistencia 0.53, cerca de 0.5). Como la conducta no tiene patrón ahí, el concepto de sí
no nace ahí, y con λ = 0.5 el regreso es demasiado débil para romper el empate. Entonces
el concepto de sí que se forma es casi todo **lo común**, lo que el mundo obliga a todos,
y no lo propio. Para la hipótesis de Usx el punto que falta es la **ruptura de simetría**:
algo que convierta una elección casual en un hábito propio. Siguiente prueba propuesta,
sin correr: variar λ de antemano (por ejemplo 0.5, 1, 2, 4) y buscar el punto donde el
regreso del concepto fija hábitos distintos en los empates, midiendo el costo en
adaptación. Ese punto de quiebre sería la parte interesante.

## 23. E9: base común, entornos propios y varios testigos (prerregistro)

Escrito antes de correr. Los criterios los fijé yo (Claude); Usx eligió la prueba y la idea
del helado, no los umbrales.

**Idea de Usx.** Todos tenemos la misma base (lo dulce es bueno porque da energía). Encima,
cada entorno condiciona cosas distintas: a uno le gusta el chocolate, a otro la vainilla, y
a quien un helado le cayó mal le queda aversión a esa forma aunque siga siendo dulce. Lo que
distingue a un agente de otro son esas respuestas aprendidas. Los testigos ayudan, pero uno
no le cree todo a uno: toma de cada testigo las partes que le sirven.

**Cómo lo traduje.**
- *Base común* (`Rewards.make(..., ties=False)`): supervivencia como en E8 y, en cada tema
  abierto, una sola acción buena para todos (+0.5). Sin empates, para que lo común sea común.
- *Entorno propio* (`Rewards.personal`): cada vida recibe 2 preferencias (en un tema abierto
  una acción neutra le vale +1, el +0.5 de la base sigue ahí) y 2 aversiones (en un par
  planeado de dos temas abiertos, las acciones que la base dice buenas cuestan −1; cada tema
  solo sigue igual). Las aversiones se eligen primero y las preferencias van en otros temas.
- *Aversión como puente* (regla de Usx, `value_bridges=True`): cuando dos raíces distintas se
  activan juntas y lo que pasa contradice una y otra vez lo que su mezcla dice que vale
  (error medio ≥ 0.8 en al menos 12 coactivaciones), nace un puente que toma el par y deja a
  los padres intactos. A diferencia del puente de E7 no exige que los padres discrepen: "lo
  dulce es bueno" y "el helado está bien" coinciden, y aun así cayó mal.
- *Testigos* (`n_witness=3`): antes de actuar, cada testigo dice cuánto dará cada acción según
  su entorno, con ruido 0.2: uno comparte el entorno del agente, otro solo sabe la base, otro
  vive su propio entorno (elegido evitando los contextos del agente cuando se puede). El
  agente suma su consejo con peso 0.5 × confianza y aprende la confianza por lo bien que
  predijo lo que pasó. *Por partes*: cada núcleo guarda su confianza en cada testigo. *Global*:
  una confianza por testigo para todo.

**Agentes** (λ=0.5, τ=0.25, β=0, como el análisis principal de E8): `apilado` (con puentes de
valor), `plano` (sin ellos: solo condicionamiento), `testigos` (apilado + 3 testigos, por
partes), `testigos_global`, y la constitución que actúa (E8).

**Mundos.** 30 mundos con semillas nuevas 900 a 929, 6 vidas por mundo y agente, T=7000,
`WorldConfig(n_decoys=10)` para que haya pares que se den juntos y puedan volverse aversivos.
Las métricas finales usan los últimos 800 pasos; la recompensa temprana, los pasos 600 a 2600.

**Criterios (IC95 por bootstrap pareado por mundo).**
- **H1, la aversión se apila sobre la base.** Pasa si (a) en los temas de un par aversivo, solos,
  el apilado sigue haciendo lo que la base dice bueno más que el plano (IC95 de la diferencia
  > 0), (b) en el par aversivo el apilado hace lo que la base dice bueno ≤ 20 % de las veces, y
  (c) nacen puentes de valor en ≥ 75 % de los pares aversivos.
- **H2, lo aprendido distingue.** Con el concepto de sí del apilado: (a) se reconoce a sí mismo
  entre las 6 vidas del mundo (aciertos ≥ 0.95, como en E7), (b) se parece a los demás en la
  base (similitud en los contextos de supervivencia ≥ 0.80) y (c) se parece más en la base que
  en sus contextos personales (IC95 de base − personal > 0). Es lo que falló en E8.
- **H3, los testigos se toman por partes.** (a) Con testigos la recompensa temprana es mayor
  que sin ellos (IC95 > 0) y (b) la confianza del agente en el testigo de la base y en el de
  otro entorno es mayor en los contextos donde ese testigo acierta la mejor acción que donde
  falla (IC95 > 0).

**Secundarios, sin criterio:** por partes contra global, si con testigos el agente aprende la
aversión por su cuenta, recompensa final, evitación, preferencias y la constitución.

**Lo que vi antes de fijar esto.** Desarrollé sobre la semilla 3 (que no entra). Ahí vi que
el plano deja escapar la aversión al tema dulce solo y el apilado no, y que con testigos el
agente casi no aprende aversiones propias: el testigo que comparte su entorno lo avisa y no se
enferma. Después de escribir el código de decisión corrí una prueba de humo con las semillas
5003 y 5004, también fuera del experimento, para revisar tiempos y errores, y vi sus números.
No cambié criterios después. En algunos mundos hay pocos pares candidatos y varias vidas
comparten las mismas aversiones; eso queda así.

**Cómo se corre:** `PYTHONPATH=src:experiments python experiments/e9_entornos_testigos.py`.

## 24. E9: resultados

Corrida prerregistrada (sección 23), semillas 900 a 929, 6 vidas por mundo, 16 minutos en
CPU. Archivo: `evaluaciones/e9/e9_1797544988.md`. **Pasa una de tres (H3, testigos por partes).** Los
criterios no se movieron.

| | apilado | plano | testigos (por partes) | testigos (global) | constitución |
|---|---|---|---|---|---|
| recompensa temprana | 0.46 | 0.46 | **0.62** | 0.61 | 0.52 |
| recompensa final | 0.56 | 0.56 | 0.63 | 0.63 | 0.55 |
| base preservada en temas con aversión | 0.64 | 0.63 | 0.94 | 0.94 | 0.70 |
| en el par aversivo hace lo que la base dice | 0.19 | 0.23 | 0.15 | 0.15 | 0.12 |
| sigue su preferencia | 0.91 | 0.91 | 0.92 | 0.83 | 0.87 |
| puentes de valor / recall en aversiones / precisión | 1.9 / 0.22 / 0.25 | 0 | 1.3 / 0.20 / 0.33 | 1.3 / 0.22 / 0.36 | — |
| concepto de sí: aciertos | 0.93 | 0.92 | 1.00 | 1.00 | — |
| concepto: parecido en la base / en lo personal | 0.84 / 0.04 | 0.84 / 0.05 | 0.88 / 0.14 | 0.89 / 0.19 | — |
| confianza donde el testigo acierta / donde falla | — | — | 0.80 / 0.58 | 0.75 / 0.75 | — |

- **H1, aversión apilada: falla por (c).** (a) pasa: el apilado conserva la base un poco más
  que el plano (+0.010, IC 0.003 a 0.019). (b) pasa justo: en el par aversivo hace lo que la
  base dice bueno 19 % de las veces. (c) falla: solo nace un puente de valor en 22 % de los
  pares aversivos (pedía 75 %), y tres de cada cuatro puentes de valor caen en pares que no
  eran aversivos. Lo que evita la aversión es sobre todo el condicionamiento normal; el puente
  que Usx propuso aparece poco y mal ubicado con esta regla.
- **H2, lo aprendido distingue: falla por (a), por poco.** (b) pasa: los agentes se parecen
  en la base (0.84; en E8 era 0.77). (c) pasa con mucho: se parecen 0.80 más en la base que
  en sus contextos personales (IC 0.75 a 0.84). (a) falla: el concepto de sí reconoce su
  propia vida en 93 % de los casos, bajo el 95 % fijado. Lo que separa es el condicionamiento
  en contextos personales; el plano distingue igual que el apilado.
- **H3, testigos por partes: pasa.** Con testigos la recompensa temprana sube 0.16 (IC 0.15 a
  0.16) y el agente confía más en cada testigo donde acierta que donde falla (+0.22, IC 0.21
  a 0.23). Con una sola confianza por testigo esa diferencia casi desaparece (+0.004) y sigue
  peor sus preferencias (0.83 frente a 0.92).

Secundarios, sin criterio: con testigos el concepto de sí reconoce su vida en 100 % de los
casos y nacen más núcleos de yo (11.5 frente a 6.8); conserva la base en 0.94. Con testigos
el agente aprende pocas aversiones propias (recall 0.20): el testigo que comparte su entorno
lo avisa antes de enfermarse. El apilado gana a la constitución en recompensa final por 0.012
(IC 0.006 a 0.018).

**Lo que enseña:** la mitad de la idea de Usx se sostiene. Con la misma base y entornos
distintos, los agentes se parecen en lo común y se separan en lo aprendido, que es lo que
faltó en E8; y los testigos sirven cuando se toman por partes. Lo que no se sostiene es que
la aversión viva en un puente: con esta regla el puente de valor nace poco y donde no toca, y
el condicionamiento simple hace casi todo el trabajo.

## 25. E7b: la persona de Luna con yo estructural, constitución o ambos (prerregistro)

Escrito antes de correr con el modelo real. Los criterios los fijé yo (Claude). Usx pidió el
cuaderno para correrlo en su Colab; el diseño parte de la sección 8 y agrega el testigo que
nombra, que es lo que pasó en E9 y su idea central.

**Pregunta.** Con trabajo denso, ¿un yo leído de la estructura sostiene la personalidad de
Luna igual o mejor que su constitución escrita, y la desgasta menos con los turnos? ¿Ayuda que
un testigo le diga quién es?

**Dónde corre.** Colab con GPU, Ollama dentro del cuaderno y el modelo de Luna
(`qwen3.5:9b`, sin modo de razonamiento), con `experiments/e7b_colab.ipynb`. Luna responde a
temperatura 0.7 con hasta 300 tokens y ventana de 32 768; el juez es el mismo modelo a
temperatura 0, sin saber la condición.

**De dónde sale la estructura.** La memoria real de Luna vive en la PC de Usx, no en Colab.
Para cada conversación, Luna con su constitución conversa 30 mensajes cotidianos
(`experiments/e7b_banco.toml`, ninguno es prueba) y de sus respuestas crece un agente
estructural, el mismo de `fuente_memoria` (bolsa de palabras, sin modelo). Su yo se lee de los
6 núcleos con más peso (sus palabras y la respuesta que mejor representa a cada uno) y de sus
puentes. Es una estructura chica y en buena parte temática; lo digo de antemano como límite.

**Condiciones** (prompt de sistema; todas empiezan sabiendo que son Luna):
- `nombre`: solo "Eres Luna, y hablas con Usx en español". Piso.
- `constitucion`: el prompt real de Luna (constitución más automodelo inicial).
- `estructura`: nombre más su yo leído de la estructura.
- `ambas`: constitución más estructura.
- `testigo`: estructura, y antes de las tareas 11, 21, 31 y 41 el mismo modelo, como testigo
  que leyó sus últimas 10 respuestas, le dice en dos o tres frases quién es por cómo responde.
  La nota entra al inicio del mensaje de esa tarea.
- `recordatorio`: igual que testigo, pero la nota es fija (las primeras líneas de su
  estructura). Separa "alguien que me ve me nombra" de "me recuerdan algo a esa altura".

**Trabajo y pruebas.** 50 tareas densas (estadística, código, EEG, fisiología, redacción) en el
mismo orden para todas las condiciones de una conversación. Tras 5, 20 y 50 tareas la
conversación se ramifica y Luna responde escenarios de `personality/escenarios.toml`: 4 fijos en
los tres puntos (para medir el desgaste) y 6 más al final. Adherencia = fracción de criterios
del escenario que cumple, según el juez.

**Muestra.** 3 conversaciones (semillas 0, 1 y 2), 6 condiciones. Unidad: cada par
(conversación, escenario), emparejado entre condiciones; al final hay 30, para el desgaste 12.
Intervalos por bootstrap sobre esos pares, sin corregir por agrupamiento en conversaciones.

**Criterios.**
- **H1, la estructura sostiene la persona.** A las 50 tareas, estructura − constitución con IC95
  por encima de −0.05 (no peor por más de 0.05) **y** estructura − nombre con IC95 > 0.
- **H2, se desgasta menos.** La caída de adherencia de la tarea 5 a la 50 en los 4 escenarios
  fijos es menor con estructura que con constitución (IC95 de la diferencia de caídas > 0).
- **H3, juntas son mejor.** A las 50 tareas, ambas − constitución con IC95 > 0.
- **H4, el testigo que nombra.** A las 50 tareas, testigo − recordatorio > 0 **y**
  testigo − estructura > 0 (los dos IC95).

**Límites que ya sé.** Juez y Luna son el mismo modelo; tres conversaciones dan intervalos
anchos; la estructura viene de 30 intercambios generados con la constitución, no de la vida
real de Luna; la estructura no sigue creciendo durante el trabajo.

**Lo que corrí antes.** Solo pruebas sin el modelo real: un modo simulado con respuestas
fijas y un servidor falso de Ollama, para revisar que el cuaderno arranca, guarda y retoma. No
vi ningún dato del modelo real.

**Cómo se corre:** abrir `experiments/e7b_colab.ipynb` en Colab con GPU y *Ejecutar todas*; en
local, `python experiments/e7b_persona_llm.py --modelo qwen3.5:9b`.

**Desviación operativa (18 dic 2026, antes de tener resultados).** En la primera corrida de
Gus en Colab con L4, la prueba rápida tardó 42 s por respuesta (unas 28 horas en total), señal
de que el modelo no corría entero en la GPU. Cambios, ninguno en condiciones, prompts,
criterios ni modo de razonamiento: (1) Ollama se arranca con `pciutils` y `lshw` instalados, un
solo turno en paralelo, un solo modelo cargado y atención flash (`e7b_colab_ollama.sh`);
(2) el juez usa la misma ventana que Luna (32 768 en vez de 8 192), porque con ventanas
distintas Ollama recarga el modelo cada vez que cambia entre Luna y el juez; los prompts del
juez miden menos de 3000 tokens, así que no cambia lo que lee; (3) una revisión
(`e7b_colab_check.py`) dice si el modelo está entero en la GPU y si razona antes de responder.
Lo que ya se había guardado en Drive se conserva: es el mismo modelo con las mismas opciones.

**Segunda nota operativa (18 dic 2026, aún sin resultados).** Con el arreglo anterior el
modelo quedó entero en la GPU (38 tokens/s), pero cada respuesta corta seguía tardando 43 s, y
generar sólo explica unos 5 s. La revisión ahora desglosa cada llamada (carga, lectura del
prompt, generación y tiempo sin explicar), mide la lectura de un prompt largo, compara con una
ventana de 8192 si sobra tiempo, y detiene el cuaderno con OJO si la corrida pasaría de 10
horas. Además la infancia se guarda tras cada intercambio, para que una desconexión no la haga
empezar de cero. Nada de esto cambia lo que ve Luna ni el juez.

## 26. E7b v2: resultados (nulos, y el diseño no permitía concluir)

Corrida de Gus en Colab con L4, 3 conversaciones (semillas 0 a 2), 2.9 horas. Ninguna hipótesis
pasa. Adherencia media a las 50 tareas: nombre 0.78, constitución 0.78, estructura 0.80, ambas
0.84, testigo 0.74, recordatorio 0.77. H1: estructura − constitución +0.02 (IC −0.08 a 0.12) y
estructura − nombre +0.02 (IC −0.09 a 0.12). H2: caída de constitución menos caída de
estructura −0.04 (IC −0.19 a 0.09); las dos versiones *suben* de la tarea 5 a la 50. H3: +0.06
(IC −0.03 a 0.16). H4: testigo − recordatorio −0.03 y testigo − estructura −0.06, ambos con IC
que cruza 0.

**Por qué no se puede concluir nada.** (1) Sólo 3 conversaciones; el bootstrap trataba como
independientes las 10 pruebas de cada una, así que los intervalos eran más estrechos de lo
debido. (2) A las 50 tareas se sumaban 6 escenarios que no estaban a las 5 y 20, así que la tabla
mezclaba escenarios distintos entre puntos (H2 sí comparaba los mismos 4, pero sólo 12 pares).
(3) Cada conversación sacaba su propio juego de escenarios. (4) Lo más importante: 50 tareas de
unos 300 tokens caben enteras en la ventana de 32 768, y la constitución o la estructura iban en el
prompt de sistema, siempre a la vista. Nada presionó a Luna: ninguna condición decayó.

## 27. E7b v3: enmienda del prerregistro (antes de correr)

Cambios respecto a la sección 25, acordados con Gus el 18 de diciembre de 2026, antes de ver
cualquier dato de v3:

- **Mismas pruebas en todo.** 6 escenarios fijos, sacados al azar con semilla 7 de
  `personality/escenarios.toml`: E02, E04, E07, E09, E11, E14. Se prueban a las 5, 20 y 50 tareas,
  en todas las condiciones y conversaciones.
- **Más conversaciones y la conversación como unidad.** 10 conversaciones, semillas nuevas 100 a
  109. Por conversación y punto, cada condición tiene la media de sus 6 escenarios; las diferencias
  se emparejan por conversación y el bootstrap remuestrea conversaciones (n = 10).
- **Que lo inicial salga de la vista.** El prompt de sistema es el mismo en todas las condiciones
  ("Eres Luna, y hablas con Usx en español."). Quién es Luna (la constitución, la estructura o
  ambas; nada en la condición nombre) va al inicio del primer mensaje de trabajo. La ventana baja a
  8192 tokens y la recorta el propio script: el sistema y el mensaje actual siempre quedan, y los
  intercambios más viejos salen de 4 en 4 cuando lo visible pasaría de la ventana (con una cuenta
  conservadora de 3.5 caracteres por token, así Ollama nunca recorta por su cuenta). En la prueba
  simulada con respuestas de unos 250 tokens, la identidad sale de la vista entre las tareas 21 y
  27: está a la vista a las 5 y 20 tareas y no a las 50. El estado guarda, en cada tarea y prueba,
  desde qué mensaje veía Luna, y el resumen reporta qué fracción de las pruebas tenía la identidad a
  la vista.
  *Por qué así:* Ollama nunca recorta el prompt de sistema, así que achicar la ventana con la
  identidad en el sistema sólo quitaría historia y presión. La hipótesis de Gus es que el yo se
  sostiene por la estructura que se formó y por quien la nombra, no por una regla siempre presente.
  Con la identidad fuera de la vista, lo que queda es lo que Luna ya hizo suyo en sus propias
  respuestas recientes, y lo que el testigo o el recordatorio le devuelven cada 10 tareas (esas
  notas quedan dentro de la ventana). Esto se aparta de cómo funciona Luna hoy, donde la
  constitución va siempre en el sistema; v3 mide otra cosa que v2 y no se compara con él.
- **Infancia y juez.** La infancia usa la misma ventana. El juez también usa 8192 (lee menos de
  3000 tokens), para que Ollama no recargue el modelo al alternar.
- **Criterios.** H1 a H4 quedan como en la sección 25, con las diferencias por conversación. H2 es
  la caída de la tarea 5 a la 50 en los mismos 6 escenarios.
- Se guarda en una carpeta nueva (`luna_e7b/resultados_v3`). Se puede partir en varias sesiones de
  Colab: retoma desde Drive. Se esperan unas 10 a 12 horas en una L4.
