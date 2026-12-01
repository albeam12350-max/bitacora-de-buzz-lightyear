# Misma función hoy, distinto potencial mañana: consistencia de la retención ante nuevas tareas

**Inteligencia Artificial Experimental — Unidad 3**

## Resumen

Dos redes neuronales pueden alcanzar una exactitud similar en una tarea y, sin embargo, conservar cantidades diferentes de ese conocimiento cuando aprenden algo nuevo. Este trabajo estudia si la retención observada después de aprender una primera tarea se relaciona con la retención después de aprender una segunda tarea. Para ello se construyeron tres tareas a partir de MNIST: imágenes sin rotación, imágenes rotadas 45 grados e imágenes rotadas 90 grados. Se realizaron dos experimentos. El primero comparó 450 checkpoints generados mediante reinicios aleatorios, snapshot ensembles y ensambles repulsivos. Cada checkpoint recibió 500 actualizaciones independientes en las dos tareas destino. La correlación entre ambas retenciones fue de 0.753. El segundo experimento utilizó 100 inicializaciones independientes y Elastic Weight Consolidation. Cada modelo se evaluó después de alcanzar al menos 90% de exactitud en la tarea destino. En este caso, la correlación fue de 0.232, con un intervalo bootstrap de 95% entre 0.080 y 0.382. Los resultados muestran una asociación positiva entre ambas retenciones, aunque su magnitud depende de la población y del protocolo experimental.

## 1. Introducción

Actualmente, los modelos de aprendizaje automático suelen evaluarse de acuerdo con su desempeño en una tarea definida previamente. Si dos redes alcanzan una exactitud similar, normalmente se consideran soluciones equivalentes. Sin embargo, esta comparación no permite saber cómo responderán cuando deban aprender algo nuevo. Dos modelos que hoy producen resultados parecidos pueden conservar cantidades diferentes de su conocimiento previo después de adaptarse a otra tarea.

Esta diferencia es importante en sistemas que deben continuar aprendiendo después de su entrenamiento inicial. Cuando una red aprende una tarea nueva, los cambios en sus parámetros pueden reducir su desempeño en tareas anteriores. Este fenómeno se conoce como olvido catastrófico y constituye uno de los problemas centrales del aprendizaje continuo (McCloskey & Cohen, 1989; Parisi et al., 2019). Por esta razón, no solamente resulta importante medir cuánto aprende un modelo, sino también cuánto conocimiento conserva durante la adaptación.

A partir de esta problemática surge la pregunta: ¿los modelos que conservan mejor una tarea después de aprender un primer cambio también tienden a conservarla mejor después de aprender un segundo cambio? Si esto ocurre, la respuesta del modelo ante una tarea conocida podría aportar información sobre su estabilidad frente a tareas futuras.

La intuición puede resumirse como **misma función hoy, distinto potencial mañana**. El desempeño actual describe lo que un sistema ya sabe hacer, pero no describe completamente lo que podrá conservar cuando cambie el ambiente. Desde la perspectiva de la Unidad 3, esta idea se relaciona con la evolvabilidad: sistemas que presentan comportamientos actuales similares pueden poseer configuraciones internas diferentes y, por lo tanto, distinta capacidad para responder a cambios posteriores (Wagner & Altenberg, 1996).

En este trabajo se utiliza una analogía computacional de esta idea. La población corresponde a un conjunto de redes neuronales, la variabilidad se representa mediante diferentes configuraciones de pesos y los cambios ambientales se implementan mediante rotaciones de MNIST. El procedimiento no es un algoritmo genético, porque no existen generaciones, reproducción, mutación ni recombinación. Las redes se entrenan mediante descenso de gradiente y posteriormente se compara su respuesta ante nuevas tareas.

El objetivo de esta investigación es estudiar si la resistencia al olvido presenta cierta consistencia entre tareas destino. Para responder esta pregunta se realizan dos experimentos. El primero utiliza una población amplia y heterogénea de 450 modelos evaluados con el mismo presupuesto de adaptación. El segundo utiliza 100 inicializaciones independientes y compara los modelos después de alcanzar condiciones de desempeño semejantes. Esta combinación permite observar el patrón general y, al mismo tiempo, estudiar cuánto de ese patrón permanece bajo un protocolo más controlado.

## 2. Antecedentes y contribución

El olvido catastrófico se estudia desde los primeros trabajos sobre aprendizaje secuencial en redes conexionistas. McCloskey y Cohen (1989) mostraron que aprender información nueva puede interferir de manera abrupta con representaciones adquiridas anteriormente. El aprendizaje continuo busca reducir esta interferencia y permitir que un sistema incorpore tareas nuevas sin perder de manera desproporcionada las anteriores (Parisi et al., 2019).

Una estrategia para reducir el olvido es Elastic Weight Consolidation (EWC). Este método estima qué parámetros fueron importantes para una tarea anterior mediante una aproximación diagonal de la información de Fisher. Durante el aprendizaje de una tarea nueva, EWC penaliza los cambios en esos parámetros (Kirkpatrick et al., 2017). En este trabajo, EWC se utiliza en el segundo experimento para comparar modelos que alcanzan una condición de desempeño semejante en cada tarea destino.

MNIST es un conjunto de imágenes de dígitos manuscritos utilizado ampliamente para estudiar redes neuronales y métodos de aprendizaje basado en gradientes (LeCun et al., 1998). Una extensión común en aprendizaje continuo consiste en construir tareas mediante diferentes rotaciones de las imágenes. Este protocolo permite modificar la distribución visual sin cambiar las clases. Lopez-Paz y Ranzato (2017) utilizaron Rotated MNIST para estudiar transferencia y olvido entre tareas secuenciales.

Además de utilizar inicializaciones independientes, este trabajo considera snapshots y ensambles repulsivos. Los snapshot ensembles guardan diferentes checkpoints de una misma trayectoria mediante ciclos de la tasa de aprendizaje. De esta forma, una sola trayectoria puede producir varias soluciones candidatas (Huang et al., 2017). Por otro lado, los ensambles repulsivos incorporan interacciones que buscan mantener diversidad entre las funciones representadas por sus miembros (D’Angelo & Fortuin, 2021).

Los trabajos anteriores proponen métodos para construir poblaciones o reducir el olvido. La contribución de este experimento es diferente. Se busca evaluar si la retención de una misma tarea inicial presenta consistencia frente a dos tareas destino. Para ello se comparan dos protocolos: una población heterogénea con presupuesto fijo y una población de inicializaciones independientes evaluada después de alcanzar una condición de desempeño comparable. La propuesta no introduce un nuevo método de aprendizaje continuo. Su contribución consiste en estudiar si la retención observada frente a un cambio contiene información sobre la retención frente a otro.

## 3. Pregunta de investigación e hipótesis

**Pregunta de investigación.** ¿Los modelos que conservan mejor la tarea original después de aprender una rotación de 45 grados también tienden a conservarla mejor después de aprender una rotación de 90 grados?

Se plantea que redes con desempeño similar en la tarea inicial pueden poseer diferente resistencia al olvido. Si esta resistencia constituye una propiedad parcialmente estable de su configuración, la retención observada después de aprender una primera tarea debería correlacionarse positivamente con la retención después de aprender otra tarea relacionada.

El primer experimento busca identificar esta relación en una población amplia de modelos generados de distintas maneras. El segundo experimento busca evaluar la misma pregunta bajo condiciones más comparables. Se espera que la correlación del segundo experimento sea menor, porque se reducen algunas diferencias de madurez y de protocolo, pero que permanezca positiva si existe una componente transferible de la retención.

En este trabajo, retención se refiere a la exactitud que permanece en la tarea inicial después de adaptar el modelo a una tarea destino. Una correlación entre retenciones indica consistencia en la estabilidad del conocimiento previo. No demuestra por sí sola que un modelo aprenda correctamente la tarea nueva, que lo haga con mayor rapidez o que exista una relación causal entre ambas medidas.

## 4. Método

### 4.1 Datos y tareas

Se utiliza MNIST, que contiene imágenes de 28 × 28 píxeles correspondientes a diez clases de dígitos manuscritos (LeCun et al., 1998). El conjunto oficial de entrenamiento se divide de manera fija en 50,000 imágenes para entrenamiento y 10,000 para validación. El conjunto oficial de prueba contiene 10,000 imágenes adicionales. Las retenciones y correlaciones presentadas en este trabajo se calculan sobre la división de validación.

La división se realiza antes de aplicar las transformaciones. Por lo tanto, los mismos identificadores de imagen aparecen en las tres tareas:

- **Tarea A:** MNIST sin rotación.
- **Tarea B:** MNIST rotado 45 grados.
- **Tarea C:** MNIST rotado 90 grados.

Las rotaciones utilizan interpolación bilineal, conservan la resolución de 28 × 28 píxeles y utilizan fondo negro. Este diseño permite estudiar cambios visuales relacionados sin modificar las etiquetas.

### 4.2 Modelo

Todos los candidatos utilizan la misma red multicapa. La entrada de 784 valores corresponde a la imagen aplanada. La red contiene dos capas ocultas de 256 unidades con activaciones ReLU y una salida de diez logits:

$$
784\rightarrow256\rightarrow256\rightarrow10.
$$

El modelo no utiliza dropout ni normalización por lotes. Esta arquitectura se mantiene fija para que las diferencias observadas dependan de los pesos y del protocolo de entrenamiento, no de cambios en la estructura de la red.

### 4.3 Ramas independientes de adaptación

Primero se entrena cada modelo en A y se guarda su checkpoint. Después se crean dos copias independientes. Una copia aprende B y la otra aprende C. La adaptación a C no comienza desde los pesos obtenidos después de aprender B. Ambas ramas parten del mismo checkpoint de A.

![Flujo del procedimiento experimental](entrega/diagrama_flujo.png)

**Figura 1.** Procedimiento general para obtener un punto del análisis. El modelo se entrena primero en A. Después se guardan sus pesos y se crean dos ramas independientes. Una copia aprende B y otra aprende C. Finalmente, ambas copias se evalúan nuevamente en A para comparar cuánto conocimiento conservaron.

La retención se define como

$$
R_{A\vert B}=\mathrm{Acc}_A(\theta_{A\rightarrow B})
$$

y

$$
R_{A\vert C}=\mathrm{Acc}_A(\theta_{A\rightarrow C}).
$$

Un valor mayor representa una mayor conservación de A y, por lo tanto, menos olvido.

### 4.4 Experimento 1: población heterogénea

El primer experimento utiliza 450 checkpoints generados mediante tres protocolos:

- 150 random restarts entrenados desde inicializaciones independientes.
- 150 snapshot ensembles obtenidos de 15 trayectorias, con diez checkpoints por trayectoria.
- 150 repulsive ensembles entrenados en grupos con una penalización de similitud funcional.

Los random restarts y los miembros repulsivos se entrenan durante 20 épocas en A. En random restarts se conserva el checkpoint con mejor exactitud de validación. Los snapshots se guardan al final de diez ciclos de tres épocas; por esta razón, los checkpoints tardíos han recibido más entrenamiento acumulado.

Después de obtener cada checkpoint, se crean dos copias. Una copia se adapta a B y otra a C. Cada adaptación realiza exactamente 500 actualizaciones de Adam, con tasa de aprendizaje 0.001 y lotes de 128 ejemplos. Al terminar, se evalúa nuevamente la exactitud en A. Cada punto representa

$$
\left(R_{A\vert B}^{500},R_{A\vert C}^{500}\right).
$$

Este experimento controla el número de actualizaciones posteriores, pero no iguala la madurez inicial ni la exactitud final alcanzada en B y C.

### 4.5 Experimento 2: condición de desempeño comparable

El segundo experimento utiliza 100 inicializaciones independientes. Cada red se entrena en A y se evalúa cada diez actualizaciones. El entrenamiento se detiene cuando alcanza al menos 90% de exactitud de validación o cuando llega al límite de 4,000 actualizaciones.

Desde el mismo checkpoint A se crean dos ramas independientes. Ambas utilizan EWC con $\lambda=10$. La diagonal de la información de Fisher se estima con 500 ejemplos de A. La función objetivo es

$$
\mathcal{L}=\mathrm{CE}_{\mathrm{destino}}
+\frac{\lambda}{2}\sum_iF_i(\theta_i-\theta_{A,i})^2.
$$

Cada adaptación se detiene cuando alcanza al menos 90% de exactitud en B o C. El número de actualizaciones puede variar entre modelos. Cada punto representa

$$
\left(R_{A\vert B}^{0.90},R_{A\vert C}^{0.90}\right).
$$

Este experimento busca igualar aproximadamente la condición de desempeño, pero no el tiempo de entrenamiento. Además, utiliza EWC, mientras que el primer experimento no lo utiliza.

### 4.6 Comparaciones, controles y métricas

La correlación de Pearson se utiliza como medida principal de asociación lineal entre ambas retenciones. La correlación de Spearman se utiliza como medida complementaria de asociación monotónica. En el segundo experimento se calcula un intervalo de confianza bootstrap de 95% para Pearson mediante 5,000 remuestras y semilla 0.

En el primer experimento, las correlaciones también se calculan por protocolo de generación. Debido a que los snapshots de una misma trayectoria no son independientes, se analiza el efecto del ciclo de entrenamiento. Para ello se resta a cada retención la media del ciclo correspondiente y se calcula nuevamente la correlación entre los residuos.

También se comparan las retenciones medias después de B y C. Esta comparación permite observar cuál de las tareas produce mayor olvido, aunque no constituye una medida formal de distancia entre tareas.

## 5. Implementación

Se desarrolló una herramienta experimental que automatiza el procedimiento mostrado en la Figura 1. La herramienta prepara las tres versiones de MNIST, entrena cada red en A, guarda sus pesos y crea dos copias independientes. Después adapta una copia a B y otra a C, vuelve a evaluar ambas en A y registra las dos retenciones asociadas con el mismo checkpoint.

En el primer experimento, la herramienta genera las tres poblaciones de modelos y aplica a cada checkpoint el mismo presupuesto de 500 actualizaciones en B y C. Las adaptaciones utilizan optimizadores nuevos, por lo que ninguna rama conserva el estado del optimizador utilizado para entrenar A. Al terminar cada rama, la herramienta guarda la exactitud alcanzada en la tarea destino y la exactitud que permanece en A. Para el análisis de este trabajo se utiliza esta última medida.

En el segundo experimento, la herramienta genera 100 inicializaciones independientes y revisa su exactitud cada diez actualizaciones. Primero detiene el entrenamiento en A cuando el modelo alcanza al menos 90%. Después calcula la importancia de los parámetros de A mediante la información de Fisher. A partir del mismo checkpoint, adapta una copia a B y otra a C utilizando EWC. Cada rama termina cuando alcanza al menos 90% en la tarea destino o cuando llega al límite de actualizaciones.

Para asegurar que los resultados puedan compararse, la división de MNIST permanece fija durante todo el experimento. También se fijan las semillas utilizadas para inicializar los modelos y ordenar los minibatches. Cada registro conserva el método de generación, la población, el índice del modelo, la exactitud inicial en A, la retención después de B y la retención después de C.

Finalmente, la herramienta reúne los resultados individuales en una tabla, calcula las correlaciones de Pearson y Spearman y genera las gráficas de dispersión. En el segundo experimento también realiza 5,000 remuestras bootstrap para estimar el intervalo de confianza de Pearson. De esta manera, el mismo procedimiento permite ejecutar el entrenamiento, construir los pares de retención y reproducir las comparaciones presentadas en la siguiente sección.

## 6. Experimentos y resultados preliminares

### 6.1 Experimento 1: población heterogénea

La Figura 2 presenta la relación entre ambas retenciones para los 450 checkpoints. El eje horizontal muestra la exactitud que permanece en A después de aprender B y el eje vertical muestra la exactitud que permanece después de aprender C.

![Retención de A después de B frente a retención después de C](codigo/figures/retention_experiment1.png)

**Figura 2.** Retención de A después de adaptar cada checkpoint a B=45 grados y C=90 grados. Azul: random restarts; rojo: repulsive ensembles; verde: snapshot ensembles. La línea discontinua representa igual retención frente a ambos destinos.

En el conjunto completo, la correlación de Pearson fue de 0.753 y la correlación de Spearman fue de 0.556. Por lo tanto, los modelos que conservaron mejor A después de aprender B también tendieron a conservarla mejor después de aprender C.

La retención media después de B fue de 0.675 y la retención media después de C fue de 0.416. La diferencia fue de aproximadamente 25.9 puntos porcentuales. Todos los puntos aparecen debajo de la línea $y=x$, lo que indica que C produjo más olvido que B en este protocolo.

La magnitud de la asociación cambió entre protocolos. Los random restarts presentaron una correlación de Pearson de 0.428. Los repulsive ensembles presentaron una correlación de 0.009. Los snapshot ensembles presentaron la relación más alta, con una correlación de 0.879.

Tabla 1. Correlación entre la retención de A después de B y después de C.

| Grupo | n | Pearson | Spearman |
|---|---:|---:|---:|
| Todos los modelos | 450 | 0.753 | 0.556 |
| Random restarts | 150 | 0.428 | 0.395 |
| Repulsive ensembles | 150 | 0.009 | 0.045 |
| Snapshot ensembles | 150 | 0.879 | 0.826 |

### 6.2 Control del ciclo de entrenamiento

Los 150 snapshots proceden de solamente 15 trayectorias. Cada trayectoria aporta diez checkpoints tomados después de diferentes cantidades acumuladas de entrenamiento. Los snapshots tardíos retienen más A frente a ambos destinos. La exactitud inicial en A correlacionó 0.812 con $R_{A\vert B}$ y 0.803 con $R_{A\vert C}$.

Al restar a cada retención la media correspondiente a su ciclo, la correlación entre ambas retenciones cambió de 0.879 a -0.038. Este control muestra que gran parte de la asociación observada entre snapshots se relaciona con la madurez compartida de los checkpoints.

Este resultado no contradice la correlación global de la Figura 2. Indica que la población heterogénea contiene una fuente adicional de variación: algunos checkpoints han recibido más entrenamiento y esta diferencia mejora simultáneamente ambas retenciones.

### 6.3 Experimento 2: condición comparable

La Figura 3 presenta los resultados de las 100 inicializaciones independientes. Cada adaptación utilizó EWC y se detuvo al alcanzar al menos 90% de exactitud en la tarea destino.

![Retención en 100 inicializaciones independientes](codigo/figures/retention_experiment2.png)

**Figura 3.** Retención de A después de adaptarse independientemente a B y C en 100 inicializaciones. La línea roja muestra el ajuste lineal.

La correlación de Pearson fue de 0.232, con un intervalo bootstrap de 95% entre 0.080 y 0.382. La correlación de Spearman fue de 0.234. Todos los modelos alcanzaron el objetivo en A, B y C.

La retención media después de B fue de 0.579 y la retención media después de C fue de 0.325. La diferencia fue de aproximadamente 25.4 puntos porcentuales. Al igual que en el primer experimento, C produjo más olvido que B.

Tabla 2. Resumen de los dos experimentos.

| Experimento | n | Pearson | Spearman | Media $R_{A\vert B}$ | Media $R_{A\vert C}$ |
|---|---:|---:|---:|---:|---:|
| Población heterogénea | 450 | 0.753 | 0.556 | 0.675 | 0.416 |
| Condición comparable | 100 | 0.232 | 0.234 | 0.579 | 0.325 |

La correlación del segundo experimento fue menor. Esto no implica que los experimentos se contradigan. El segundo protocolo eliminó los snapshots encadenados, utilizó un único procedimiento de generación y comparó modelos después de alcanzar objetivos semejantes. Sin embargo, también incorporó EWC y permitió un número variable de actualizaciones. Por esta razón, ambos valores describen protocolos distintos.

## 7. Discusión

La pregunta central es si no olvidar una tarea anticipa no olvidar otra. Si ambas retenciones correlacionan, entonces «no olvidar» es una propiedad del modelo y no solo de la tarea. Eso permitiría buscar, de forma evolutiva, modelos que resistan cambios futuros sin tener que evaluarlos todos.

En el primer experimento la correlación global fue positiva (r = 0.75): los modelos que conservaron mejor A frente a B tendieron también a conservarla frente a C. El resultado dependió del método. Fue claro en random restarts (0.43) y snapshots (0.88), pero nulo en repulsive (0.01). La asociación de snapshots se explica por la madurez: al controlar el ciclo cae a ≈ 0. La consistencia existe, pero no en todos los casos.

El segundo experimento fue más estricto: 100 modelos independientes, EWC y desempeño comparable. La correlación fue menor (r = 0.23, IC95% [0.08, 0.38]) pero siguió siendo positiva. La relación se mantiene, aunque se debilita al igualar las condiciones. En ambos experimentos, C produjo unos 25 puntos porcentuales más de olvido que B: todos olvidan más en la tarea difícil, pero el orden entre modelos se conserva.

Esto es útil para el enfoque evolutivo: la retención frente a una tarea sirve como señal barata de robustez futura, siempre como hipótesis a validar y no como garantía. El estudio se limita a MLP, MNIST y dos rotaciones, y una correlación no prueba causalidad.

## 8. Conclusiones

En resumen, la retención transfiere parcialmente entre tareas: lo suficiente para guiar la búsqueda evolutiva, pero depende del método y del protocolo.

## Referencias

D’Angelo, F., & Fortuin, V. (2021). Repulsive deep ensembles are Bayesian. *Advances in Neural Information Processing Systems, 34*, 3451–3465. https://proceedings.neurips.cc/paper_files/paper/2021/hash/1c63926ebcabda26b5cdb31b5cc91efb-Abstract.html

Huang, G., Li, Y., Pleiss, G., Liu, Z., Hopcroft, J. E., & Weinberger, K. Q. (2017). Snapshot ensembles: Train 1, get M for free. In *Proceedings of the 5th International Conference on Learning Representations*. https://openreview.net/forum?id=BJYwwY9ll

Kirkpatrick, J., Pascanu, R., Rabinowitz, N., Veness, J., Desjardins, G., Rusu, A. A., Milan, K., Quan, J., Ramalho, T., Grabska-Barwinska, A., Hassabis, D., Clopath, C., Kumaran, D., & Hadsell, R. (2017). Overcoming catastrophic forgetting in neural networks. *Proceedings of the National Academy of Sciences, 114*(13), 3521–3526. https://doi.org/10.1073/pnas.1611835114

LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE, 86*(11), 2278–2324. https://doi.org/10.1109/5.726791

Lopez-Paz, D., & Ranzato, M. (2017). Gradient episodic memory for continual learning. *Advances in Neural Information Processing Systems, 30*, 6467–6476. https://proceedings.neurips.cc/paper_files/paper/2017/hash/f87522788a2be2d171666752f97ddebb-Abstract.html

McCloskey, M., & Cohen, N. J. (1989). Catastrophic interference in connectionist networks: The sequential learning problem. In G. H. Bower (Ed.), *Psychology of learning and motivation* (Vol. 24, pp. 109–165). Academic Press. https://doi.org/10.1016/S0079-7421(08)60536-8

Parisi, G. I., Kemker, R., Part, J. L., Kanan, C., & Wermter, S. (2019). Continual lifelong learning with neural networks: A review. *Neural Networks, 113*, 54–71. https://doi.org/10.1016/j.neunet.2019.01.012

Wagner, G. P., & Altenberg, L. (1996). Complex adaptations and the evolution of evolvability. *Evolution, 50*(3), 967–976. https://doi.org/10.1111/j.1558-5646.1996.tb02339.x
