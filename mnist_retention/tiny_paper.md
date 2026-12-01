# Misma funcion hoy, distinto potencial manana: consistencia de la retencion ante nuevas tareas

Inteligencia Artificial Experimental — Unidad 3

## 1. Introduccion

Los modelos de aprendizaje automatico suelen evaluarse de acuerdo con su desempeno en una tarea actual. Si dos redes alcanzan una exactitud similar, normalmente se consideran soluciones equivalentes. Sin embargo, esta comparacion no permite saber como responderan cuando tengan que aprender algo nuevo. Dos modelos que hoy producen resultados parecidos pueden conservar cantidades diferentes de su conocimiento previo despues de adaptarse a otra tarea.

Esta diferencia es importante en sistemas que deben continuar aprendiendo. Cuando una red se entrena en una tarea nueva, sus parametros cambian y parte de la informacion anterior puede perderse. Este fenomeno se conoce como olvido catastrofico. Algunos modelos pueden ser mas resistentes que otros, incluso cuando todos resolvian de manera similar la tarea inicial.

A partir de esta idea surge la pregunta: ¿los modelos que conservan mejor una tarea despues de aprender un primer cambio tambien tienden a conservarla mejor despues de aprender un segundo cambio? Si esto ocurre, la respuesta del modelo ante una tarea conocida podria aportar informacion sobre su estabilidad frente a tareas futuras.

La intuicion puede resumirse como **misma funcion hoy, distinto potencial manana**. El desempeno actual describe lo que un sistema ya sabe hacer, pero no describe completamente lo que podra conservar cuando cambie el ambiente. Desde la perspectiva de la Unidad 3, esta idea se relaciona con la evolvabilidad: sistemas con comportamientos actuales similares pueden poseer configuraciones internas diferentes y, por lo tanto, distinta capacidad para responder a cambios posteriores.

En este trabajo se utiliza una analogia computacional. La poblacion corresponde a un conjunto de redes neuronales, la variabilidad se representa mediante diferentes configuraciones de pesos y los cambios ambientales se implementan mediante rotaciones de MNIST. El procedimiento no es un algoritmo genetico, porque no existen generaciones, reproduccion, mutacion ni recombinacion. Las redes se entrenan mediante descenso de gradiente y despues se compara su respuesta ante nuevas tareas.

Para estudiar esta pregunta se realizan dos experimentos. El primero utiliza una poblacion amplia de 450 modelos obtenidos mediante diferentes protocolos de entrenamiento. Todos reciben el mismo numero de actualizaciones para aprender dos tareas nuevas. Este experimento permite observar el patron general de retencion en una poblacion heterogenea. El segundo utiliza 100 inicializaciones independientes y detiene el entrenamiento cuando cada modelo alcanza una condicion de desempeno comparable. Este segundo experimento busca reducir las diferencias de madurez y obtener una estimacion mas controlada de la relacion entre ambas retenciones.

## 2. Pregunta de investigacion e hipotesis

Los modelos que conservan mejor la tarea original despues de aprender una rotacion de 45 grados tambien tienden a conservarla mejor despues de aprender una rotacion de 90 grados?

Se plantea que redes con desempeno similar en la tarea inicial pueden poseer diferente resistencia al olvido. Si esta resistencia constituye una propiedad parcialmente transferible de su configuracion, la retencion observada despues de aprender una primera tarea deberia correlacionarse con la retencion observada despues de aprender otra tarea relacionada.

El primer experimento busca identificar esta relacion en una poblacion amplia de modelos generados de distintas maneras. Se espera que la heterogeneidad de la poblacion permita observar diferencias grandes de retencion, aunque tambien puede introducir efectos asociados con el protocolo y la cantidad de entrenamiento inicial.

El segundo experimento busca evaluar la misma pregunta bajo condiciones mas comparables. Se espera que al utilizar inicializaciones independientes y detener el entrenamiento al alcanzar objetivos comunes se reduzcan los efectos de madurez. Si la retencion es una propiedad parcialmente estable del modelo, la correlacion deberia permanecer positiva, aunque podria ser menor que en la poblacion heterogenea.

En este trabajo, retencion se refiere a la exactitud que permanece en la tarea inicial despues de adaptar el modelo a una tarea destino. Una correlacion entre retenciones indica consistencia en la estabilidad del conocimiento previo. No demuestra por si sola que un modelo aprenda correctamente la tarea nueva o que lo haga con mayor rapidez.

## 3. Metodologia

### 3.1 Tareas y modelo

Se definen tres tareas a partir de MNIST. La tarea A contiene las imagenes originales sin rotacion. La tarea B rota las imagenes 45 grados y la tarea C las rota 90 grados. El conjunto oficial de entrenamiento se divide de manera fija en 50,000 ejemplos de entrenamiento y 10,000 de validacion. La division se realiza antes de aplicar las transformaciones, por lo que los mismos identificadores aparecen en A, B y C.

Las rotaciones utilizan interpolacion bilineal, conservan la resolucion de 28 × 28 pixeles y utilizan fondo negro. Todos los modelos comparten una red multicapa con arquitectura 784–256–256–10 y activaciones ReLU.

Para medir la retencion, primero se entrena un modelo en A y se guarda su checkpoint. A partir de estos mismos pesos se ejecutan dos adaptaciones independientes:

\[
A\longrightarrow
\begin{cases}
B & \text{rotacion de 45 grados},\\
C & \text{rotacion de 90 grados}.
\end{cases}
\]

La adaptacion a C no comienza desde los pesos obtenidos despues de aprender B. Ambas ramas parten del mismo checkpoint de A. Por lo tanto, cada punto compara dos respuestas distintas de una misma configuracion inicial.

La retencion se define como

\[
R_{A|B}=\operatorname{Acc}_A(\theta_{A\rightarrow B})
\]

y

\[
R_{A|C}=\operatorname{Acc}_A(\theta_{A\rightarrow C}),
\]

donde \(R_{A|B}\) es la exactitud que permanece en A despues de aprender B y \(R_{A|C}\) es la exactitud que permanece despues de aprender C.

### 3.2 Experimento 1: poblacion heterogenea con presupuesto fijo

El primer experimento utiliza 450 checkpoints generados mediante tres protocolos. Los random restarts corresponden a 150 modelos entrenados desde inicializaciones independientes. Los repulsive ensembles corresponden a 150 modelos entrenados en grupos e incluyen una penalizacion que busca producir comportamientos funcionalmente diferentes. Los snapshot ensembles corresponden a 150 checkpoints obtenidos a lo largo de 15 trayectorias de entrenamiento. Cada trayectoria aporta diez snapshots tomados despues de diferentes cantidades acumuladas de entrenamiento.

La intuicion de este experimento es observar la relacion entre retenciones en una poblacion amplia. Los modelos no se encuentran completamente igualados. Fueron generados con protocolos diferentes y, en el caso de los snapshots, algunos checkpoints recibieron mas entrenamiento en A que otros. Esta heterogeneidad permite observar un rango amplio de comportamientos, pero tambien puede aumentar la correlacion si una misma variable, como la madurez, mejora ambas retenciones.

Despues de obtener cada checkpoint, se crean dos copias. Una copia se adapta a B y otra a C. Ambas adaptaciones realizan exactamente 500 actualizaciones de Adam con tasa de aprendizaje 0.001 y lotes de 128 ejemplos. Al terminar, se evalua nuevamente la exactitud en A.

De esta manera, todos los modelos reciben el mismo presupuesto posterior de adaptacion, pero no necesariamente terminan con la misma exactitud en B o C. Cada punto de la primera figura representa

\[
\left(R_{A|B}^{500},R_{A|C}^{500}\right).
\]

La pregunta de este experimento es:

> Cuando una poblacion heterogenea recibe el mismo presupuesto de adaptacion, los modelos que olvidan menos A al aprender B tambien olvidan menos A al aprender C?

### 3.3 Experimento 2: inicializaciones independientes con condicion comparable

El segundo experimento utiliza 100 modelos obtenidos mediante inicializaciones independientes. Todos siguen el mismo protocolo. Cada red se entrena en A y el entrenamiento se detiene cuando alcanza al menos 90% de exactitud de validacion. De esta manera, los checkpoints iniciales parten de una condicion de desempeno aproximadamente comparable, aunque no todos requieren el mismo numero de actualizaciones para alcanzarla.

Desde cada checkpoint A se crean nuevamente dos ramas independientes. Una rama aprende B y otra aprende C. En ambas se utiliza Elastic Weight Consolidation. EWC estima que parametros son importantes para A mediante una aproximacion diagonal de la informacion de Fisher y penaliza sus cambios durante la nueva tarea:

\[
\mathcal{L}=\operatorname{CE}_{\mathrm{destino}}
+\frac{\lambda}{2}\sum_iF_i(\theta_i-\theta_{A,i})^2.
\]

Se utiliza \(\lambda=10\) y 500 ejemplos de A para estimar la Fisher. Cada adaptacion se evalua cada diez actualizaciones y se detiene cuando alcanza al menos 90% de exactitud en la tarea destino. En ese momento se mide la exactitud que permanece en A.

En este experimento no se controla que todos entrenen durante la misma cantidad de tiempo. Algunos modelos necesitan mas actualizaciones que otros. Lo que se controla es la condicion de llegada: todos se evaluan despues de alcanzar un desempeno comparable en B o C.

Cada punto de la segunda figura representa

\[
\left(R_{A|B}^{90\%},R_{A|C}^{90\%}\right).
\]

La pregunta de este experimento es:

> Cuando los modelos son independientes y se comparan despues de alcanzar un objetivo comun, la retencion frente a B sigue relacionada con la retencion frente a C?

### 3.4 Diferencias entre los experimentos

Los dos experimentos utilizan los mismos ejes conceptuales, pero cada punto se obtiene de forma diferente. La Tabla 1 resume estas diferencias.

Tabla 1. Diferencias entre los dos experimentos de retencion.

| Aspecto | Experimento 1 | Experimento 2 |
|---|---|---|
| Numero de modelos | 450 | 100 |
| Generacion de A | Tres protocolos | Un protocolo comun |
| Independencia | Parcial | Inicializaciones independientes |
| Entrenamiento previo en A | Variable | Hasta alcanzar al menos 90% |
| Adaptacion a B y C | 500 actualizaciones | Hasta alcanzar al menos 90% |
| Tiempo de adaptacion | Igual para todos | Variable |
| Condicion final en B y C | No igualada | Aproximadamente comparable |
| EWC | No | Si, \(\lambda=10\) |
| Pregunta | Retencion con igual presupuesto | Retencion al alcanzar igual objetivo |

La primera figura describe el patron amplio de la poblacion experimental. La segunda funciona como una evaluacion mas controlada de modelos independientes, aunque introduce EWC y un numero variable de actualizaciones. Por esta razon, los dos valores de correlacion no son estimaciones del mismo protocolo y no deben compararse como si una figura reemplazara a la otra.

## 4. Resultados

### 4.1 Experimento 1: correlacion en la poblacion heterogenea

La Figura 1 presenta el resultado central del primer experimento. Cada punto corresponde a un checkpoint de A adaptado separadamente a B y C. El eje horizontal muestra la exactitud que permanece en A despues de aprender B y el eje vertical muestra la exactitud que permanece despues de aprender C.

![Retencion de A despues de B frente a retencion despues de C](codigo/figures/retention_experiment1.png)

Figura 1. Retencion de la tarea A despues de adaptar cada checkpoint a B=45 grados y C=90 grados. Azul: random restarts; rojo: repulsive ensembles; verde: snapshot ensembles. Todos los modelos se incluyen de la misma manera. La linea discontinua representa igual retencion frente a ambos destinos.

En el conjunto completo de 450 modelos, la correlacion entre ambas retenciones es

\[
r=0.753.
\]

Por lo tanto, los modelos que conservaron mejor A despues de aprender B tambien tendieron a conservarla mejor despues de aprender C. Este resultado muestra una consistencia global en la respuesta al olvido ante dos cambios relacionados.

Todos los puntos aparecen debajo de la linea \(y=x\). En promedio, la retencion de A despues de B es 0.675 y la retencion despues de C es 0.416. La diferencia es de aproximadamente 25.9 puntos porcentuales. La rotacion de 90 grados ocasiona mas olvido que la rotacion de 45 grados, aunque el orden relativo de los modelos conserva cierta consistencia.

La magnitud de la asociacion cambia segun el protocolo utilizado para generar los modelos (Tabla 2). Los random restarts presentan una correlacion moderada de 0.428. Los repulsive ensembles presentan una correlacion de 0.009, practicamente nula. Los snapshot ensembles presentan la relacion mas alta, con \(r=0.879\).

Tabla 2. Correlacion entre retencion de A despues de B y despues de C.

| Grupo | n | Pearson | Spearman |
|---|---:|---:|---:|
| Todos los modelos | 450 | 0.753 | 0.556 |
| Random restarts | 150 | 0.428 | 0.395 |
| Repulsive ensembles | 150 | 0.009 | 0.045 |
| Snapshot ensembles | 150 | 0.879 | 0.826 |

En random restarts, controlar la exactitud inicial en A y la poblacion conserva una correlacion aproximada de 0.401. Este grupo ofrece la evidencia mas directa dentro del primer experimento, porque sus modelos proceden de inicializaciones independientes.

La elevada correlacion de snapshots requiere una interpretacion diferente. Los 150 puntos verdes proceden de solamente 15 trayectorias y cada trayectoria aporta diez checkpoints sucesivos. Los snapshots tardios han recibido mas entrenamiento en A y retienen mejor frente a ambos destinos. La exactitud inicial en A correlaciona 0.812 con \(R_{A|B}\) y 0.803 con \(R_{A|C}\).

Cuando se resta a cada retencion la media correspondiente a su ciclo, la correlacion cambia de 0.879 a -0.038. Por lo tanto, gran parte de la linea verde se explica por el entrenamiento acumulado y no por diferencias entre snapshots con el mismo nivel de madurez.

<!-- ESPACIO PARA FIGURA 2: analisis de snapshots por ciclo -->

Figura 2. Retencion despues de B y C para snapshots coloreados por ciclo de entrenamiento. Los puntos se desplazan de abajo a la izquierda hacia arriba a la derecha conforme aumenta la madurez. Al controlar el ciclo, la correlacion cambia de 0.879 a -0.038.

### 4.2 Experimento 2: correlacion con condiciones comparables

La Figura 3 presenta los resultados del segundo experimento. Cada punto corresponde a una inicializacion independiente. Todos los modelos comienzan las adaptaciones desde una exactitud cercana a 90% en A y se evaluan despues de alcanzar al menos 90% en la tarea destino.

![Retencion en 100 inicializaciones independientes](codigo/figures/retention_experiment2.png)

Figura 3. Retencion de A despues de adaptarse independientemente a B y C en 100 inicializaciones. Cada adaptacion utiliza EWC y se detiene al alcanzar al menos 90% de exactitud en la tarea destino.

La correlacion de Pearson entre ambas retenciones es

\[
r=0.232,
\]

con un intervalo bootstrap de 95% entre 0.080 y 0.382. La correlacion de Spearman es 0.234. Todos los modelos alcanzan el objetivo en A, B y C.

La retencion media de A despues de B es 0.579 y la retencion media despues de C es 0.325. La diferencia es de aproximadamente 25.4 puntos porcentuales. Al igual que en el primer experimento, C produce mas olvido que B.

La correlacion es menor que en la Figura 1. Esto no significa que los experimentos se contradigan. En el segundo experimento se eliminan los snapshots encadenados, se utiliza un unico protocolo de generacion y se comparan modelos despues de alcanzar objetivos semejantes. Al reducir estas fuentes de variacion, la relacion restante es positiva pero mas debil.

## 5. Discusion

Los dos experimentos muestran una asociacion positiva entre la retencion frente a B y la retencion frente a C. Sin embargo, la magnitud de esta asociacion depende de como se construye y se compara la poblacion.

El primer experimento muestra el patron amplio. En una poblacion de 450 modelos, quienes olvidan menos A al aprender B tambien tienden a olvidarla menos al aprender C. La correlacion global de 0.753 resume esta relacion, pero incluye diferencias entre protocolos y niveles de entrenamiento. En particular, los snapshots aumentan considerablemente la correlacion porque los checkpoints tardios retienen mas frente a ambos destinos.

El segundo experimento responde una pregunta mas controlada. Los modelos son independientes y se comparan despues de alcanzar condiciones de desempeno semejantes. En este caso, la correlacion disminuye a 0.232. Este valor indica que la retencion contiene una componente transferible, pero que esta componente explica solamente una parte de las diferencias entre modelos.

La relacion entre ambas figuras permite distinguir dos resultados. Primero, la madurez y el protocolo de entrenamiento influyen de manera importante sobre la retencion. Segundo, incluso despues de reducir estas diferencias, permanece una asociacion positiva entre ambas tareas destino.

Este resultado apoya la intuicion de **misma funcion hoy, distinto potencial manana**. Los modelos pueden comenzar con desempenos similares en A y, aun asi, conservar cantidades diferentes de conocimiento cuando el ambiente cambia. La funcion observable en la tarea inicial no describe completamente la estabilidad futura del sistema.

La tarea destino tambien tiene un efecto importante. En ambos experimentos, aprender C produce aproximadamente 25 puntos porcentuales mas de olvido que aprender B. Por lo tanto, la retencion depende tanto de la configuracion del modelo como de la distancia entre la tarea inicial y la tarea destino.

El segundo experimento tambien presenta una limitacion. Aunque todos los modelos se evaluan al alcanzar una condicion comparable, no todos entrenan durante la misma cantidad de tiempo. Un modelo que necesita mas actualizaciones tiene mas oportunidades de modificar sus parametros y olvidar A. Ademas, el segundo experimento utiliza EWC y el primero no. Por esta razon, el valor de 0.232 debe interpretarse como el resultado de un protocolo diferente y no como una correccion exacta del valor 0.753.

Ambos experimentos utilizan rotaciones de la misma distribucion. Esto permite estudiar cambios relacionados, pero no demuestra resistencia al olvido ante cualquier tarea futura. Un estudio posterior podria utilizar tareas cualitativamente diferentes, repetir el entrenamiento con multiples semillas y comparar modelos mediante un protocolo que controle simultaneamente el desempeno final y el numero de actualizaciones.

## 6. Conclusiones

El primer experimento muestra que, en una poblacion heterogenea de 450 modelos evaluados con el mismo presupuesto de adaptacion, la retencion de A despues de aprender B y la retencion despues de aprender C presentan una correlacion global de 0.753. Los modelos que conservaron mejor la tarea original frente a una rotacion tendieron tambien a conservarla mejor frente a la otra.

El segundo experimento utiliza 100 inicializaciones independientes y compara los modelos despues de alcanzar condiciones de desempeno semejantes. Bajo este protocolo, la correlacion permanece positiva pero disminuye a 0.232. Esto muestra que una parte de la relacion observada en la poblacion amplia corresponde a diferencias de protocolo y madurez, mientras que otra parte permanece en condiciones mas controladas.

Desde la perspectiva de la Unidad 3, los resultados muestran que configuraciones con una funcion actual similar pueden poseer diferente estabilidad futura. La respuesta ante un cambio conocido contiene informacion parcial sobre la respuesta ante otro cambio, aunque esta informacion depende de la poblacion, del protocolo y de la tarea destino.

De esta manera, el experimento no demuestra una propiedad universal de resistencia al olvido, pero si una forma limitada de consistencia entre tareas. Seleccionar o comparar un sistema por lo que hace en el presente es diferente de analizar lo que sera capaz de conservar cuando el ambiente cambie.
