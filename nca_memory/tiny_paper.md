# Memoria distribuida en un automata celular neural

Inteligencia Artificial Experimental — Unidad 1

## 1. Introduccion

La memoria puede entenderse como aquello que permanece despues de que una experiencia ha terminado y permite que esa experiencia influya sobre una respuesta futura. Esta definicion resulta especialmente importante cuando el estado de un sistema cambia con el tiempo o sufre una perturbacion. Si toda la informacion desaparece al modificar ese estado, el sistema no puede distinguir lo que ocurrio anteriormente. Para recordar, alguna modificacion interna debe sobrevivir.

Los automatas celulares neuronales proporcionan un modelo para estudiar esta idea. Estos sistemas estan formados por una malla de celulas que comparten la misma regla de actualizacion y se comunican mediante mensajes locales. La aplicacion repetida de esta regla puede producir patrones globales complejos. Sin embargo, los mensajes tambien forman un estado dinamico que puede cambiar o desaparecer. Por ello, surge la pregunta de como introducir un mecanismo que permita conservar un evento aun cuando la comunicacion entre las celulas sea alterada.

A partir de esta problematica se propone incorporar una memoria separada del canal de comunicacion. El sistema observa varias imagenes y una senal externa indica cual representa el evento que debe recordar. Despues se retira la entrada visual y se reemplaza por ruido el estado de comunicacion. La memoria regional no se perturba. Si el automata reconstruye la imagen seleccionada, entonces la informacion necesaria debio conservarse en ese estado persistente.

La politica de almacenamiento tambien representa un problema. Una sola celula no observa la imagen completa y no puede decidir por si misma el contenido de toda la memoria. Por esta razon, se utiliza una memoria regional compartida. Las celulas de cada region proponen valores y sus propuestas se combinan mediante un promedio. De esta manera, el contenido almacenado depende de una decision colectiva local y no de una unica celula.

El experimento se relaciona principalmente con la cognicion basal y los automatas celulares. El objetivo no es afirmar que el sistema posee cognicion en un sentido psicologico, sino estudiar tres capacidades mas elementales: conservar informacion sobre un evento, mantenerla mientras otro estado es perturbado y utilizarla posteriormente para coordinar una respuesta. Tambien existe una relacion secundaria con la morfogenesis, porque una forma global aparece mediante la aplicacion repetida de una regla compartida. Sin embargo, el sistema no modela crecimiento, diferenciacion celular ni regeneracion biologica.

## 2. Pregunta de investigacion e hipotesis

Puede un automata celular neural almacenar colectivamente un evento y reconstruirlo despues de eliminar la entrada visual y reemplazar por ruido su estado de comunicacion?

Se plantea que una memoria persistente separada del estado de comunicacion puede conservar la informacion de la imagen seleccionada. Durante la fase de almacenamiento, las celulas de cada region producen propuestas de escritura y su promedio determina el contenido hacia el que se actualiza la memoria. Durante la fase de recuerdo, las celulas leen esa memoria y generan una nueva dinamica de mensajes para reconstruir la forma original. Se espera que la reconstruccion sea especifica para la imagen marcada y no una salida promedio que se parezca parcialmente a todos los digitos.

En este trabajo se utiliza el termino memoria colectiva regional para referirse a un conjunto de registros compartidos cuyo contenido se obtiene al combinar las propuestas de varias celulas. La palabra colectiva no implica una votacion global ni una decision por mayoria. Cada grupo de 16 celulas participa solamente en la memoria de su region y sus propuestas continuas se promedian. Las regiones, las senales de guardado y recuerdo, y la identidad de cada posicion dentro de una region se definen externamente.

## 3. Metodologia

Se utilizan las 60,000 imagenes del conjunto de entrenamiento de MNIST. Las intensidades se dividen entre 255 y posteriormente se binarizan con un umbral de 0.5. Las etiquetas numericas no se utilizan. Cada episodio contiene cinco imagenes elegidas con reemplazo y una de ellas se selecciona aleatoriamente como la imagen que debe guardarse.

El sistema opera sobre una malla de 28 × 28 celulas. Todas las celulas comparten la misma red neuronal, implementada mediante convoluciones de 1 × 1 con arquitectura 99–128–64–25. La red contiene 22,681 parametros entrenables. En cada paso, una celula recibe su pixel actual, 64 valores correspondientes a los mensajes de sus ocho vecinas, las senales `SAVE` y `RECALL`, 16 valores de memoria regional y un vector one-hot de 16 posiciones que identifica su lugar dentro de la region. La red produce ocho mensajes nuevos, una estimacion del pixel reconstruido y 16 propuestas de escritura en memoria. Aunque las celulas se comunican localmente, tambien reciben la memoria compartida de su region y las dos senales globales que indican la fase del episodio.

La malla se divide en regiones de 4 × 4 celulas. De esta manera, se obtienen 7 × 7 regiones y cada una conserva un vector de 16 valores continuos. Las 16 celulas de una region leen el mismo vector. A la vez, cada celula propone los 16 valores que deberia contener esa memoria. Las propuestas se promedian de manera independiente en cada region para formar un consenso suave. No se utiliza una mayoria binaria ni un umbral de acuerdo. Cuando la senal `SAVE` esta activa, la memoria se actualiza mediante

\[
M_t=(1-\alpha)M_{t-1}+\alpha V_t,
\]

donde \(M_t\) es la memoria regional, \(V_t\) es el promedio de las propuestas de las 16 celulas y \(\alpha=0.3\). La actualizacion se repite durante los 25 pasos en los que se presenta la imagen marcada. Por lo tanto, la memoria combina agregacion espacial entre celulas e integracion temporal entre pasos. La memoria completa contiene \(7\times7\times16=784\) valores continuos, el mismo numero de valores que pixeles tiene la imagen. El experimento estudia almacenamiento distribuido y recuperacion, pero no compresion.

Cada una de las cinco imagenes permanece visible durante 25 pasos. La senal `SAVE` se activa solamente durante la imagen seleccionada, por lo que las otras cuatro funcionan como distractores y no modifican la memoria. Despues de los 125 pasos de presentacion, los pixeles de entrada se ponen en cero y el canal de comunicacion se reemplaza por ruido gaussiano,

\[
h\sim\mathcal{N}(0,0.5^2).
\]

La memoria regional se conserva sin modificaciones. A continuacion, la senal `RECALL` se activa durante 25 pasos. En esta fase, el sistema ya no observa la imagen original y las nuevas propuestas de escritura se ignoran. La reconstruccion depende de la memoria persistente, de los pesos aprendidos, de la identidad local de cada celula y de una nueva dinamica de comunicacion que comienza desde el ruido.

El entrenamiento realiza 500 actualizaciones de Adam con lotes de ocho episodios y una tasa de aprendizaje efectiva de 0,001. Esto equivale aproximadamente a 4,000 episodios de entrenamiento. La funcion objetivo es

\[
\mathcal{L}=\mathcal{L}_{\mathrm{BCE}}^{\mathrm{deep}}
+0.5\mathcal{L}_{\mathrm{Dice}}
+\mathcal{L}_{\mathrm{contrastiva}}
+0.05H(M).
\]

La entropia cruzada binaria ponderada asigna mayor peso a los pixeles positivos para compensar el predominio del fondo. Esta perdida se aplica a los ultimos seis pasos de recuerdo con pesos linealmente crecientes. La perdida Dice favorece el solapamiento entre la reconstruccion y el objetivo. La perdida contrastiva compara cada reconstruccion con todos los objetivos del lote y premia que se parezca mas a su propia imagen que a las demas. Este termino busca evitar que el sistema produzca el mismo digito promedio en todos los episodios. Finalmente, la penalizacion de entropia favorece valores de memoria cercanos a los extremos del intervalo continuo.

<!-- ESPACIO PARA FIGURA 1: esquema PRESENTACION -> SAVE -> DISRUPCION -> RECALL -->

![Dashboard del protocolo de memoria](codigo/artifacts_500_contrast/gifs/dashboard_contrast.gif)

Figura 1. Protocolo experimental. El sistema observa cinco imagenes, actualiza la memoria solamente durante la imagen marcada con `SAVE`, reemplaza las comunicaciones por ruido y reconstruye la imagen seleccionada durante `RECALL`.

### Evaluacion

El desempeno se evalua en la primera actualizacion y despues cada 50 actualizaciones. En cada punto se generan cuatro lotes frescos de ocho episodios, obteniendo 32 episodios de evaluacion. Estas secuencias no corresponden al lote utilizado en la actualizacion, pero se muestrean del mismo conjunto `x_train`. Por ello, la evaluacion mide el desempeno sobre episodios nuevos del mismo conjunto y no sobre un conjunto de prueba independiente.

La reconstruccion se binariza con un umbral de 0.5. Se calcula la exactitud por pixel y la interseccion sobre union,

\[
\operatorname{IoU}=\frac{|\hat{Y}\cap Y|}{|\hat{Y}\cup Y|}.
\]

La IoU evalua el solapamiento de la forma reconstruida. La exactitud por pixel se utiliza como medida complementaria, aunque puede aumentar debido a la gran cantidad de pixeles de fondo. Tambien se registra la media de las activaciones de memoria. Aunque el archivo de resultados denomina esta medida `memory_ones_ratio`, la memoria es continua y el valor no representa literalmente una proporcion de bits iguales a uno.

## 4. Resultados

La Tabla 1 muestra la evolucion de las metricas durante el entrenamiento. La IoU aumenta de 0,0421 en la primera actualizacion a 0,4488 en la actualizacion 50. En la actualizacion 200 alcanza 0,6990 y en la actualizacion 500 llega a 0,8715. La exactitud por pixel aumenta de 0,8166 a 0,9830. El checkpoint de la actualizacion 500 presenta la mayor IoU registrada en la corrida.

Tabla 1. Resultados durante el entrenamiento del automata celular neural.

| Actualizacion | Perdida de entrenamiento | Exactitud por pixel | IoU | Media de memoria |
|---:|---:|---:|---:|---:|
| 1 | 4,0008 | 0,8166 | 0,0421 | 0,4914 |
| 50 | 3,2236 | 0,8412 | 0,4488 | 0,5393 |
| 100 | 1,9225 | 0,9105 | 0,5974 | 0,6603 |
| 150 | 1,5246 | 0,9305 | 0,6397 | 0,6382 |
| 200 | 1,2195 | 0,9532 | 0,6990 | 0,6364 |
| 250 | 0,7382 | 0,9666 | 0,7737 | 0,6389 |
| 300 | 1,2296 | 0,9616 | 0,7670 | 0,6274 |
| 350 | 0,8226 | 0,9668 | 0,7854 | 0,6008 |
| 400 | 0,7493 | 0,9695 | 0,8086 | 0,6094 |
| 450 | 0,8678 | 0,9787 | 0,8507 | 0,6339 |
| 500 | 0,6392 | 0,9830 | 0,8715 | 0,6185 |

La IoU constituye la medida mas informativa porque exige que los pixeles positivos de la reconstruccion coincidan con la forma del objetivo. La exactitud por pixel puede estar parcialmente inflada por el fondo negro. Sin embargo, la combinacion de IoU 0,8715 y exactitud 0,9830 indica que la reconstruccion final conserva gran parte de la estructura espacial de la imagen seleccionada.

El valor de perdida registrado en cada fila corresponde al lote de entrenamiento de esa actualizacion. En contraste, la exactitud, la IoU y la media de memoria corresponden al promedio de los cuatro lotes frescos de evaluacion. Por esta razon, la perdida no debe interpretarse como una metrica de evaluacion independiente.

<!-- ESPACIO PARA FIGURA 2: codigo/artifacts_500_contrast/gifs/recall_examples_exp2.gif -->

![Ejemplos de reconstruccion durante recall](codigo/artifacts_500_contrast/gifs/recall_examples_exp2.gif)

Figura 2. Evolucion del recuerdo en cuatro episodios. La imagen objetivo aparece a la izquierda y la salida del automata a la derecha. Despues de eliminar la entrada visual y corromper la comunicacion, la forma se estabiliza progresivamente durante los 25 pasos de `RECALL`.

<!-- ESPACIO PARA FIGURA 3: codigo/artifacts_500_contrast/plots/training_metrics.png -->

![Metricas de entrenamiento](codigo/artifacts_500_contrast/plots/training_metrics.png)

Figura 3. Evolucion de la perdida, la exactitud por pixel y la activacion media de la memoria durante 500 actualizaciones. La medida denominada `Memory Ones Ratio` representa la media de valores continuos de memoria.

## 5. Discusion

El sistema no clasifica los digitos ni recibe sus etiquetas. La capacidad estudiada es mas elemental: una experiencia marcada como relevante modifica un estado persistente y ese estado condiciona una conducta posterior. Ante la misma senal `RECALL`, la respuesta cambia segun la imagen que recibio `SAVE`. Esta dependencia de la historia permite discutir el experimento como un modelo minimo de memoria y cognicion basal.

La politica de escritura puede describirse como colectiva en un sentido regional. Ninguna celula determina por si sola el contenido persistente. Cada region combina las propuestas de 16 celulas y actualiza gradualmente un registro compartido. Sin embargo, este mecanismo no emerge de manera autonoma: el promedio se encuentra definido por la arquitectura y la senal `SAVE` determina externamente cuando puede escribirse.

La perturbacion tampoco se aplica a toda la memoria del sistema. Se reemplaza el estado de comunicacion, mientras que la memoria regional permanece protegida. Por esta razon, el resultado no demuestra que la memoria pueda recuperarse despues de ser destruida. Demuestra que separar un estado persistente de un estado dinamico permite conservar informacion mientras la comunicacion es alterada.

Durante `RECALL`, la imagen no se obtiene mediante una lectura directa unica. Las celulas utilizan la memoria junto con una nueva dinamica de mensajes para producir la reconstruccion durante 25 pasos. No obstante, el experimento no incluye una ablacion que permita determinar cuanto de la reconstruccion depende de la comunicacion recurrente y cuanto puede obtenerse directamente de la memoria regional y la identidad de cada posicion.

La palabra autoorganizacion debe utilizarse con precision. El patron no es generado por un decoder central que emite directamente 784 pixeles. Durante `RECALL`, la salida aparece mediante la dinamica recurrente de las celulas. Sin embargo, la arquitectura, las regiones, las senales `SAVE` y `RECALL`, la identidad de los slots y la funcion de perdida fueron definidas externamente. La autoorganizacion describe la forma en que se ejecuta la solucion aprendida, no la ausencia de diseno.

La arquitectura tambien proporciona una ruta de almacenamiento favorable. La memoria contiene 784 valores continuos para una imagen de 784 pixeles y cada celula conoce su posicion exacta dentro de la region. Por ello, el resultado demuestra almacenamiento regional selectivo, pero no compresion ni una memoria que haya emergido sin estructura previa.

Las metricas proceden de imagenes del conjunto de entrenamiento, aunque se utilizan episodios frescos. Solo se conserva una corrida del modelo ganador y no se reportan intervalos de confianza, analisis por clase ni replicas con diferentes semillas. Ademas, la robustez se evalua con un unico nivel de ruido. Para estudiar la estabilidad del mecanismo seria necesario repetir el entrenamiento, utilizar `x_test`, anular o permutar la memoria y evaluar distintos niveles de perturbacion.

Este trabajo se plantea como un experimento exploratorio de pequena escala. Su contribucion no consiste en demostrar cognicion autonoma, sino en proporcionar un mecanismo observable para discutir como memoria, coordinacion local y conducta dependiente de la experiencia pueden coexistir en una arquitectura distribuida.

## 6. Conclusiones

El automata celular neural aprendio a almacenar una imagen seleccionada entre cinco en una memoria regional compartida y a reconstruirla despues de retirar la entrada visual y sustituir las comunicaciones por ruido. El modelo alcanzo una IoU de 0,8715 y una exactitud por pixel de 0,9830.

Desde la perspectiva de la cognicion basal, el resultado muestra que una conducta dependiente de la experiencia puede apoyarse en registros compartidos y en la coordinacion de unidades locales. La memoria es el componente que permanece mientras cambia el estado de comunicacion. Su contenido se construye a partir del promedio de las propuestas de varias celulas y se utiliza posteriormente durante el recuerdo.

Sin embargo, las senales de control, las regiones, la operacion de promedio y la estructura de memoria fueron proporcionadas externamente. De esta manera, el modelo ofrece un ejemplo computacional de memoria colectiva regional.