# Experimentos de retencion en MNIST

Esta carpeta contiene el codigo necesario para reproducir dos experimentos:

1. **Experimento 1:** 450 checkpoints reciben 500 actualizaciones en B=45 grados y 500 actualizaciones independientes en C=90 grados.
2. **Experimento 2:** 100 inicializaciones independientes se entrenan hasta alcanzar al menos 90% en A, B y C. Las adaptaciones a B y C utilizan EWC.

Tambien se incluyen las tablas originales en `results/` para regenerar inmediatamente las dos figuras sin volver a entrenar.

## Instalacion

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

MNIST se descarga automaticamente la primera vez.

## Regenerar las figuras con los datos incluidos

```bash
python run.py plots
```

Salidas:

```text
figures/retention_experiment1.png
figures/retention_experiment2.png
```

Resultados esperados:

- Experimento 1: Pearson aproximado de `0.753`, `n=450`.
- Experimento 2: Pearson aproximado de `0.232`, `n=100`.

## Reproducir el Experimento 1

El experimento tiene tres metodos y cinco poblaciones. Ejecutar las 15 combinaciones:

```bash
python run.py --device auto experiment1 --method random_restarts --population 0
python run.py --device auto experiment1 --method snapshots --population 0
python run.py --device auto experiment1 --method repulsive --population 0
```

Repetir con `--population 1`, `2`, `3` y `4`.

Cada comando:

1. Entrena los checkpoints en A=0 grados.
2. Adapta una copia de cada checkpoint a B=45 grados durante 500 actualizaciones.
3. Adapta otra copia del mismo checkpoint a C=90 grados durante 500 actualizaciones.
4. Guarda los JSON en `results/` y los checkpoints en `checkpoints/`.

Cuando terminen las 15 combinaciones:

```bash
python run.py consolidate1
python run.py plots
```

## Reproducir el Experimento 2

Se puede ejecutar en un solo bloque:

```bash
python run.py --device auto experiment2 --start 0 --count 100
```

O en diez bloques, que pueden ejecutarse en paralelo:

```bash
python run.py --device auto experiment2 --start 0 --count 10
python run.py --device auto experiment2 --start 10 --count 10
# continuar con 20, 30, ..., 90
```

Cuando terminen todos los bloques:

```bash
python run.py aggregate2
python run.py plots
```

Cada modelo del Experimento 2:

1. Se entrena en A hasta alcanzar al menos 90% de exactitud.
2. Desde esos pesos se adapta a B con EWC hasta alcanzar al menos 90%.
3. Se restauran los pesos de A y se adapta a C con EWC hasta alcanzar al menos 90%.
4. Se mide la retencion de A en ambos casos.

## Estructura

```text
run.py          comandos para ejecutar y graficar
src/            implementacion de modelos, datos, entrenamiento y EWC
configs/        hiperparametros
results/        tablas incluidas y resultados de nuevas corridas
figures/        plots generados
```

Las dos adaptaciones siempre parten del mismo checkpoint A. No se realiza una secuencia A -> B -> C.
