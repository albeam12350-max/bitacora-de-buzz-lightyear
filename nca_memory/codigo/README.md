# NCA con memoria regional

Esta carpeta contiene solamente la version ganadora del experimento: `artifacts_500_contrast`, que es la misma version utilizada por la Web UI.

El modelo observa cinco imagenes MNIST, guarda una de ellas en memoria regional, reemplaza el canal de comunicacion por ruido y reconstruye la imagen guardada durante `RECALL`.

Resultado final preservado:

- IoU: `0.8715`
- Exactitud por pixel: `0.9830`
- Checkpoint: `artifacts_500_contrast/checkpoints/ckpt-500`

## Instalacion

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

MNIST se descarga automaticamente la primera vez.

## Abrir la Web UI

```bash
python web_ui/app.py
```

Abrir en el navegador:

```text
http://127.0.0.1:5000
```

La interfaz carga automaticamente el checkpoint `ckpt-500`.

Flujo recomendado:

1. Dibujar varias imagenes.
2. Marcar una con `GUARDAR`.
3. Usar 25 pasos por imagen.
4. Usar 25 pasos de recall.
5. Mantener `mem leak = 0.30`.
6. Mantener `ruido = 0.50`.
7. Ejecutar `Presentar & Guardar`, `Disrumpir comms` y `Recall`.

## Regenerar la grafica de resultados

```bash
python plot_results.py
```

Salida:

```text
artifacts_500_contrast/plots/training_metrics.png
```

## Generar el dashboard GIF

```bash
python make_dashboard_gif.py \
  --artifact-dir artifacts_500_contrast \
  --ckpt ckpt-500 \
  --num-images 5 \
  --steps-per-image 25 \
  --recall-steps 25 \
  --noise-std 0.5 \
  --mem-leak 0.3 \
  --save-image-index 2 \
  --out artifacts_500_contrast/gifs/dashboard_recreated.gif
```

## Reentrenar la version ganadora

```bash
python run.py \
  --epochs 500 \
  --batch-size 8 \
  --lr 0.001 \
  --save-interval 50 \
  --steps-per-image 25 \
  --num-images 5 \
  --recall-steps 25 \
  --noise-std 0.5 \
  --mem-leak 0.3 \
  --contrast-weight 1.0 \
  --contrast-temp 0.5 \
  --artifact-dir artifacts_reproduced \
  --output artifacts_reproduced/results_500.json
```

La tasa de aprendizaje `0.001` es la que esta almacenada en el checkpoint ganador.

## Estructura

```text
run.py                       entrenamiento
model.py                     arquitectura y memoria regional
plot_results.py              grafica a partir del JSON preservado
make_dashboard_gif.py        visualizacion animada
web_ui/                      demo interactiva
artifacts_500_contrast/      checkpoint, resultados, plots y GIFs ganadores
```

No se incluyen las variantes fallidas o intermedias del experimento.
