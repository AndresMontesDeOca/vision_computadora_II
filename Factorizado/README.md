# Detección y Clasificación de Jugadores en Counter-Strike en Tiempo Real Mediante Optimización Empírica de YOLOv11

**Trabajo Práctico Final — Visión por Computadora II**  
*Especialización en Inteligencia Artificial (CEIA) — Facultad de Ingeniería, Universidad de Buenos Aires (FIUBA)*

**Autores:**
- **Juan Sebastián Bonals** (`jsbonals@gmail.com`)
- **Jose Andres Montes de Oca** (`amontesdeoca1982@gmail.com`)
- **Federico Santiago Fontanari** (`federicofontanari@gmail.com`)

---

## 1. Objetivo del Proyecto

Diseñar, validar y optimizar empíricamente un detector de objetos en tiempo real basado en **Ultralytics YOLOv11** capaz de localizar y clasificar agentes **Counter-Terrorist (`CT`)** y **Terrorist (`T`)** en escenas de *Counter-Strike* bajo condiciones competitivas ($\ge 144\text{ FPS}$, latencia por cuadro $< 6.94\text{ ms}$ evaluada estrictamente con $\text{batch}=1$).

El repositorio implementa de forma modular y reproducible (sin dependencias de rutas locales ni de Google Drive) la metodología experimental en embudo de tres etapas presentada en el informe IEEE:

1. **Etapa 1 — Selección de Escala Arquitectónica:** Comparativa de las cinco variantes preentrenadas (`YOLOv11n`, `11s`, `11m`, `11l`, `11x`), seleccionando **`YOLOv11s`** (`52.03% mAP@50-95` a `161.9 FPS`).
2. **Etapa 2 — Aprendizaje por Transferencia:** Contraste controlado entre **`Fine-Tuning (COCO)`** y **`Random Initialization`** sobre `YOLOv11s` (`+1.88 pp` en `mAP@50-95`, `+4.13 pp` en *Recall* y `-51.9%` en tiempo de entrenamiento).
3. **Etapa 3 — Ablación de Aumentación de Datos en Dominio FPS:** Evaluación aislada de siete configuraciones adaptadas a FPS. **`Escala/FOV`** (`scale=0.75`, `translate=0.20`) resulta la única estrategia con mejora integral, alcanzando **`52.69% mAP@50-95`**, **`95.81% mAP@50`** y **`94.17% F1-Score`** a **`162.5 FPS` (`6.15 ms/cuadro`)** sin sobrecosto en inferencia.

### Resumen de Hitos Principales (`Test`, `batch = 1`, RTX 4070 FP32)

| Hito del Pipeline | Precision (%) | Recall (%) | F1-Score (%) | mAP@50 (%) | mAP@50-95 (%) | Latencia (ms) | FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `YOLOv11n` (Fine-Tuning) | 92.95 | 88.62 | 90.74 | 93.91 | 50.45 | 3.91 | 255.5 |
| `YOLOv11s` (Random Initialization) | 92.67 | 88.48 | 90.52 | 93.01 | 50.15 | 5.83 | 171.5 |
| `YOLOv11s` (Fine-Tuning, Baseline) | 93.57 | 92.61 | 93.09 | 94.81 | 52.03 | 6.18 | 161.9 |
| **`YOLOv11s + Escala/FOV` (Ganador)** | **95.92** | **92.49** | **94.17** | **95.81** | **52.69** | **6.15** | **162.5** |

---

## 2. Estructura del Proyecto

```text
Factorizado/
├── README.md                          # Documentación e instrucciones de ejecución
├── requirements.txt                   # Dependencias reproducibles (Local y Google Colab)
├── .env.example                       # Plantilla para ROBOFLOW_API_KEY
├── configs/
│   └── experiments.yaml               # Hiperparámetros de las 3 etapas (seed=42, imgsz=640)
├── weights/
│   └── yolo11s_escala_fov_best.pt     # Peso entrenado del modelo ganador incluido (~18.3 MB)
├── results/                           # Métricas y curvas precomputadas de referencia
│   ├── benchmark_etapa1_etapa2.csv
│   ├── benchmark_etapa3_ablation.csv
│   ├── ganador_diagnostico.json
│   └── history/                       # Historiales por época (Etapas 1, 2 y 3)
├── src/                               # Módulos reutilizables de Python
│   ├── utils.py                       # Semillas, hardware (CUDA/CPU) y configuración
│   ├── dataset.py                     # Descarga Roboflow, YAML portable multi-SO y EDA
│   ├── trainer.py                     # Entrenamiento controlado de experimentos YOLOv11
│   ├── evaluator.py                   # Evaluación en Test (batch=1) + CUDA Graph / Event
│   └── plots.py                       # Figuras científicas en estilo IEEE (% y pp)
└── scripts/                           # Punto de entrada por línea de comandos (CLI)
    ├── 01_download_and_eda.py         # Descarga/verifica dataset + auditoría EDA + Figura 1
    ├── 02_train_stages_1_2.py         # Entrena Etapa 1 (escalas) y Etapa 2 (inicialización)
    ├── 03_train_stage_3_ablation.py   # Entrena Etapa 3 (ablación de aumentación FPS)
    ├── 04_evaluate_benchmark.py       # Evalúa en vivo el modelo ganador en Test (batch=1)
    ├── 05_generate_paper_figures.py   # Regenera todas las figuras del paper en outputs/figures/
    └── 06_demo_inference.py           # Inferencia visual sobre muestras de Test o video .mp4
```

---

## 3. Conjunto de Datos (Dataset)

Se utiliza el dataset público **Counter Strike (`v1`)** alojado en Roboflow Universe (licencia CC BY 4.0):
- **Enlace directo:** https://universe.roboflow.com/counter-strike-uovxc/counter-strike-h9y80
- **Composición:** `3681` imágenes (`640×640`) y `4919` instancias anotadas (`CT` y `T`), divididas en `Train` (`2577`), `Validation` (`736`) y `Test` (`368`).

### Dos formas de obtener el dataset:
1. **Automática vía API (recomendada):** copie `.env.example` a `.env` colocando su `ROBOFLOW_API_KEY` gratuita de Roboflow (o pásela con `--api-key TU_KEY` al ejecutar `01_download_and_eda.py`). El script lo descargará automáticamente en `data/Counter-Strike-1/`.
2. **Manual desde navegador (sin API key en código):** descargue la versión **v1** en formato **YOLOv11** desde el enlace anterior y descomprímala en `Factorizado/data/Counter-Strike-1/`.

> El módulo `src/dataset.py` genera automáticamente un archivo `data_portable.yaml` con rutas absolutas adaptadas al sistema operativo actual, garantizando compatibilidad directa entre Windows, Linux, macOS y Google Colab.

---

## 4. Instalación y Ejecución Paso a Paso

### Opción A — Ejecución Local (Windows / Linux / macOS)

```bash
# 1. Ubicarse en la carpeta Factorizado
cd Factorizado

# 2. Crear y activar entorno virtual
python -m venv .venv
# En Windows (PowerShell):
.venv\Scripts\Activate.ps1
# En Linux / macOS:
# source .venv/bin/activate

# 3. Instalar dependencias
pip install -r requirements.txt
```

### Opción B — Ejecución en Google Colab

En una celda de Google Colab (con entorno de ejecución **GPU T4** recomendado):

```bash
!git clone https://github.com/AndresMontesDeOca/vision_computadora_II.git
%cd vision_computadora_II/Factorizado
!pip install -q -r requirements.txt
```

---

## 5. Guía Rápida de Comandos

Como el repositorio ya incluye el peso ganador (`weights/yolo11s_escala_fov_best.pt`) y los CSVs de resultados (`results/`), **no es necesario esperar horas de reentrenamiento** para verificar métricas, figuras o inferencia:

### A. Verificación rápida para corrección (toma menos de 1 minuto)

```bash
# 1) Regenerar todas las figuras del paper en outputs/figures/ (.png y .pdf)
python scripts/05_generate_paper_figures.py

# 2) Descargar/verificar el dataset y ejecutar el Análisis Exploratorio (EDA)
python scripts/01_download_and_eda.py --api-key TU_ROBOFLOW_API_KEY

# 3) Evaluar en vivo el modelo ganador sobre las 368 imágenes de Test (batch=1, conf=0.49)
python scripts/04_evaluate_benchmark.py

# 4) Generar predicciones visuales en Test (o procesar un video .mp4 propio para la Demo)
python scripts/06_demo_inference.py
python scripts/06_demo_inference.py --source ruta/a/video_partida.mp4 --max-seconds 120
```

### B. Reproducción completa de los entrenamientos desde cero (opcional)

```bash
# Etapa 1 (5 escalas: yolo11n, yolo11s, yolo11m, yolo11l, yolo11x)
python scripts/02_train_stages_1_2.py --stage 1

# Etapa 2 (Fine-Tuning desde COCO vs. Random Initialization sobre YOLOv11s)
python scripts/02_train_stages_1_2.py --stage 2

# Etapa 3 (Ablación de las 7 estrategias de aumentación de datos; o elegir una puntual)
python scripts/03_train_stage_3_ablation.py --strategies aug_escala
python scripts/03_train_stage_3_ablation.py
```
