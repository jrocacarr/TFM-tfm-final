# Predicción de la gravedad e impacto de brotes epidémicos

Proyecto de investigación del TFM. El repositorio contiene dos líneas complementarias:

1. Construcción de índices descriptivos de impacto epidemiológico y vulnerabilidad contextual.
2. Predicción de mortalidad reportada futura mediante modelos clásicos y redes neuronales, con evaluación temporal, geográfica e interpretabilidad.

## Alcance y definiciones

- **IES**: índice de impacto epidemiológico-sanitario, basado en transmisibilidad y mortalidad. La dimensión clínica se analiza como extensión cuando la cobertura lo permite.
- **VSE**: componente de vulnerabilidad socioeconómica, construido con indicadores demográficos, económicos y de condiciones de vida.
- **IGC**: combinación del IES y el VSE con ponderación principal 0,75/0,25 y análisis de sensibilidad.

En la implementación actual, el VSE no incorpora todavía un componente climático explícito. Las variables climáticas se conservan en el panel y se utilizan como predictores contextuales en los experimentos predictivos. No debe describirse el IGC actual como un índice climático y socioeconómico completo.

Los objetivos predictivos mensuales y semanales son proxies de mortalidad reportada futura. No son escalas clínicas universales de gravedad ni deben interpretarse como medidas causales.

## Estructura

```text
.
├── configs/                 # Configuraciones de fuentes y experimentos
├── data/                    # Datos locales (no versionados)
├── docs/                    # Diccionario y decisiones metodológicas
├── notebooks/               # Auditoría, índices y experimentos
├── scripts/                 # Puntos de entrada ejecutables
├── src/epipred/             # Código modular
├── tests/                   # Pruebas unitarias
├── models/                  # Checkpoints (no versionados)
└── results/                 # Métricas y figuras (no versionadas)
```

## Instalación

Se recomienda Python 3.10 o 3.11 y un entorno virtual:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Ejecución

Ejecuta los comandos desde la raíz del repositorio:

```bash
# Pruebas unitarias
pytest -q

# Modelos clásicos semanales
python -m scripts.train_weekly_baselines

# Deep learning: MLP, GRU, LSTM y Transformer
python -m scripts.train_deep_learning

# Añadir validación geográfica LORO
python -m scripts.train_deep_learning --loro

# Tree SHAP y Gradient SHAP
python -m scripts.run_shap

# Transfer learning (requiere datos de destino y checkpoints compatibles)
python -m scripts.train_transfer_learning
```

Los scripts requieren los paneles locales descritos en `data/README.md`. El entrenamiento profundo guarda checkpoints en `models/` y métricas/predicciones en `results/`; estos artefactos no se suben a Git.

## Reproducibilidad y límites

- Las particiones temporales, purgas, predictores y objetivos se definen en `configs/`.
- Los imputadores y escaladores se ajustan solo con datos de entrenamiento.
- La transferencia se ejecuta únicamente cuando existen datos armonizados y checkpoints compatibles en arquitectura, variables, orden y dimensiones.
- SHAP describe contribuciones al comportamiento del modelo; no demuestra causalidad.
- Las fuentes, cobertura, transformaciones y decisiones están documentadas en `data/README.md` y `docs/`.
