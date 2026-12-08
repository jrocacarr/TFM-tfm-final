# Predicción epidemiológica: implementación y resultados del TFM

Repositorio de trabajo del TFM de Joan Roca Carreira. Contiene dos líneas relacionadas:
1. Construcción de índices descriptivos de impacto epidemiológico y vulnerabilidad contextual.
2. Predicción de mortalidad reportada futura mediante modelos clásicos y redes neuronales, con evaluación temporal, geográfica e interpretabilidad.

## Alcance y definiciones

- **IES**: índice de impacto epidemiológico-sanitario, basado en transmisibilidad y mortalidad. La dimensión clínica se analiza como extensión cuando la cobertura lo permite.
- **VSE**: componente de vulnerabilidad socioeconómica, construido con indicadores demográficos, económicos y de condiciones de vida.
- **IGC**: combinación del IES y el VSE con ponderación principal 0,75/0,25 y análisis de sensibilidad.

El VSE implementado no incorpora todavía un componente climático explícito. Las variables climáticas disponibles se han estudiado como contexto/predictores, pero no existe un panel global completo. El IGC no debe describirse como un índice climático-socioeconómico completo.

Los objetivos predictivos mensuales y semanales son proxies de mortalidad reportada futura; no son escalas clínicas universales ni medidas causales.

## Estructura compacta

```text
.
├── Memòria/                 # Memoria LaTeX y recursos UOC
├── configs/                 # Configuraciones de fuentes y experimentos
├── data/                    # Datos locales (no versionados)
├── docs/                    # Diccionario de datos y decisiones metodológicas
├── notebooks/               # Cuadernos ordenados, con outputs cuando existen
├── scripts/                 # Puntos de entrada ejecutables
├── src/epipred/             # Código Python modular
├── tests/                   # Pruebas unitarias
├── models/                  # Checkpoints locales (no versionados)
└── results/                 # Métricas y figuras generadas localmente
```

## Cuadernos

| Cuaderno | Contenido |
|---|---|
| `00_auditoria_i_preparacio_panel.ipynb` | Auditoría ejecutada de fuentes y calidad del panel; outputs conservados. |
| `01_pipeline_predictiu.ipynb` | Ingesta, EDA, baselines, deep learning, SHAP y plantilla de transfer learning; consolida los antiguos cuadernos 01–06. |
| `02_construccio_indexs_gravetat.ipynb` | Construcción y sensibilidad de los índices IES, VSE e IGC; outputs conservados. |
| `03_experiment_setmanal_complementari.ipynb` | Construcción y análisis del panel semanal complementario; outputs conservados. |
| `04_transfer_learning_influenza_a_v3.ipynb` | Experimento final V3 COVID-19 → influenza A y diagnósticos por país; outputs relevantes conservados. |

Los ficheros originales `Untitled*.ipynb` se han retirado de la raíz: el primero era una utilidad local de inspección/copia de archivos; del segundo se ha conservado el experimento final V3 y sus diagnósticos, excluyendo pruebas preliminares V1/V2 y trazas de progreso por minibatch. Se mantienen los resúmenes por época, métricas finales y gráficos.

## Resultados principales

- **COVID-19, holdout temporal:** XGBoost epidemiológico MAE = 0,4729; Transformer epidemiológico MAE = 0,4882 (mejor modelo profundo reportado).
- **COVID-19, LORO:** Transformer epidemiológico MAE global agrupado = 0,3634 y MAE macro por país = 0,3628. XGBoost contextual obtiene el mejor RMSE global agrupado = 0,9016.
- **Influenza A, test temporal:** fine-tuning completo MAE = 60,792 y RMSE = 768,029; el modelo scratch obtiene MAE = 61,150. Persistencia mantiene el mejor RMSE global = 633,160.

Las métricas dependen de la tarea y la ponderación: no hay un único modelo ganador en todas las regiones y métricas. Consulta la memoria y el cuaderno 04 para las limitaciones e interpretación.

## Instalación

Se recomienda Python 3.10 o 3.11:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Reproducción

Ejecuta Jupyter desde la raíz del repositorio. Los cuadernos con outputs permiten consultar los resultados ya obtenidos; volver a ejecutar las celdas de entrenamiento puede requerir tiempo de cálculo y volverá a entrenar los modelos.

Los datos originales no se incluyen en el repositorio por tamaño y condiciones de uso. Sigue `data/README.md` para prepararlos. Los checkpoints tampoco se incluyen por defecto; el cuaderno 04 necesita el checkpoint fuente `models/deep_transformer_epidemiological.pt` además de los datos de influenza A.

Comandos habituales:

```powershell
pytest -q
python -m scripts.train_weekly_baselines
python -m scripts.train_deep_learning
python -m scripts.train_deep_learning --loro
python -m scripts.run_shap
python -m scripts.train_transfer_learning
```

Las particiones, purgas, predictores y objetivos se definen en `configs/`. Imputadores y escaladores se ajustan solo con train. SHAP describe contribuciones del modelo, no causalidad.

## Memoria LaTeX

El archivo principal es `Memòria/memoria.tex`. La clase `TFUOC.cls` y los recursos gráficos/licencias se mantienen en el mismo directorio. Consulta `Memòria/README.md` para la compilación.
