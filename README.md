# Predicción de la gravedad e impacto de brotes epidémicos

Proyecto de investigación del TFM. El repositorio contiene dos líneas
complementarias:

1. Construcción de índices descriptivos de impacto epidemiológico y
   vulnerabilidad contextual.
2. Predicción de mortalidad reportada futura mediante modelos clásicos
   y redes neuronales, con evaluación temporal, geográfica e
   interpretabilidad.

## Alcance y definiciones

El trabajo distingue entre:

- **IES**: índice de impacto epidemiológico-sanitario, basado en
  transmisibilidad y mortalidad. La dimensión clínica se analiza como
  extensión cuando la cobertura lo permite.
- **VSE**: componente de vulnerabilidad socioeconómica, construido con
  indicadores demográficos, económicos y de condiciones de vida.
- **IGC**: combinación del IES y el VSE con ponderación principal
  0,75/0,25 y análisis de sensibilidad.

En la implementación actual, el VSE no incorpora todavía un componente
climático explícito. Las variables climáticas se conservan en el panel
y se utilizan como predictores contextuales en los experimentos
predictivos. No debe describirse el IGC actual como un índice climático
y socioeconómico completo.

Los objetivos predictivos mensuales y semanales son proxies de
mortalidad reportada futura. No son escalas clínicas universales de
gravedad ni deben interpretarse como medidas causales.

## Estructura

```text
.
├── configs/                 # Configuraciones de fuentes y experimentos
├── data/
│   ├── raw/                 # Fuentes originales, no versionadas
│   ├── interim/
│   └── processed/           # Paneles e informes, no versionados
├── docs/                    # Diccionario y decisiones metodológicas
├── Memòria/                 # Memoria del TFM en LaTeX
├── notebooks/               # Auditoría, índices y experimentos
├── scripts/                 # Puntos de entrada ejecutables
├── src/epipred/             # Código modular
├── tests/                   # Pruebas unitarias
├── models/                  # Checkpoints, no versionados
└── results/                 # Métricas y figuras, no versionadas