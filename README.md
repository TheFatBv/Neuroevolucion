# Neuroevolución — T-Rex Runner

Proyecto colaborativo de **neuroevolución** aplicado al juego del dinosaurio (T-Rex Runner), entrenando un perceptrón multicapa (MLP `3-4-1`) mediante **Algoritmo Genético (GA)** y **Optimización por Enjambre de Partículas (PSO)** sin retropropagación.

## Estructura del proyecto

```text
Neuroevolucion/
├── src/
│   ├── bridge/          # Simulador headless determinista (TRexEnv) y evaluador multi-semilla
│   ├── nn/              # Red neuronal artificial MLP (3-4-1, 21 parámetros) en Python puro
│   ├── metaheuristics/  # Implementación de GA, PSO y función objetivo TRexObjective
│   └── experiments/     # Runner comparativo (GA vs. PSO), evaluación antes/después y gráficas SVG
├── tests/               # Pruebas unitarias y de integración (unittest)
├── viewer/              # Visor web interactivo para observar el agente entrenado en t-rex-runner
├── results/             # Modelos JSON entrenados, métricas, CSV y gráficas SVG generadas
├── t-rex-runner/        # Código base del juego original (sin modificaciones)
├── Especificacion_Neuroevolucion.md
├── .gitignore
└── README.md
```

> Toda la lógica de neuroevolución se desarrolla fuera de `t-rex-runner/` para mantener una separación clara entre el código de terceros y el desarrollo propio del proyecto.

## Cómo ejecutar

### 1. Ejecutar pruebas unitarias e integración
```bash
python -m unittest discover -s tests -v
```

### 2. Ejecutar experimentos (GA vs. PSO, 5 ejecuciones independientes)
```bash
python -m src.experiments
```
Esto genera en `results/` los mejores modelos (`best_ga_mlp.json`, `best_pso_mlp.json`), historiales, `summary.md`, `summary.json`, `history_comparison.csv` y las gráficas SVG de convergencia y comparación antes vs. después.

Puedes ajustar los parámetros desde CLI, por ejemplo:
```bash
python -m src.experiments --runs 5 --population 30 --generations 30 --budget 900 --max-ticks 10000
```

### 3. Abrir el visor web del agente entrenado
Levanta un servidor HTTP local desde la raíz del proyecto:
```bash
python -m http.server 8000
```
Luego abre:
- Visor con piloto automático (antes y después del entrenamiento): `http://localhost:8000/viewer/`
- Juego base original: `http://localhost:8000/t-rex-runner/`

## Flujo de trabajo en equipo

1. Crea una rama nueva por cada funcionalidad o experimento (`git checkout -b feature/nombre`).
2. Realiza tus commits con mensajes descriptivos.
3. Sube tu rama y abre un *Pull Request* hacia `main`.

## Atribución y licencia del código base

El directorio [`t-rex-runner/`](t-rex-runner/) contiene el código base extraído de [wayou/t-rex-runner](https://github.com/wayou/t-rex-runner) (originalmente extraído del código fuente de Chromium por `@liuwayong`), distribuido bajo la **BSD 3-Clause License**.

- Consulta [`t-rex-runner/LICENSE`](t-rex-runner/LICENSE) para los términos completos y avisos de copyright (`Copyright (c) 2022, 牛さん` y `Copyright (c) 2014 The Chromium Authors`).
