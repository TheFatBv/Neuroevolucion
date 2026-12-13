# Proyecto final: Neuroevolución

## 1. Objetivo

Desarrollar un agente inteligente basado en una red neuronal artificial (RNA), cuyos pesos y sesgos sean optimizados mediante una metaheurística, con la finalidad de aprender a realizar una tarea dentro de un videojuego sin utilizar retropropagación del error (*backpropagation*).

## 2. Descripción del proyecto

Construir un agente capaz de interactuar de manera autónoma con un videojuego. El agente deberá percibir información del entorno, procesarla mediante una RNA y tomar decisiones que le permitan alcanzar un objetivo. Para optimizar sus pesos y sesgos se deberá implementar un algoritmo genético (GA) o un algoritmo de optimización por enjambre de partículas (PSO). La calidad de cada solución candidata estará determinada por el desempeño del agente.

Flujo general: estado del videojuego → entradas de la RNA → propagación hacia adelante → acción del agente → actualización del entorno. Al finalizar la partida, se calcula la aptitud y la metaheurística utiliza este resultado para generar nuevas configuraciones de pesos y sesgos.

## 3. Selección del videojuego

Seleccionar un videojuego que permita definir las entradas, las acciones y una función objetivo para evaluar al agente. Algunas opciones son:

| Videojuego | Tarea del agente |
| :--- | :--- |
| Dinosaur Game | Saltar obstáculos. |
| Flappy Bird | Atravesar obstáculos. |
| Conducción autónoma | Recorrer una pista. |
| Snake | Recolectar alimentos y evitar colisiones. |
| Pong | Interceptar la pelota. |
| Laberinto | Desplazarse hasta una meta. |

El videojuego puede desarrollarse en JavaScript, Python, Java, C++ o cualquier lenguaje de su preferencia. Se permite usar bibliotecas, frameworks, proyectos de código abierto e IA generativa. Los estudiantes deberán comprender y explicar el código que utilicen. No se evaluará la calidad estética del videojuego.

## 4. Diseño de la red neuronal artificial

Implementar una RNA de tipo perceptrón multicapa (MLP) con una capa de entrada, una capa oculta pequeña y una capa de salida. El número de neuronas dependerá del videojuego seleccionado.

### Ejemplo: Dinosaur Game (arquitectura 3-4-1)

```mermaid
flowchart LR
    subgraph Entrada
        x3((x3))
        x2((x2))
        x1((x1))
    end
    subgraph Oculta
        h4((h4))
        h3((h3))
        h2((h2))
        h1((h1))
    end
    subgraph Salida
        y1((y1))
    end

    x1 --> h1 & h2 & h3 & h4
    x2 --> h1 & h2 & h3 & h4
    x3 --> h1 & h2 & h3 & h4
    h1 & h2 & h3 & h4 --> y1
```

| Variable | Descripción |
| :--- | :--- |
| `x₁` | Distancia horizontal al siguiente obstáculo. |
| `x₂` | Altura del siguiente obstáculo. |
| `x₃` | Velocidad de desplazamiento del videojuego. |

Se recomienda normalizar las entradas. La capa oculta tendrá cuatro neuronas con activación ReLU o tangente hiperbólica. La salida tendrá una neurona con activación sigmoide: si `ŷ ≥ 0.5`, saltar; en otro caso, no saltar. Se podrá modificar la arquitectura justificando las decisiones.

## 5. Representación de las soluciones candidatas

Cada solución candidata representa todos los pesos y sesgos de la RNA. Para la arquitectura propuesta:

| Componente | Cálculo | Parámetros |
| :--- | :--- | :--- |
| Pesos entrada–oculta | `3 × 4` | 12 |
| Sesgos de capa oculta | `4` | 4 |
| Pesos oculta–salida | `4 × 1` | 4 |
| Sesgo de salida | `1` | 1 |
| **Total** | | **21** |

`θ = [w₁, w₂, …, w₁₆, b₁, …, b₅]`. Inicializar los 21 valores reales, por ejemplo, en `[−1, 1]`. En GA, el vector será el cromosoma de un individuo; en PSO, la posición de una partícula en un espacio de 21 dimensiones.

## 6. Definición de la función objetivo

La función objetivo evaluará el desempeño del agente con los parámetros `θ` asignados a la RNA. Para Dinosaur Game se propone maximizar la distancia recorrida y la cantidad de obstáculos superados:

Maximizar:

$$f(\theta) = D + (100 \times O)$$

| Variable | Descripción |
| :--- | :--- |
| `θ` | Vector de pesos y sesgos. |
| `D` | Distancia recorrida. |
| `O` | Cantidad de obstáculos superados. |
| `f(θ)` | Aptitud de la solución candidata. |

Ejemplo: si el agente recorre 850 unidades y supera cinco obstáculos, `f(θ) = 850 + 100(5) = 1350`. El coeficiente 100 es orientativo; se deberán justificar los componentes y ponderaciones de la función objetivo.

| Videojuego | Posible función objetivo |
| :--- | :--- |
| Flappy Bird | Maximizar supervivencia y tuberías superadas. |
| Snake | Maximizar alimentos y penalizar movimientos innecesarios. |
| Conducción autónoma | Maximizar avance sobre la pista y penalizar colisiones. |
| Pong | Maximizar pelotas interceptadas y puntos. |
| Laberinto | Minimizar distancia a la meta y movimientos, recompensando la llegada. |

Establecer un límite de tiempo, movimientos o pasos por partida para evitar evaluaciones indefinidas. Si el entorno es aleatorio, evaluar las soluciones bajo escenarios equivalentes y utilizar la aptitud promedio de varias partidas.

## 7. Implementación de la metaheurística

### Opción A. Algoritmo genético (GA)

Generar una población inicial de vectores reales. Asignar cada vector a una RNA, evaluar al agente y calcular su aptitud. Seleccionar padres, aplicar cruce y mutación, conservar al mejor individuo y formar una nueva población. Repetir la evaluación durante al menos 30 generaciones y recuperar la mejor RNA encontrada.

| Parámetro | Valor sugerido |
| :--- | :--- |
| Población | 30 individuos |
| Generaciones | Al menos 30 |
| Representación | Codificación real |
| Selección | Torneo |
| Cruzamiento | Aritmético o uniforme; probabilidad 0.8 |
| Mutación | Probabilidad 0.1 por gen; perturbación aleatoria |
| Elitismo | Conservar al mejor individuo |

- Cruzamiento aritmético: $H = \alpha P_1 + (1 - \alpha)P_2$, con $\alpha$ entre 0 y 1.
- Mutación: $w'_i = w_i + \varepsilon$, donde $\varepsilon$ es una perturbación aleatoria.

### Opción B. Optimización por enjambre de partículas (PSO)

Inicializar posiciones y velocidades. Asignar cada posición a los parámetros de una RNA, evaluar al agente y calcular su aptitud. Actualizar la mejor posición personal (`pBest`) y global (`gBest`), actualizar las velocidades y posiciones, y repetir al menos 30 iteraciones. Recuperar la mejor RNA encontrada.

| Parámetro | Valor sugerido |
| :--- | :--- |
| Enjambre | 30 partículas |
| Iteraciones | Al menos 30 |
| Inercia (`ω`) | 0.7 |
| Coeficiente cognitivo (`c₁`) | 1.5 |
| Coeficiente social (`c₂`) | 1.5 |
| Posiciones iniciales | Valores aleatorios entre −1 y 1 |
| Velocidades iniciales | Valores aleatorios entre −0.1 y 0.1 |

- Actualización de velocidad: $v_i(t+1) = \omega v_i(t) + c_1 r_1 (\text{pBest}_i - x_i(t)) + c_2 r_2 (\text{gBest} - x_i(t))$.
- Actualización de posición: $x_i(t+1) = x_i(t) + v_i(t+1)$.

Los valores `r₁` y `r₂` son aleatorios en `[0, 1]`. Los hiperparámetros propuestos son orientativos. En ambas alternativas se deberán implementar los mecanismos principales de la metaheurística; no será suficiente utilizar una biblioteca que resuelva automáticamente la optimización.

## 8. Integración del videojuego, la RNA y la metaheurística

| Componente | Responsabilidad |
| :--- | :--- |
| Videojuego | Obtener estado, ejecutar acciones, detectar colisiones y calcular puntuación. |
| RNA | Asignar parámetros y realizar propagación hacia adelante. |
| Metaheurística | Generar soluciones, evaluar aptitud, actualizar soluciones y guardar la mejor RNA. |

Pseudocódigo de la evaluación de una solución candidata:

```text
función evaluarSolucion(solucion):
    asignarPesosYSesgos(RNA, solucion)
    reiniciarVideojuego()
    mientras agente vivo y no se alcance el límite:
        entradas = obtenerEstadoDelVideojuego()
        salida = RNA.predecir(entradas)
        accion = determinarAccion(salida)
        ejecutarAccion(accion)
        actualizarVideojuego()
    fin mientras
    retornar calcularFuncionObjetivo()
```

La metaheurística invocará esta función para evaluar cada solución. Se recomienda ejecutar el entrenamiento sin renderizado gráfico para reducir el tiempo de evaluación.

## 9. Experimentación y análisis de resultados

Ejecutar al menos 30 generaciones (GA) o iteraciones (PSO). Registrar la mejor aptitud de cada generación, la aptitud promedio, la mejor aptitud histórica, el tiempo de optimización y los parámetros de la mejor solución.

Generar una gráfica del comportamiento de la metaheurística durante el proceso de optimización.

> **Figura 1** *(en el documento original)*: Ejemplo ilustrativo de la evolución de la aptitud (*Mejor aptitud histórica* vs. *Aptitud promedio* a lo largo de 30 generaciones/iteraciones); no corresponde a una ejecución real.

Comparar el comportamiento del agente antes y después del entrenamiento:

| Métrica | Antes | Después |
| :--- | :--- | :--- |
| Distancia recorrida | 150 | 2100 |
| Obstáculos superados | 0 | 18 |
| Tiempo de supervivencia | 3 s | 42 s |
| Aptitud | 150 | 3900 |

Los valores son ilustrativos. Evaluar ambas configuraciones bajo las mismas condiciones; se recomienda realizar al menos cinco partidas con cada configuración, utilizando escenarios equivalentes no empleados durante la optimización. No se exige un desempeño perfecto, sino una implementación correcta y un análisis de los resultados.

## 10. Requerimientos mínimos

- Videojuego o entorno de simulación funcional.
- RNA con una capa oculta pequeña y entradas y salidas justificadas.
- Función objetivo y representación de pesos y sesgos justificadas.
- Implementación de GA o PSO; al menos 30 generaciones o iteraciones.
- Gráficas de aptitud y almacenamiento de la mejor RNA.
- Demostración antes y después del entrenamiento y discusión de resultados.

## 11. Uso de herramientas de inteligencia artificial generativa

Se permite usar IA generativa como apoyo para desarrollar el videojuego y la interfaz gráfica, generar código y resolver problemas técnicos. Los estudiantes deberán demostrar que comprenden la solución desarrollada, incluido el código generado por IA.

- Propagación hacia adelante de la RNA.
- Representación de pesos y sesgos y cálculo de la función objetivo.
- Operadores o mecanismos de la metaheurística.
- Integración de la RNA con el videojuego.

El profesor podrá solicitar explicaciones específicas. La generación automática de código no sustituye la comprensión de los conceptos estudiados.

## 12. Entregables

- **Reporte:** descripción del problema, arquitectura, entradas y salidas, función objetivo, representación de soluciones, configuración de la metaheurística, resultados, gráficas y conclusiones.
- **Código fuente:** videojuego, RNA, metaheurística, instrucciones de ejecución y parámetros de la mejor solución.
- **Video demostrativo:** comportamiento antes y después del entrenamiento y proceso de optimización.
- **Presentación y demostración:** ambos integrantes deberán explicar la solución y responder preguntas.

## 13. Criterios de evaluación

| Criterio | Ponderación |
| :--- | :--- |
| Diseño e implementación de la RNA | 15% |
| Representación de soluciones y función objetivo | 15% |
| Implementación de la metaheurística | 25% |
| Integración con el videojuego | 15% |
| Experimentación y análisis de resultados | 15% |
| Reporte, presentación y dominio del proyecto | 15% |
| **Total** | **100%** |

## 14. Actividad adicional para obtener un punto extra

De manera opcional, implementar ambas metaheurísticas (GA y PSO) y comparar experimentalmente su desempeño. Utilizar la misma arquitectura, función objetivo, condiciones de evaluación y presupuesto de evaluaciones de la función objetivo. Realizar al menos cinco ejecuciones independientes por algoritmo.

Comparar la mejor aptitud, aptitud final promedio, desviación estándar, velocidad de convergencia y tiempo de ejecución. El punto extra estará condicionado a la implementación correcta de ambas metaheurísticas, la evidencia experimental y la discusión de resultados.

> **Figura 2** *(en el documento original)*: Ejemplo ilustrativo de curvas promedio de convergencia de GA y PSO (aptitud vs. evaluaciones de la función objetivo). Los valores no corresponden a ejecuciones reales.

---

## Estructura del reporte del proyecto

El reporte deberá documentar el diseño, la implementación y la evaluación del agente inteligente desarrollado mediante neuroevolución. Se deberá considerar la siguiente estructura:

### Introducción

Describir brevemente el contexto del proyecto, el problema que se pretende resolver, el objetivo del agente inteligente y cómo se utilizará la neuroevolución como mecanismo de aprendizaje.

### Descripción del videojuego

Describir el entorno en el que interactuará el agente inteligente, considerando los siguientes aspectos:

- Descripción general del videojuego.
- Reglas y mecánicas del videojuego.
- Objetivo que deberá alcanzar el agente.
- Información disponible del entorno.
- Acciones que puede realizar el agente.
- Condiciones de terminación de una partida.
- Tecnologías utilizadas para su implementación.

Incluir capturas de pantalla del videojuego.

### Diseño de la red neuronal artificial

Describa y justifique la arquitectura de la red neuronal artificial utilizada para controlar el comportamiento del agente.

Considerar los siguientes aspectos:

- Variables de entrada y su significado.
- Normalización de las variables de entrada, cuando corresponda.
- Número de capas y neuronas por capa.
- Funciones de activación utilizadas.
- Variables de salida y su interpretación.
- Mecanismo para determinar las acciones del agente a partir de las salidas de la RNA.
- Número total de pesos y sesgos a optimizar.

Incluir un diagrama de la arquitectura neuronal propuesta.

### Formulación del problema de optimización

Describir cómo se formula el aprendizaje del agente inteligente como un problema de optimización.

#### Representación de las soluciones candidatas

Describir cómo se representan los pesos y sesgos de la RNA mediante un cromosoma, en el caso de GA, o mediante la posición de una partícula, en el caso de PSO.

Incluir un ejemplo de una solución candidata e identificar la correspondencia entre sus elementos y los parámetros de la RNA.

#### Función objetivo

Presentar la expresión matemática de la función objetivo, describir cada una de sus variables y justificar su definición.

Indicar si se trata de un problema de maximización o minimización.

Incluir un ejemplo numérico del cálculo de la aptitud de una solución candidata a partir del desempeño del agente dentro del videojuego.

#### Espacio de búsqueda

Especificar la dimensionalidad del espacio de búsqueda, los límites de los valores de los pesos y sesgos, así como las restricciones consideradas durante el proceso de optimización.

### Diseño e implementación de la metaheurística

Describir la metaheurística seleccionada para optimizar los pesos y sesgos de la RNA.

En caso de utilizar un algoritmo genético (GA), describir:

- Inicialización de la población.
- Evaluación de los individuos.
- Mecanismo de selección.
- Operador de cruzamiento.
- Operador de mutación.
- Mecanismo de reemplazo y elitismo, cuando corresponda.
- Criterio de terminación.

En caso de utilizar optimización por enjambre de partículas (PSO), describir:

- Inicialización de las posiciones y velocidades.
- Evaluación de las partículas.
- Actualización de las mejores posiciones individuales (`pBest`).
- Actualización de la mejor posición global (`gBest`).
- Actualización de velocidades y posiciones.
- Criterio de terminación.

Incluir una tabla con los parámetros utilizados y un pseudocódigo o diagrama de flujo del algoritmo implementado.

### Implementación e integración de la solución

Describir cómo se realizó la integración entre el videojuego, la red neuronal artificial y la metaheurística.

Explicar el procedimiento mediante el cual:

1. Se genera una solución candidata.
2. Se asignan los pesos y sesgos a la RNA.
3. Se obtiene información del entorno.
4. La RNA determina las acciones del agente.
5. El agente interactúa con el videojuego.
6. Se evalúa el desempeño del agente.
7. La metaheurística utiliza la aptitud obtenida para continuar el proceso de optimización.

Incluir un diagrama general de los componentes de la solución y fragmentos de código relevantes, acompañados de su correspondiente explicación.

### Experimentación y resultados

#### Configuración experimental

Describir las condiciones bajo las cuales se realizaron los experimentos:

- Características del equipo de cómputo.
- Tamaño de la población o enjambre.
- Número de generaciones o iteraciones.
- Número de partidas utilizadas para evaluar cada solución candidata.
- Condiciones iniciales del videojuego.
- Criterios de terminación.
- Métricas de evaluación.

#### Resultados del proceso de optimización

Presentar los resultados obtenidos durante la ejecución de la metaheurística.

Incluir, al menos:

- Gráfica de la mejor aptitud por generación o iteración.
- Gráfica de la aptitud promedio de la población o enjambre.
- Mejor aptitud encontrada durante el proceso de optimización.
- Tiempo de ejecución.
- Parámetros de la mejor RNA encontrada.

#### Evaluación del agente antes y después del entrenamiento

Presentar una comparación del desempeño del agente utilizando una RNA inicializada aleatoriamente y la RNA optimizada mediante la metaheurística.

La comparación deberá realizarse bajo condiciones equivalentes y utilizando métricas acordes con el videojuego seleccionado.

Incluir tablas, gráficas y evidencias del comportamiento del agente.

#### Comparación de metaheurísticas (opcional, punto extra)

En caso de implementar GA y PSO, presentar la metodología utilizada para comparar ambas metaheurísticas, las configuraciones experimentales, las gráficas de convergencia y el análisis comparativo de los resultados obtenidos.

### Discusión de resultados

Analizar e interpretar los resultados obtenidos durante el proceso de optimización.

Considerar las siguientes preguntas como guía:

- ¿La metaheurística permitió mejorar el desempeño del agente?
- ¿Cómo evolucionó la aptitud durante el proceso de optimización?
- ¿Se observó un estancamiento o convergencia prematura?
- ¿La función objetivo permitió favorecer el comportamiento esperado del agente?
- ¿El agente es capaz de desempeñarse adecuadamente en escenarios diferentes a los utilizados durante el entrenamiento?
- ¿Qué limitaciones se identificaron en la solución desarrollada?
- ¿Qué modificaciones podrían mejorar el desempeño del agente?

No limitarse a describir las gráficas, sino explicar las posibles causas de los resultados obtenidos.

### Conclusiones

Presentar las conclusiones derivadas del desarrollo del proyecto, los objetivos alcanzados, los conocimientos aplicados, las dificultades encontradas y las posibles mejoras a la solución.

### Uso de herramientas de inteligencia artificial generativa

En caso de haber utilizado herramientas de inteligencia artificial generativa, indicar cuáles fueron utilizadas, para qué actividades y cómo se verificó, comprendió y adaptó el código generado.

### Referencias

Incluir las referencias bibliográficas, documentación técnica, bibliotecas, repositorios y demás recursos utilizados durante el desarrollo del proyecto.

### Anexos

Incluir el enlace al repositorio del código fuente, las instrucciones de ejecución, el enlace al video demostrativo y, cuando corresponda, los archivos con los resultados experimentales y los parámetros de la RNA optimizada.
