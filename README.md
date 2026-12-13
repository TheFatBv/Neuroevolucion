# Neuroevolución — T-Rex Runner

Proyecto colaborativo de **neuroevolución** aplicado al juego del dinosaurio (T-Rex Runner).

## Estructura del proyecto

```text
Neuroevolucion/
├── t-rex-runner/        # Código base del juego original (sin modificaciones)
│   ├── assets/          # Sprites e imágenes del juego
│   ├── index.html
│   ├── index.css
│   ├── index.js
│   ├── LICENSE          # Licencia BSD 3-Clause del juego base
│   └── README.md        # README original de wayou/t-rex-runner
├── .gitignore
└── README.md
```

> La lógica de **neuroevolución** (redes neuronales, algoritmo genético, integración/controlador y experimentos del equipo) se desarrollará fuera de `t-rex-runner/` para mantener una separación clara entre el código de terceros y el desarrollo propio del proyecto.

## Cómo ejecutar el juego base

Puedes abrir `t-rex-runner/index.html` directamente en tu navegador o levantarlo con un servidor local (por ejemplo, con Live Server en VS Code o `python -m http.server` desde la raíz del proyecto y visitando `/t-rex-runner/`).

## Flujo de trabajo en equipo

1. Crea una rama nueva por cada funcionalidad o experimento (`git checkout -b feature/nombre`).
2. Realiza tus commits con mensajes descriptivos.
3. Sube tu rama y abre un *Pull Request* hacia `main`.

## Atribución y licencia del código base

El directorio [`t-rex-runner/`](t-rex-runner/) contiene el código base extraído de [wayou/t-rex-runner](https://github.com/wayou/t-rex-runner) (originalmente extraído del código fuente de Chromium por `@liuwayong`), distribuido bajo la **BSD 3-Clause License**.

- Consulta [`t-rex-runner/LICENSE`](t-rex-runner/LICENSE) para los términos completos y avisos de copyright (`Copyright (c) 2022, 牛さん` y `Copyright (c) 2014 The Chromium Authors`).
