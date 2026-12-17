# Visualizador FC

Solución y análisis de convergencia de ecuaciones no lineales en problemas de equilibrio físico, con los métodos de **bisección, falsa posición, Newton-Raphson y secante**.

![Interfaz de la aplicación](docs/img/interfaz.png)

## Problemas que resuelve

| Modelo | Incógnita |
| --- | --- |
| Catenaria | Parámetro de forma de un cable colgado |
| Van der Waals | Volumen molar de un gas real |
| Equilibrio térmico | Temperatura con convección y radiación |

## Cómo ejecutarlo

Requiere Python 3.10 o superior.

```bash
git clone https://github.com/kzenayuca/Visualizador_FC.git
cd Visualizador_FC
python -m venv .venv
source .venv/bin/activate      # En Windows: .venv\Scripts\activate
python -m pip install -e ".[test]"

python app.py                  # interfaz interactiva
python app.py --experimentos   # 20 ejecuciones (5 casos x 4 métodos)
python -m pytest               # 141 pruebas
```

## Resultados

| Método | Convergencias | Iteraciones promedio | Orden mediano |
| --- | --- | --- | --- |
| Bisección | 5/5 | 31 | 1.31 |
| Falsa posición | 5/5 | 20.8 | 1.00 |
| Newton-Raphson | 5/5 | 5.4 | 1.98 |
| Secante | 5/5 | 7.4 | 1.64 |

El orden de bisección (teórico: 1) se distorsiona porque su error no baja de forma regular.

## Estructura

- `app.py`: punto de entrada.
- `fisica/`: modelos y casos base.
- `numerica/`: métodos y motor de resolución.
- `validacion/`: raíces de referencia con SciPy.
- `visualizacion/`: interfaz, animaciones y gráficas.
- `resultados/`: tablas y análisis generados.
- `tests/`: pruebas automáticas.
- `docs/`: [modelos físicos](docs/modelos_fisicos.md), [métodos numéricos](docs/metodos_numericos.md) y [visualización](docs/visualizacion.md).

## Integrantes

- Cuevas Apaza, Kathia Yerardine
- Esteba Feria, Sophia Alejandra
- Ticona Pereyra, Erika Daysi
- Tito Vilca, Lizeth Angelica
- Zenayuca Corimanya, Katherin Milagros

Física Computacional, UNSA, 2026-B. Docente: Dr. Danny Giancarlo Apaza Veliz.
