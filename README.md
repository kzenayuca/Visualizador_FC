# Visualizador_FC

Laboratorio de ecuaciones no lineales aplicado a catenaria, van der Waals
y equilibrio térmico (Python >= 3.10).

## Entorno de desarrollo

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
python -m pytest
```

En Windows, activar con `.venv\Scripts\activate`.
Los modelos usan solo la biblioteca estándar; SciPy se utiliza para validación.

## Organización acordada

- `fisica/modelos.py`: ecuaciones, derivadas, unidades y dominios.
- `fisica/casos.py`: cinco casos base e intervalos/semillas numéricas.
- `numerica/metodos.py`: cuatro métodos de raíces con interfaz común.
- `numerica/motor.py`: ejecución, historial, parada, orden experimental y exportación.
- `validacion/referencias.py`: referencias reproducibles con SciPy.
- `visualizacion/`: animaciones, gráficas comparativas e interfaz (Matplotlib).
- `resultados/`: CSV y análisis generados con las 20 ejecuciones base.
- `tests/`: pruebas físicas, matemáticas y de compatibilidad.
- `docs/modelos_fisicos.md`: fundamentos y límites de precisión.
- `docs/metodos_numericos.md`: fórmulas, criterios y manejo de errores.
- `docs/visualizacion.md`: animaciones, interfaz, gráficas y decisiones de diseño.
- `docs/explicacion_proyecto.md`: recorrido completo del proyecto.

`configs.py` y `Methods.py` conservan imports de compatibilidad que delegan
en `numerica.motor`.

## Modelos y referencias

```python
from fisica.casos import casos_base
from validacion.referencias import calcular_referencia

caso = casos_base()[0]
referencia = calcular_referencia(caso)
print(referencia.raiz, caso.modelo.unidad_x, referencia.convergio)
```

```bash
python -m validacion.referencias
python -m numerica.motor
python configs.py
python Methods.py
```

El primer comando emite las cinco referencias en CSV, con tolerancias,
residuales y versión de SciPy. `python -m numerica.motor` ejecuta las cuatro
técnicas en los cinco casos y genera `resultados/resumen.csv`,
`resultados/historial.csv`, `resultados/comparativa.csv` y
`resultados/analisis_comparativo.md`. Se puede elegir otra carpeta y tolerancias
con `--salida`, `--tol-x`, `--tol-f` y `--max-iter`. Los otros scripts mantienen
las demostraciones previas.
Ver [documentación matemática](docs/modelos_fisicos.md) y
[métodos numéricos](docs/metodos_numericos.md).

## Visualización

```bash
python -m visualizacion              # interfaz interactiva
python -m visualizacion.graficas     # figuras en resultados/figuras/
python -m visualizacion.animador --caso Catenaria --metodo Newton --gif newton.gif
```

Requiere `matplotlib` (incluido en los extras `test` y `visualizacion`).
Ver [visualización](docs/visualizacion.md)
y la [explicación del proyecto](docs/explicacion_proyecto.md).

## Ramas

`main` contiene la base estable, `dev` integra el trabajo del equipo y
cada rama `feature/*` desarrolla un módulo y se integra mediante un PR hacia `dev`.
