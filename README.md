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
- `validacion/referencias.py`: referencias reproducibles con SciPy.
- `tests/`: pruebas físicas, matemáticas y de compatibilidad.
- `docs/modelos_fisicos.md`: fundamentos y límites de precisión.
- `docs/metodos_numericos.md`: fórmulas, criterios y manejo de errores.

Los motores existentes permanecen en `configs.py` y `Methods.py` hasta su
integración por el equipo. No se duplicarán las ecuaciones ni los métodos.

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
python configs.py
python Methods.py
```

El primer comando emite las cinco referencias en CSV, con tolerancias,
residuales y versión de SciPy. Los otros mantienen las demostraciones previas.
Ver [documentación matemática](docs/modelos_fisicos.md) y
[métodos numéricos](docs/metodos_numericos.md).

## Ramas

`main` contiene la base estable, `dev` integra el trabajo del equipo y
cada rama `feature/*` desarrolla un módulo y se integra mediante un PR hacia `dev`.
