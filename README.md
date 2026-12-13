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
- `validacion/referencias.py`: referencias reproducibles con SciPy.
- `tests/`: pruebas físicas, matemáticas y de compatibilidad.
- `docs/modelos_fisicos.md`: fundamentos y límites de precisión.

Los métodos y motores existentes permanecen en `configs.py` y `Methods.py`
hasta su integración por el equipo. No se duplicarán las ecuaciones físicas.

## Ramas

`main` contiene la base estable, `dev` integra el trabajo del equipo y
`feature/modelos-fisicos` desarrolla el módulo físico mediante un PR hacia `dev`.
