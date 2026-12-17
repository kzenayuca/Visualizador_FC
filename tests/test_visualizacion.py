"""Pruebas del módulo de visualización (sin ventanas: backend Agg)."""
from math import isclose, sqrt

import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from fisica.casos import Caso, casos_base  # noqa: E402
from numerica.metodos import Newton  # noqa: E402
from numerica.motor import (  # noqa: E402
    Resultado, ejecutar_experimentos, exportar_experimentos, resolver,
)
from visualizacion import tema  # noqa: E402
from visualizacion.animador import (  # noqa: E402
    Animador, Ejecucion, crear_ejes, crear_figura, ejecutar, guardar_animacion,
)
from visualizacion.escenas import (  # noqa: E402
    construir_escena, escenas_desde_historial, historial_desde_csv, muestrear,
)
from visualizacion.graficas import (  # noqa: E402
    exportar_figuras, figura_comparativa_caso, figura_convergencia,
    figura_iteraciones, figura_orden,
)
from visualizacion.interfaz import (  # noqa: E402
    Interfaz, reconstruir_modelo, sugerir_intervalo,
)

METODOS = ["Biseccion", "FalsaPosicion", "Newton", "Secante"]


def f(x):
    return x * x - 2


def df(x):
    return 2 * x


@pytest.fixture(autouse=True)
def cerrar_figuras():
    yield
    plt.close("all")


def _historial(nombre):
    from visualizacion.animador import metodo_por_nombre

    m = metodo_por_nombre(nombre)
    return resolver(m, f, 1.0, 2.0, df, raiz_ref=sqrt(2)).historial


# ------------------------------------------------------------- escenas ---

def test_biseccion_dibuja_punto_medio_del_intervalo():
    for paso in _historial("Biseccion"):
        e = construir_escena(paso, "Biseccion", f)
        a, b = e.intervalo
        assert isclose(e.x_nuevo, (a + b) / 2)
        assert e.recta is None and len(e.anclas) == 2


@pytest.mark.parametrize("metodo", ["FalsaPosicion", "Secante", "Newton"])
def test_recta_de_construccion_corta_el_eje_en_la_nueva_aproximacion(metodo):
    for paso in _historial(metodo)[:4]:
        e = construir_escena(paso, metodo, f)
        (x0, y0), (x1, y1) = e.recta
        if x0 == x1:
            continue
        corte = x0 - y0 * (x1 - x0) / (y1 - y0)
        assert isclose(corte, e.x_nuevo, rel_tol=1e-9, abs_tol=1e-12)


def test_newton_usa_un_solo_apoyo_y_tipos_correctos():
    escenas = escenas_desde_historial(_historial("Newton"), "Newton", f)
    assert all(len(e.anclas) == 1 and e.tipo == "tangente" for e in escenas)
    tipos = {m: construir_escena(_historial(m)[0], m, f).tipo for m in METODOS}
    assert tipos == {"Biseccion": "punto medio", "FalsaPosicion": "cuerda",
                     "Newton": "tangente", "Secante": "secante"}


def test_metodo_desconocido_se_rechaza():
    with pytest.raises(ValueError):
        construir_escena(_historial("Newton")[0], "Brent", f)


def test_muestreo_marca_fuera_de_dominio_como_nan():
    caso = casos_base()[1]  # van der Waals: V > b
    xs, ys = muestrear(caso.modelo.f, 0.0, 1e-4, 50)
    assert (ys[xs <= 4.267e-5] != ys[xs <= 4.267e-5]).all()  # NaN
    assert (ys[xs > 5e-5] == ys[xs > 5e-5]).all()


def test_historial_desde_csv_reproduce_el_motor(tmp_path):
    experimentos = ejecutar_experimentos()
    exportar_experimentos(experimentos, tmp_path)
    exp = next(e for e in experimentos if e.metodo == "Secante")
    leido = historial_desde_csv(tmp_path / "historial.csv", exp.caso.nombre, "Secante")
    assert [p.x for p in leido] == [p.x for p in exp.resultado.historial]
    with pytest.raises(ValueError):
        historial_desde_csv(tmp_path / "historial.csv", "No existe", "Secante")


# ------------------------------------------------------------ animador ---

@pytest.mark.parametrize("metodo", METODOS)
@pytest.mark.parametrize("indice", range(5))
def test_animador_recorre_los_veinte_casos_base(indice, metodo):
    ej = ejecutar(casos_base()[indice], metodo)
    assert ej.resultado.convergio
    fig, an = crear_figura(ej)
    n = an.n
    for t in (0.0, 0.2, 0.5, 0.8, 0.95, n / 2, n - 0.1, n):
        an.mostrar(t)
    fig.canvas.draw()
    assert an.iteracion_actual == n
    assert "Convergió" in an.i_estado.get_text()


def test_animador_sin_zoom_mantiene_la_ventana():
    ej = ejecutar(casos_base()[0], "Biseccion")
    fig, an = crear_figura(ej, zoom=False)
    an.mostrar(0.3)
    inicio = an.ejes["curva"].get_xlim()
    an.mostrar(an.n)
    assert an.ejes["curva"].get_xlim() == inicio


def test_animador_informa_falta_de_convergencia():
    ej = ejecutar(casos_base()[0], "Biseccion", max_iter=3)
    fig, an = crear_figura(ej)
    an.mostrar(an.n)
    assert not ej.resultado.convergio
    assert "Sin convergencia" in an.i_estado.get_text()
    assert an.i_estado.get_color() == tema.ALERTA


def test_animador_con_historial_vacio():
    caso = casos_base()[0]
    vacio = Resultado(None, False, "Newton requiere derivada", [], 0.0)
    fig = plt.figure()
    an = Animador(crear_ejes(fig), Ejecucion(caso, "Newton", vacio, None))
    assert an.n == 0 and an.n_cuadros == 1
    an.mostrar(5)
    assert "Newton requiere derivada" in an.i_estado.get_text()


def test_guardar_gif(tmp_path):
    ej = ejecutar(casos_base()[4], "Newton")
    ruta = guardar_animacion(ej, tmp_path / "n.gif", fps=4, dpi=30,
                             max_iter_animadas=1, subpasos=2)
    assert ruta.exists() and ruta.stat().st_size > 0


# ------------------------------------------------------------- gráficas ---

def test_graficas_comparativas(tmp_path):
    exps = ejecutar_experimentos()
    assert len(figura_convergencia(exps).axes) == 6
    assert len(figura_iteraciones(exps).axes[0].patches) == 20
    assert figura_orden(exps).axes
    assert len(figura_comparativa_caso(casos_base()[2]).axes) == 2
    rutas = exportar_figuras(tmp_path, exps)
    assert all(r.exists() for r in rutas.values())


def test_estilos_distintos_por_metodo():
    estilos = [tema.estilo(m) for m in METODOS]
    assert len({e.color for e in estilos}) == 4
    assert len({e.marcador for e in estilos}) == 4
    assert tema.estilo("Newton-Raphson").clave == "Newton"


# ------------------------------------------------------------- interfaz ---

def test_reconstruir_modelo_cambia_raiz_y_escalas():
    base = casos_base()[0].modelo
    nuevo = reconstruir_modelo(base, {"L": 20.0})
    assert nuevo.escala_x == 20.0 and nuevo.f(6.5586) != base.f(6.5586)
    intervalo = sugerir_intervalo(nuevo, 10.0)
    a, b = intervalo
    assert (nuevo.f(a) < 0) != (nuevo.f(b) < 0)
    Caso("L=20", nuevo, intervalo, intervalo)


def test_interfaz_flujo_completo():
    ui = Interfaz()
    assert ui.ejecucion.resultado.convergio
    for _ in range(5):
        ui._tic()
    ui.radio_metodo.set_active(2)  # Newton
    assert ui.metodo == "Newton" and ui.ejecucion.metodo == "Newton"
    ui.radio_caso.set_active(3)
    assert ui.caso_actual.nombre == "vdW gas"
    ui.ir_fin()
    assert ui.t == ui.animador.n
    ui.anterior()
    assert ui.t < ui.animador.n
    ui.ir_inicio()
    ui.siguiente()
    assert ui.objetivo is not None
    ui.slider_iter.set_val(2)
    assert ui.animador.iteracion_actual == 2
    ui.caja_x0.set_val("abc")
    assert "no es un número" in ui.estado.get_text()


def test_interfaz_parametros_fisicos_reajustan_intervalo():
    ui = Interfaz()  # Catenaria; la flecha nueva mueve la raíz fuera de [5, 10]
    ui.cajas_fisicas["h"].set_val("0.2")
    assert "ajustado" in ui.estado.get_text()
    assert ui.ejecucion.resultado.convergio
    raiz = ui.ejecucion.resultado.raiz
    assert abs(ui.caso_actual.modelo.f(raiz)) < 1e-9


def test_newton_de_la_interfaz_usa_el_motor():
    ui = Interfaz()
    ui.radio_metodo.set_active(2)
    caso = ui.caso_actual
    directo = resolver(Newton(), caso.modelo.f, *caso.semillas, caso.modelo.df,
                       escala_x=caso.modelo.escala_x, escala_f=caso.modelo.escala_f)
    assert [p.x for p in ui.ejecucion.historial] == [p.x for p in directo.historial]
