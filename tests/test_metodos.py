"""Pruebas unitarias de los métodos, sin depender del motor."""
from itertools import islice
from math import ceil, log2, sqrt

import pytest

import Methods
import configs
from fisica.casos import casos_base
from numerica import metodos
from numerica.metodos import (
    METODOS, Biseccion, FalsaPosicion, Newton, Secante, converge,
)


def f(x):
    return x * x - 2


def df(x):
    return 2 * x


def primeros(metodo, n, *args):
    return [paso[0] for paso in islice(metodo.iterar(*args), n)]


def raiz(metodo, f, x0, x1, df=None, escala_x=1.0, escala_f=1.0, n=200):
    """Mini motor de prueba: itera hasta cumplir el criterio común."""
    anterior = None
    for x, _, _ in islice(metodo.iterar(f, x0, x1, df), n):
        error = float("inf") if anterior is None else abs(x - anterior)
        if converge(x, f(x), error, escala_x=escala_x, escala_f=escala_f):
            return x
        anterior = x
    pytest.fail(f"{type(metodo).__name__} no convergió")


@pytest.mark.parametrize(
    "metodo,x0,esperado",
    [
        (Biseccion(), 1, [1.5, 1.25, 1.375]),
        (FalsaPosicion(), 1, [4 / 3, 7 / 5]),
        (Newton(), 1, [3 / 2, 17 / 12]),
        (Secante(), 1, [4 / 3, 7 / 5]),
    ],
    ids=["biseccion", "falsa_posicion", "newton", "secante"],
)
def test_formulas_iterativas(metodo, x0, esperado):
    obtenido = primeros(metodo, len(esperado), f, x0, 2, df)
    assert obtenido == pytest.approx(esperado, rel=1e-15)


@pytest.mark.parametrize("metodo", METODOS, ids=lambda m: type(m).__name__)
def test_raiz_conocida(metodo):
    assert raiz(metodo, f, 1.0, 2.0, df) == pytest.approx(sqrt(2), abs=1e-8)


@pytest.mark.parametrize("caso", casos_base(), ids=lambda c: c.nombre)
@pytest.mark.parametrize("metodo", METODOS, ids=lambda m: type(m).__name__)
def test_casos_base(metodo, caso):
    modelo = caso.modelo
    x0, x1 = caso.intervalo if metodo.cerrado else caso.semillas
    x = raiz(metodo, modelo.f, x0, x1, modelo.df,
             modelo.escala_x, modelo.escala_f)
    assert abs(modelo.f(x)) <= 1e-10 * modelo.escala_f
    assert caso.intervalo[0] < x < caso.intervalo[1]


def test_cota_de_biseccion():
    tol = 1e-6
    n = ceil(log2((2 - 1) / tol))
    x = primeros(Biseccion(), n, f, 1, 2)[-1]
    assert abs(x - sqrt(2)) <= tol


def test_intervalo_invertido_y_extremos():
    assert primeros(Biseccion(), 1, f, 2, 1) == [1.5]
    for metodo in (Biseccion(), FalsaPosicion(), Secante()):
        assert list(metodo.iterar(lambda x: x - 1, 1, 2)) == [(1, 1, 2)]
        assert list(metodo.iterar(lambda x: x - 2, 1, 2)) == [(2, 1, 2)]


@pytest.mark.parametrize("metodo", [Biseccion(), FalsaPosicion()])
def test_sin_cambio_de_signo(metodo):
    with pytest.raises(ValueError, match="cambio de signo"):
        next(metodo.iterar(f, 2, 3))


@pytest.mark.parametrize("metodo", [Biseccion(), FalsaPosicion()])
def test_signo_con_residuales_diminutos(metodo):
    # fa*fb se redondea a cero aunque ambos sean positivos.
    with pytest.raises(ValueError, match="cambio de signo"):
        next(metodo.iterar(lambda x: 1e-200 * x, 1, 2))


@pytest.mark.parametrize("metodo", [Biseccion(), FalsaPosicion(), Secante()])
@pytest.mark.parametrize("x0,x1", [(1, 1), (float("nan"), 2), (1, float("inf"))])
def test_puntos_invalidos(metodo, x0, x1):
    with pytest.raises(ValueError):
        next(metodo.iterar(f, x0, x1))


def test_newton_entradas_invalidas():
    with pytest.raises(ValueError):
        next(Newton().iterar(f, 1, 2))  # sin derivada
    with pytest.raises(ValueError):
        next(Newton().iterar(f, float("nan"), 2, df))
    with pytest.raises(ValueError):
        Newton(umbral_derivada=0)


def test_newton_derivada_nula():
    with pytest.raises(ArithmeticError, match="Derivada"):
        next(Newton().iterar(f, 0, 1, df))


def test_secante_denominador_nulo():
    with pytest.raises(ArithmeticError, match="Denominador"):
        next(Secante().iterar(f, -1, 1))


def test_residual_no_finito():
    with pytest.raises(ArithmeticError, match="Residual"):
        next(Biseccion().iterar(lambda x: float("nan"), 1, 2))


def test_newton_puede_oscilar():
    # Caso clásico: x³ - 2x + 2 desde 0 alterna entre 0 y 1.
    x = primeros(Newton(), 6, lambda x: x**3 - 2 * x + 2, 0, 1,
                 lambda x: 3 * x * x - 2)
    assert x == [1, 0, 1, 0, 1, 0]


def test_falsa_posicion_mantiene_un_extremo():
    pasos = list(islice(FalsaPosicion().iterar(lambda x: x**10 - 1, 0, 1.3), 10))
    assert all(b == 1.3 for _, _, b in pasos)


def test_criterio_de_convergencia():
    assert converge(1.0, 0.0, float("inf"))
    assert converge(1.0, 1e-11, 1e-10)
    assert not converge(1.0, 1e-11, 1e-3)  # residual pequeño no basta
    assert not converge(1.0, 1e-3, 1e-10)  # desplazamiento pequeño no basta


def test_prototipos_no_duplican_metodos():
    for modulo in (configs, Methods):
        for nombre in ("Biseccion", "FalsaPosicion", "Newton", "Secante"):
            assert getattr(modulo, nombre) is getattr(metodos, nombre)
