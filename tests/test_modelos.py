"""Contrastes analíticos, derivadas y escenarios físicos adversos."""
from math import cosh, isfinite, sinh
from sys import float_info

import pytest

from fisica.casos import casos_base
from fisica.modelos import (
    R_GAS,
    SIGMA_SB,
    ModeloFisico,
    catenaria,
    dcatenaria,
    dPdV,
    dequilibrio_termico,
    dvan_der_waals,
    equilibrio_termico,
    modelo_catenaria,
    modelo_termico,
    modelo_van_der_waals,
    van_der_waals,
)


@pytest.mark.parametrize("caso", casos_base(), ids=lambda caso: caso.nombre)
def test_derivada_por_diferencias_centrales(caso):
    modelo = caso.modelo
    assert modelo.df is not None
    # h~epsilon^(1/3)*escala equilibra truncamiento y redondeo.
    for x in (*caso.semillas, sum(caso.intervalo) / 2):
        paso = float_info.epsilon ** (1 / 3) * max(abs(x), modelo.escala_x)
        numerica = (modelo.f(x + paso) - modelo.f(x - paso)) / (2 * paso)
        assert modelo.df(x) == pytest.approx(numerica, rel=2e-7)


def test_catenaria_con_geometria_conocida():
    a, L = 7.0, 10.0
    h = a * (cosh(L / (2 * a)) - 1)
    assert catenaria(a, L, h) == pytest.approx(0, abs=1e-15)
    assert dcatenaria(a, L, h) < 0


def test_catenaria_evitar_cancelacion():
    a, L = 1e10, 1.0
    h = 2 * a * sinh(L / (4 * a)) ** 2
    assert catenaria(a, L, h) == pytest.approx(0, abs=1e-35)
    assert cosh(L / (2 * a)) - 1 == 0  # la fórmula directa pierde la flecha


def test_catenaria_desbordamiento_explicito():
    with pytest.raises(ArithmeticError):
        catenaria(1e-6)


def test_vdw_sin_atraccion():
    P, T, b = 1e5, 300.0, 4e-5
    V = b + R_GAS * T / P
    assert van_der_waals(V, P, T, 0, b) == pytest.approx(0, abs=1e-10)
    assert dvan_der_waals(V, P, T, 0, b) == P
    # En el límite b->0 se recupera el volumen molar ideal RT/P.
    casi_ideal = modelo_van_der_waals(P, T, 0, 1e-20)
    assert casi_ideal.f(R_GAS * T / P) == pytest.approx(0, abs=1e-10)


def test_vdw_constante_R_compatible():
    assert van_der_waals(1.0, 1000, 300, 0, 0.1, R=3) == 0


@pytest.mark.parametrize("R", [0, -1, float("nan"), float("inf")])
def test_constante_R_invalida(R):
    with pytest.raises(ValueError):
        van_der_waals(1.0, 1000, 300, 0, 0.1, R=R)


def test_termico_solo_conveccion():
    modelo = modelo_termico(Q=500, T_a=300, A=0.5, h_c=10, eps=0)
    assert modelo.f(400) == 0
    assert modelo.df(400) == 5


def test_termico_solo_radiacion():
    Q, T_a, A, eps = 500, 300, 0.5, 0.9
    T = (T_a**4 + Q / (eps * SIGMA_SB * A)) ** 0.25
    modelo = modelo_termico(Q, T_a, A, 0, eps)
    assert modelo.f(T) == pytest.approx(0, abs=1e-10)
    assert modelo.df(T) > 0


def test_termico_cerca_del_ambiente():
    T_a = 300.0
    modelo = modelo_termico(500, T_a, 0.5, 10, 0.9)
    assert modelo.f(T_a) == -500
    assert modelo.f(T_a + 1e-8) > modelo.f(T_a)


@pytest.mark.parametrize(
    "fabrica,parametros",
    [
        (modelo_catenaria, dict(L=10.0, h=2.0)),
        (modelo_van_der_waals, dict(P=4.5e6, T=280.0, a_v=0.364, b=4.267e-5)),
        (modelo_termico, dict(Q=500.0, T_a=293.15, A=0.5, h_c=10.0, eps=0.9)),
    ],
)
@pytest.mark.parametrize("invalido", [float("nan"), float("inf"), -float("inf"), -1.0])
def test_parametros_invalidos(fabrica, parametros, invalido):
    for nombre in parametros:
        with pytest.raises(ValueError):
            fabrica(**{**parametros, nombre: invalido})


@pytest.mark.parametrize("caso", casos_base(), ids=lambda caso: caso.nombre)
@pytest.mark.parametrize("x", [0, -1, float("nan"), float("inf"), -float("inf")])
def test_dominio_en_residual_y_derivada(caso, x):
    for funcion in (caso.modelo.f, caso.modelo.df):
        with pytest.raises(ValueError):
            funcion(x)


@pytest.mark.parametrize("x", [4.267e-5, 2e-5])
def test_volumen_excluido(x):
    modelo = modelo_van_der_waals(4.5e6, 280, 0.364, 4.267e-5)
    for funcion in (modelo.f, modelo.df):
        with pytest.raises(ValueError):
            funcion(x)
    with pytest.raises(ValueError):
        dPdV(x, 280, 0.364, 4.267e-5)


@pytest.mark.parametrize(
    "fabrica,args",
    [
        (modelo_catenaria, (0, 2)),
        (modelo_catenaria, (10, 0)),
        (modelo_van_der_waals, (0, 280, 0.364, 4e-5)),
        (modelo_van_der_waals, (4.5e6, 0, 0.364, 4e-5)),
        (modelo_van_der_waals, (4.5e6, 280, 0.364, 0)),
        (modelo_termico, (0, 293.15, 0.5, 10, 0.9)),
        (modelo_termico, (500, 0, 0.5, 10, 0.9)),
        (modelo_termico, (500, 293.15, 0, 10, 0.9)),
        (modelo_termico, (500, 293.15, 0.5, 0, 0)),
        (modelo_termico, (500, 293.15, 0.5, 10, 1.1)),
    ],
)
def test_limites_invalidos(fabrica, args):
    with pytest.raises(ValueError):
        fabrica(*args)


@pytest.mark.parametrize("funcion", [equilibrio_termico, dequilibrio_termico])
def test_coeficientes_termicos_directos_sin_disipacion(funcion):
    with pytest.raises(ValueError):
        funcion(350, 500, 300, 0, 0)


@pytest.mark.parametrize("funcion", [equilibrio_termico, dequilibrio_termico])
@pytest.mark.parametrize("invalido", [float("nan"), float("inf"), -1])
def test_coeficientes_termicos_invalidos(funcion, invalido):
    for nombre in ("Q", "T_a", "hA", "gamma"):
        parametros = dict(Q=500, T_a=300, hA=5, gamma=1e-8)
        parametros[nombre] = invalido
        with pytest.raises(ValueError):
            funcion(350, **parametros)


def test_resultados_no_finitos():
    with pytest.raises(ArithmeticError):
        modelo_termico(500, 300, 0.5, 10, 0.9).f(1e100)


@pytest.mark.parametrize("escala", [0, -1, float("nan"), float("inf")])
def test_escalas_invalidas(escala):
    with pytest.raises(ValueError):
        ModeloFisico("invalido", lambda x: x, None, "m", escala_x=escala)
    with pytest.raises(ValueError):
        ModeloFisico("invalido", lambda x: x, None, "m", escala_f=escala)


def test_unidades_y_escalas():
    casos = casos_base()
    assert [c.modelo.unidad_f for c in casos] == ["1", "J/mol", "J/mol", "J/mol", "W"]
    assert all(isfinite(c.modelo.escala_f) and c.modelo.escala_f > 0 for c in casos)
