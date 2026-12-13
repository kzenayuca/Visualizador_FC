import pytest

import Methods
import configs
from fisica.casos import Caso, casos_base
from fisica import modelos
from fisica.modelos import ModeloFisico


def test_cinco_casos_y_contratos():
    casos = casos_base()
    assert len(casos) == 5
    assert len({caso.nombre for caso in casos}) == 5
    for caso in casos:
        a, b = caso.intervalo
        assert caso.modelo.f(a) * caso.modelo.f(b) < 0
        assert caso.semillas[0] != caso.semillas[1]


def test_prototipos_no_duplican_modelos():
    assert configs.casos_base is casos_base
    assert configs.ModeloFisico is ModeloFisico
    assert configs.modelo_catenaria is modelos.modelo_catenaria
    assert configs.modelo_van_der_waals is modelos.modelo_van_der_waals
    assert configs.modelo_termico is modelos.modelo_termico
    for nombre in ("catenaria", "dcatenaria", "van_der_waals", "equilibrio_termico"):
        assert getattr(Methods, nombre) is getattr(modelos, nombre)


@pytest.mark.parametrize(
    "intervalo,semillas",
    [
        ((2, 1), (1, 2)),
        ((1, 1), (1, 2)),
        ((2, 3), (1, 2)),
        ((-1, 1), (0, 0)),
        ((-1, 1), (0, float("nan"))),
        ((-float("inf"), 1), (0, 1)),
        ((0,), (0, 1)),
    ],
)
def test_casos_invalidos(intervalo, semillas):
    modelo = ModeloFisico("lineal", lambda x: x, lambda x: 1, "1")
    with pytest.raises(ValueError):
        Caso("invalido", modelo, intervalo, semillas)


def test_caso_extremo_exacto_admitido():
    modelo = ModeloFisico("lineal", lambda x: x, lambda x: 1, "1")
    Caso("extremo", modelo, (0, 1), (0, 1))


def test_semillas_fuera_del_dominio():
    with pytest.raises(ValueError):
        Caso("catenaria", modelos.modelo_catenaria(10, 2), (5, 10), (-1, 10))


def test_residuales_no_finitos():
    modelo = ModeloFisico("no finito", lambda x: float("nan"), None, "1")
    with pytest.raises(ValueError):
        Caso("invalido", modelo, (-1, 1), (0, 1))
