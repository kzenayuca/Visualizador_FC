"""Casos base: intervalos para métodos cerrados y semillas para abiertos."""
from dataclasses import dataclass

from fisica.modelos import (
    ModeloFisico,
    modelo_catenaria,
    modelo_termico,
    modelo_van_der_waals,
)


@dataclass(frozen=True)
class Caso:
    nombre: str
    modelo: ModeloFisico
    intervalo: tuple[float, float]
    semillas: tuple[float, float]


def casos_base() -> list[Caso]:
    cat = modelo_catenaria(L=10.0, h=2.0)
    vdw = modelo_van_der_waals(4.5e6, 280.0, 0.3640, 4.267e-5)
    ter = modelo_termico(500.0, 293.15, 0.5, 10.0, 0.9)
    return [
        Caso("Catenaria", cat, (5.0, 10.0), (5.0, 10.0)),
        Caso("vdW liquido", vdw, (8.0e-5, 9.5e-5), (7.0e-5, 9.0e-5)),
        Caso("vdW intermedia", vdw, (1.0e-4, 1.8e-4), (1.2e-4, 1.6e-4)),
        Caso("vdW gas", vdw, (2.0e-4, 1.0e-3), (4.5e-4, 6.0e-4)),
        Caso("Termico", ter, (293.15, 600.0), (300.0, 350.0)),
    ]
