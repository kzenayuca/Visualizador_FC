"""Casos base: intervalos para métodos cerrados y semillas para abiertos."""
from dataclasses import dataclass
from math import isfinite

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

    def __post_init__(self) -> None:
        if len(self.intervalo) != 2 or len(self.semillas) != 2:
            raise ValueError("Se requieren dos extremos y dos semillas")
        a, b = self.intervalo
        x0, x1 = self.semillas
        if not all(isfinite(x) for x in (a, b, x0, x1)):
            raise ValueError("Extremos y semillas deben ser finitos")
        if a >= b:
            raise ValueError("El intervalo debe cumplir a < b")
        if x0 == x1:
            raise ValueError("Secante requiere semillas distintas")
        fa, fb = self.modelo.f(a), self.modelo.f(b)
        if not isfinite(fa) or not isfinite(fb):
            raise ValueError("Residual no finito en el intervalo")
        if fa != 0 and fb != 0 and (fa > 0) == (fb > 0):
            raise ValueError("El intervalo debe encerrar un cambio de signo")
        for x in self.semillas:
            if not isfinite(self.modelo.f(x)):
                raise ValueError("Residual no finito en una semilla")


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
