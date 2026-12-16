"""Vista física: lo que significa cada aproximación en el fenómeno real.

- Catenaria: el cable que cuelga con el parámetro ``a_k`` frente a la flecha
  pedida ``h``.
- Van der Waals: la isoterma ``P(V)``; el residual es la distancia vertical
  entre ``P(V_k)`` y la presión impuesta.
- Equilibrio térmico: potencia disipada (convección + radiación) frente a la
  potencia ``Q`` que entra; el residual es la diferencia.

Las vistas leen los parámetros de ``ModeloFisico.f`` (un ``functools.partial``
creado por las fábricas de :mod:`fisica.modelos`).
"""
from __future__ import annotations

from functools import partial
from math import cosh, isfinite

import numpy as np

from fisica.modelos import R_GAS, ModeloFisico
from numerica.motor import buscar_cambios_signo, raiz_referencia
from visualizacion import tema


def parametros(modelo: ModeloFisico) -> dict[str, float]:
    f = modelo.f
    return dict(f.keywords) if isinstance(f, partial) else {}


class VistaFisica:
    """Contrato: ``preparar`` una vez por ejecución y ``actualizar`` por cuadro."""

    def __init__(self, ax, modelo: ModeloFisico, raiz_ref: float | None,
                 color: str, rango: tuple[float, float]) -> None:
        self.ax = ax
        self.modelo = modelo
        self.p = parametros(modelo)
        self.raiz_ref = raiz_ref
        self.color = color
        self.rango = rango
        self.preparar()

    def preparar(self) -> None:  # pragma: no cover - interfaz
        raise NotImplementedError

    @property
    def dinamicos(self) -> list:
        """Artistas que cambian en cada cuadro (para blitting)."""
        nombres = ("fantasma", "cable", "punto", "brecha", "texto")
        return [getattr(self, n) for n in nombres if hasattr(self, n)]

    def actualizar(self, x: float | None, x_prev: float | None = None) -> None:  # pragma: no cover
        raise NotImplementedError

    def _nota(self, texto: str, y: float = 0.97, **kw):
        return self.ax.text(0.02, y, texto, transform=self.ax.transAxes,
                            ha="left", va="top", fontsize=8.6,
                            color=tema.TINTA_2, **kw)


class VistaVacia(VistaFisica):
    def preparar(self) -> None:
        tema.ejes_limpios(self.ax)
        self.ax.text(0.5, 0.5, "Sin vista física para este modelo",
                     transform=self.ax.transAxes, ha="center", va="center",
                     color=tema.TINTA_3)

    def actualizar(self, x, x_prev=None) -> None:
        pass


class VistaCatenaria(VistaFisica):
    """Cable entre dos apoyos a igual altura separados ``L``."""

    def preparar(self) -> None:
        ax = self.ax
        L, h = self.p["L"], self.p["h"]
        self.Y0 = 2.3 * h
        ax.set_xlim(-0.6 * L, 0.8 * L)
        ax.set_ylim(-0.12 * self.Y0, 1.16 * self.Y0)
        ax.set_aspect("auto")
        ax.grid(False)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("posición horizontal (m)")
        ax.axhline(0, color=tema.LINEA_PANEL, lw=1.2, zorder=1)
        for s in (-1, 1):
            ax.plot([s * L / 2] * 2, [0, self.Y0], color=tema.TINTA, lw=3.2,
                    solid_capstyle="butt", zorder=4)
            ax.plot(s * L / 2, self.Y0, marker="o", ms=6, color=tema.TINTA,
                    mec=tema.PANEL, mew=1.5, zorder=5)
        fondo = self.Y0 - h
        ax.plot([-L / 2, L / 2], [fondo, fondo], color=tema.REFERENCIA,
                lw=1.1, ls=(0, (4, 3)), zorder=2)
        ax.annotate("", xy=(0.58 * L, fondo), xytext=(0.58 * L, self.Y0),
                    arrowprops=dict(arrowstyle="<->", color=tema.TINTA_2, lw=0.9,
                                    shrinkA=0, shrinkB=0))
        ax.text(0.61 * L, fondo + h / 2, f"h = {h:g} m", ha="left",
                va="center", fontsize=8.6, color=tema.TINTA_2)
        self.xs = np.linspace(-L / 2, L / 2, 160)
        self.fantasma, = ax.plot([], [], color=tema.mezclar(self.color, t=0.32),
                                 lw=1.4, zorder=3)
        self.cable, = ax.plot([], [], color=self.color, lw=2.6, zorder=6)
        self.punto, = ax.plot([], [], "o", ms=6, color=self.color,
                              mec=tema.PANEL, mew=1.5, zorder=7)
        self.texto = self._nota("")
        self.ax.text(0.98, 0.03, "a = H/w  ·  tensión horizontal / peso por metro",
                     transform=ax.transAxes, ha="right", va="bottom",
                     fontsize=7.8, color=tema.TINTA_3)

    def _curva(self, a: float) -> tuple[np.ndarray, np.ndarray, float] | None:
        if not (isfinite(a) and a > 0):
            return None
        L = self.p["L"]
        try:
            flecha = a * (cosh(L / (2 * a)) - 1)
            ys = self.Y0 - flecha + a * (np.cosh(self.xs / a) - 1)
        except OverflowError:
            return None
        if not np.all(np.isfinite(ys)):
            return None
        return self.xs, ys, flecha

    def actualizar(self, x, x_prev=None) -> None:
        actual = None if x is None else self._curva(x)
        previo = None if x_prev is None else self._curva(x_prev)
        if previo:
            self.fantasma.set_data(previo[0], previo[1])
        else:
            self.fantasma.set_data([], [])
        if actual:
            xs, ys, flecha = actual
            self.cable.set_data(xs, ys)
            self.punto.set_data([0], [self.Y0 - flecha])
            self.texto.set_text(
                f"a = {x:.4f} m   flecha = {flecha:.3f} m   (objetivo {self.p['h']:g} m)")
        else:
            self.cable.set_data([], [])
            self.punto.set_data([], [])
            self.texto.set_text("a fuera del dominio físico (a > 0)")


class VistaVanDerWaals(VistaFisica):
    """Isoterma P(V) en MPa frente a V en cm³/mol (eje logarítmico)."""

    def preparar(self) -> None:
        ax = self.ax
        P, T, a_v, b = (self.p[k] for k in ("P", "T", "a_v", "b"))
        self.P, self.T, self.a_v, self.b = P, T, a_v, b
        v_hi = max(1.2e-3, 2.5 * max(self.rango), 2.5 * (self.raiz_ref or 0))
        v_lo = 1.45 * b
        V = np.geomspace(v_lo, v_hi, 500)
        Pv = self._presion(V)
        ax.set_xscale("log")
        ax.plot(V * 1e6, Pv / 1e6, color=tema.CURVA, lw=1.8, zorder=3)
        ax.axhline(P / 1e6, color=tema.REFERENCIA, lw=1.1, ls=(0, (4, 3)), zorder=2)
        ax.text(v_hi * 1e6, P / 1e6, f"P = {P / 1e6:.2f} MPa  ", ha="right",
                va="bottom", fontsize=8.4, color=tema.TINTA_2)
        ax.set_xlim(v_lo * 1e6, v_hi * 1e6)
        ax.set_ylim(min(0.0, np.nanmin(Pv) / 1e6 * 1.1), 2.6 * P / 1e6)
        ax.set_xlabel("volumen molar V (cm³/mol)")
        ax.set_ylabel("presión (MPa)")
        try:
            tramos = buscar_cambios_signo(self.modelo.f, 1.01 * b, v_hi, 3000)
            raices = sorted({raiz_referencia(self.modelo.f, lo, hi) if lo != hi else lo
                             for lo, hi in tramos})
        except ValueError:
            raices = []
        nombres = ["líquido", "inestable", "gas"] if len(raices) == 3 else []
        for i, r in enumerate(raices):
            propio = self.raiz_ref is not None and abs(r - self.raiz_ref) <= 1e-9 * r
            ax.plot(r * 1e6, P / 1e6, "o", ms=7 if propio else 5.5,
                    mfc=tema.PANEL, mec=tema.TINTA if propio else tema.TINTA_3,
                    mew=1.6 if propio else 1.0, zorder=5)
            if nombres:
                dx, ha = [(-4, "right"), (4, "left"), (0, "center")][i]
                ax.annotate(nombres[i], (r * 1e6, P / 1e6), xytext=(dx, -12),
                            textcoords="offset points", ha=ha, va="top",
                            fontsize=8, color=tema.TINTA_2 if propio else tema.TINTA_3)
        self.brecha, = ax.plot([], [], color=self.color, lw=1.4,
                               ls=(0, (2, 2)), zorder=4)
        self.punto, = ax.plot([], [], "o", ms=8, color=self.color,
                              mec=tema.PANEL, mew=1.6, zorder=7)
        self.texto = self._nota("")

    def _presion(self, V):
        V = np.asarray(V, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            return R_GAS * self.T / (V - self.b) - self.a_v / V**2

    def actualizar(self, x, x_prev=None) -> None:
        if x is None or not isfinite(x) or x <= self.b:
            self.punto.set_data([], [])
            self.brecha.set_data([], [])
            self.texto.set_text("V fuera del dominio físico (V > b)")
            return
        Pk = float(self._presion(x))
        self.punto.set_data([x * 1e6], [Pk / 1e6])
        self.brecha.set_data([x * 1e6] * 2, [Pk / 1e6, self.P / 1e6])
        self.texto.set_text(
            f"V = {x * 1e6:.3f} cm³/mol   P(V) = {Pk / 1e6:.3f} MPa")


class VistaTermica(VistaFisica):
    """Balance de potencia: pérdidas por convección y radiación frente a Q."""

    def preparar(self) -> None:
        ax = self.ax
        Q, Ta, hA, g = (self.p[k] for k in ("Q", "T_a", "hA", "gamma"))
        self.Q, self.Ta, self.hA, self.g = Q, Ta, hA, g
        raiz = self.raiz_ref or max(self.rango)
        t_hi = raiz + 1.3 * (raiz - Ta) if raiz > Ta else max(self.rango)
        T = np.linspace(Ta, t_hi, 300)
        conv = hA * (T - Ta)
        rad = g * (T**4 - Ta**4)
        ax.fill_between(T, 0, conv, color="#DCCBA5", lw=0, zorder=1,
                        label="convección")
        ax.fill_between(T, conv, conv + rad, color="#EEE3CB", lw=0, zorder=1,
                        label="radiación")
        ax.plot(T, conv + rad, color=tema.CURVA, lw=1.8, zorder=3,
                label="potencia disipada")
        ax.axhline(Q, color=tema.REFERENCIA, lw=1.1, ls=(0, (4, 3)), zorder=2)
        ax.text(Ta + 4, Q, f"Q = {Q:g} W", ha="left", va="bottom",
                fontsize=8.4, color=tema.TINTA_2)
        ax.set_xlim(Ta, t_hi)
        ax.set_ylim(0, 2.1 * Q)
        ax.set_xlabel("temperatura T (K)")
        ax.set_ylabel("potencia (W)")
        ax.legend(loc="lower right", fontsize=8, handlelength=1.4,
                  facecolor=tema.PANEL, frameon=True, edgecolor="none")
        self.brecha, = ax.plot([], [], color=self.color, lw=1.4,
                               ls=(0, (2, 2)), zorder=4)
        self.punto, = ax.plot([], [], "o", ms=8, color=self.color,
                              mec=tema.PANEL, mew=1.6, zorder=7)
        self.texto = self._nota("")

    def _perdidas(self, T: float) -> float:
        return self.hA * (T - self.Ta) + self.g * (T**4 - self.Ta**4)

    def actualizar(self, x, x_prev=None) -> None:
        if x is None or not isfinite(x) or x <= 0:
            self.punto.set_data([], [])
            self.brecha.set_data([], [])
            self.texto.set_text("T fuera del dominio físico (T > 0 K)")
            return
        pk = self._perdidas(x)
        self.punto.set_data([x], [pk])
        self.brecha.set_data([x, x], [pk, self.Q])
        self.texto.set_text(
            f"T = {x:.2f} K ({x - 273.15:.1f} °C)   disipa {pk:.1f} W")


_VISTAS = {
    "Catenaria": VistaCatenaria,
    "Van der Waals": VistaVanDerWaals,
    "Equilibrio termico": VistaTermica,
}


def crear_vista(ax, modelo: ModeloFisico, raiz_ref: float | None, color: str,
                rango: tuple[float, float]) -> VistaFisica:
    clase = _VISTAS.get(modelo.nombre) if parametros(modelo) else None
    try:
        return (clase or VistaVacia)(ax, modelo, raiz_ref, color, rango)
    except (KeyError, ValueError, ArithmeticError):
        ax.cla()
        return VistaVacia(ax, modelo, raiz_ref, color, rango)
