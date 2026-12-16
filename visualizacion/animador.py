"""Animaciones de los cuatro métodos de raíces construidas con Matplotlib.

Cada iteración registrada por :func:`numerica.motor.resolver` se anima en
tres tiempos:

1. **Construcción**: aparece el intervalo (cerrados) o los puntos de apoyo,
   y crece la cuerda, la tangente o la secante hasta cortar el eje.
2. **Nueva aproximación**: cae el punto ``x_k`` y se mide su residual.
3. **Transición**: el intervalo descartado se desvanece y la cámara se
   acerca a la siguiente iteración.

Uso rápido::

    python -m visualizacion.animador --caso Catenaria --metodo Newton
    python -m visualizacion.animador --caso "vdW gas" --metodo Secante --gif s.gif

La interfaz completa con controles está en :mod:`visualizacion.interfaz`.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from math import floor, isfinite
from pathlib import Path
from typing import Sequence

import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter

from fisica.casos import Caso, casos_base
from numerica.metodos import METODOS, MetodoRaiz
from numerica.motor import Paso, Resultado, raiz_referencia, resolver
from visualizacion import tema
from visualizacion.escenas import (
    Escena, escenas_desde_historial, muestrear, ventana,
)
from visualizacion.vistas_fisicas import crear_vista

SUBPASOS = 14          # cuadros por iteración a velocidad 1×
PISO_LOG = 1e-17       # dónde se dibujan los errores exactamente nulos
VARIABLE = {"Catenaria": "a", "Van der Waals": "V", "Equilibrio termico": "T"}


# ---------------------------------------------------------------- datos ---

@dataclass(frozen=True)
class Ejecucion:
    """Un método aplicado a un caso, con su historial completo del motor."""

    caso: Caso
    metodo: str
    resultado: Resultado
    raiz_ref: float | None
    tol_x: float = 1e-9
    tol_f: float = 1e-10

    @property
    def historial(self) -> list[Paso]:
        return self.resultado.historial


def metodo_por_nombre(nombre: str) -> MetodoRaiz:
    for metodo in METODOS:
        if type(metodo).__name__ == nombre:
            return metodo
    clave = tema.estilo(nombre).clave
    return metodo_por_nombre(clave)


def referencia_segura(caso: Caso) -> float | None:
    try:
        return raiz_referencia(caso.modelo.f, *caso.intervalo)
    except (ValueError, ArithmeticError):
        return None


def ejecutar(
    caso: Caso, metodo: str, *, tol_x: float = 1e-9, tol_f: float = 1e-10,
    max_iter: int = 200, raiz_ref: float | None = None,
) -> Ejecucion:
    """Corre ``metodo`` sobre ``caso`` con el motor numérico del equipo."""
    m = metodo_por_nombre(metodo)
    if raiz_ref is None:
        raiz_ref = referencia_segura(caso)
    x0, x1 = caso.intervalo if m.cerrado else caso.semillas
    modelo = caso.modelo
    resultado = resolver(
        m, modelo.f, x0, x1, modelo.df, tol_x=tol_x, tol_f=tol_f,
        max_iter=max_iter, escala_x=modelo.escala_x,
        escala_f=modelo.escala_f, raiz_ref=raiz_ref,
    )
    return Ejecucion(caso, type(m).__name__, resultado, raiz_ref, tol_x, tol_f)


def buscar_caso(nombre: str) -> Caso:
    for caso in casos_base():
        if caso.nombre.lower() == nombre.lower():
            return caso
    disponibles = ", ".join(c.nombre for c in casos_base())
    raise ValueError(f"Caso desconocido {nombre!r}. Disponibles: {disponibles}")


# ------------------------------------------------------------ utilidades ---

def _suave(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def _salida(u: float) -> float:
    """Ease-out exponencial: arranca rápido y se posa."""
    u = min(max(u, 0.0), 1.0)
    return 1.0 if u >= 1 else 1 - 2 ** (-10 * u)


def _fase(u: float, ini: float, fin: float) -> float:
    return min(max((u - ini) / (fin - ini), 0.0), 1.0)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def unidad(u: str) -> str:
    """Unidades legibles: m3/mol → m³/mol."""
    return u.replace("m3", "m³").replace("K4", "K⁴")


def formato(valor: float | None, cifras: int = 10) -> str:
    if valor is None or (isinstance(valor, float) and not isfinite(valor)):
        return "—"
    if valor == 0:
        return "0"
    if 1e-3 <= abs(valor) < 1e5:
        return f"{valor:.{cifras}g}"
    return f"{valor:.{max(cifras - 4, 3)}e}"


# --------------------------------------------------------------- disposición

def crear_ejes(fig, rect: Sequence[float] = (0.04, 0.06, 0.94, 0.84)) -> dict:
    """Crea los cuatro paneles dentro de ``rect`` (coordenadas de figura).

    ``curva`` (grande, arriba a la izquierda), ``info`` (tarjeta, arriba a la
    derecha), ``error`` y ``fisica`` (abajo).
    """
    x, y, w, h = rect
    sep_x, sep_y = 0.035 * w, 0.13 * h
    alto_sup = 0.58 * h
    alto_inf = h - alto_sup - sep_y
    ancho_info = 0.27 * w
    ancho_curva = w - ancho_info - sep_x
    ancho_err = 0.44 * w
    return {
        "curva": fig.add_axes((x, y + alto_inf + sep_y, ancho_curva, alto_sup)),
        "info": fig.add_axes((x + ancho_curva + sep_x, y + alto_inf + sep_y,
                              ancho_info, alto_sup)),
        "error": fig.add_axes((x, y, ancho_err, alto_inf)),
        "fisica": fig.add_axes((x + ancho_err + 1.6 * sep_x, y,
                                w - ancho_err - 1.6 * sep_x, alto_inf)),
    }


# ---------------------------------------------------------------- animador

class Animador:
    """Dibuja una :class:`Ejecucion` en los ejes dados, cuadro a cuadro.

    El tiempo ``t`` es continuo: su parte entera es la iteración (desde 0) y
    su parte fraccionaria la fase dentro de ella. ``t = n`` es el final.
    """

    def __init__(self, ejes: dict, ejecucion: Ejecucion, *, zoom: bool = True,
                 subpasos: int = SUBPASOS) -> None:
        self.ejes = ejes
        self.ej = ejecucion
        self.zoom = zoom
        self.subpasos = subpasos
        self.estilo = tema.estilo(ejecucion.metodo)
        self.modelo = ejecucion.caso.modelo
        self.f = self.modelo.f
        self.escenas: list[Escena] = escenas_desde_historial(
            ejecucion.historial, ejecucion.metodo, self.f)
        self.n = len(self.escenas)
        self.t = 0.0
        self._ventanas = self._calcular_ventanas()
        self._ventana_global = self._calcular_ventana_global()
        self._ancho_ref = self._ventanas[0][1] - self._ventanas[0][0] if self._ventanas else 1.0
        for ax in ejes.values():
            ax.cla()
        self._preparar_curva()
        self._preparar_info()
        self._preparar_error()
        self._preparar_fisica()
        self.mostrar(0.0)

    # ---- tiempo ---------------------------------------------------------
    @property
    def n_cuadros(self) -> int:
        return self.n * self.subpasos + 1

    def cuadro(self, i: int) -> None:
        self.mostrar(i / self.subpasos)

    @property
    def iteracion_actual(self) -> int:
        """Iteración visible, de 1 a n (0 si no hay historial)."""
        if not self.n:
            return 0
        return min(int(floor(self.t)), self.n - 1) + 1

    # ---- ventanas -------------------------------------------------------
    def _ancho_minimo(self) -> float:
        escala = max(self.modelo.escala_x,
                     abs(self.ej.raiz_ref or 0.0)) or 1.0
        return 4e-7 * escala

    def _calcular_ventanas(self) -> list[tuple[float, float]]:
        minimo = self._ancho_minimo()
        return [ventana(e.xs_relevantes, 0.22, minimo) for e in self.escenas]

    def _calcular_ventana_global(self) -> tuple[float, float]:
        caso = self.ej.caso
        xs = [*caso.intervalo] if self.ej.metodo in ("Biseccion", "FalsaPosicion") \
            else [*caso.semillas]
        if self.ej.raiz_ref is not None:
            xs.append(self.ej.raiz_ref)
        lo, hi = ventana(xs, 0.15)
        ancho = hi - lo
        for e in self.escenas:  # iterados razonables (no los que divergen)
            for x in e.xs_relevantes:
                if lo - 2 * ancho <= x <= hi + 2 * ancho:
                    lo, hi = min(lo, x), max(hi, x)
        return ventana([lo, hi], 0.06)

    def _ventana(self, i: int, u: float) -> tuple[float, float]:
        if not self.zoom or not self._ventanas:
            return self._ventana_global
        actual = self._ventanas[i]
        if i + 1 < self.n:
            s = _suave(_fase(u, 0.74, 1.0))
            sig = self._ventanas[i + 1]
            return _lerp(actual[0], sig[0], s), _lerp(actual[1], sig[1], s)
        return actual

    # ---- preparación de artistas ----------------------------------------
    def _preparar_curva(self) -> None:
        ax = self.ejes["curva"]
        c = self.estilo.color
        var = VARIABLE.get(self.modelo.nombre, "x")
        ax.set_xlabel(f"${var}$  ({unidad(self.modelo.unidad_x)})")
        unidad_f = "" if self.modelo.unidad_f == "1" else f"  ({self.modelo.unidad_f})"
        ax.set_ylabel(f"$f({var})${unidad_f}")
        tema.titulo(ax, f"{self.ej.caso.nombre}  ·  {self.estilo.nombre}",
                    f"construcción por {self.escenas[0].tipo if self.escenas else 'método'}")
        ax.axhline(0, color=tema.TINTA_3, lw=0.9, zorder=2)
        # Sin texto de desplazamiento (×1e-3) que choque con el título.
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:.3g}"))
        self.a_curva, = ax.plot([], [], color=tema.CURVA, lw=2.0, zorder=4)
        self.a_banda = Rectangle((0, 0), 0, 1, transform=ax.get_xaxis_transform(),
                                 facecolor=tema.con_alfa(c, 0.10), edgecolor="none",
                                 zorder=1)
        ax.add_patch(self.a_banda)
        self.a_bordes = [ax.axvline(0, color=tema.con_alfa(c, 0.55), lw=1.0,
                                    zorder=2, visible=False) for _ in range(2)]
        self.a_etq_bordes = [ax.text(0, 0.015, t, transform=ax.get_xaxis_transform(),
                                     ha="center", va="bottom", fontsize=9,
                                     color=c, fontweight=600, visible=False)
                             for t in ("a", "b")]
        self.a_ref = ax.axvline(0, color=tema.REFERENCIA, lw=1.0,
                                ls=(0, (4, 3)), zorder=2, visible=False)
        self.a_etq_ref = ax.text(0, 0.985, " x* referencia", transform=ax.get_xaxis_transform(),
                                 ha="left", va="top", fontsize=8.3,
                                 color=tema.TINTA_2, visible=False, clip_on=True)
        self.a_rastro = ax.scatter([], [], s=26, zorder=5, marker="|",
                                   linewidths=1.6)
        self.a_recta, = ax.plot([], [], color=c, lw=1.7, zorder=6,
                                ls=self.estilo.trazo if self.estilo.trazo != "-" else "-")
        self.a_anclas, = ax.plot([], [], "o", ms=7.5, mfc=tema.PANEL, mec=c,
                                 mew=1.8, zorder=8)
        self.a_caida, = ax.plot([], [], color=c, lw=1.1, ls=(0, (1.5, 2)), zorder=6)
        self.a_en_curva, = ax.plot([], [], "o", ms=5, color=c, zorder=8)
        self.a_pulso, = ax.plot([], [], "o", mfc="none", mec=c, mew=1.6, zorder=7)
        self.a_nuevo, = ax.plot([], [], self.estilo.marcador, ms=9, color=c,
                                mec=tema.PANEL, mew=1.6, zorder=9)
        self.a_etq_nuevo = ax.annotate("", (0, 0), xytext=(0, 13),
                                       textcoords="offset points", ha="center",
                                       va="bottom", fontsize=11, color=tema.TINTA,
                                       zorder=10)
        self.a_zoom = ax.text(0.012, 0.03, "", transform=ax.transAxes,
                              ha="left", va="bottom", fontsize=8.3,
                              color=tema.TINTA_2, fontfamily=[tema.FUENTE_DATOS, "monospace"])
        self.a_aviso = ax.text(0.5, 0.5, "", transform=ax.transAxes,
                               ha="center", va="center", fontsize=11,
                               color=tema.ALERTA, wrap=True)
        if self.ej.raiz_ref is not None:
            for art in (self.a_ref, self.a_etq_ref):
                art.set_visible(True)
            self.a_ref.set_xdata([self.ej.raiz_ref] * 2)
            self.a_etq_ref.set_x(self.ej.raiz_ref)
        if not self.n:
            self.a_aviso.set_text("El método no produjo iteraciones\n"
                                  f"{self.ej.resultado.motivo}")

    def _preparar_info(self) -> None:
        ax = self.ejes["info"]
        tema.ejes_limpios(ax)
        ax.set_facecolor(tema.PANEL)
        for lado in ax.spines.values():
            lado.set_visible(True)
            lado.set_color(tema.LINEA_PANEL)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        e = self.estilo
        ax.plot(0.075, 0.915, e.marcador, ms=10, color=e.color, mec=tema.PANEL,
                transform=ax.transAxes)
        ax.text(0.14, 0.915, e.nombre, transform=ax.transAxes, va="center",
                fontsize=14, fontweight=600, color=tema.TINTA,
                fontfamily=tema.familia_titulo())
        ax.text(0.06, 0.80, e.formula, transform=ax.transAxes, va="center",
                fontsize=11 if len(e.formula) < 50 else 9.6, color=tema.TINTA)
        ax.plot([0.06, 0.94], [0.715, 0.715], color=tema.LINEA_PANEL, lw=0.9,
                transform=ax.transAxes)
        var = VARIABLE.get(self.modelo.nombre, "x")
        u = unidad(self.modelo.unidad_x)
        etiquetas = [
            "iteración",
            f"${var}_k$  ({u})",
            f"$f({var}_k)$",
            f"$|{var}_k - {var}_{{k-1}}|$",
            f"$|{var}_k - {var}^*|$",
        ]
        self.i_valores = []
        y = 0.645
        for etq in etiquetas:
            ax.text(0.06, y, etq, transform=ax.transAxes, va="center",
                    fontsize=9, color=tema.TINTA_2)
            self.i_valores.append(ax.text(
                0.94, y, "", transform=ax.transAxes, va="center", ha="right",
                fontsize=10, color=tema.TINTA,
                fontfamily=[tema.FUENTE_DATOS, "monospace"]))
            y -= 0.092
        ax.plot([0.06, 0.94], [0.19, 0.19], color=tema.LINEA_PANEL, lw=0.9,
                transform=ax.transAxes)
        ref = formato(self.ej.raiz_ref)
        ax.text(0.06, 0.13, f"referencia  ${var}^*$ = {ref} {unidad(self.modelo.unidad_x)}",
                transform=ax.transAxes, va="center", fontsize=8.4, color=tema.TINTA_3)
        self.i_estado = ax.text(0.06, 0.055, "", transform=ax.transAxes,
                                va="center", fontsize=9.6, fontweight=600)

    def _preparar_error(self) -> None:
        ax = self.ejes["error"]
        tema.titulo(ax, "Convergencia", "escala logarítmica", tam=11.5)
        ax.set_yscale("log")
        ax.set_ylim(PISO_LOG / 4, 10)
        ax.set_xlabel("iteración k")
        c = self.estilo.color
        hist = self.ej.historial
        esc_x, esc_f = self.modelo.escala_x, self.modelo.escala_f
        self.k = np.array([p.k for p in hist], dtype=float)
        ev = [p.error_verd for p in hist]
        self.err = np.array([PISO_LOG if (e is None or e == 0) else e / esc_x
                             for e in ev], dtype=float)
        if all(e is None for e in ev):
            self.err[:] = np.nan
        self.res = np.array([max(abs(p.fx) / esc_f, PISO_LOG) for p in hist], dtype=float)
        ax.axhline(self.ej.tol_x, color=tema.TINTA_3, lw=0.9, ls=(0, (4, 3)))
        ax.axhline(self.ej.tol_f, color=tema.TINTA_3, lw=0.9, ls=(0, (1, 2)))
        ax.text(1.0, self.ej.tol_x, "tol_x ", transform=ax.get_yaxis_transform(),
                ha="right", va="bottom", fontsize=7.8, color=tema.TINTA_2)
        ax.text(1.0, self.ej.tol_f, "tol_f ", transform=ax.get_yaxis_transform(),
                ha="right", va="top", fontsize=7.8, color=tema.TINTA_2)
        self.e_err, = ax.plot([], [], color=c, lw=2.0, marker=self.estilo.marcador,
                              ms=5.5, mec=tema.PANEL, mew=1.0, label="error verdadero / escala")
        self.e_res, = ax.plot([], [], color=tema.mezclar(c, t=0.55), lw=1.4,
                              ls=(0, (3, 2)), label="|residual| / escala")
        validos = np.concatenate([self.err[np.isfinite(self.err)], self.res,
                                  [self.ej.tol_x, self.ej.tol_f]])
        hi = max(float(np.nanmax(validos)) * 8, 1.0) if validos.size else 1.0
        ax.set_ylim(PISO_LOG / 4, hi)
        ax.set_xlim(0.5, max(self.n, 2) + 0.5)
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.legend(loc="lower left", fontsize=7.8, handlelength=2.2)

    def _preparar_fisica(self) -> None:
        ax = self.ejes["fisica"]
        tema.titulo(ax, "Vista física", self.modelo.nombre.replace("termico", "térmico"),
                    tam=11.5)
        caso = self.ej.caso
        rango = (min(*caso.intervalo, *caso.semillas), max(*caso.intervalo, *caso.semillas))
        self.vista = crear_vista(ax, self.modelo, self.ej.raiz_ref,
                                 self.estilo.color, rango)

    def artistas_dinamicos(self) -> list:
        """Lo que cambia fuera del panel de la curva (para blitting)."""
        return [*self.i_valores, self.i_estado, self.e_err, self.e_res,
                *self.vista.dinamicos]

    # ---- dibujo -----------------------------------------------------------
    def mostrar(self, t: float) -> None:
        self.t = min(max(t, 0.0), float(max(self.n, 0)))
        if not self.n:
            self._dibujar_vacio()
            return
        i = min(int(floor(self.t)), self.n - 1)
        u = 1.0 if self.t >= self.n else self.t - i
        e = self.escenas[i]
        self._dibujar_curva(i, u, e)
        self._dibujar_info(i, u)
        self._dibujar_error(i, u)
        x_prev = self.escenas[i - 1].x_nuevo if i else (e.anclas[0][0] if e.anclas else None)
        visible = e.x_nuevo if u >= 0.5 else x_prev
        anterior = x_prev if u >= 0.5 else (self.escenas[i - 2].x_nuevo if i >= 2 else None)
        self.vista.actualizar(visible, anterior)

    def _dibujar_vacio(self) -> None:
        ax = self.ejes["curva"]
        lo, hi = self._ventana_global
        xs, ys = muestrear(self.f, lo, hi)
        self.a_curva.set_data(xs, ys)
        ax.set_xlim(lo, hi)
        self._ajustar_y(ys, [])
        self.i_valores[0].set_text("0")
        self.i_estado.set_text(self.ej.resultado.motivo)
        self.i_estado.set_color(tema.ALERTA)
        self.vista.actualizar(None)

    def _ajustar_y(self, ys: np.ndarray, extra: list[float]) -> None:
        vals = np.concatenate([ys[np.isfinite(ys)], np.array(extra, dtype=float), [0.0]])
        vals = vals[np.isfinite(vals)]
        lo, hi = float(vals.min()), float(vals.max())
        if hi - lo <= 0:
            hi, lo = hi + 1, lo - 1
        pad = 0.16 * (hi - lo)
        self.ejes["curva"].set_ylim(lo - pad, hi + pad)

    def _dibujar_curva(self, i: int, u: float, e: Escena) -> None:
        ax = self.ejes["curva"]
        c = self.estilo.color
        lo, hi = self._ventana(i, u)
        ax.set_xlim(lo, hi)
        xs, ys = muestrear(self.f, lo, hi, 420)
        self.a_curva.set_data(xs, ys)
        extra = [p[1] for p in e.anclas if lo <= p[0] <= hi]
        self._ajustar_y(ys, extra)
        ancho = hi - lo
        aumento = self._ancho_ref / ancho if ancho > 0 else 1.0
        self.a_zoom.set_text(f"zoom ×{aumento:,.3g}" if aumento > 1.5 else "")

        construir = _salida(_fase(u, 0.0, 0.42))
        caer = _salida(_fase(u, 0.40, 0.70))
        transicion = _suave(_fase(u, 0.74, 1.0))

        # Intervalo vigente (y el que sobrevive, en la transición).
        if e.intervalo is not None:
            a, b = e.intervalo
            if i + 1 < self.n and self.escenas[i + 1].intervalo is not None:
                a2, b2 = self.escenas[i + 1].intervalo
                a, b = _lerp(a, a2, transicion), _lerp(b, b2, transicion)
            self.a_banda.set_bounds(a, 0, b - a, 1)
            self.a_banda.set_visible(True)
            for linea, etq, x in zip(self.a_bordes, self.a_etq_bordes, (a, b)):
                linea.set_xdata([x, x])
                linea.set_visible(True)
                etq.set_x(x)
                etq.set_visible(lo < x < hi)
        else:
            self.a_banda.set_visible(False)
            for art in (*self.a_bordes, *self.a_etq_bordes):
                art.set_visible(False)

        # Puntos de apoyo sobre la curva.
        alfa_anclas = construir * (1 - 0.6 * transicion)
        if e.anclas:
            self.a_anclas.set_data([p[0] for p in e.anclas], [p[1] for p in e.anclas])
            self.a_anclas.set_alpha(max(alfa_anclas, 0.0))
        # Recta de construcción que crece desde los apoyos hasta el eje.
        if e.recta is not None:
            (x0, y0), (x1, y1) = e.recta
            if e.tipo in ("tangente", "secante"):
                # Desde el apoyo más alejado hasta el corte con el eje.
                inicio = max(e.anclas, key=lambda p: abs(p[0] - e.x_nuevo))
                fin = (e.x_nuevo, 0.0)
            else:
                inicio, fin = (x0, y0), (x1, y1)
            px = [inicio[0], _lerp(inicio[0], fin[0], construir)]
            py = [inicio[1], _lerp(inicio[1], fin[1], construir)]
            if construir >= 1:
                px, py = [x0, x1], [y0, y1]
            self.a_recta.set_data(px, py)
            self.a_recta.set_alpha(1 - 0.7 * transicion)
        else:
            self.a_recta.set_data([], [])

        # Nueva aproximación.
        xn, fn = e.x_nuevo, e.fx_nuevo
        if caer > 0:
            self.a_nuevo.set_data([xn], [0.0])
            self.a_nuevo.set_alpha(caer)
            self.a_caida.set_data([xn, xn], [0.0, fn * caer])
            if caer >= 1:
                self.a_en_curva.set_data([xn], [fn])
            else:
                self.a_en_curva.set_data([], [])
            pulso = _fase(u, 0.42, 0.85)
            self.a_pulso.set_data([xn], [0.0])
            self.a_pulso.set_markersize(9 + 24 * _salida(pulso))
            self.a_pulso.set_alpha(0.55 * (1 - pulso))
            self.a_etq_nuevo.xy = (xn, 0.0)
            self.a_etq_nuevo.set_text(f"$x_{{{e.k}}}$")
            self.a_etq_nuevo.set_alpha(caer)
        else:
            for art in (self.a_nuevo, self.a_caida, self.a_en_curva, self.a_pulso):
                art.set_data([], [])
            self.a_etq_nuevo.set_text("")

        # Rastro de aproximaciones anteriores (las más viejas, más tenues).
        previas = [s.x_nuevo for s in self.escenas[:i]]
        if previas:
            n = len(previas)
            colores = [tema.con_alfa(c, 0.15 + 0.55 * (j + 1) / n) for j in range(n)]
            self.a_rastro.set_offsets(np.column_stack([previas, np.zeros(n)]))
            self.a_rastro.set_color(colores)
            self.a_rastro.set_sizes([70] * n)
        else:
            self.a_rastro.set_offsets(np.empty((0, 2)))

    def _dibujar_info(self, i: int, u: float) -> None:
        paso = self.ej.historial[i]
        revelado = u >= 0.5
        final = self.t >= self.n or (i == self.n - 1 and u >= 0.7)
        vals = self.i_valores
        vals[0].set_text(f"{i + 1} / {self.n}")
        if revelado:
            vals[1].set_text(formato(paso.x))
            vals[2].set_text(formato(paso.fx, 6))
            vals[3].set_text(formato(paso.error_abs if isfinite(paso.error_abs) else None, 6))
            vals[4].set_text(formato(paso.error_verd, 6))
        else:
            for v in vals[1:]:
                v.set_text("…")
        r = self.ej.resultado
        if final:
            if r.convergio:
                self.i_estado.set_text(f"Convergió en {r.iteraciones} iteraciones")
                self.i_estado.set_color(tema.EXITO)
            else:
                self.i_estado.set_text(f"Sin convergencia: {r.motivo}")
                self.i_estado.set_color(tema.ALERTA)
        else:
            self.i_estado.set_text("Iterando…")
            self.i_estado.set_color(tema.TINTA_2)

    def _dibujar_error(self, i: int, u: float) -> None:
        hasta = i + (1 if u >= 0.55 else 0)
        self.e_err.set_data(self.k[:hasta], self.err[:hasta])
        self.e_res.set_data(self.k[:hasta], self.res[:hasta])


# ------------------------------------------------------- figura autónoma ---

def crear_figura(ejecucion: Ejecucion, *, zoom: bool = True, tam=(13.0, 7.6),
                 ventana: bool = True, subpasos: int = SUBPASOS):
    """Figura con los cuatro paneles y un encabezado; devuelve (fig, animador).

    Con ``ventana=False`` la figura no pasa por pyplot (útil para exportar
    desde la interfaz sin abrir otra ventana).
    """
    tema.aplicar_tema()
    if ventana:
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=tam)
    else:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        fig = Figure(figsize=tam)
        FigureCanvasAgg(fig)
    ejes = crear_ejes(fig, (0.055, 0.08, 0.915, 0.80))
    fig.text(0.055, 0.955, "Visualizador de raíces", fontsize=17, fontweight=600,
             fontfamily=tema.familia_titulo(), color=tema.TINTA,
             va="center")
    r = ejecucion.resultado
    estado = "convergió" if r.convergio else "no convergió"
    fig.text(0.97, 0.955, f"{r.iteraciones} iteraciones · {estado}",
             ha="right", va="center", fontsize=10, color=tema.TINTA_2)
    animador = Animador(ejes, ejecucion, zoom=zoom, subpasos=subpasos)
    return fig, animador


def animar(ejecucion: Ejecucion, *, fps: int = 24, zoom: bool = True):
    """FuncAnimation lista para ``plt.show()`` o para guardar."""
    from matplotlib.animation import FuncAnimation

    fig, animador = crear_figura(ejecucion, zoom=zoom)
    pausa = list(range(animador.n_cuadros)) + [animador.n_cuadros - 1] * fps
    anim = FuncAnimation(fig, lambda c: animador.cuadro(c), frames=pausa,
                         interval=1000 / fps, repeat=True)
    return fig, anim


def guardar_animacion(ejecucion: Ejecucion, ruta: str | Path, *, fps: int = 16,
                      dpi: int = 80, max_iter_animadas: int = 12,
                      subpasos: int = 9) -> Path:
    """Exporta GIF (Pillow) o MP4 (ffmpeg) según la extensión de ``ruta``.

    Las ejecuciones largas se recortan a ``max_iter_animadas`` para que el
    archivo sea manejable; el resto ocurre ya a escala sub-píxel.
    """
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter

    destino = Path(ruta)
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig, animador = crear_figura(ejecucion, ventana=False, subpasos=subpasos)
    n = min(animador.n, max_iter_animadas) if animador.n else 0
    ultimo = n * animador.subpasos if n < animador.n else animador.n_cuadros - 1
    cuadros = list(range(ultimo + 1)) + [ultimo] * fps
    anim = FuncAnimation(fig, lambda c: animador.cuadro(c), frames=cuadros,
                         interval=1000 / fps)
    escritor = FFMpegWriter(fps=fps) if destino.suffix.lower() == ".mp4" \
        else PillowWriter(fps=fps)
    anim.save(destino, writer=escritor, dpi=dpi)
    return destino


def main(argv: list[str] | None = None) -> None:
    nombres = [e.clave for e in tema.METODOS_ESTILO.values()]
    parser = argparse.ArgumentParser(description="Anima un método sobre un caso base.")
    parser.add_argument("--caso", default="Catenaria",
                        help="; ".join(c.nombre for c in casos_base()))
    parser.add_argument("--metodo", default="Newton", choices=nombres)
    parser.add_argument("--tol-x", type=float, default=1e-9)
    parser.add_argument("--tol-f", type=float, default=1e-10)
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument("--sin-zoom", action="store_true",
                        help="mantiene fija la ventana horizontal")
    parser.add_argument("--gif", type=Path, help="guarda la animación (.gif o .mp4)")
    args = parser.parse_args(argv)
    ej = ejecutar(buscar_caso(args.caso), args.metodo, tol_x=args.tol_x,
                  tol_f=args.tol_f, max_iter=args.max_iter)
    if args.gif:
        print(guardar_animacion(ej, args.gif))
        return
    import matplotlib.pyplot as plt

    _fig, _anim = animar(ej, zoom=not args.sin_zoom)  # mantener referencia viva
    plt.show()


if __name__ == "__main__":
    main()
