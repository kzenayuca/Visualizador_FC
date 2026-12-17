"""Interfaz interactiva hecha solo con Matplotlib (sin Tk ni Qt explícitos).

Panel izquierdo: caso, método, parámetros físicos y numéricos.
Centro: animación del método (curva, tarjeta, convergencia y vista física).
Abajo: reproducir/pausar, avanzar y retroceder por iteración, barra de
iteraciones y velocidad.

Atajos: ``espacio`` reproduce/pausa, ``←``/``→`` iteración anterior/siguiente,
``inicio``/``fin`` salta a los extremos, ``enter`` vuelve a ejecutar.

Ejecutar con ``python -m visualizacion``.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from math import floor, isfinite
from pathlib import Path
from time import perf_counter

from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
from matplotlib.widgets import Button, CheckButtons, RadioButtons, Slider, TextBox

from fisica.casos import Caso, casos_base
from fisica.modelos import R_GAS, ModeloFisico
from numerica.motor import buscar_cambios_signo
from visualizacion import tema
from visualizacion.animador import (
    SUBPASOS, Animador, crear_ejes, ejecutar, formato, unidad,
)
from visualizacion.vistas_fisicas import parametros

TICK_MS = 33           # ~30 cuadros por segundo
PARADA = 0.72          # fase en la que una iteración se ve completa
RAIZ = Path(__file__).resolve().parents[1]


# ------------------------------------------------------ parámetros físicos

@dataclass(frozen=True)
class Campo:
    clave: str
    etiqueta: str
    unidad: str
    factor: float = 1.0  # valor mostrado = valor SI / factor


CAMPOS_FISICOS: dict[str, tuple[Campo, ...]] = {
    "Catenaria": (Campo("L", "L", "m"), Campo("h", "h", "m")),
    "Van der Waals": (Campo("P", "P", "MPa", 1e6), Campo("T", "T", "K")),
    "Equilibrio termico": (Campo("Q", "Q", "W"), Campo("T_a", "Tₐ", "K"),
                           Campo("hA", "hA", "W/K")),
}


def reconstruir_modelo(modelo: ModeloFisico, cambios: dict[str, float]) -> ModeloFisico:
    """Nuevo modelo con parámetros cambiados y escalas coherentes."""
    if not cambios:
        return modelo
    kw = {**parametros(modelo), **cambios}
    f = partial(modelo.f.func, **kw)
    df = partial(modelo.df.func, **kw) if isinstance(modelo.df, partial) else None
    escalas = {
        "Catenaria": lambda: (kw["L"], 1.0),
        "Van der Waals": lambda: (kw["b"], R_GAS * kw["T"]),
        "Equilibrio termico": lambda: (kw["T_a"], kw["Q"]),
    }
    ex, ef = escalas.get(modelo.nombre, lambda: (modelo.escala_x, modelo.escala_f))()
    return replace(modelo, f=f, df=df, escala_x=ex, escala_f=ef)


def rango_busqueda(modelo: ModeloFisico) -> tuple[float, float]:
    kw = parametros(modelo)
    if modelo.nombre == "Catenaria":
        return 0.02 * kw["L"], 50 * kw["L"]
    if modelo.nombre == "Van der Waals":
        return 1.001 * kw["b"], 200 * kw["b"]
    if modelo.nombre == "Equilibrio termico":
        return kw["T_a"], kw["T_a"] + 5000
    return -10.0, 10.0


def sugerir_intervalo(modelo: ModeloFisico, cerca_de: float) -> tuple[float, float] | None:
    """Intervalo con cambio de signo más cercano a ``cerca_de``."""
    lo, hi = rango_busqueda(modelo)
    tramos = buscar_cambios_signo(modelo.f, lo, hi, 4000)
    if not tramos:
        return None
    a, b = min(tramos, key=lambda t: abs((t[0] + t[1]) / 2 - cerca_de))
    paso = (hi - lo) / 4000
    for k in (3, 2, 1):  # ensancha mientras conserve el cambio de signo
        try:
            a2, b2 = max(lo, a - k * paso), min(hi, b + k * paso)
            Caso("tmp", modelo, (a2, b2), (a2, b2))
            return a2, b2
        except (ValueError, ArithmeticError):
            continue
    return (a, b) if a < b else None


# ------------------------------------------------------------ controles UI

def _px(fig, rect) -> tuple[float, float]:
    """Tamaño del rectángulo en puntos tipográficos (para dibujar a escala)."""
    ancho_in, alto_in = fig.get_size_inches()
    return rect[2] * ancho_in * 72, rect[3] * alto_in * 72


class Boton:
    """Botón redondeado con hover, dibujado dentro de su propio eje."""

    def __init__(self, fig, rect, texto: str = "", *, primario: bool = False,
                 icono: str | None = None, al_pulsar=None, tam: float = 9.5) -> None:
        self.fig = fig
        self.ax = fig.add_axes(rect)
        self.ax.set_navigate(False)
        self.W, self.H = _px(fig, rect)
        self.ax.set_xlim(0, self.W)
        self.ax.set_ylim(0, self.H)
        tema.ejes_limpios(self.ax)
        self.ax.patch.set_alpha(0)
        self.primario = primario
        self.base = tema.BOTON_ACTIVO if primario else tema.BOTON
        self.hover = "#3A3F47" if primario else tema.BOTON_HOVER
        self.fondo = FancyBboxPatch(
            (1, 1), self.W - 2, self.H - 2,
            boxstyle=f"round,pad=0,rounding_size={min(7, self.H / 2 - 1)}",
            facecolor=self.base, edgecolor="none" if primario else tema.LINEA_PANEL,
            linewidth=0.8)
        self.ax.add_patch(self.fondo)
        self.color_tinta = tema.PAPEL if primario else tema.TINTA
        self.texto = self.ax.text(self.W / 2, self.H / 2, texto, ha="center",
                                  va="center", fontsize=tam, color=self.color_tinta,
                                  fontweight=600 if primario else 400)
        self.iconos: dict[str, list] = {}
        self.boton = Button(self.ax, "", color="none", hovercolor="none")
        if al_pulsar:
            self.boton.on_clicked(lambda _e: al_pulsar())
        fig.canvas.mpl_connect("motion_notify_event", self._mover)
        if icono:
            self.dibujar_icono(icono)
            self.mostrar_icono(icono)

    def _mover(self, evento) -> None:
        dentro = evento.inaxes is self.ax
        color = self.hover if dentro else self.base
        if self.fondo.get_facecolor()[:3] != tema.mezclar(color, color, 1):
            self.fondo.set_facecolor(color)
            self.fig.canvas.draw_idle()

    def dibujar_icono(self, nombre: str) -> None:
        """Iconos geométricos: inicio, anterior, play, pausa, siguiente, fin."""
        cx, cy, s = self.W / 2, self.H / 2, self.H * 0.2
        c = self.color_tinta
        tri_der = lambda x: Polygon([(x - s * 0.8, cy - s), (x - s * 0.8, cy + s),
                                     (x + s * 0.8, cy)], closed=True, fc=c, ec=c,
                                    lw=1.2, joinstyle="round")
        tri_izq = lambda x: Polygon([(x + s * 0.8, cy - s), (x + s * 0.8, cy + s),
                                     (x - s * 0.8, cy)], closed=True, fc=c, ec=c,
                                    lw=1.2, joinstyle="round")
        barra = lambda x: Rectangle((x - s * 0.2, cy - s), s * 0.4, 2 * s, fc=c, ec="none")
        piezas = {
            "play": [tri_der(cx + s * 0.15)],
            "pausa": [Rectangle((cx - s * 0.75, cy - s), s * 0.5, 2 * s, fc=c, ec="none"),
                      Rectangle((cx + s * 0.25, cy - s), s * 0.5, 2 * s, fc=c, ec="none")],
            "anterior": [tri_izq(cx + s * 0.25), barra(cx - s * 0.85)],
            "siguiente": [tri_der(cx - s * 0.25), barra(cx + s * 0.85)],
            "inicio": [tri_izq(cx + s * 0.95), tri_izq(cx - s * 0.45), barra(cx - s * 1.5)],
            "fin": [tri_der(cx - s * 0.95), tri_der(cx + s * 0.45), barra(cx + s * 1.5)],
        }[nombre]
        for p in piezas:
            self.ax.add_patch(p)
            p.set_visible(False)
        self.iconos[nombre] = piezas

    def mostrar_icono(self, nombre: str) -> None:
        for clave, piezas in self.iconos.items():
            for p in piezas:
                p.set_visible(clave == nombre)


def _etiqueta(fig, x, y, texto, *, tam=9.2, color=tema.TINTA, peso=600, **kw):
    return fig.text(x, y, texto, fontsize=tam, color=color, fontweight=peso,
                    va="bottom", **kw)


def _caja(fig, rect, inicial: str, etiqueta: str, sufijo: str = "") -> TextBox:
    ax = fig.add_axes(rect)
    caja = TextBox(ax, "", initial=inicial, color=tema.PANEL,
                   hovercolor="#FFFFFF", textalignment="right")
    for lado in ax.spines.values():
        lado.set_color(tema.LINEA_PANEL)
        lado.set_visible(True)
    caja.text_disp.set_fontfamily([tema.FUENTE_DATOS, "monospace"])
    caja.text_disp.set_fontsize(9)
    caja.text_disp.set_color(tema.TINTA)
    x, y, w, h = rect
    caja.etiqueta = fig.text(x, y + h + 0.004, etiqueta, fontsize=8.6,
                             color=tema.TINTA_2, va="bottom", ha="left")
    if sufijo:
        fig.text(x + w, y + h + 0.004, sufijo, fontsize=8, color=tema.TINTA_3,
                 va="bottom", ha="right")
    return caja


def _texto_num(valor: float) -> str:
    return f"{valor:.6g}"


# ---------------------------------------------------------------- interfaz

class Interfaz:
    """Ventana principal. ``Interfaz().mostrar()`` abre la aplicación."""

    ANCHO, ALTO = 15.6, 9.2
    X0, W_LATERAL = 0.016, 0.208

    def __init__(self, fig=None) -> None:
        import matplotlib.pyplot as plt

        tema.aplicar_tema()
        self.casos_base = casos_base()
        self.fig = fig or plt.figure(figsize=(self.ANCHO, self.ALTO))
        try:
            self.fig.canvas.manager.set_window_title("Visualizador FC · métodos de raíces")
        except AttributeError:
            pass
        self.idx_caso = 0
        self.metodo = "Biseccion"
        self.t = 0.0
        self.reproduciendo = False
        self.objetivo: float | None = None
        self.velocidad = 1.0
        self._sincronizando = False
        self._fondo = None
        self._blit = False
        self._reloj = perf_counter()
        self.cajas_fisicas: dict[str, TextBox] = {}
        self._ejes_fisicos: list = []
        self._textos_fisicos: list = []
        self.caso_actual: Caso = self.casos_base[0]

        self._encabezado()
        self._lateral()
        self.ejes = crear_ejes(self.fig, (0.268, 0.175, 0.712, 0.705))
        self._transporte()
        self._cargar_caso(0)

        self.timer = self.fig.canvas.new_timer(interval=TICK_MS)
        self.timer.add_callback(self._tic)
        self.timer.start()
        self.fig.canvas.mpl_connect("key_press_event", self._tecla)

    # ---- construcción --------------------------------------------------
    def _encabezado(self) -> None:
        f = self.fig
        f.text(self.X0 + 0.004, 0.962, "Visualizador FC", fontsize=19, fontweight=600,
               fontfamily=tema.familia_titulo(), color=tema.TINTA, va="center")
        f.text(self.X0 + 0.004, 0.927, "Raíces de ecuaciones no lineales en modelos físicos",
               fontsize=9.6, color=tema.TINTA_2, va="center")
        self.estado = f.text(0.98, 0.955, "", fontsize=9.4, color=tema.TINTA_2,
                             ha="right", va="center")

    def _lateral(self) -> None:
        f, x0, w = self.fig, self.X0, self.W_LATERAL
        f.patches.append(FancyBboxPatch(
            (x0, 0.03), w, 0.865, boxstyle="round,pad=0,rounding_size=0.006",
            transform=f.transFigure, facecolor=tema.PANEL, edgecolor=tema.LINEA_PANEL,
            linewidth=0.8, zorder=-1, mutation_aspect=self.ANCHO / self.ALTO))
        xi, wi = x0 + 0.012, w - 0.024

        _etiqueta(f, xi, 0.858, "Caso")
        ax = f.add_axes((xi - 0.004, 0.71, wi, 0.145))
        ax.set_navigate(False)
        nombres = [c.nombre for c in self.casos_base]
        self.radio_caso = RadioButtons(
            ax, nombres, active=0,
            label_props={"fontsize": [9.6] * len(nombres), "color": [tema.TINTA] * len(nombres)},
            radio_props={"s": [52] * len(nombres), "facecolor": tema.TINTA,
                         "edgecolor": tema.TINTA_3})
        self._limpiar_radio(ax)
        self.radio_caso.on_clicked(lambda nombre: self._cargar_caso(nombres.index(nombre)))

        _etiqueta(f, xi, 0.672, "Método")
        ax = f.add_axes((xi - 0.004, 0.548, wi, 0.122))
        ax.set_navigate(False)
        estilos = list(tema.METODOS_ESTILO.values())
        self.radio_metodo = RadioButtons(
            ax, [e.nombre for e in estilos], active=0,
            label_props={"fontsize": [9.6] * 4, "color": [tema.TINTA] * 4},
            radio_props={"s": [58] * 4, "facecolor": [e.color for e in estilos],
                         "edgecolor": [e.color for e in estilos]})
        self._limpiar_radio(ax)
        self.radio_metodo.on_clicked(self._elegir_metodo)

        self.y_fisicos = 0.515
        self.titulo_fisicos = _etiqueta(f, xi, self.y_fisicos, "Parámetros físicos")

        y = 0.37
        self.etq_puntos = _etiqueta(f, xi, y + 0.052, "Intervalo [a, b]")
        mitad = (wi - 0.008) / 2
        self.caja_x0 = _caja(f, (xi, y, mitad, 0.03), "", "a")
        self.caja_x1 = _caja(f, (xi + mitad + 0.008, y, mitad, 0.03), "", "b")
        y -= 0.088
        _etiqueta(f, xi, y + 0.052, "Criterio de parada")
        self.caja_tol = _caja(f, (xi, y, mitad, 0.03), "1e-9", "tol_x")
        self.caja_iter = _caja(f, (xi + mitad + 0.008, y, mitad, 0.03), "200", "máx. iter.")
        for caja in (self.caja_x0, self.caja_x1, self.caja_tol, self.caja_iter):
            caja.on_submit(lambda _t: self.ejecutar())

        y -= 0.062
        Boton(f, (xi, y, mitad, 0.038), "Ejecutar", primario=True, al_pulsar=self.ejecutar)
        Boton(f, (xi + mitad + 0.008, y, mitad, 0.038), "Restaurar",
              al_pulsar=lambda: self._cargar_caso(self.idx_caso))

        y -= 0.048
        ax = f.add_axes((xi - 0.004, y, wi, 0.036))
        ax.set_navigate(False)
        self.check_zoom = CheckButtons(
            ax, ["Zoom automático"], [True],
            label_props={"fontsize": [9.2], "color": [tema.TINTA]},
            frame_props={"edgecolor": [tema.TINTA_3], "facecolor": [tema.PANEL], "s": [64]},
            check_props={"facecolor": [tema.TINTA], "s": [64]})
        self._limpiar_radio(ax)
        self.check_zoom.on_clicked(lambda _l: self._reconstruir_animador(conservar_t=True))

        y -= 0.05
        Boton(f, (xi, y, wi, 0.036), "Comparar los cuatro métodos",
              al_pulsar=self.comparar, tam=9.2)
        y -= 0.044
        Boton(f, (xi, y, wi, 0.036), "Exportar animación GIF",
              al_pulsar=self.exportar_gif, tam=9.2)

        f.text(xi, 0.042, "espacio reproducir · ← → iteración · enter ejecutar",
               fontsize=7.8, color=tema.TINTA_3, va="bottom")

    @staticmethod
    def _limpiar_radio(ax) -> None:
        tema.ejes_limpios(ax)
        ax.patch.set_alpha(0)

    def _transporte(self) -> None:
        f = self.fig
        y, h = 0.045, 0.05
        x = 0.268
        self.b_inicio = Boton(f, (x, y, 0.034, h), icono="inicio", al_pulsar=self.ir_inicio)
        self.b_ant = Boton(f, (x + 0.038, y, 0.034, h), icono="anterior", al_pulsar=self.anterior)
        self.b_play = Boton(f, (x + 0.076, y, 0.046, h), primario=True, icono="play",
                            al_pulsar=self.alternar)
        self.b_play.dibujar_icono("pausa")
        self.b_sig = Boton(f, (x + 0.126, y, 0.034, h), icono="siguiente", al_pulsar=self.siguiente)
        self.b_fin = Boton(f, (x + 0.164, y, 0.034, h), icono="fin", al_pulsar=self.ir_fin)

        ax = f.add_axes((0.505, y + 0.012, 0.29, 0.026))
        self.slider_iter = Slider(ax, "", 0, 1, valinit=0, valstep=1,
                                  color=tema.TINTA, track_color=tema.REJILLA,
                                  initcolor="none",
                                  handle_style={"facecolor": tema.PANEL,
                                                "edgecolor": tema.TINTA, "size": 11})
        self.slider_iter.valtext.set_visible(False)
        self.slider_iter.on_changed(self._mover_slider)
        f.text(0.505, y + 0.043, "iteración", fontsize=8.4, color=tema.TINTA_2)
        self.texto_iter = f.text(0.795, y + 0.043, "", fontsize=8.6, ha="right",
                                 color=tema.TINTA,
                                 fontfamily=[tema.FUENTE_DATOS, "monospace"])

        ax = f.add_axes((0.835, y + 0.012, 0.145, 0.026))
        self.slider_vel = Slider(ax, "", 0.25, 4.0, valinit=1.0,
                                 color=tema.TINTA_3, track_color=tema.REJILLA,
                                 initcolor="none",
                                 handle_style={"facecolor": tema.PANEL,
                                               "edgecolor": tema.TINTA_2, "size": 10})
        self.slider_vel.valtext.set_visible(False)
        f.text(0.835, y + 0.043, "velocidad", fontsize=8.4, color=tema.TINTA_2)
        self.texto_vel = f.text(0.98, y + 0.043, "1.0×", fontsize=8.6, ha="right",
                                color=tema.TINTA, fontfamily=[tema.FUENTE_DATOS, "monospace"])
        self.slider_vel.on_changed(self._cambiar_velocidad)

    # ---- parámetros ----------------------------------------------------
    def _construir_campos_fisicos(self, modelo: ModeloFisico) -> None:
        for ax in self._ejes_fisicos:
            ax.remove()
        for t in self._textos_fisicos:
            t.remove()
        self._ejes_fisicos, self._textos_fisicos, self.cajas_fisicas = [], [], {}
        campos = CAMPOS_FISICOS.get(modelo.nombre, ())
        kw = parametros(modelo)
        xi, wi = self.X0 + 0.012, self.W_LATERAL - 0.024
        n = max(len(campos), 1)
        ancho = (wi - 0.008 * (n - 1)) / n
        y = self.y_fisicos - 0.058
        textos_antes = set(self.fig.texts)
        for j, campo in enumerate(campos):
            rect = (xi + j * (ancho + 0.008), y, ancho, 0.03)
            caja = _caja(self.fig, rect, _texto_num(kw[campo.clave] / campo.factor),
                         campo.etiqueta, campo.unidad)
            caja.on_submit(lambda _t: self.ejecutar())
            self.cajas_fisicas[campo.clave] = caja
            self._ejes_fisicos.append(caja.ax)
        if not campos:
            self.fig.text(xi, y + 0.01, "Este modelo no tiene parámetros editables",
                          fontsize=8.4, color=tema.TINTA_3)
        self._textos_fisicos = [t for t in self.fig.texts if t not in textos_antes]

    def _leer(self, caja: TextBox, nombre: str) -> float:
        try:
            valor = float(caja.text.strip().replace(",", "."))
        except ValueError:
            raise ValueError(f"{nombre}: «{caja.text}» no es un número") from None
        if not isfinite(valor):
            raise ValueError(f"{nombre} debe ser finito")
        return valor

    def _armar_caso(self) -> tuple[Caso, str | None]:
        base = self.casos_base[self.idx_caso]
        cambios = {}
        for campo in CAMPOS_FISICOS.get(base.modelo.nombre, ()):
            if campo.clave in self.cajas_fisicas:
                cambios[campo.clave] = self._leer(self.cajas_fisicas[campo.clave],
                                                  campo.etiqueta) * campo.factor
        originales = parametros(base.modelo)
        cambios = {k: v for k, v in cambios.items() if v != originales.get(k)}
        modelo = reconstruir_modelo(base.modelo, cambios)
        p0 = self._leer(self.caja_x0, "a" if self._cerrado() else "x₀")
        p1 = self._leer(self.caja_x1, "b" if self._cerrado() else "x₁")
        if self._cerrado():
            intervalo, semillas = (min(p0, p1), max(p0, p1)), base.semillas
        else:
            intervalo, semillas = base.intervalo, (p0, p1)
        aviso = None
        try:
            caso = Caso(base.nombre, modelo, intervalo, semillas)
        except (ValueError, ArithmeticError) as exc:
            if not cambios:
                raise ValueError(str(exc)) from None
            # Parámetros físicos nuevos: buscar un intervalo válido cercano.
            centro = (base.intervalo[0] + base.intervalo[1]) / 2
            sugerido = sugerir_intervalo(modelo, centro)
            if sugerido is None:
                raise ValueError("Con estos parámetros no se encontró ningún cambio de signo") from None
            semillas_nuevas = semillas
            try:
                Caso("tmp", modelo, sugerido, semillas)
            except (ValueError, ArithmeticError):
                semillas_nuevas = sugerido
            caso = Caso(base.nombre, modelo, sugerido, semillas_nuevas)
            aviso = (f"Intervalo ajustado a [{formato(sugerido[0], 5)}, "
                     f"{formato(sugerido[1], 5)}]")
        return caso, aviso

    def _cerrado(self) -> bool:
        return self.metodo in ("Biseccion", "FalsaPosicion")

    def _rellenar_puntos(self, caso: Caso) -> None:
        a, b = caso.intervalo if self._cerrado() else caso.semillas
        self.caja_x0.set_val(_texto_num(a))
        self.caja_x1.set_val(_texto_num(b))
        u = unidad(caso.modelo.unidad_x)
        nombres = ("a", "b") if self._cerrado() else ("$x_0$", "$x_1$")
        self.caja_x0.etiqueta.set_text(nombres[0])
        self.caja_x1.etiqueta.set_text(nombres[1] + ("  (no se usa)" if self.metodo == "Newton" else ""))
        if self._cerrado():
            self.etq_puntos.set_text(f"Intervalo [a, b]  ({u})")
        elif self.metodo == "Newton":
            self.etq_puntos.set_text(f"Semilla $x_0$  ({u})")
        else:
            self.etq_puntos.set_text(f"Semillas $x_0$, $x_1$  ({u})")

    # ---- acciones --------------------------------------------------------
    def _cargar_caso(self, idx: int) -> None:
        self.idx_caso = idx
        caso = self.casos_base[idx]
        self.caso_actual = caso
        self._construir_campos_fisicos(caso.modelo)
        self._silenciar_cajas(True)
        self._rellenar_puntos(caso)
        self.caja_tol.set_val("1e-9")
        self.caja_iter.set_val("200")
        self._silenciar_cajas(False)
        self.ejecutar()

    def _silenciar_cajas(self, silencio: bool) -> None:
        for caja in (self.caja_x0, self.caja_x1, self.caja_tol, self.caja_iter):
            caja.eventson = not silencio

    def _elegir_metodo(self, nombre: str) -> None:
        # Leer las cajas con el método anterior: intervalo o semillas.
        try:
            caso, _ = self._armar_caso()
        except ValueError:
            caso = self.caso_actual
        self.metodo = tema.estilo(nombre).clave
        self._silenciar_cajas(True)
        self._rellenar_puntos(caso)
        self._silenciar_cajas(False)
        self.ejecutar()

    def ejecutar(self) -> None:
        try:
            caso, aviso = self._armar_caso()
            tol = self._leer(self.caja_tol, "tol_x")
            max_iter = int(self._leer(self.caja_iter, "máx. iter."))
            if tol <= 0 or max_iter < 1:
                raise ValueError("tol_x debe ser positiva y máx. iter. ≥ 1")
            ej = ejecutar(caso, self.metodo, tol_x=tol, max_iter=max_iter)
        except (ValueError, ArithmeticError) as exc:
            self._mensaje(f"No se pudo ejecutar: {exc}", tema.ALERTA)
            return
        self.caso_actual = caso
        self.ejecucion = ej
        if aviso:
            self._silenciar_cajas(True)
            self._rellenar_puntos(caso)
            self._silenciar_cajas(False)
        self._reconstruir_animador(conservar_t=False)
        r = ej.resultado
        resumen = (f"{tema.estilo(self.metodo).nombre}: "
                   + (f"convergió en {r.iteraciones} iteraciones"
                      if r.convergio else f"sin convergencia ({r.motivo})"))
        self._mensaje(f"{aviso} · {resumen}" if aviso else resumen,
                      tema.TINTA_2 if r.convergio and not aviso else
                      (tema.ALERTA if not r.convergio else tema.TINTA_2))
        self.t = 0.0
        self.objetivo = None
        self.reproducir()

    def _reconstruir_animador(self, conservar_t: bool) -> None:
        if not hasattr(self, "ejecucion"):
            return
        t = self.t if conservar_t else 0.0
        zoom = self.check_zoom.get_status()[0]
        self.animador = Animador(self.ejes, self.ejecucion, zoom=zoom)
        n = max(self.animador.n, 1)
        self._sincronizando = True
        self.slider_iter.valmax = n
        self.slider_iter.ax.set_xlim(0, n)
        self.slider_iter.set_val(0)
        self._sincronizando = False
        self.slider_iter.poly.set_color(tema.estilo(self.metodo).color)
        self.t = min(t, self.animador.n)
        if self._blit:  # artistas nuevos: recapturar el fondo
            self._marcar_animados()
            self._fondo = None
            self.fig.canvas.draw_idle()
        self._pintar()

    def _mensaje(self, texto: str, color: str = tema.TINTA_2) -> None:
        self.estado.set_text(texto)
        self.estado.set_color(color)
        self.fig.canvas.draw_idle()

    def comparar(self) -> None:
        from visualizacion.graficas import figura_comparativa_caso

        try:
            tol = self._leer(self.caja_tol, "tol_x")
            max_iter = int(self._leer(self.caja_iter, "máx. iter."))
            fig = figura_comparativa_caso(self.caso_actual, tol_x=tol, max_iter=max_iter)
        except (ValueError, ArithmeticError) as exc:
            self._mensaje(f"No se pudo comparar: {exc}", tema.ALERTA)
            return
        fig.show()

    def exportar_gif(self) -> None:
        from visualizacion.animador import guardar_animacion

        nombre = f"{self.caso_actual.nombre}_{self.metodo}".replace(" ", "_").lower()
        ruta = RAIZ / "resultados" / "animaciones" / f"{nombre}.gif"
        self._mensaje("Exportando GIF…")
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        try:
            guardar_animacion(self.ejecucion, ruta)
        except Exception as exc:  # noqa: BLE001 - se informa en la interfaz
            self._mensaje(f"No se pudo exportar: {exc}", tema.ALERTA)
            return
        self._mensaje(f"GIF guardado en {ruta.relative_to(RAIZ)}", tema.EXITO)

    # ---- reproducción ------------------------------------------------------
    def _paradas(self) -> list[float]:
        n = self.animador.n
        return [i + PARADA for i in range(n)] + [float(n)] if n else [0.0]

    def reproducir(self) -> None:
        if self.t >= self.animador.n:
            self.t = 0.0
        self.reproduciendo = True
        self.b_play.mostrar_icono("pausa")

    def pausar(self) -> None:
        self.reproduciendo = False
        self.objetivo = None
        self.b_play.mostrar_icono("play")
        self.fig.canvas.draw_idle()

    def alternar(self) -> None:
        self.pausar() if self.reproduciendo else self.reproducir()

    def siguiente(self) -> None:
        self.reproduciendo = False
        self.b_play.mostrar_icono("play")
        destino = next((p for p in self._paradas() if p > self.t + 1e-9), None)
        if destino is not None:
            self.objetivo = destino

    def anterior(self) -> None:
        self.reproduciendo = False
        self.b_play.mostrar_icono("play")
        previas = [p for p in self._paradas() if p < self.t - 1e-9]
        self.objetivo = None
        self.t = previas[-1] if previas else 0.0
        self._pintar()

    def ir_inicio(self) -> None:
        self.pausar()
        self.t = 0.0
        self._pintar()

    def ir_fin(self) -> None:
        self.pausar()
        self.t = float(self.animador.n)
        self._pintar()

    def _cambiar_velocidad(self, valor: float) -> None:
        self.velocidad = valor
        self.texto_vel.set_text(f"{valor:.2g}×")

    def _mover_slider(self, valor: float) -> None:
        if self._sincronizando:
            return
        self.reproduciendo = False
        self.objetivo = None
        self.b_play.mostrar_icono("play")
        k = int(round(valor))
        self.t = 0.0 if k <= 0 else min(k - 1 + PARADA, float(self.animador.n))
        if k >= self.animador.n:
            self.t = float(self.animador.n)
        self._pintar(sincronizar=False)

    def _tic(self) -> None:
        ahora = perf_counter()
        dt = min(ahora - self._reloj, 0.1)  # tiempo real, no cuadros
        self._reloj = ahora
        if not hasattr(self, "animador"):
            return
        paso = dt * 24 / SUBPASOS
        if self.objetivo is not None:
            self.t = min(self.t + paso * max(self.velocidad, 1.0) * 1.6, self.objetivo)
            if self.t >= self.objetivo:
                self.objetivo = None
            self._pintar()
        elif self.reproduciendo:
            self.t += paso * self.velocidad
            if self.t >= self.animador.n:
                self.t = float(self.animador.n)
                self.pausar()
            self._pintar()

    def _pintar(self, sincronizar: bool = True) -> None:
        self.animador.mostrar(self.t)
        k = self.animador.iteracion_actual
        hecho = self.t - floor(self.t) >= 0.5 or self.t >= self.animador.n
        visible = k if hecho else k - 1
        if sincronizar:
            self._sincronizando = True
            self.slider_iter.set_val(max(visible, 0))
            self._sincronizando = False
        self.texto_iter.set_text(f"{max(visible, 0)} / {self.animador.n}")
        self._refrescar()

    # ---- blitting: solo se redibujan los paneles animados --------------
    def _animados(self) -> list:
        # La curva cambia de límites: se repinta el panel entero. En los
        # demás paneles solo se repintan los artistas que cambian.
        return [self.ejes["curva"], *self.animador.artistas_dinamicos(),
                self.slider_iter.ax, self.texto_iter]

    def _marcar_animados(self) -> None:
        for artista in self._animados():
            artista.set_animated(True)

    def activar_blit(self) -> None:
        """Repinta solo lo que cambia; el resto de la ventana queda en caché."""
        if not getattr(self.fig.canvas, "supports_blit", False):
            return
        self._marcar_animados()
        self.slider_iter.drawon = False
        self._blit = True
        self.fig.canvas.mpl_connect("draw_event", self._al_dibujar)
        self.fig.canvas.mpl_connect("close_event", lambda _e: self.timer.stop())
        self.fig.canvas.mpl_connect("resize_event", lambda _e: setattr(self, "_fondo", None))

    def _al_dibujar(self, _evento) -> None:
        self._fondo = self.fig.canvas.copy_from_bbox(self.fig.bbox)
        self._dibujar_animados()

    def _dibujar_animados(self) -> None:
        for artista in self._animados():
            self.fig.draw_artist(artista)

    def _refrescar(self) -> None:
        canvas = self.fig.canvas
        if not self._blit or self._fondo is None:
            canvas.draw_idle()
            return
        canvas.restore_region(self._fondo)
        self._dibujar_animados()
        canvas.blit(self.fig.bbox)

    def _tecla(self, evento) -> None:
        acciones = {
            " ": self.alternar, "right": self.siguiente, "left": self.anterior,
            "home": self.ir_inicio, "end": self.ir_fin, "enter": self.ejecutar,
        }
        if any(isinstance(c, TextBox) and c.capturekeystrokes
               for c in (self.caja_x0, self.caja_x1, self.caja_tol, self.caja_iter,
                         *self.cajas_fisicas.values())):
            return  # escribiendo en una caja de texto
        accion = acciones.get(evento.key)
        if accion:
            accion()

    def mostrar(self) -> None:
        import matplotlib.pyplot as plt

        self.activar_blit()
        plt.show()


def main() -> None:
    Interfaz().mostrar()


if __name__ == "__main__":
    main()
