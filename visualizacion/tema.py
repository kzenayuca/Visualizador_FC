"""Identidad visual compartida: papel, tinta, un color por método y tipografía.

La paleta de métodos se validó para daltonismo sobre el fondo ``PAPEL``
(todas las parejas). Como una pareja queda en la banda de aviso, cada método
lleva además un marcador y un trazo propios: el color nunca es la única pista.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager

# Superficies y tintas -----------------------------------------------------
PAPEL = "#F7F3EA"         # fondo de la figura
PANEL = "#FBF9F4"         # fondo de los ejes
LINEA_PANEL = "#DDD5C4"   # bordes y separadores
REJILLA = "#E9E2D3"
TINTA = "#1F2328"         # texto principal (13.9:1 sobre PAPEL)
TINTA_2 = "#545A63"       # texto secundario (6.4:1 sobre PAPEL)
TINTA_3 = "#7C828A"       # notas y ejes menores (3.7:1, solo texto grande)
CURVA = "#2B2F36"         # f(x)
REFERENCIA = "#1F2328"    # raíz de referencia (trazo discontinuo)
ALERTA = "#A3342B"        # fallos de convergencia (siempre con texto)
EXITO = "#2F7A4D"         # convergencia (siempre con texto)
BOTON = "#EFE9DC"
BOTON_HOVER = "#E4DCCB"
BOTON_ACTIVO = "#1F2328"


@dataclass(frozen=True)
class EstiloMetodo:
    clave: str        # nombre de la clase en numerica.metodos
    nombre: str       # nombre para mostrar
    color: str
    marcador: str
    trazo: str
    formula: str      # mathtext
    orden: float      # orden teórico de convergencia


METODOS_ESTILO: dict[str, EstiloMetodo] = {
    "Biseccion": EstiloMetodo(
        "Biseccion", "Bisección", "#2867B2", "o", "-",
        r"$c=a+\dfrac{b-a}{2}$", 1.0),
    "FalsaPosicion": EstiloMetodo(
        "FalsaPosicion", "Falsa posición", "#D2652D", "s", "--",
        r"$c=a-\dfrac{f(a)\,(b-a)}{f(b)-f(a)}$", 1.0),
    "Newton": EstiloMetodo(
        "Newton", "Newton-Raphson", "#16967A", "D", "-",
        r"$x_{k+1}=x_k-\dfrac{f(x_k)}{f\,'(x_k)}$", 2.0),
    "Secante": EstiloMetodo(
        "Secante", "Secante", "#B03A8C", "^", "-.",
        r"$x_{k+1}=x_k-\dfrac{f(x_k)\,(x_k-x_{k-1})}{f(x_k)-f(x_{k-1})}$",
        (1 + 5 ** 0.5) / 2),
}

FUENTE_TEXTO = "IBM Plex Sans"
FUENTE_TITULO = "Source Serif 4"
FUENTE_DATOS = "IBM Plex Mono"

_DIR_FUENTES = Path(__file__).with_name("fuentes")
_aplicado = False


def estilo(metodo: str) -> EstiloMetodo:
    """Estilo de un método por nombre de clase (``Newton``) o para mostrar."""
    if metodo in METODOS_ESTILO:
        return METODOS_ESTILO[metodo]
    for e in METODOS_ESTILO.values():
        if e.nombre == metodo:
            return e
    raise KeyError(f"Método desconocido: {metodo}")


def con_alfa(color: str, alfa: float) -> tuple[float, float, float, float]:
    r, g, b = mpl.colors.to_rgb(color)
    return (r, g, b, alfa)


def mezclar(color: str, fondo: str = PANEL, t: float = 0.5) -> tuple[float, float, float]:
    """Mezcla opaca de ``color`` con ``fondo`` (t=1 → color puro)."""
    c, f = mpl.colors.to_rgb(color), mpl.colors.to_rgb(fondo)
    return tuple(f[i] + (c[i] - f[i]) * t for i in range(3))


def registrar_fuentes() -> bool:
    """Registra las fuentes incluidas; devuelve False si no hay ninguna."""
    rutas = sorted(_DIR_FUENTES.glob("*.ttf"))
    for ruta in rutas:
        font_manager.fontManager.addfont(str(ruta))
    return bool(rutas)


def aplicar_tema() -> None:
    """Configura ``rcParams`` una sola vez por proceso."""
    global _aplicado
    if _aplicado:
        return
    # El respaldo DejaVu no tiene peso 600; el aviso de sustitución es ruido.
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    hay_fuentes = registrar_fuentes()
    texto = [FUENTE_TEXTO, "DejaVu Sans"] if hay_fuentes else ["DejaVu Sans"]
    mpl.rcParams.update({
        "figure.facecolor": PAPEL,
        "savefig.facecolor": PAPEL,
        "axes.facecolor": PANEL,
        "axes.edgecolor": LINEA_PANEL,
        "axes.linewidth": 0.9,
        "axes.labelcolor": TINTA_2,
        "axes.titlecolor": TINTA,
        "axes.titlesize": 11.5,
        "axes.titleweight": 600,
        "axes.titlelocation": "left",
        "axes.titlepad": 9,
        "axes.labelsize": 9.5,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": mpl.cycler(
            color=[e.color for e in METODOS_ESTILO.values()]),
        "grid.color": REJILLA,
        "grid.linewidth": 0.8,
        "xtick.color": TINTA_3,
        "ytick.color": TINTA_3,
        "xtick.labelcolor": TINTA_2,
        "ytick.labelcolor": TINTA_2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        # Lista explícita: Matplotlib busca glifo a glifo (subíndices, flechas).
        "font.family": texto,
        "font.sans-serif": texto,
        "font.size": 10,
        "mathtext.fontset": "dejavusans",
        "legend.frameon": False,
        "legend.fontsize": 9,
        "legend.labelcolor": TINTA_2,
        "lines.linewidth": 2.0,
        "lines.solid_capstyle": "round",
        "lines.dash_capstyle": "round",
        "text.color": TINTA,
        "axes.formatter.use_mathtext": True,
        "axes.formatter.limits": (-3, 4),
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "animation.embed_limit": 60,
    })
    _aplicado = True


def familia_titulo() -> list[str]:
    """Serif de títulos si está registrada; si no, la serif de Matplotlib."""
    nombres = {f.name for f in font_manager.fontManager.ttflist}
    return [FUENTE_TITULO] if FUENTE_TITULO in nombres else ["DejaVu Serif"]


def titulo(ax, texto: str, sub: str | None = None, *, tam: float = 12.5) -> None:
    """Título serif en el borde izquierdo del eje, con subtítulo opcional."""
    ax.set_title("")
    ax.text(0, 1.0, texto, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=tam, fontfamily=familia_titulo(),
            fontweight=600, color=TINTA)
    if sub:
        ax.text(1.0, 1.0, sub, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8.8, color=TINTA_2)


def ejes_limpios(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for lado in ax.spines.values():
        lado.set_visible(False)
