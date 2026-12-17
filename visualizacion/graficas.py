"""Gráficas comparativas de errores, iteraciones y orden de convergencia.

Usa los :class:`numerica.motor.Experimento` producidos por
``ejecutar_experimentos`` (las 20 ejecuciones base). Ejecutar::

    python -m visualizacion.graficas            # PNG en resultados/figuras/
    python -m visualizacion.graficas --mostrar  # además abre las ventanas

Cada método conserva su color, marcador y trazo en todas las figuras.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from fisica.casos import Caso
from numerica.motor import Experimento, comparar_metodos, ejecutar_experimentos
from visualizacion import tema

PISO_LOG = 1e-17


def _serie_error(exp_resultado, escala_x: float) -> tuple[np.ndarray, np.ndarray]:
    hist = exp_resultado.historial
    k = np.array([p.k for p in hist], dtype=float)
    e = np.array([PISO_LOG if (p.error_verd in (None, 0)) else p.error_verd / escala_x
                  for p in hist], dtype=float)
    return k, e


def _casos(experimentos: Sequence[Experimento]) -> list[Caso]:
    vistos: dict[str, Caso] = {}
    for exp in experimentos:
        vistos.setdefault(exp.caso.nombre, exp.caso)
    return list(vistos.values())


def _metodos(experimentos: Sequence[Experimento]) -> list[str]:
    return list(dict.fromkeys(exp.metodo for exp in experimentos))


def _encabezado(fig, titulo: str, sub: str) -> None:
    alto = fig.get_figheight()  # posiciones fijas en pulgadas
    fig.text(0.04, 1 - 0.22 / alto, titulo, fontsize=16, fontweight=600, va="top",
             fontfamily=tema.familia_titulo(), color=tema.TINTA)
    fig.text(0.04, 1 - 0.60 / alto, sub, fontsize=9.6, va="top", color=tema.TINTA_2)


def _leyenda_metodos(ax_o_fig, metodos: Iterable[str], *, con_orden: bool = False, **kw):
    from matplotlib.lines import Line2D

    def etiqueta(m: str) -> str:
        e = tema.estilo(m)
        return f"{e.nombre}\norden teórico {e.orden:.3g}" if con_orden else e.nombre

    manejadores = [
        Line2D([], [], color=tema.estilo(m).color, ls=tema.estilo(m).trazo,
               marker=tema.estilo(m).marcador, ms=6, mec=tema.PANEL, lw=2,
               label=etiqueta(m))
        for m in metodos
    ]
    return ax_o_fig.legend(handles=manejadores, **kw)


def dibujar_convergencia(ax, resultados: dict, caso: Caso, *, tol_x: float | None = 1e-9,
                         etiquetas: bool = True) -> None:
    """Error verdadero escalado vs iteración para varios métodos en ``ax``."""
    esc = caso.modelo.escala_x
    ax.set_yscale("log")
    ax.set_ylim(PISO_LOG / 4, 10)
    k_max = 1
    for metodo, res in resultados.items():
        e = tema.estilo(metodo)
        k, err = _serie_error(res, esc)
        if not k.size:
            continue
        k_max = max(k_max, int(k[-1]))
        ax.plot(k, err, color=e.color, ls=e.trazo, marker=e.marcador, ms=4.2,
                mec=tema.PANEL, mew=0.8, lw=1.7, zorder=3)
        if etiquetas:
            ax.annotate(f"{len(k)}", (k[-1], err[-1]), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=7.6,
                        color=tema.TINTA_2)
    if tol_x:
        ax.axhline(tol_x, color=tema.TINTA_3, lw=0.8, ls=(0, (4, 3)), zorder=2)
    ax.set_xlim(0, k_max + 3)
    ax.set_yticks([1e0, 1e-4, 1e-8, 1e-12, 1e-16])
    ax.xaxis.get_major_locator().set_params(integer=True)


def figura_convergencia(experimentos: Sequence[Experimento], tol_x: float = 1e-9):
    """Seis paneles: un caso por panel y una clave de métodos."""
    import matplotlib.pyplot as plt

    tema.aplicar_tema()
    casos = _casos(experimentos)
    metodos = _metodos(experimentos)
    fig, ejes = plt.subplots(2, 3, figsize=(12.5, 7.4), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.82, bottom=0.09,
                        wspace=0.12, hspace=0.42)
    _encabezado(fig, "Convergencia en los cinco casos base",
                "Error verdadero $|x_k - x^*|$ dividido por la escala del modelo. "
                "El número al final de cada curva es la cantidad de iteraciones.")
    for ax, caso in zip(ejes.flat, casos):
        resultados = {e.metodo: e.resultado for e in experimentos if e.caso.nombre == caso.nombre}
        dibujar_convergencia(ax, resultados, caso, tol_x=tol_x)
        tema.titulo(ax, caso.nombre, f"x* = {_ref(experimentos, caso):.6g} "
                    f"{caso.modelo.unidad_x.replace('m3', 'm³')}", tam=11)
    for ax in ejes.flat[len(casos):]:
        # Las celdas sobrantes no comparten eje: se reemplazan por la clave.
        posicion = ax.get_position()
        ax.remove()
    for ax in ejes.flat[:len(casos)]:
        if ax.get_subplotspec().is_last_row() or ax is ejes.flat[len(casos) - 1]:
            ax.set_xlabel("iteración k")
    for ax in ejes[:, 0]:
        ax.set_ylabel("error escalado")
    if len(casos) < 6:
        clave = fig.add_axes(posicion)
        tema.ejes_limpios(clave)
        clave.set_facecolor(tema.PAPEL)
        _leyenda_metodos(clave, metodos, con_orden=True, loc="upper left",
                         fontsize=9.6, handlelength=3, labelspacing=1.0,
                         borderaxespad=0.3)
        clave.text(0.03, 0.0, f"línea discontinua: tol_x = {tol_x:g}",
                   transform=clave.transAxes, fontsize=8.4, color=tema.TINTA_2)
    return fig


def _ref(experimentos, caso) -> float:
    return next(e.raiz_referencia for e in experimentos if e.caso.nombre == caso.nombre)


def figura_iteraciones(experimentos: Sequence[Experimento]):
    """Barras agrupadas: iteraciones hasta convergencia por caso y método."""
    import matplotlib.pyplot as plt

    tema.aplicar_tema()
    casos = _casos(experimentos)
    metodos = _metodos(experimentos)
    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.78, bottom=0.12)
    _encabezado(fig, "Iteraciones hasta la convergencia",
                "Mismas tolerancias en los 20 experimentos. Las barras con borde rojo no convergieron.")
    ancho = 0.8 / len(metodos)
    x = np.arange(len(casos))
    for j, m in enumerate(metodos):
        e = tema.estilo(m)
        alturas, fallos = [], []
        for caso in casos:
            exp = next(x for x in experimentos if x.caso.nombre == caso.nombre and x.metodo == m)
            alturas.append(exp.resultado.iteraciones)
            fallos.append(not exp.resultado.convergio)
        pos = x - 0.4 + ancho * (j + 0.5)
        barras = ax.bar(pos, alturas, ancho, color=e.color, edgecolor=tema.PANEL,
                        linewidth=1.2, label=e.nombre, zorder=3)
        for barra, fallo, h in zip(barras, fallos, alturas):
            if fallo:
                barra.set_edgecolor(tema.ALERTA)
                barra.set_linewidth(2)
            ax.text(barra.get_x() + barra.get_width() / 2, h + 0.4, str(h),
                    ha="center", va="bottom", fontsize=8, color=tema.TINTA_2)
    ax.set_xticks(x, [c.nombre for c in casos])
    ax.tick_params(axis="x", length=0, labelsize=9.5, labelcolor=tema.TINTA)
    ax.set_ylabel("iteraciones")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.13), ncol=len(metodos),
              fontsize=9.5, handlelength=1.2, columnspacing=1.6)
    return fig


def figura_orden(experimentos: Sequence[Experimento]):
    """Orden experimental por caso frente al orden teórico de cada método."""
    import matplotlib.pyplot as plt

    tema.aplicar_tema()
    metodos = _metodos(experimentos)
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    fig.subplots_adjust(left=0.17, right=0.95, top=0.76, bottom=0.14)
    _encabezado(fig, "Orden de convergencia experimental",
                r"Mediana de $p=\ln(e_{k+1}/e_k)\,/\,\ln(e_k/e_{k-1})$ por caso (puntos) "
                "frente al orden teórico (barra vertical).")
    for fila, m in enumerate(metodos):
        e = tema.estilo(m)
        y = len(metodos) - 1 - fila
        ax.plot([e.orden] * 2, [y - 0.32, y + 0.32], color=tema.TINTA, lw=2.2,
                solid_capstyle="butt", zorder=2)
        ax.text(e.orden, y + 0.36, f"teórico {e.orden:.3g}", ha="center",
                va="bottom", fontsize=7.8, color=tema.TINTA_2)
        ordenes = [x.orden_experimental for x in experimentos if x.metodo == m]
        validos = [o for o in ordenes if o is not None]
        jitter = np.linspace(-0.16, 0.16, max(len(validos), 1))
        ax.scatter(validos, y + jitter, s=58, marker=e.marcador, color=e.color,
                   edgecolor=tema.PANEL, linewidth=1.2, zorder=3)
        if validos:
            med = float(np.median(validos))
            ax.text(2.42, y, f"mediana {med:.3f}", va="center", fontsize=8.8,
                    color=tema.TINTA, fontfamily=[tema.FUENTE_DATOS, "monospace"])
    ax.set_yticks(range(len(metodos)), [tema.estilo(m).nombre for m in reversed(metodos)])
    ax.tick_params(axis="y", length=0, labelsize=10, labelcolor=tema.TINTA)
    ax.set_xlim(0.7, 2.75)
    ax.set_ylim(-0.6, len(metodos) - 0.35)
    ax.set_xlabel("orden p")
    ax.grid(axis="y", visible=False)
    return fig


def figura_comparativa_caso(caso: Caso, **opciones):
    """Para la interfaz: los cuatro métodos sobre un solo caso."""
    import matplotlib.pyplot as plt

    tema.aplicar_tema()
    resultados = comparar_metodos(caso, **opciones)
    fig = plt.figure(figsize=(11.5, 5.4))
    ax = fig.add_axes((0.07, 0.13, 0.56, 0.66))
    barras = fig.add_axes((0.71, 0.13, 0.26, 0.66))
    _encabezado(fig, f"Comparación de métodos · {caso.nombre}",
                "Error verdadero escalado por iteración y total de iteraciones.")
    dibujar_convergencia(ax, resultados, caso, tol_x=opciones.get("tol_x", 1e-9))
    ax.set_xlabel("iteración k")
    ax.set_ylabel("error escalado")
    _leyenda_metodos(ax, resultados, loc="upper right", fontsize=8.6)
    nombres = list(resultados)
    its = [resultados[m].iteraciones for m in nombres]
    y = np.arange(len(nombres))[::-1]
    barras.barh(y, its, color=[tema.estilo(m).color for m in nombres], height=0.62,
                edgecolor=tema.PANEL, linewidth=1.2, zorder=3)
    for yi, n, m in zip(y, its, nombres):
        r = resultados[m]
        marca = "" if r.convergio else "  no convergió"
        barras.text(n + 0.3, yi, f"{n}{marca}", va="center", fontsize=8.6,
                    color=tema.ALERTA if marca else tema.TINTA_2)
    barras.set_yticks(y, [tema.estilo(m).nombre for m in nombres])
    barras.tick_params(axis="y", length=0, labelcolor=tema.TINTA)
    barras.set_xlim(0, max(its + [1]) * 1.3)
    barras.set_xlabel("iteraciones")
    barras.grid(axis="y", visible=False)
    return fig


def exportar_figuras(directorio: str | Path = "resultados/figuras",
                     experimentos: Sequence[Experimento] | None = None,
                     **opciones) -> dict[str, Path]:
    import matplotlib.pyplot as plt

    destino = Path(directorio)
    destino.mkdir(parents=True, exist_ok=True)
    exps = list(experimentos) if experimentos is not None else ejecutar_experimentos(**opciones)
    figuras = {
        "convergencia": figura_convergencia(exps, opciones.get("tol_x", 1e-9)),
        "iteraciones": figura_iteraciones(exps),
        "orden": figura_orden(exps),
    }
    rutas = {}
    for nombre, fig in figuras.items():
        ruta = destino / f"{nombre}.png"
        fig.savefig(ruta)
        plt.close(fig)
        rutas[nombre] = ruta
    return rutas


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Gráficas comparativas de los 20 experimentos.")
    parser.add_argument("--salida", type=Path,
                        default=Path(__file__).resolve().parents[1] / "resultados" / "figuras")
    parser.add_argument("--mostrar", action="store_true")
    args = parser.parse_args(argv)
    if not args.mostrar:
        import matplotlib
        matplotlib.use("Agg")
    exps = ejecutar_experimentos()
    for nombre, ruta in exportar_figuras(args.salida, exps).items():
        print(f"{nombre}: {ruta}")
    if args.mostrar:
        import matplotlib.pyplot as plt
        figura_convergencia(exps)
        figura_iteraciones(exps)
        figura_orden(exps)
        plt.show()


if __name__ == "__main__":
    main()
