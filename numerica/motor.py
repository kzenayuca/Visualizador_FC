"""Motor, análisis de convergencia y experimentos de métodos de raíces.

El motor no depende de SciPy: recibe un método y una función, registra cada
iterado y comprueba simultáneamente el desplazamiento y el residual. Para los
experimentos usa los modelos y casos del paquete :mod:`fisica`.

Ejecutar ``python -m numerica.motor`` genera los CSV y el análisis Markdown
en ``resultados/``.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from math import isfinite, log
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from typing import Iterable

from fisica.casos import Caso, casos_base
from numerica.metodos import METODOS, Funcion, MetodoRaiz, converge, evaluar


@dataclass(frozen=True)
class Paso:
    """Datos de una aproximación de ``x`` y su residual ``f(x)``."""

    k: int
    x: float
    fx: float
    error_abs: float
    error_rel: float
    p1: float | None
    p2: float | None
    error_verd: float | None = None

    @property
    def residual_abs(self) -> float:
        return abs(self.fx)


@dataclass
class Resultado:
    """Resultado de una ejecución, incluido el historial completo."""

    raiz: float | None
    convergio: bool
    motivo: str
    historial: list[Paso]
    tiempo_s: float

    @property
    def iteraciones(self) -> int:
        return len(self.historial)

    @property
    def ultimo_paso(self) -> Paso | None:
        return self.historial[-1] if self.historial else None


@dataclass(frozen=True)
class Experimento:
    caso: Caso
    metodo: str
    raiz_referencia: float
    resultado: Resultado

    @property
    def orden_experimental(self) -> float | None:
        return orden_estimado(self.resultado.historial)


def _positivo_finito(nombre: str, valor: float) -> None:
    if not isfinite(valor) or valor <= 0:
        raise ValueError(f"{nombre} debe ser finito y positivo")


def resolver(
    metodo: MetodoRaiz,
    f: Funcion,
    x0: float,
    x1: float,
    df: Funcion | None = None,
    tol_x: float = 1e-9,
    tol_f: float = 1e-10,
    max_iter: int = 200,
    escala_x: float = 1.0,
    escala_f: float = 1.0,
    raiz_ref: float | None = None,
) -> Resultado:
    """Ejecuta un método hasta convergencia, fallo o ``max_iter``.

    ``tol_x`` es relativa a ``max(escala_x, |x_k|)`` y ``tol_f`` es relativa
    a ``escala_f``. Se exige que ambos criterios se cumplan, salvo que el
    residual sea exactamente cero. Los fallos numéricos del algoritmo se
    devuelven en ``Resultado.motivo``; las opciones inválidas se rechazan.
    """
    _positivo_finito("tol_x", tol_x)
    _positivo_finito("tol_f", tol_f)
    _positivo_finito("escala_x", escala_x)
    _positivo_finito("escala_f", escala_f)
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError("max_iter debe ser un entero positivo")
    if raiz_ref is not None and not isfinite(raiz_ref):
        raise ValueError("raiz_ref debe ser finita")

    inicio = perf_counter()
    historial: list[Paso] = []
    anterior: float | None = None
    motivo = "Límite de iteraciones"

    try:
        pasos = metodo.iterar(f, x0, x1, df)
        for k, (x, p1, p2) in enumerate(pasos, start=1):
            fx = evaluar(f, x)
            ea = float("inf") if anterior is None else abs(x - anterior)
            er = ea / max(abs(x), escala_x)
            ev = None if raiz_ref is None else abs(x - raiz_ref)
            historial.append(Paso(k, x, fx, ea, er, p1, p2, ev))

            if converge(x, fx, ea, tol_x, tol_f, escala_x, escala_f):
                return Resultado(x, True, "Convergencia", historial,
                                 perf_counter() - inicio)
            if anterior is not None and x == anterior:
                motivo = "Estancamiento numérico"
                break
            if k >= max_iter:
                break
            anterior = x
    except (ValueError, ArithmeticError, OverflowError, ZeroDivisionError) as exc:
        motivo = str(exc)

    raiz = historial[-1].x if historial else None
    return Resultado(raiz, False, motivo, historial, perf_counter() - inicio)


def raiz_referencia(f: Funcion, a: float, b: float) -> float:
    """Calcula una referencia por bisección hasta resolución de ``float``."""
    if not (isfinite(a) and isfinite(b)) or a >= b:
        raise ValueError("El intervalo de referencia debe ser finito y cumplir a < b")
    fa, fb = evaluar(f, a), evaluar(f, b)
    if fa == 0:
        return a
    if fb == 0:
        return b
    if (fa < 0) == (fb < 0):
        raise ValueError("No existe cambio de signo")

    for _ in range(2048):
        c = a + (b - a) / 2
        if c == a or c == b:
            return c
        fc = evaluar(f, c)
        if fc == 0:
            return c
        if (fa < 0) != (fc < 0):
            b, fb = c, fc
        else:
            a, fa = c, fc
    return a + (b - a) / 2


def buscar_cambios_signo(
    f: Funcion, a: float, b: float, n: int = 2000
) -> list[tuple[float, float]]:
    """Busca intervalos de cambio de signo con un barrido uniforme."""
    if not (isfinite(a) and isfinite(b)) or a >= b:
        raise ValueError("Los límites deben ser finitos y cumplir a < b")
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n debe ser un entero positivo")
    salida: list[tuple[float, float]] = []
    previo: tuple[float, float] | None = None
    for i in range(n + 1):
        x = a + i * (b - a) / n
        try:
            fx = evaluar(f, x)
        except (ValueError, ArithmeticError, OverflowError):
            previo = None
            continue
        if fx == 0:
            salida.append((x, x))
        elif previo is not None and (previo[1] < 0) != (fx < 0):
            salida.append((previo[0], x))
        previo = (x, fx)
    return salida


def exportar_csv(resultado: Resultado, ruta: str | Path) -> None:
    """Exporta el historial de una ejecución individual a CSV."""
    destino = Path(ruta)
    destino.parent.mkdir(parents=True, exist_ok=True)
    filas = [{
        "k": paso.k,
        "x": paso.x,
        "fx": paso.fx,
        "error_abs": paso.error_abs,
        "error_rel": paso.error_rel,
        "error_verd": paso.error_verd,
        "p1": paso.p1,
        "p2": paso.p2,
    } for paso in resultado.historial]
    _escribir_csv(destino, filas)


def orden_convergencia(
    historial: list[Paso], piso_rel: float = 1e-12
) -> list[float]:
    """Estima ``p`` con errores verdaderos consecutivos.

    Usa ``p = log(e[k+1]/e[k]) / log(e[k]/e[k-1])`` y omite tripletas sin
    referencia, no positivas, cercanas al piso de precisión o degeneradas.
    """
    _positivo_finito("piso_rel", piso_rel)
    if len(historial) < 3:
        return []
    piso = piso_rel * max(abs(historial[-1].x), 1e-300)
    errores = [paso.error_verd for paso in historial]
    estimaciones: list[float] = []
    for e0, e1, e2 in zip(errores, errores[1:], errores[2:]):
        if e0 is None or e1 is None or e2 is None:
            continue
        if not all(isfinite(e) and e > piso for e in (e0, e1, e2)):
            continue
        denominador = log(e1 / e0)
        numerador = log(e2 / e1)
        if denominador == 0:
            continue
        p = numerador / denominador
        if isfinite(p) and p > 0:
            estimaciones.append(p)
    return estimaciones


def orden_estimado(historial: list[Paso]) -> float | None:
    """Mediana de las estimaciones locales de orden experimental."""
    estimaciones = orden_convergencia(historial)
    return median(estimaciones) if estimaciones else None


def comparar_metodos(
    caso: Caso,
    raiz_ref: float | None = None,
    *,
    metodos: Iterable[MetodoRaiz] = METODOS,
    **opciones,
) -> dict[str, Resultado]:
    """Ejecuta cada método una vez sobre el mismo caso y referencia."""
    modelo = caso.modelo
    if raiz_ref is None:
        raiz_ref = raiz_referencia(modelo.f, *caso.intervalo)
    resultados: dict[str, Resultado] = {}
    for metodo in metodos:
        x0, x1 = caso.intervalo if metodo.cerrado else caso.semillas
        nombre = type(metodo).__name__
        resultados[nombre] = resolver(
            metodo, modelo.f, x0, x1, modelo.df,
            escala_x=modelo.escala_x, escala_f=modelo.escala_f,
            raiz_ref=raiz_ref, **opciones,
        )
    return resultados


def ejecutar_experimentos(
    casos: Iterable[Caso] | None = None,
    metodos: Iterable[MetodoRaiz] = METODOS,
    **opciones,
) -> list[Experimento]:
    """Ejecuta todas las combinaciones caso/método y guarda sus referencias."""
    lista_casos = list(casos_base() if casos is None else casos)
    lista_metodos = list(metodos)
    experimentos: list[Experimento] = []
    for caso in lista_casos:
        referencia = raiz_referencia(caso.modelo.f, *caso.intervalo)
        resultados = comparar_metodos(
            caso, referencia, metodos=lista_metodos, **opciones
        )
        experimentos.extend(
            Experimento(caso, nombre, referencia, resultado)
            for nombre, resultado in resultados.items()
        )
    return experimentos


def _filas_resumen(experimentos: list[Experimento]) -> list[dict[str, object]]:
    filas = []
    for exp in experimentos:
        r, paso = exp.resultado, exp.resultado.ultimo_paso
        escala_x, escala_f = exp.caso.modelo.escala_x, exp.caso.modelo.escala_f
        filas.append({
            "caso": exp.caso.nombre,
            "metodo": exp.metodo,
            "convergio": r.convergio,
            "motivo": r.motivo,
            "raiz": r.raiz,
            "raiz_referencia": exp.raiz_referencia,
            "unidad_x": exp.caso.modelo.unidad_x,
            "residual": None if paso is None else paso.fx,
            "residual_abs": None if paso is None else paso.residual_abs,
            "residual_escalado": None if paso is None else paso.residual_abs / escala_f,
            "error_abs": None if paso is None else paso.error_abs,
            "error_rel": None if paso is None else paso.error_rel,
            "error_verdadero": None if paso is None else paso.error_verd,
            "error_verdadero_escalado": (
                None if paso is None or paso.error_verd is None
                else paso.error_verd / escala_x
            ),
            "iteraciones": r.iteraciones,
            "orden_experimental": exp.orden_experimental,
            "tiempo_s": r.tiempo_s,
        })
    return filas


def _filas_historial(experimentos: list[Experimento]) -> list[dict[str, object]]:
    filas = []
    for exp in experimentos:
        for paso in exp.resultado.historial:
            filas.append({
                "caso": exp.caso.nombre,
                "metodo": exp.metodo,
                "k": paso.k,
                "x": paso.x,
                "fx": paso.fx,
                "residual_abs": paso.residual_abs,
                "error_abs": paso.error_abs,
                "error_rel": paso.error_rel,
                "error_verdadero": paso.error_verd,
                "p1": paso.p1,
                "p2": paso.p2,
            })
    return filas


def _escribir_csv(ruta: Path, filas: list[dict[str, object]]) -> None:
    if not filas:
        ruta.write_text("", encoding="utf-8")
        return
    with ruta.open("w", newline="", encoding="utf-8-sig") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)


def _formato(valor: object, cifras: int = 4) -> str:
    if valor is None:
        return "—"
    if isinstance(valor, bool):
        return "Sí" if valor else "No"
    if isinstance(valor, float):
        return f"{valor:.{cifras}e}"
    return str(valor)


def _tabla_comparativa(filas: list[dict[str, object]]) -> tuple[list[dict[str, object]], str]:
    metodos = list(dict.fromkeys(str(f["metodo"]) for f in filas))
    resumen = []
    for metodo in metodos:
        grupo = [f for f in filas if f["metodo"] == metodo]
        exitos = [f for f in grupo if f["convergio"]]
        residuos = [float(f["residual_escalado"]) for f in exitos
                    if f["residual_escalado"] is not None]
        errores = [float(f["error_verdadero_escalado"]) for f in exitos
                   if f["error_verdadero_escalado"] is not None]
        ordenes = [float(f["orden_experimental"]) for f in exitos
                   if f["orden_experimental"] is not None]
        iteraciones = [int(f["iteraciones"]) for f in grupo]
        tiempos = [float(f["tiempo_s"]) for f in grupo]
        resumen.append({
            "metodo": metodo,
            "exitos": len(exitos),
            "casos": len(grupo),
            "tasa_exito": len(exitos) / len(grupo) if grupo else 0.0,
            "iteraciones_promedio": mean(iteraciones) if iteraciones else None,
            "iteraciones_mediana": median(iteraciones) if iteraciones else None,
            "tiempo_promedio_s": mean(tiempos) if tiempos else None,
            "tiempo_mediano_s": median(tiempos) if tiempos else None,
            "residual_escalado_max": max(residuos) if residuos else None,
            "error_raiz_escalado_max": max(errores) if errores else None,
            "orden_experimental_mediano": median(ordenes) if ordenes else None,
        })

    tabla = [
        "| Método | Convergencias | Iteraciones promedio | Tiempo mediano (s) | Residual escalado máx. | Error de raíz escalado máx. | Orden experimental mediano |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for f in resumen:
        tabla.append(
            f"| {f['metodo']} | {f['exitos']}/{f['casos']} "
            f"({100*f['tasa_exito']:.0f}%) | {_formato(f['iteraciones_promedio'], 2)} "
            f"| {_formato(f['tiempo_mediano_s'], 3)} "
            f"| {_formato(f['residual_escalado_max'])} "
            f"| {_formato(f['error_raiz_escalado_max'])} "
            f"| {_formato(f['orden_experimental_mediano'], 3)} |"
        )
    return resumen, "\n".join(tabla)


def exportar_experimentos(
    experimentos: list[Experimento],
    directorio: str | Path = "resultados",
    *,
    tol_x: float = 1e-9,
    tol_f: float = 1e-10,
    max_iter: int = 200,
) -> dict[str, Path]:
    """Escribe resumen, historial, agregados y análisis reproducible."""
    destino = Path(directorio)
    destino.mkdir(parents=True, exist_ok=True)
    filas = _filas_resumen(experimentos)
    filas_historial = _filas_historial(experimentos)
    resumen_metodos, tabla_metodos = _tabla_comparativa(filas)
    _escribir_csv(destino / "resumen.csv", filas)
    _escribir_csv(destino / "historial.csv", filas_historial)
    _escribir_csv(destino / "comparativa.csv", resumen_metodos)

    lineas_casos = [
        "| Caso | Método | Convergió | Iter. | Raíz aproximada | Error verdadero escalado | Residual escalado | Orden | Tiempo (s) |",
        "|---|---|:---:|---:|---:|---:|---:|---:|---:|",
    ]
    for f in filas:
        lineas_casos.append(
            f"| {f['caso']} | {f['metodo']} | {_formato(f['convergio'])} "
            f"| {f['iteraciones']} | {_formato(f['raiz'])} "
            f"| {_formato(f['error_verdadero_escalado'])} "
            f"| {_formato(f['residual_escalado'])} "
            f"| {_formato(f['orden_experimental'], 3)} "
            f"| {_formato(f['tiempo_s'], 3)} |"
        )

    total = len(filas)
    exitos = sum(bool(f["convergio"]) for f in filas)
    intentos = [f for f in resumen_metodos if f["iteraciones_promedio"] is not None]
    mas_rapido = min(intentos, key=lambda f: float(f["iteraciones_promedio"])) if intentos else None
    mas_preciso = min(
        (f for f in resumen_metodos if f["error_raiz_escalado_max"] is not None),
        key=lambda f: float(f["error_raiz_escalado_max"]), default=None,
    )
    analisis = [
        "# Resultados y análisis comparativo",
        "",
        f"Se ejecutaron **{total} combinaciones** (métodos × casos); "
        f"convergieron {exitos}/{total}. Cada referencia se obtuvo por bisección "
        "hasta que el punto medio dejó de cambiar en doble precisión.",
        "",
        "## Criterio y métricas",
        "",
        f"Se usaron `tol_x={tol_x:g}`, `tol_f={tol_f:g}`, "
        f"`max_iter={max_iter}` y las escalas "
        "de cada modelo. La parada requiere simultáneamente un residual "
        "escalado y un desplazamiento menores que sus tolerancias; un residual "
        "exactamente cero también detiene la iteración. El error verdadero se "
        "mide contra la referencia numérica. El orden se estima con tripletas "
        "de errores verdaderos, omitiendo valores próximos al piso de precisión.",
        "",
        "## Resumen por método",
        "",
        tabla_metodos,
        "",
        "## Las 20 ejecuciones",
        "",
        *lineas_casos,
        "",
        "## Lectura de precisión, eficiencia y robustez",
        "",
        f"- **Robustez observada:** {exitos}/{total} ejecuciones convergieron. "
        "La tasa por método aparece en la tabla; son cinco casos deterministas, "
        "así que describe estos casos y semillas, no una garantía general.",
        f"- **Iteraciones:** el menor promedio observado corresponde a "
        f"**{mas_rapido['metodo']}** ({float(mas_rapido['iteraciones_promedio']):.2f} "
        "iteraciones por caso). El número de iteraciones permite comparar el "
        "trabajo algorítmico sin depender tanto del equipo."
        if mas_rapido else "- **Iteraciones:** no hay ejecuciones para resumir.",
        f"- **Precisión respecto de las referencias:** el menor máximo de error "
        f"de raíz escalado se observó para **{mas_preciso['metodo']}** "
        f"({float(mas_preciso['error_raiz_escalado_max']):.3e}). "
        "Los residuales y errores por corrida se muestran arriba."
        if mas_preciso else "- **Precisión:** no hay resultados convergentes para comparar.",
        "- **Tiempo:** se registra una sola corrida por combinación; los tiempos "
        "son útiles como traza del experimento, pero su resolución es pequeña "
        "y dependen de la carga de la máquina. No se interpretan como un "
        "benchmark estadístico.",
        "- **Orden:** la mediana experimental se contrasta con los órdenes "
        "teóricos (bisección y falsa posición lineales, Newton cuadrático en "
        "raíces simples y secante aproximadamente 1.618). Pocos iterados, "
        "redondeo y raíces múltiples pueden impedir una estimación estable.",
        "",
        "## Archivos",
        "",
        "- `resumen.csv`: una fila por ejecución con aproximación, errores, "
        "residual, iteraciones, orden y tiempo.",
        "- `historial.csv`: todos los iterados y sus residuales y errores.",
        "- `comparativa.csv`: indicadores agregados por método.",
    ]
    ruta_analisis = destino / "analisis_comparativo.md"
    ruta_analisis.write_text("\n".join(analisis) + "\n", encoding="utf-8")
    return {
        "resumen": destino / "resumen.csv",
        "historial": destino / "historial.csv",
        "comparativa": destino / "comparativa.csv",
        "analisis": ruta_analisis,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path,
                        default=Path(__file__).resolve().parents[1] / "resultados")
    parser.add_argument("--tol-x", type=float, default=1e-9)
    parser.add_argument("--tol-f", type=float, default=1e-10)
    parser.add_argument("--max-iter", type=int, default=200)
    args = parser.parse_args()
    experimentos = ejecutar_experimentos(
        tol_x=args.tol_x, tol_f=args.tol_f, max_iter=args.max_iter
    )
    rutas = exportar_experimentos(
        experimentos, args.salida, tol_x=args.tol_x,
        tol_f=args.tol_f, max_iter=args.max_iter,
    )
    print(f"Ejecuciones: {len(experimentos)}")
    for nombre, ruta in rutas.items():
        print(f"{nombre}: {ruta}")


if __name__ == "__main__":
    main()
