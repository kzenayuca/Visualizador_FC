"""Punto de entrada: python app.py [--experimentos]."""
import argparse

from numerica.motor import ejecutar_experimentos, exportar_experimentos


def correr_experimentos(salida: str = "resultados"):
    """Ejecuta las 20 combinaciones base y guarda CSV y análisis."""
    experimentos = ejecutar_experimentos()
    exportar_experimentos(experimentos, salida)
    return experimentos


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Visualizador de raíces")
    parser.add_argument("--experimentos", action="store_true",
                        help="genera los resultados sin abrir la interfaz")
    parser.add_argument("--salida", default="resultados")
    args = parser.parse_args(argv)

    if args.experimentos:
        total = len(correr_experimentos(args.salida))
        print(f"{total} ejecuciones guardadas en {args.salida}")
    else:
        from visualizacion.interfaz import main as abrir_interfaz
        abrir_interfaz()


if __name__ == "__main__":
    main()
