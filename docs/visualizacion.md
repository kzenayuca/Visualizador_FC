# Visualización, animaciones e interfaz gráfica

Entregable 4: interfaz interactiva, animaciones de los cuatro métodos y
gráficas comparativas. Todo está en el paquete `visualizacion/` y se apoya
en lo que ya hicieron los módulos 1–3, **sin modificarlos**:

- `fisica/` aporta los modelos (`ModeloFisico`) y los cinco casos base.
- `numerica/metodos.py` aporta los cuatro algoritmos.
- `numerica/motor.py` aporta `resolver()`, que devuelve el historial
  (`Paso`: `k, x, fx, error_abs, error_rel, p1, p2, error_verd`).
  **Las animaciones dibujan exactamente ese historial**: no se recalcula
  ninguna iteración por separado.

![Interfaz](img/interfaz.png)

## Cómo ejecutarlo

```bash
python -m pip install -e ".[visualizacion]"   # o ".[test]"; instala matplotlib

python -m visualizacion                        # interfaz completa
python -m visualizacion.animador --caso "vdW gas" --metodo Secante
python -m visualizacion.animador --caso Catenaria --metodo Newton --gif newton.gif
python -m visualizacion.graficas               # PNG en resultados/figuras/
python -m pytest tests/test_visualizacion.py
```

Los métodos se nombran como sus clases: `Biseccion`, `FalsaPosicion`,
`Newton`, `Secante`. Los casos se nombran como en `fisica/casos.py`:
`Catenaria`, `vdW liquido`, `vdW intermedia`, `vdW gas`, `Termico`.

La interfaz usa solo widgets de Matplotlib (`RadioButtons`, `TextBox`,
`Slider`, `CheckButtons`, `Button`), así que funciona con cualquier backend
gráfico (macOS nativo, Tk, Qt) sin dependencias extra.

## Estructura del paquete

| Archivo | Responsabilidad |
|---|---|
| `tema.py` | Paleta, tipografía, estilo de cada método (color, marcador, trazo, fórmula, orden teórico). |
| `escenas.py` | Geometría pura de cada iteración (intervalo, puntos de apoyo, cuerda/tangente/secante). No depende de Matplotlib, así que se puede probar. También lee `resultados/historial.csv`. |
| `vistas_fisicas.py` | Panel de “vista física”: qué significa cada aproximación en el fenómeno. |
| `animador.py` | Clase `Animador`: dibuja una ejecución del motor cuadro a cuadro. Exporta GIF/MP4. |
| `graficas.py` | Gráficas comparativas de las 20 ejecuciones. |
| `interfaz.py` | Ventana interactiva con controles. |
| `__main__.py` | `python -m visualizacion` abre la interfaz. |
| `fuentes/` | IBM Plex Sans/Mono y Source Serif 4 (licencia OFL) para que las figuras se vean igual en cualquier equipo. |

Flujo de datos:

```
Caso (fisica) ──► ejecutar() ──► numerica.motor.resolver() ──► Resultado.historial
                                                               │
                         escenas.construir_escena() ◄──────────┘
                                   │
                              Animador.mostrar(t) ──► curva · tarjeta · convergencia · vista física
```

## Qué muestra cada animación

Cada iteración se anima en tres tiempos, para que se lea como una
construcción geométrica y no como puntos que saltan:

1. **Construcción** – aparecen los puntos de apoyo sobre la curva y crece
   la recta del método hasta el eje.
2. **Nueva aproximación** – cae el punto `x_k` sobre el eje (con un pulso) y
   una línea punteada mide el residual `f(x_k)`.
3. **Transición** – en los métodos cerrados la banda del intervalo se encoge
   hacia la mitad que conserva el cambio de signo, y la cámara se acerca a la
   siguiente iteración (“zoom automático”, desactivable).

| Método | Qué se dibuja | Datos del motor usados |
|---|---|---|
| Bisección | Banda `[a, b]`, extremos `a`/`b`, punto medio | `p1 = a`, `p2 = b`, `x = c` |
| Falsa posición | Banda `[a, b]` y **cuerda** entre `(a, f(a))` y `(b, f(b))` | `p1`, `p2`, `x` |
| Newton-Raphson | **Tangente** en `(x_k, f(x_k))` hasta el eje | `p1 = x_k`, `x = x_{k+1}` |
| Secante | **Secante** por `(x_{k-1}, f)` y `(x_k, f)` hasta el eje | `p1`, `p2`, `x` |

| Bisección | Falsa posición |
|---|---|
| ![Bisección](img/biseccion.png) | ![Falsa posición](img/falsa_posicion.png) |
| **Newton-Raphson** | **Secante** |
| ![Newton](img/newton.png) | ![Secante](img/secante.png) |

Animación exportada (Secante en vdW gas):

![Secante animada](img/secante_vdw_gas.gif)

### Paneles

- **Curva** `f(x)`: línea de referencia `x*` (raíz de referencia del motor),
  rastro de aproximaciones previas (las antiguas más tenues) e indicador de
  zoom.
- **Tarjeta**: método, fórmula iterativa, `k / n`, `x_k`, `f(x_k)`,
  `|x_k − x_{k−1}|`, `|x_k − x*|` y estado final (convergió / motivo de
  salida que reporta el motor, p. ej. “Límite de iteraciones”).
- **Convergencia** (escala log): error verdadero y residual escalados por
  `escala_x` y `escala_f` del modelo, con las líneas `tol_x` y `tol_f`. Se
  revelan al ritmo de la animación.
- **Vista física**:
  - *Catenaria*: el cable cuelga con el `a_k` actual entre los dos apoyos; la
    línea discontinua es la flecha pedida `h`. Cuando `a_k → a*`, el punto
    más bajo toca esa línea.
  - *Van der Waals*: isoterma `P(V)` con las tres raíces (líquido, inestable,
    gas) y la presión impuesta. El segmento punteado vertical **es** el
    residual: la diferencia entre `P(V_k)` y `P`.
  - *Equilibrio térmico*: potencia disipada por convección (franja oscura) y
    radiación (franja clara) frente a la potencia `Q` que entra. La
    temperatura de equilibrio es donde la curva corta la línea `Q`.

## Interfaz y controles

| Zona | Control | Efecto |
|---|---|---|
| Lateral | Caso | Carga el caso base con sus parámetros, intervalo y semillas. |
| | Método | Cambia el método; las cajas pasan de `[a, b]` a `x₀, x₁` según corresponda (Newton solo usa `x₀`). |
| | Parámetros físicos | `L, h` (catenaria), `P [MPa], T` (vdW), `Q, Tₐ, hA` (térmico). Si el intervalo deja de encerrar un cambio de signo se busca automáticamente uno cercano con `buscar_cambios_signo` del motor, y se avisa. |
| | Intervalo / semillas, `tol_x`, máx. iter. | Se aplican con *enter* en la caja o con **Ejecutar**. **Restaurar** vuelve a los valores del caso base. |
| | Zoom automático | Cámara que sigue a la iteración, o ventana fija. |
| | Comparar los cuatro métodos | Abre una ventana con las curvas de error y las iteraciones de los cuatro métodos sobre el caso actual. |
| | Exportar animación GIF | Guarda en `resultados/animaciones/`. |
| Inferior | ⏮ ◀ ▶/⏸ ▶ ⏭ | Inicio, iteración anterior, reproducir/pausa, iteración siguiente (avance animado), final. |
| | Barra de iteración | Salta a cualquier iteración. |
| | Velocidad | 0.25× a 4×. |

Atajos: `espacio` reproducir/pausa, `←`/`→` iteración, `inicio`/`fin`,
`enter` ejecutar.

Los errores de entrada no cierran la aplicación: se muestran arriba a la
derecha (“`x₀: «abc» no es un número`”, “No existe cambio de signo”, etc.).

## Gráficas comparativas

`python -m visualizacion.graficas` corre las 20 ejecuciones con
`ejecutar_experimentos()` del motor y guarda:

| Archivo | Contenido |
|---|---|
| `resultados/figuras/convergencia.png` | Error verdadero escalado vs. iteración, un panel por caso. |
| `resultados/figuras/iteraciones.png` | Barras agrupadas de iteraciones por caso y método. |
| `resultados/figuras/orden.png` | Orden experimental por caso frente al teórico (1, 1, 2, 1.618). |

![Convergencia](../resultados/figuras/convergencia.png)
![Iteraciones](../resultados/figuras/iteraciones.png)
![Orden](../resultados/figuras/orden.png)

Lectura rápida (con `tol_x = 1e-9`, `tol_f = 1e-10`):

- Newton (4–7 iteraciones) y secante (5–12) bajan en picada en escala log:
  es la firma de la convergencia superlineal.
- Bisección (28–34) y falsa posición (9–28) bajan en línea recta: convergencia
  lineal. La falsa posición puede **estancar un extremo** (se ve en la
  animación de *vdW intermedia*: `b` queda fijo en 1.8e-4 y el zoom no puede
  acercarse por ese lado).
- La bisección tiene un orden experimental >1 en la figura porque su error no
  decrece de forma monótona (el punto medio puede caer muy cerca de la raíz
  por casualidad); su orden teórico sigue siendo 1.

## Decisiones de diseño

- **Tema claro “papel”**: se proyecta bien en clase y las capturas encajan en
  el informe Typst impreso.
- **Un color por método, siempre el mismo** en animaciones, gráficas y
  controles: azul bisección, naranja falsa posición, verde azulado Newton,
  magenta secante. La paleta se validó para daltonismo sobre el fondo; como
  una pareja queda en zona de aviso, cada método tiene además **marcador**
  (●, ■, ◆, ▲) y **trazo** propios, de modo que el color nunca es la única
  pista.
- Texto siempre en tinta (no en el color del método) para mantener contraste.
- Los íconos de reproducción se dibujan como geometría, no con emojis, para
  que se vean iguales en todos los sistemas.
- **Rendimiento**: la interfaz usa *blitting* (solo se repintan el panel de
  la curva y los artistas que cambian; el lateral queda en caché) y avanza
  con tiempo real, así la velocidad es la misma aunque el equipo dibuje menos
  cuadros por segundo (~20 fps medidos en macOS).

## Pruebas

`tests/test_visualizacion.py` (38 pruebas, backend sin ventana `Agg`):

- Geometría: el punto medio de bisección, y que la cuerda, tangente y secante
  **cortan el eje exactamente en la `x_k` del motor**.
- Lectura de `historial.csv` exportado por el motor = historial en memoria.
- El animador recorre las **20 combinaciones base** sin errores y termina en
  “Convergió”.
- Casos adversos: sin convergencia (`max_iter=3`), historial vacío, entradas
  no numéricas, parámetros físicos que obligan a buscar otro intervalo.
- La interfaz usa el mismo historial que `resolver()` directo.
- Las gráficas y el GIF se generan.

## Limitaciones

- La exportación GIF corta en 12 iteraciones: después los cambios son
  sub‑píxel. Tarda unos segundos y bloquea la ventana mientras escribe.
- Con zoom automático, cerca de la raíz la ventana mide ~1e‑7 de la escala;
  más allá la curva parecería una recta por redondeo de coma flotante.
- Solo se editan los parámetros físicos principales (por ejemplo, `a_v` y `b`
  de van der Waals quedan fijos en los valores ilustrativos del caso base).
- Los nombres “líquido / inestable / gas” de la vista de van der Waals son
  descriptivos, igual que en `docs/modelos_fisicos.md`: no prueban
  coexistencia de fases (no hay construcción de Maxwell).
- La vista física se dibuja para los tres modelos del proyecto; un modelo
  nuevo muestra el resto de paneles y un aviso en ese panel.
