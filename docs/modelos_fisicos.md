# Modelos físicos y validación matemática

## Alcance y organización

Los tres fenómenos se reducen a una ecuación escalar `f(x)=0`. El módulo
`fisica/modelos.py` es la única fuente de los residuales y sus derivadas.
No depende del motor, de la interfaz ni de SciPy. Las funciones importadas
desde `Methods.py` y `configs.py` conservan las interfaces del prototipo.
Los algoritmos propios no se refactorizan en esta entrega.

`ModeloFisico` contiene nombre, funciones `f`/`df`, unidades y escalas
positivas de la incógnita y el residual. Las fábricas fijan los parámetros
mediante `functools.partial`, sin crear jerarquías adicionales.
`fisica/casos.py` define los cinco casos; `validacion/referencias.py` los
contrasta con SciPy, sin reemplazar los métodos desarrollados por el equipo.

## 1. Catenaria

### Supuestos y ecuación

Cable perfectamente flexible e inextensible, sometido a gravedad uniforme,
con peso uniforme por unidad de longitud del cable y apoyos a igual altura.
El origen está en su punto más bajo:

$$y(x)=a\left[\cosh(x/a)-1\right],\qquad a=H/w>0.$$

Aquí `H` es la componente horizontal de la tensión, en N, y `w` el peso
por unidad de longitud, en N/m. No debe confundirse con el coeficiente
térmico `H=h_c A` utilizado en otros textos.

Para separación horizontal `L` y flecha `h`:

$$h=a[\cosh(L/(2a))-1].$$

Se conserva el residual adimensional del prototipo:

$$f(a)=\cosh(L/(2a))-1-h/a,$$

$$f'(a)=\frac{h-(L/2)\sinh(L/(2a))}{a^2}.$$

| Magnitud | Unidad | Condición |
|---|---|---|
| `L`, separación horizontal | m | `L > 0` |
| `h`, flecha | m | `h > 0` |
| `a`, parámetro incógnita | m | `a > 0` |
| `f`, `f'` | 1, m⁻¹ | Valores representables |

### Existencia, unicidad e interpretación

Sea `g(a)=a[cosh(L/(2a))-1]`. Es continua y estrictamente decreciente
para `a>0`: con `z=L/(2a)>0`,
`g'(a)=cosh(z)-1-z sinh(z)<0`, pues esta expresión vale cero en `z=0`
y su derivada respecto de `z` es `-z cosh(z)<0`.
Además, `g(a)` tiende a infinito cuando `a→0+` y a cero cuando `a→∞`.
Por ello, para cada `h>0` hay una única raíz finita.

La raíz determina la forma del cable, no su longitud. Con `w` conocido
permite obtener `H=aw`; la longitud suspendida sería `2a sinh(L/(2a))`.

### Estabilidad numérica

Se evalúa `cosh(z)-1` como `2 sinh²(z/2)` para evitar cancelación cuando
`z` es pequeño. La derivada analítica no se sustituye por diferencias finitas.
Las entradas no finitas y no positivas se rechazan; un desbordamiento
produce `ArithmeticError`/`OverflowError`, nunca una raíz fabricada.

**Advertencia:** el residual conservado también tiende a cero cuando
`a→∞`, aunque no sea una raíz finita. Un residual pequeño no basta para
validar una solución. Se comprueba el intervalo y se reconstruye la flecha.
Cambiar al residual dimensional `g(a)-h` preservaría las raíces, pero puede
cambiar las trayectorias de Newton y secante; no se hace silenciosamente.

## 2. Van der Waals

### Ecuación de estado y derivadas

Para un fluido descrito mediante su volumen **molar**:

$$(P+a_v/V^2)(V-b)=RT,$$

$$f(V)=(P+a_v/V^2)(V-b)-RT,$$

$$f'(V)=P-a_v/V^2+2a_vb/V^3.$$

| Magnitud | Unidad SI | Condición |
|---|---|---|
| `P`, presión | Pa | `P > 0` |
| `T`, temperatura absoluta | K | `T > 0` |
| `V`, volumen molar incógnita | m³/mol | `V > b` |
| `a_v`, atracción molecular | Pa·m⁶/mol² | `a_v ≥ 0` |
| `b`, volumen excluido molar | m³/mol | `b > 0` |
| `R` | J/(mol·K) | `8.314462618` por defecto |
| `f`, `f'` | J/mol, Pa | Valores representables |

Con `a_v=0`, la raíz es `V=b+RT/P`; al tomar además el límite `b→0`,
se recupera la ecuación del gas ideal. No se interpreta `V` como volumen
total ni se introduce un número de moles implícito.

La forma cúbica equivalente en el dominio físico es:

$$PV^3-(Pb+RT)V^2+a_vV-a_vb=0.$$

En pruebas se calculan también sus raíces, utilizando `u=V/b` para mejorar
la escala de los coeficientes. Es un contraste de formulación y algoritmo,
no una prueba de precisión arbitraria.

### Ramas y significado físico

La presión explícita y su derivada isotérmica son:

$$P(V,T)=RT/(V-b)-a_v/V^2,$$

$$\left(\frac{\partial P}{\partial V}\right)_T
=-\frac{RT}{(V-b)^2}+\frac{2a_v}{V^3}.$$

Una pendiente negativa corresponde a compresibilidad isotérmica positiva
y estabilidad mecánica local; una pendiente positiva corresponde a una
rama mecánicamente inestable. Una pendiente nula requiere análisis límite.
Las ramas de menor y mayor volumen se denominan líquida y gaseosa de forma
descriptiva; esto no demuestra coexistencia ni estabilidad termodinámica
global. La evaluación del potencial termodinámico o una construcción de
Maxwell queda fuera del alcance.

Los parámetros se consideran ilustrativos: no se asigna un fluido real sin
documentar una fuente y el rango de validez de sus constantes.

## 3. Equilibrio térmico

### Supuestos, ecuación y derivada

Cuerpo a temperatura uniforme en régimen estacionario; potencia positiva
constante, convección con coeficiente constante y radiación gris hacia un
entorno grande a temperatura `T_a`. Se supone la misma temperatura de
referencia para convección y radiación, sin conducción adicional.

Definiendo `H=h_c A` y `γ=εσA`:

$$f(T)=H(T-T_a)+\gamma(T^4-T_a^4)-Q,$$

$$f'(T)=H+4\gamma T^3.$$

| Magnitud | Unidad SI | Condición |
|---|---|---|
| `T`, incógnita; `T_a`, ambiente | K | Ambas positivas |
| `Q`, potencia suministrada | W | `Q > 0` |
| `A`, área | m² | `A > 0` |
| `h_c`, coeficiente convectivo | W/(m²·K) | `h_c ≥ 0` |
| `ε`, emisividad | 1 | `0 ≤ ε ≤ 1` |
| `σ` | W/(m²·K⁴) | `5.670374419e-8` |
| `H`, `γ` | W/K, W/K⁴ | No ambos nulos |
| `f`, `f'` | W, W/K | Valores representables |

Se admite convección pura o radiación pura, pero no la ausencia de ambas:
con `Q>0` no habría equilibrio. Las funciones antiguas que reciben `hA`
y `gamma` directamente usan exactamente el mismo residual.

### Existencia, unicidad y controles físicos

`f(T_a)=-Q<0`, `f(T)→∞` para `T→∞` y `f'(T)>0` para `T>0`.
Hay una única raíz positiva y necesariamente `T>T_a`. Representa la
temperatura estacionaria, no el tiempo requerido para alcanzarla.

Casos de contraste analítico:

- Convección pura: `T=T_a+Q/H`.
- Radiación pura: `T=(T_a⁴+Q/γ)^(1/4)`.

Para evitar restar potencias próximas, se utiliza:

$$T^4-T_a^4=(T-T_a)(T+T_a)(T^2+T_a^2).$$

## 4. Cinco casos base

### Parámetros

- Catenaria: `L=10 m`, `h=2 m`.
- Van der Waals: `P=4.5e6 Pa`, `T=280 K`,
  `a_v=0.3640 Pa·m⁶/mol²`, `b=4.267e-5 m³/mol`.
- Térmico: `Q=500 W`, `T_a=293.15 K`, `A=0.5 m²`,
  `h_c=10 W/(m²·K)`, `ε=0.9`.

### Intervalos y semillas numéricas

| Caso | Intervalo cerrado | `(x₀,x₁)` | Unidad |
|---|---|---|---|
| Catenaria | `[5,10]` | `(5,10)` | m |
| vdW líquido | `[8e-5,9.5e-5]` | `(7e-5,9e-5)` | m³/mol |
| vdW intermedia | `[1e-4,1.8e-4]` | `(1.2e-4,1.6e-4)` | m³/mol |
| vdW gas | `[2e-4,1e-3]` | `(4.5e-4,6e-4)` | m³/mol |
| Térmico | `[293.15,600]` | `(300,350)` | K |

Se conservan los valores del prototipo. Cada intervalo está ordenado,
pertenece al dominio continuo del modelo y presenta cambio de signo.
Los intervalos de vdW separan las tres raíces. Las semillas son distintas,
fijas y físicamente válidas. Newton usa solo `x₀`; secante usa ambas.
En los casos base se comprueba que ambos métodos alcanzan la rama esperada,
pero no se garantiza ese comportamiento para otras semillas o parámetros.
No se necesita aleatoriedad ni Monte Carlo para estos cinco casos.

`Caso` valida extremos, cambio de signo y semillas al construirse.
No certifica continuidad o unicidad para funciones arbitrarias de terceros;
esas propiedades se justifican aquí para los modelos implementados.

## 5. Referencias y precisión

Instalación y ejecución desde la raíz:

```bash
python -m pip install -e ".[test]"
python -m pytest
python -m validacion.referencias
# Exportación opcional; no se escribe ningún archivo sin solicitarlo:
python -m validacion.referencias > referencias.csv
```

SciPy utiliza Brent (`root_scalar`, `method="brentq"`), no los algoritmos
del prototipo. Se resuelve en `u=x/escala_x`, con residual `f(x)/escala_f`.
Las escalas actuales son `L` y `1` para catenaria, `b` y `RT` para vdW,
y `T_a` y `Q` para el caso térmico.

Por defecto:

- Tolerancia absoluta en `u`: `tol_x=1e-14`.
- Tolerancia absoluta equivalente en `x`: `tol_x*escala_x`.
- Tolerancia relativa: `8*epsilon`, aproximadamente `1.776e-15`.
- Residual escalado máximo: `tol_f=1e-12`.
- Máximo de 200 iteraciones.

La precisión en `x` combina los términos absoluto y relativo de Brent;
`xtol_abs` no es, por sí solo, una cota certificada del error físico.
Una referencia solo se acepta si SciPy converge, permanece en el intervalo
y satisface la comprobación del residual. Se registran raíz, residual
con signo, residual escalado absoluto, unidades, tolerancias, método,
iteraciones, número total de evaluaciones y versión de SciPy.
Los extremos exactos se tratan explícitamente con cero iteraciones.

### Resultados de referencia verificados

Ejecución con Python 3.10.12, SciPy 1.15.3 y NumPy 2.2.6:

| Caso | Raíz aproximada | Unidad | Residual escalado absoluto |
|---|---|---|---|
| Catenaria | `6.558625867531416` | m | `5.55e-17` |
| vdW líquido | `8.613322623296789e-5` | m³/mol | `1.95e-16` |
| vdW intermedia | `1.1017759731082675e-4` | m³/mol | `0.0` |
| vdW gas | `3.637035171317609e-4` | m³/mol | `0.0` |
| Térmico | `352.2598620387446` | K | `1.14e-15` |

Un residual `0.0` significa cero en la evaluación de coma flotante, no
exactitud matemática. Las últimas cifras pueden variar entre versiones
y plataformas. La catenaria reconstruye una flecha de 2 m; las ramas vdW
líquida y gaseosa tienen pendiente isotérmica negativa y la intermedia
positiva; el equilibrio térmico está por encima de los 293.15 K del ambiente.

La suite compacta usa casos representativos para las restricciones compartidas,
sin repetir el mismo control de dominio en las tres ramas del modelo vdW.
Conserva la validación de las cinco referencias y el contraste de las 20
ejecuciones del motor existente. Se utiliza pytest 8.4.2 en el entorno descrito.
Para registrar el entorno completo de una ejecución:

```bash
python --version
python -m pip freeze
```

`pyproject.toml` declara rangos compatibles, no un bloqueo exacto de versiones.
Para reproducir este entorno científico se pueden instalar explícitamente
`numpy==2.2.6 scipy==1.15.3 pytest==8.4.2` antes de ejecutar las pruebas.

### Coma flotante y cifras significativas

Se usa `float` de Python (doble precisión en las plataformas habituales):
aproximadamente 15–16 cifras significativas, no 15 decimales garantizados.
No se redondean los valores intermedios ni se usa `Decimal` como sustituto
de fórmulas estables. El formato de las tablas no modifica los cálculos.
Las constantes mantienen los valores truncados del prototipo para evitar
cambios silenciosos; se deben citar y revisar antes de afirmar precisión
metrológica. Más dígitos de salida no mejoran los datos de entrada.

La validación distingue:

- Desplazamiento aproximado: `|x_k-x_(k-1)|`.
- Error respecto a una referencia numérica: `|x_k-x_ref|`.
- Residual: `|f(x)|`, con las unidades de su modelo.
- Sensibilidad local en una raíz simple: `Δx ≈ -Δf/f'(x)`.

SciPy sigue usando doble precisión: una referencia no es una raíz exacta.
Una derivada pequeña amplifica perturbaciones y puede limitar las cifras
útiles. La incertidumbre de parámetros físicos no se calcula en esta entrega.
Las diferencias finitas verifican derivadas con pasos escalados de orden
`epsilon^(1/3)`, sin exigir igualdad exacta.

Entradas finitas físicamente admisibles pueden producir desbordamiento o
subdesbordamiento si son extremas. No se promete soporte de todo el rango
de `float`; el dominio físico no equivale al dominio representable.
`mpmath` puede añadirse para un contraste de alta precisión si se requiere;
no es una dependencia necesaria para esta entrega.

## 6. Pruebas y límites de integración

Las pruebas cubren derivadas, geometría conocida, límites analíticos,
parámetros no finitos, dominios, falta de disipación, referencias SciPy,
ramas vdW y las 20 combinaciones caso/método del prototipo.
Se comprueba además que los módulos antiguos importan las mismas funciones,
no copias de las ecuaciones.

`configs.raiz_referencia` sigue siendo la bisección histórica del motor.
No se modifica en esta tarea: para validar se utiliza
`calcular_referencia`, y al comparar se pasa explícitamente su raíz como
`configs.comparar_metodos(caso, raiz_ref=referencia.raiz)`.
Las tolerancias y el umbral de derivada del motor antiguo son responsabilidad
de su módulo; no deben interpretarse como una política universal.

El Typst compartido corresponde al prototipo anterior. Cuando el equipo
rehaga el informe deberá incluir esta formulación, las tres derivadas,
las tablas de casos y referencias, versiones del entorno y limitaciones.
Es preferible enlazar un commit o importar fragmentos del código antes que
mantener una segunda copia manual dentro del informe.

## Fuentes para el informe

- Chapra y Canale, *Métodos numéricos para ingenieros*, 7.ª ed.:
  métodos de raíces, error y convergencia.
- Landau, Páez y Bordeianu, *Computational Physics: Problem Solving with
  Python*: modelado y cálculo científico.
- [SciPy: root_scalar](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.root_scalar.html).
- [SciPy: brentq](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.brentq.html):
  hipótesis y restricciones de tolerancias.
- [Python: Floating Point Arithmetic](https://docs.python.org/3/tutorial/floatingpoint.html).

La bibliografía final debe añadir fuentes físicas específicas de catenaria,
ecuación de estado y transferencia de calor; no se inventan páginas ni
atribuciones a la bibliografía de Typst que no se ha proporcionado.
