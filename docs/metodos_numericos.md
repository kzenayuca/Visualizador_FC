# Métodos numéricos

## Interfaz común

`numerica/metodos.py` es la única implementación de los cuatro algoritmos.
Todos heredan de `MetodoRaiz` y ofrecen `iterar(f, x0, x1, df=None)`, un
generador que entrega `(x, p1, p2)`. El atributo `cerrado` indica si `x0, x1`
son un intervalo o semillas. El módulo no depende de los modelos físicos.

| Método | Aproximación | Orden teórico | Requisito |
|---|---|---|---|
| Bisección | `c = a + (b-a)/2` | 1 | Cambio de signo |
| Falsa posición | `c = a - f(a)(b-a)/(f(b)-f(a))` | 1 (general) | Cambio de signo |
| Newton-Raphson | `x - f(x)/f'(x)` | 2 (raíz simple) | Derivada y `x0` |
| Secante | `x1 - f(x1)(x1-x0)/(f(x1)-f(x0))` | ≈1.618 (raíz simple) | Dos semillas |

## Criterio de convergencia

`converge()` acepta `x_k` si `f(x_k) = 0`, o si se cumplen a la vez
`|f(x_k)| <= tol_f * escala_f` y
`|x_k - x_(k-1)| <= tol_x * max(escala_x, |x_k|)`.

## Validaciones y fallos

| Situación | Excepción |
|---|---|
| Extremos o semillas no finitos o iguales | `ValueError` |
| Intervalo sin cambio de signo | `ValueError` |
| Newton sin derivada | `ValueError` |
| Derivada casi nula | `ArithmeticError` |
| Denominador nulo o no finito | `ArithmeticError` |
| Iterado o residual no finito | `ArithmeticError` |

Las excepciones se lanzan al pedir la primera iteración (o la que falla),
y el motor las registra como motivo de no convergencia.

## Limitaciones

- El umbral de derivada de Newton (`1e-14`) es absoluto y configurable:
  `Newton(umbral_derivada=...)`.
- El límite de iteraciones y el estancamiento los controla el motor.
- Newton y secante no garantizan convergencia ni conservar la rama deseada.
- Falsa posición usa la variante clásica; puede dejar un extremo fijo.

## Pruebas

```bash
python -m pytest tests/test_metodos.py
```
