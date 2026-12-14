# Resultados y análisis comparativo

Se ejecutaron **20 combinaciones** (métodos × casos); convergieron 20/20. Cada referencia se obtuvo por bisección hasta que el punto medio dejó de cambiar en doble precisión.

## Criterio y métricas

Se usaron `tol_x=1e-09`, `tol_f=1e-10`, `max_iter=200` y las escalas de cada modelo. La parada requiere simultáneamente un residual escalado y un desplazamiento menores que sus tolerancias; un residual exactamente cero también detiene la iteración. El error verdadero se mide contra la referencia numérica. El orden se estima con tripletas de errores verdaderos, omitiendo valores próximos al piso de precisión.

## Resumen por método

| Método | Convergencias | Iteraciones promedio | Tiempo mediano (s) | Residual escalado máx. | Error de raíz escalado máx. | Orden experimental mediano |
|---|---:|---:|---:|---:|---:|---:|
| Biseccion | 5/5 (100%) | 31 | 9.870e-05 | 9.7400e-11 | 1.7520e-09 | 1.306e+00 |
| FalsaPosicion | 5/5 (100%) | 2.08e+01 | 7.080e-05 | 9.0095e-11 | 9.1096e-10 | 1.000e+00 |
| Newton | 5/5 (100%) | 5.40e+00 | 2.320e-05 | 1.9533e-16 | 2.5409e-15 | 1.983e+00 |
| Secante | 5/5 (100%) | 7.40e+00 | 2.040e-05 | 3.9067e-16 | 7.6227e-15 | 1.643e+00 |

## Las 20 ejecuciones

| Caso | Método | Convergió | Iter. | Raíz aproximada | Error verdadero escalado | Residual escalado | Orden | Tiempo (s) |
|---|---|:---:|---:|---:|---:|---:|---:|---:|
| Catenaria | Biseccion | Sí | 31 | 6.5586e+00 | 5.2455e-11 | 2.6729e-11 | 1.534e+00 | 1.054e-04 |
| Catenaria | FalsaPosicion | Sí | 27 | 6.5586e+00 | 1.4734e-10 | 7.5076e-11 | 1.000e+00 | 8.540e-05 |
| Catenaria | Newton | Sí | 6 | 6.5586e+00 | 8.8818e-17 | 5.5511e-17 | 1.995e+00 | 2.680e-05 |
| Catenaria | Secante | Sí | 12 | 6.5586e+00 | 0.0000e+00 | 1.1102e-16 | 1.614e+00 | 3.440e-05 |
| vdW liquido | Biseccion | Sí | 28 | 8.6133e-05 | 3.8432e-10 | 2.8516e-11 | 1.306e+00 | 9.580e-05 |
| vdW liquido | FalsaPosicion | Sí | 18 | 8.6133e-05 | 6.4652e-10 | 4.7970e-11 | 1.000e+00 | 5.800e-05 |
| vdW liquido | Newton | Sí | 7 | 8.6133e-05 | 9.5284e-16 | 0.0000e+00 | 1.916e+00 | 3.140e-05 |
| vdW liquido | Secante | Sí | 8 | 8.6133e-05 | 0.0000e+00 | 0.0000e+00 | 1.643e+00 | 2.520e-05 |
| vdW intermedia | Biseccion | Sí | 30 | 1.1018e-04 | 4.2638e-10 | 1.7660e-11 | 1.382e+00 | 9.320e-05 |
| vdW intermedia | FalsaPosicion | Sí | 9 | 1.1018e-04 | 1.5184e-11 | 6.2917e-13 | 1.000e+00 | 3.130e-05 |
| vdW intermedia | Newton | Sí | 4 | 1.1018e-04 | 2.5409e-15 | 0.0000e+00 | 1.982e+00 | 1.720e-05 |
| vdW intermedia | Secante | Sí | 6 | 1.1018e-04 | 6.3523e-15 | 3.9067e-16 | 2.005e+00 | 1.890e-05 |
| vdW gas | Biseccion | Sí | 32 | 3.6370e-04 | 1.7520e-09 | 7.6875e-11 | 1.154e+00 | 9.870e-05 |
| vdW gas | FalsaPosicion | Sí | 22 | 3.6370e-04 | 9.1096e-10 | 3.9971e-11 | 1.000e+00 | 7.080e-05 |
| vdW gas | Newton | Sí | 5 | 3.6370e-04 | 2.5409e-15 | 1.9533e-16 | 1.983e+00 | 1.950e-05 |
| vdW gas | Secante | Sí | 6 | 3.6370e-04 | 7.6227e-15 | 3.9067e-16 | 1.709e+00 | 2.040e-05 |
| Termico | Biseccion | Sí | 34 | 3.5226e+02 | 1.7558e-11 | 9.7400e-11 | 1.250e+00 | 9.900e-05 |
| Termico | FalsaPosicion | Sí | 28 | 3.5226e+02 | 1.6241e-11 | 9.0095e-11 | 1.000e+00 | 8.280e-05 |
| Termico | Newton | Sí | 5 | 3.5226e+02 | 0.0000e+00 | 0.0000e+00 | 2.000e+00 | 2.320e-05 |
| Termico | Secante | Sí | 5 | 3.5226e+02 | 0.0000e+00 | 0.0000e+00 | 1.418e+00 | 1.520e-05 |

## Lectura de precisión, eficiencia y robustez

- **Robustez observada:** 20/20 ejecuciones convergieron. La tasa por método aparece en la tabla; son cinco casos deterministas, así que describe estos casos y semillas, no una garantía general.
- **Iteraciones:** el menor promedio observado corresponde a **Newton** (5.40 iteraciones por caso). El número de iteraciones permite comparar el trabajo algorítmico sin depender tanto del equipo.
- **Precisión respecto de las referencias:** el menor máximo de error de raíz escalado se observó para **Newton** (2.541e-15). Los residuales y errores por corrida se muestran arriba.
- **Tiempo:** se registra una sola corrida por combinación; los tiempos son útiles como traza del experimento, pero su resolución es pequeña y dependen de la carga de la máquina. No se interpretan como un benchmark estadístico.
- **Orden:** la mediana experimental se contrasta con los órdenes teóricos (bisección y falsa posición lineales, Newton cuadrático en raíces simples y secante aproximadamente 1.618). Pocos iterados, redondeo y raíces múltiples pueden impedir una estimación estable.

## Archivos

- `resumen.csv`: una fila por ejecución con aproximación, errores, residual, iteraciones, orden y tiempo.
- `historial.csv`: todos los iterados y sus residuales y errores.
- `comparativa.csv`: indicadores agregados por método.
