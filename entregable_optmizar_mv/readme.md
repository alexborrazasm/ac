# Entrega p3

Autor: Alexandre Borrazás Mancebo

Junto a este readme, se entregan:

- mv.c: El código.

- makefile: Usando para compilar el código.

- run.sh: El script para ejecutar el código.

- memoria.pdf: La memoria con los resultados obtenidos.

- config_ert: La configuración para la herramienta ERT, usada para obtener el
Roofline de la máquina.

## Requisitos

PAPI, gcc, make y perf.

Es muy probable que en otra arquitectura o sistema operativo, no funciones las
métricas del código en PAPI, al igual que las de perf.

# Compilación

Para compilar simplemente:
```bash
make FLAGS="<opciones>" 
```

Por defecto se añaden siempre `-O2 -Wall -Wextra`.

Se pueden añadir las definiciones:

`-DSTART`-> Para compilar el código original, sin optimizar.

`-DMANUAL_UNROLL` -> Para compilar el código con un unrolling manual.

Las opciones con las cuales se han obtenido el mejor rendimiento han sido:

```bash
make FLAGS="-march=native -fno-tree-vectorize -funroll-loops"
```