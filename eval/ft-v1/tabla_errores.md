# Tabla de errores: línea base vs. modelo ajustado (ft-v1)

Partición de prueba: lotes 5 y 14 de TACO, **212 imágenes y 483 objetos**. Métrica: AP@0.5 por clase ([`test_baseline.json`](test_baseline.json) y [`test_finetuned.json`](test_finetuned.json)). La evidencia cualitativa viene de las fotos propias ([`docs/figures/`](../../docs/figures/)).

## Errores que el ajuste corrige

| # | Error de la línea base | Evidencia | Qué cambió con el ajuste | Causa probable de la mejora |
|---|---|---|---|---|
| 1 | No reconoce fragmentos de plástico | AP `fragmento_plastico` = 0.000 (64 objetos) | AP = 0.217 | COCO no tiene esa clase; el ajuste la aprende de 491 ejemplos de entrenamiento |
| 2 | Casi no detecta envases ni bolsas | AP `envase_rigido` 0.056 → 0.264 (157 obj.); `bolsa_plastico` 0.007 → 0.191 (70 obj.) | Mejora de +0.209 y +0.185 | Las clases de COCO (`cup`, `bowl`, `handbag`) solo se parecen de lejos a envases y bolsas de residuos |
| 3 | No ve residuos en la orilla y confunde personas con el objetivo | `litoral_24`: 0 detecciones; `muelle_02`: 7 "personas" y 1 "bote" | Detecta muchas botellas en `litoral_24` y ya no da falsos positivos en `muelle_02` | El modelo ajustado solo conoce clases de residuos; COCO busca 80 objetos generales |

## Errores que persisten

| # | Error | Evidencia | Causa probable | Qué probar después |
|---|---|---|---|---|
| 1 | No detecta redes ni cabos | AP `red_cabo_pesca` = 0.000; **solo 4 objetos en prueba**, por lo que el valor no es concluyente | Solo 25 ejemplos de entrenamiento y **0 en validación**: la selección del checkpoint no podía medir esta clase | Sumar SeaClear (artes de pesca) y fotos locales anotadas |
| 2 | Falla en agua con residuos densos | `agua_31`: 0 detecciones en ambos modelos | Cambio de dominio: TACO casi no tiene residuos flotando en el agua | Sumar imágenes de agua (SeaClear) y aumentar los datos (brillo, reflejos) |
| 3 | Confunde el tipo de residuo y no ve neumáticos | `agua_32`: llama `bolsa_plastico` a botellas transparentes; `muelle_02`: no ve neumáticos; `otro_residuo` AP = 0.041 (160 obj.) | Clases visualmente parecidas; `neumatico` y `madera` no tienen ejemplos en TACO; `otro_residuo` mezcla objetos muy distintos | Revisar la taxonomía (separar o fusionar clases), más datos por clase; usar el conteo total como indicador principal (AP sin clase = 0.433) |

## Objetos por clase y partición (para interpretar los AP)

| Clase | Entrenamiento | Validación | Prueba |
|---|---|---|---|
| `botella_plastico` | 278 | 29 | 28 |
| `bolsa_plastico` | 693 | 87 | 70 |
| `envase_rigido` | 948 | 183 | 157 |
| `fragmento_plastico` | 491 | 28 | 64 |
| `red_cabo_pesca` | 25 | 0 | 4 |
| `neumatico` / `madera` | 0 | 0 | 0 |
| `otro_residuo` | 1,302 | 237 | 160 |

## Lectura

La mejora es clara en las clases con muchos objetos de prueba (envase 157, otro 160, bolsa 70, fragmento 64). En `botella_plastico` (28 objetos) la diferencia (+0.101) es menos robusta, y en `red_cabo_pesca` (4 objetos) **no se puede concluir nada**: un solo acierto cambiaría mucho el AP.
