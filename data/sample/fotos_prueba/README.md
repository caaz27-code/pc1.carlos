# Fotos de prueba (evidencia visual del proyecto)

Fotografías aportadas por Carlos Alfonso Arroyo Zuniga (57, en dos tandas: n.º 01–40 y 41–70) como evidencia visual de los tres escenarios del proyecto. Se usan para **pruebas cualitativas** del detector y de la demo, **no para entrenar**: no tienen etiquetas YOLO.

- Formato: JPG, lado mayor ≤ 1280 px (redimensionadas para no pesar en el repo).
- Nombre: `<escenario>_<n.º original>.jpg`.
- Antes de mostrarlas públicamente, difuminar rostros y placas identificables.

| Escenario | Cantidad | Archivos |
|---|---|---|
| litoral | 41 | `litoral_01.jpg`, `litoral_03.jpg`, `litoral_04.jpg`, `litoral_08.jpg`, `litoral_09.jpg`, `litoral_10.jpg`, `litoral_12.jpg`, `litoral_13.jpg`, `litoral_14.jpg`, `litoral_18.jpg`, `litoral_19.jpg`, `litoral_20.jpg`, `litoral_21.jpg`, `litoral_24.jpg`, `litoral_27.jpg`, `litoral_28.jpg`, `litoral_41.jpg`, `litoral_42.jpg`, `litoral_43.jpg`, `litoral_44.jpg`, `litoral_45.jpg`, `litoral_46.jpg`, `litoral_47.jpg`, `litoral_49.jpg`, `litoral_50.jpg`, `litoral_51.jpg`, `litoral_52.jpg`, `litoral_53.jpg`, `litoral_55.jpg`, `litoral_56.jpg`, `litoral_57.jpg`, `litoral_58.jpg`, `litoral_60.jpg`, `litoral_61.jpg`, `litoral_62.jpg`, `litoral_63.jpg`, `litoral_64.jpg`, `litoral_65.jpg`, `litoral_67.jpg`, `litoral_69.jpg`, `litoral_70.jpg` |
| muelle | 3 | `muelle_02.jpg`, `muelle_11.jpg`, `muelle_17.jpg` |
| agua | 13 | `agua_29.jpg`, `agua_30.jpg`, `agua_31.jpg`, `agua_32.jpg`, `agua_33.jpg`, `agua_34.jpg`, `agua_35.jpg`, `agua_36.jpg`, `agua_37.jpg`, `agua_38.jpg`, `agua_39.jpg`, `agua_40.jpg`, `agua_68.jpg` |

**Uso rápido** (con la app o en Python):

```python
from vision_models.inference import detect, summarize_detections
dets, img, size = detect('data/sample/fotos_prueba/litoral_24.jpg')
print(summarize_detections(dets, size))
```

**Observación de la línea base (E00/CP2):** con YOLOv8n COCO sin ajuste (conf = 0.25), `litoral_24.jpg` (decenas de botellas en la orilla) da **0 residuos detectados**, y `muelle_02.jpg` solo detecta personas y un bote. Esto justifica el ajuste fino del CP3.
