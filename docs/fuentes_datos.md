# Fuentes de datos

El detalle operativo (estructura de carpetas, partición y comandos) está en [`data/README.md`](../data/README.md).

| Fuente | Escenario que cubre | Formato | Licencia | Volumen | Uso |
|---|---|---|---|---|---|
| TACO | Litoral y residuos en tierra | Imágenes + anotación COCO | CC BY 4.0 | 1,500 imágenes · 4,784 objetos | Entrenamiento, validación y prueba (partición por lote) |
| SeaClear Marine Debris | Agua (fondo y superficie) | Imágenes + anotación por objeto | por verificar | por confirmar | Entrenamiento y validación |
| Fotos locales del grupo | Muelles y playas pesqueras del Perú | JPG + etiquetas YOLO (a anotar) | propia | por capturar | Prueba de dominio (no se usan para entrenar) |
| Compendio normativo ambiental | — | DOCX → JSONL | elaboración del grupo a partir de normas públicas | 24 fragmentos | Corpus del RAG |

## Pendientes

- [x] Registrar el volumen real de TACO y los objetos por clase (ver README, sección 3).
- [ ] Ejecutar el notebook de CP2 para descargar las imágenes de TACO y evaluar la línea base.
- [ ] Descargar SeaClear (aporta redes, cabos y residuos en agua; TACO no tiene neumáticos ni madera).
- [ ] Confirmar la licencia de SeaClear en la página oficial del dataset.
- [ ] Tomar fotos propias en un desembarcadero (con georreferencia y escala) y anotarlas.
- [x] Definir la partición agrupada por lote y registrarla en el README (sección 3).
