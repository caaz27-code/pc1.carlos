# Descripción PEAS del agente

| Desempeño | Entorno | Actuadores | Sensores |
|---|---|---|---|
| mAP@0.5, precisión y exhaustividad del detector por clase; acierto@k y MRR del recuperador; fidelidad de citas; tasa de detección de inyecciones; 0 reportes sin marca de validación humana | Muelles, dársenas, playas y superficie de agua de desembarcaderos pesqueros del Perú (luz diurna variable, niebla, oleaje, residuos superpuestos o semienterrados) y la oficina de gestión ambiental | Imagen anotada con cajas y clases, conteo por clase, reporte preliminar en Markdown con citas normativas, alertas de calidad | Fotografía JPG/PNG, fecha, sector, escenario (litoral, muelle o agua) y observaciones del inspector |

## Propiedades del entorno

| Propiedad | Valor | Justificación |
|---|---|---|
| Observable | Parcialmente | Una foto no muestra residuos ocultos, sumergidos o fuera de cuadro |
| Determinista | Estocástico | Iluminación, oleaje y oclusiones cambian entre tomas |
| Episódico | Episódico | Cada fotografía se analiza de forma independiente |
| Estático | Estático | La escena no cambia durante el análisis de la foto |
| Discreto | Continuo (percepción) y discreto (reporte) | Posiciones y tamaños continuos; clases y conteos discretos |
| Agentes | Un agente | El sistema apoya a un inspector que toma la decisión final |
