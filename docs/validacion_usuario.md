# Validación de uso con el público objetivo (CP4)

La guía del curso pide realizar una prueba de tarea o recoger la opinión de **al menos un representante del público objetivo**, sin exponer datos personales innecesarios.

## 1. Perfil del participante

Una persona que haga o revise registros de residuos en zonas costeras o pesqueras, por ejemplo:

- inspector o especialista ambiental (municipalidad, OEFA, DICAPI, PRODUCE, gobierno regional);
- responsable de gestión ambiental de un desembarcadero o terminal pesquero;
- personal técnico que elabora reportes de limpieza de playas.

**No se registra** el nombre, el DNI ni la institución exacta. Solo se anota el **rol** (p. ej., "especialista ambiental de gobierno local") y los **años de experiencia** aproximados.

## 2. Consentimiento (leer antes de empezar)

> "Esta prueba es parte de un proyecto académico de la UPeU. Vamos a pedirle que use un prototipo que detecta residuos en fotografías y redacta un reporte preliminar. No evaluamos a usted, sino a la herramienta. No guardaremos su nombre ni datos personales; solo su rol y sus respuestas. Puede detenerse cuando quiera. ¿Está de acuerdo en participar?"

Marcar: ☐ Acepta ☐ No acepta

## 3. Preparación (5 min)

1. Abrir la app con el notebook `notebooks/cp4_app_colab.ipynb` (paso 7) y copiar el enlace `*.gradio.live`.
2. Tener a mano 3 fotos: `data/sample/fotos_prueba/litoral_24.jpg`, `agua_32.jpg` y `muelle_17.jpg`. Si el participante tiene una foto propia de su trabajo, mejor.
3. Cronómetro (el del celular).

## 4. Tareas (15–20 min)

| # | Tarea que se le pide | Qué observar |
|---|---|---|
| T1 | "Suba la foto `litoral_24.jpg`, indique que es *litoral* y genere el reporte." | ¿Lo logra sin ayuda? Tiempo hasta ver el reporte |
| T2 | "Revise la imagen anotada: ¿los recuadros corresponden a residuos reales? ¿Falta alguno importante?" | Falsos positivos y negativos que señala |
| T3 | "Lea el reporte. ¿El marco normativo citado es pertinente para este caso?" | Normas que considera correctas, faltantes o incorrectas |
| T4 | "Repita con `muelle_17.jpg` (escenario *muelle*) y agregue una observación propia." | ¿Usa las observaciones? ¿El reporte las respeta? |
| T5 | "¿Usaría este reporte como borrador de su registro? ¿Qué cambiaría?" | Utilidad real y ajustes pedidos |

**Registro por tarea:** ✔ completada sin ayuda · ◐ con ayuda · ✘ no completada · tiempo en minutos · comentarios textuales breves.

## 5. Cuestionario final (escala 1 = totalmente en desacuerdo … 5 = totalmente de acuerdo)

| # | Afirmación | 1–5 |
|---|---|---|
| Q1 | La aplicación es fácil de usar sin capacitación. | |
| Q2 | Las detecciones de residuos son útiles como primer conteo. | |
| Q3 | El reporte es claro y está bien organizado. | |
| Q4 | Las normas citadas son pertinentes para el caso. | |
| Q5 | El reporte me ahorraría tiempo frente a hacerlo desde cero. | |
| Q6 | Confiaría en el reporte **después** de revisarlo y corregirlo yo. | |
| Q7 | Recomendaría la herramienta a un colega. | |

**Preguntas abiertas:**
1. ¿Qué tipo de residuo importante no detectó la herramienta?
2. ¿Qué información le falta al reporte para que le sirva en su trabajo?
3. ¿En qué situación **no** usaría esta herramienta?

## 6. Registro de resultados (completar y pegar en el README, sección 6)

| Campo | Valor |
|---|---|
| Fecha | |
| Rol del participante | |
| Años de experiencia | |
| Tareas completadas sin ayuda | __ / 5 |
| Tiempo medio por reporte | __ min |
| Promedio Q1–Q7 | __ / 5 |
| Principales hallazgos | |
| Ajustes que se harán antes del Final | |

> Si se graba la sesión, pedir consentimiento aparte y no publicar la grabación. En el repositorio solo se sube esta tabla, sin datos personales.
