# Flujo de trabajo del grupo

Todo cambio entra en `main` **solo por Pull Request (PR) aprobado por el profesor**.

## Ciclo de cada entrega (CP1, CP2, CP3, CP4 y Final)

```bash
git checkout main && git pull            # empezar siempre desde main actualizada
git checkout -b deliverable-cp2          # luego: deliverable-cp3, deliverable-cp4, deliverable-final
# ... trabajar ...
git add <archivos>
git commit -m "Add data pipeline and baseline evaluation"
git push -u origin deliverable-cp2
```

1. En GitHub, abrir el PR **base: `main` ← compare: `deliverable-cp2`**.
2. Usar la plantilla de la etapa agregando `?template=CP2.md` al enlace de comparación.
3. Título: `CP2 – Datos preparados y línea base (gXX)`.
4. Fecha límite del PR: **viernes a las 23:59** (CP3 y CP4 admiten entrega anticipada).
5. Si el profesor pide cambios, responder con nuevos commits en la misma rama.
6. Después del merge, marcar la entrega:
   ```bash
   git checkout main && git pull
   git tag cp2 && git push origin cp2
   ```

## Buenas prácticas (forman parte de la evaluación)

- Commits pequeños y frecuentes, con mensajes claros en inglés y en imperativo (ej.: `Add baseline evaluation`).
- Todos los integrantes deben tener commits propios.
- Nada de archivos grandes (> 50 MB), datos completos, fotografías de terceros ni pesos de modelos: usar enlaces (Google Drive, Hugging Face).
- Nunca subir claves ni credenciales: usar `.env` (ignorado) y documentar las variables en `.env.example`.
- Registrar decisiones en `docs/decisions.md` y experimentos en `docs/experiments.md`.
- **Idioma:** el código (archivos, funciones, variables, ramas y commits) va en **inglés**; README, `docs/`, PR y comentarios pueden ir en español.
- Docstrings en estilo **NumPy**.
