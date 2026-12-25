# Notebooks

- [`costa_limpia_colab.ipynb`](costa_limpia_colab.ipynb): pipeline completo para Google Colab con GPU T4. Descarga TACO, convierte, hace la partición sin fuga, evalúa la línea base (CP2), hace el ajuste fino y lo compara con la línea base (CP3), prueba el modelo con las fotos propias, guarda pesos y resultados, instala el LLM (opcional) y lanza la app web.

  [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/caaz27-code/pc1.carlos/blob/caaz27-code-patch-2/notebooks/costa_limpia_colab.ipynb)

- [`cp4_app_colab.ipynb`](cp4_app_colab.ipynb): CP4. Usa los pesos ya entrenados (desde Drive), instala el LLM, evalúa el RAG y la capa generativa, ejecuta un caso completo y lanza la app para la demo y la validación con usuario.

  [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/caaz27-code/pc1.carlos/blob/caaz27-code-patch-2/notebooks/cp4_app_colab.ipynb)

Antes de hacer commit de un notebook ejecutado, limpien las salidas pesadas (imágenes y logs largos).
