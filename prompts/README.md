# Registro de asistencia de inteligencia artificial

Este registro documenta el uso de asistencia de IA en el proyecto LSC Vision AI. Se distingue entre mensajes textuales conservados y síntesis retrospectivas de tareas. No constituye una exportación íntegra del historial de conversaciones ni afirma que las síntesis sean prompts literales.

## 1. Solicitudes textuales recuperadas

Se conserva la redacción original, incluidas erratas. Los siguientes ejemplos pertenecen a la conversación de apoyo al proyecto.

### Preparación de la sustentación y análisis

> Por ultima dame un resumen de que se hace en cada cuaderno, un resumen corto, de tres renglones por cuaderno max

> que son los videos AVI

> Con respecto a los resultados de ese articulo y a los resultados de nuestro proyecto, que se asemeja y que resulto ser diferente

### Evaluación externa

> Ya se presento el proyecto y nos fue bien, el profesor nos dijo que ahora intentaramos predecir con el modeloo que ya entrenamos señas de otro dataset (por ejemplo el LSC70) que opinas? seria complicado?, porque me imagino el lo que quiere ver es que tambien predeci con otro dataset

> Listo, comencemos entonces

Durante esta etapa se compartieron las salidas de las celdas, errores de ejecución y gráficas para decidir los pasos siguientes. Por ejemplo, se notificó el error `NameError: name 'EXTERNO' is not defined` tras el reinicio de Colab; se recuperaron las variables y funciones sin repetir las extracciones ya guardadas.

### Documento académico

> Si quieres generame el documento completo con todas las actulizaciones, despues de todo cuantes con la informacion necesaria con respecto a como se hizo, graficas, conclusiones y etc. Y sobre incluir LSC70, si me gustaria dejarlo como una evaluacion externa complementaria

> Ayudame a aplicar esto en todo el documento:
> El formato es 11 pt, a una sola columna, espacio 1.15, justificado – texto homogéneo izq y derecha.

### Organización del repositorio

> Ayudame ahora con Repositorio github con codigo y demas (prompts,...)

## 2. Síntesis retrospectiva de la asistencia técnica

**No son transcripciones de prompts originales.** Estas descripciones permiten relacionar las tareas asistidas con el código y la evidencia experimental conservada.

| Etapa | Tareas documentadas | Evidencia |
|---|---|---|
| 01. Preparación | Organización de carpetas, descarga de LSC50, inspección de archivos y metadatos de COLOR_BODY. | Cuaderno 01 |
| 02. Geometría | Selección de 32 cuadros, extracción de manos, pose y rostro con MediaPipe Holistic, normalización, máscaras y validación de NPZ (32 × 2180). | Cuaderno 02 |
| 03. Representación visual | Carga de C-RADIOv3-B congelado, preprocesamiento RGB, extracción de embeddings (32 × 2304), procesamiento por lotes y verificación de archivos. | Cuaderno 03 |
| 04. Arquitecturas | Separación por participante, implementación de los Transformer geométrico, visual y multimodal; versiones V1–V3, ajustes de capacidad y representación del movimiento. | Cuaderno 04 y `src/` |
| 05. Evaluación | Accuracy, F1 macro, Top-3, matrices de confusión, ensemble, aumento de datos, aprendizaje contrastivo, prototipos y vecinos; adaptación supervisada y fine-tuning. | Cuaderno 05 y `checkpoints/` |
| 06. Demostración | Carga de checkpoints y reconocimiento desde NPZ o AVI; verificación de inferencia y tiempos. | Cuaderno 06 |
| 07. Interfaz | Integración del prototipo LSC Vision AI en Colab y presentación de predicciones. | Cuaderno 07 y `src/` |
| 08. Generalización | Inspección de LSC70W, correspondencia de tres clases, remuestreo de 6 a 32 cuadros, extracción geométrica y visual, pruebas piloto y completas sin reentrenamiento de Transformer; vocabulario restringido, pesos exploratorios y pruebas de estabilidad. | Cuaderno 08 y `resultados/LSC70/` |
| Informe | Revisión de redacción y tiempos verbales, incorporación de diagramas y figuras, discusión de resultados y limitaciones; preservación del contenido previo. | `docs/` |
| Repositorio | Organización del código, documentación, resultados y checkpoints; configuración de exclusiones de archivos. | README y estructura del repositorio |

## 3. Verificación y alcance

La asistencia de IA se utilizó como apoyo para explicaciones, código, depuración, documentación y organización. Los resultados reportados proceden de ejecuciones de los cuadernos de Colab. Se distinguen los experimentos de selección por validación de los exploratorios y los distintos vocabularios de salida.

El registro textual anterior es parcial. Los mensajes históricos completos de las etapas iniciales y de otros integrantes no se recuperaron para esta actualización. No se presentan prompts reconstruidos como citas originales. No se incluyen credenciales, datos personales ni enlaces privados a conversaciones.
