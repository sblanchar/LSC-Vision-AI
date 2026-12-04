# MEMORIA TÉCNICA Y REGISTRO DEL DESARROLLO EXPERIMENTAL

**LSC Vision AI | Reconocimiento de Lengua de Señas Colombiana mediante keypoints y representaciones visuales**

Universidad Nacional de Colombia, Sede de La Paz · Ingeniería Mecatrónica · Proyecto de Inteligencia Artificial

**Corte del respaldo: 2 de diciembre de 2026.** Documento interno de continuidad, no tercera entrega académica terminada. Elaborado a partir del código y las salidas guardadas en los seis cuadernos entregados, la metodología de la segunda entrega y el historial de decisiones de la conversación. No se volvieron a ejecutar entrenamientos ni se accedió a la cuenta de Drive: los resultados que se reportan son los registrados en las fuentes.

## 0. Leer primero: contexto para continuar en otro chat

El proyecto estudia el reconocimiento de 50 señas aisladas de LSC50. El objetivo original no es traducir conversaciones, detectar señas en directo, identificar personas ni reconocer cualquier vídeo externo. Se busca determinar experimentalmente qué aporta la representación geométrica de MediaPipe, qué aporta la representación visual de C-RADIOv3-B y si fusionarlas con un Transformer mejora el reconocimiento. La metodología contempla comparar las tres modalidades, separar participantes, calcular Accuracy, Precision, Recall y F1 macro, estudiar matrices de confusión y costo computacional. El Ensemble y la adaptación supervisada aparecieron después como extensiones para mejorar los resultados iniciales. No deben sustituir la comparación principal.

**Estado al cierre:** los seis cuadernos están desarrollados; extracción geométrica y visual de 1.000 vídeos completa; tres familias de Transformer probadas; cinco particiones por participante entrenadas; experimentos de aumento de datos, contrastivo y similitud realizados; 15 Transformer personalizados finales guardados. El sistema alcanza 98 % (245/250) en evaluación personalizada exploratoria, con tres ejemplos etiquetados por seña y un ajuste profundo posterior. El participante P0 obtuvo 50/50 mediante NPZ y 50/50 al procesar los AVI directamente. Los otros cuatro participantes tienen una comprobación funcional directa cada uno (GRACIAS), no una evaluación exhaustiva de sus AVI. La interfaz HTML5 LSC Vision AI se ejecuta dentro de Colab y se simplificó para trabajar con LSC50. Se instaló la versión Fullscreen; queda pendiente verificar el botón de pantalla completa / pestaña independiente en el portátil y preparar el cuaderno 07 de arranque. No volver a entrenar ni ampliar el alcance antes de la presentación.

**Qué debe entender el siguiente asistente:** el resultado del 98 % no significa que el sistema reconozca personas desconocidas con esa exactitud. Los modelos personalizados reciben ejemplos etiquetados de cada participante. La selección estricta basada en validación conservó el 96 %; la variante profunda de 98 % se adoptó como demostración después de observar resultados de prueba repetidamente. La repetición R3 no se usó para actualizar pesos del modelo personalizado correspondiente, pero dejó de ser una evaluación totalmente independiente para decisiones de desarrollo. Reportar esta limitación. No usar las repeticiones R0–R2 para afirmar generalización del modelo final, no combinar modelos de otros perfiles para evaluar R3 como si nunca la hubieran visto en entrenamiento y no inventar precisión para vídeos externos.

**Próximas prioridades:** (1) verificar la interfaz y hacer un cuaderno 07 autónomo de arranque, sin celdas de descarga, extracción masiva, entrenamiento o evaluación; (2) consolidar las tablas y gráficas ya guardadas; (3) actualizar metodología en pasado, redactar resultados, discusión y conclusiones; (4) preparar diapositivas y guion con la evolución completa, incluidas estrategias descartadas. El usuario quiere cerrar implementación a más tardar el miércoles 2 de diciembre y había indicado tercera entrega el viernes 4 de diciembre. La exposición se ha planteado con 10 minutos y cinco diapositivas; confirmar requisitos de la guía final antes de preparar el entregable. No hacer trabajo adicional por alcanzar un 100 % global.

### Fuentes y convención de numeración

| Identificador | Cuaderno recibido | Celdas de código |
|---|---|---:|
| C01 | `01_Preparacion_Entorno_LSC.ipynb` | 9 |
| C02 | `02_Preprocesamiento_y_MediaPipe (1).ipynb` | 18 |
| C03 | `03_Extraccion_Visual_CRADIOv3 (1).ipynb` | 17 |
| C04 | `04_Arquitectura_Transformer_LSC.ipynb` | 22 |
| C05 | `05_Evaluacion_Experimental_LSC.ipynb` | 46 |
| C06 | `06_Demostracion_Reconocimiento_LSC.ipynb` | 28 |

Total: 140 celdas de código. En este documento se usa Cxx:n para indicar el número físico de la celda (contando desde 1 en el archivo recibido), no el contador de ejecución de Colab. En C06, a partir de la celda histórica 21 hay un desplazamiento de una posición: la celda 20 propuesta en el chat no quedó incluida. Por eso la «celda 29» histórica corresponde a C06:28. En otros cuadernos la numeración se mantiene. Los archivos `.py` de Drive no están incrustados íntegramente en todos los notebooks: conservarlos por separado. Se inspeccionaron además las copias locales de `lsc_video_inferencia.py` y `LSC_Vision_AI_Colab_PantallaCompleta.py` generadas durante la conversación; no se puede verificar que los bytes actuales de Drive sean idénticos. Los números y rutas citados son los observados en el código/salidas o, cuando se especifica, en la conversación.

## 1. Arquitectura global y justificación

**Flujo:** LSC50 (AVI RGB) → muestreo uniforme de 32 cuadros → dos ramas sincronizadas → características geométricas G y visuales V → Transformer geométrico / Transformer visual / Transformer multimodal → softmax de 50 clases → combinación ponderada de probabilidades (Ensemble, etapa posterior) → clase de mayor puntuación y Top-3.

La rama geométrica intenta concentrarse en el movimiento y configuración corporal, reduciendo parte de la influencia del entorno. La rama visual conserva información derivada de píxeles, incluidas formas y contexto; los embeddings también pueden contener identidad, ropa o fondo, por lo cual no se presupone que mejoren generalización. El Transformer aprende relaciones entre los 32 instantes con autoatención y codificación posicional. El modelo multimodal fusiona características antes del encoder; el Ensemble fusiona decisiones después de tres clasificadores independientes. No confundirlos: no es una misma operación ni tres ramas de un único modelo entrenado conjuntamente.

**Formatos:** G = (32, 2180), V = (32, 2304), salida = 50 logits por muestra. Se guardaron 1.000 pares NPZ sincronizados para evitar volver a ejecutar extractores durante cada época y durante la demostración rápida. La extracción visual usa un modelo preentrenado congelado (98.254.848 parámetros), y solo se entrenan las arquitecturas temporales diseñadas para el proyecto. En Colab se usó una T4 para extraer visión; después, al no estar disponible GPU, se usó CPU (2 hilos disponibles, PyTorch limitado a 1). El portátil del usuario tiene Intel Celeron N4500, 8 GB RAM y gráfica integrada; la solución está pensada para Colab y Drive, no para entrenar todo localmente.

## 2. Cuaderno 01 — Preparación del entorno y caracterización de LSC50

**Objetivo y razón:** obtener una base de datos organizada, etiquetada y verificable antes de extraer características. Se escogió LSC50 por ser específico de la lengua colombiana, contener clases aisladas y permitir análisis por participante. No se necesitaba usar IMU, profundidad ni otros datasets para cumplir la pregunta de investigación. Usar solo COLOR_BODY mantiene una entrada RGB con manos, cuerpo y cara para ambas ramas.

### Mapa de celdas

| Celda | Qué se hace y por qué |
|---|---|
| 1 | `drive.mount`: conectar Drive para persistencia entre sesiones de Colab. |
| 2 | Definir ROOT y crear directorios de dataset, notebooks, código, checkpoints y resultados. |
| 3 | Consultar API Figshare artículo 27383016, identificar archivos y enlaces sin adivinar nombres. |
| 4 | Descargar VIDEOS.zip con subprocess, verificar tamaño/formato ZIP. Evita trabajar con una descarga incompleta. |
| 5 | Inspeccionar contenido y distribución del ZIP antes de extraer; cuatro grupos de 1.000 vídeos. |
| 6 | Extraer únicamente COLOR_BODY (1.000 AVI), evitando ocupar almacenamiento con modalidades no usadas. |
| 7 | Construir etiquetas, IDs y rutas relativas a partir del nombre del vídeo; guardar metadata.csv y classes.json. |
| 8 | Comprobar balance por clase y participante y producir tablas y gráficas. |
| 9 | Leer metadatos técnicos con OpenCV y verificar primer cuadro; integrar FPS, dimensiones, frames y duración a metadata.csv; graficar duración. |

### Datos comprobados

- Figshare artículo `27383016`: IMU.zip ID 50115549 (1,498 GB mostrados), LANDMARKS.zip ID 50117670 (2,580 GB), VIDEOS.zip ID 50118645 (5,818 en salida; la descarga se reporta como 5,818 GiB). La consulta y descarga ya se hicieron. No repetirlas para presentar.
- VIDEOS.zip contiene COLOR_BODY, COLOR_FACE, GRAY_DEPTH, GRAY_IR, con 1.000 vídeos cada uno. COLOR_BODY extraído: 2,437 GiB.
- 50 clases, 5 participantes (P0–P4), 4 repeticiones (R0–R3): 50 × 5 × 4 = 1.000 vídeos; 20 por clase, 200 por participante, 4 por clase y participante. Todos los vídeos se reportaron legibles (comprobación del primer cuadro y metadatos, no auditoría exhaustiva cuadro a cuadro).
- Resolución 1920 × 1080, 24 fps en los 1.000 vídeos. Frames media 67,328, DE 11,088, mínimo 40, máximo 135. Duración media 2,805 s, DE 0,462; mínimo 1,667 y máximo 5,625 s.
- ID `0000_0000_0003` = clase 0 GRACIAS, participante 0, repetición 3. La etiqueta procede de la tabla de clases; el modelo de reconocimiento no usa el nombre del archivo como entrada semántica. Mantener IDs como cadenas para no perder ceros.

**Salidas:** `dataset_original/VIDEOS.zip`, `dataset_original/COLOR_BODY/`, `dataset_procesado/metadata.csv`, `dataset_procesado/classes.json`, `resultados/metricas/distribucion_clases.csv`, `distribucion_participantes.csv`; gráficas `distribucion_clases.png`, `distribucion_participantes.png`, `duracion_videos.png` en resultados/graficas. El C02 depende de metadata.csv y los AVI.

## 3. Cuaderno 02 — Preprocesamiento y MediaPipe Holistic

**Objetivo y razón:** representar manos, pose y rostro mediante coordenadas normalizadas y máscaras, de modo que vídeos de duraciones distintas compartan tamaño fijo y se pueda entrenar sin cargar imágenes RGB completas. MediaPipe detecta 33 puntos de pose, pero el código retiene solo los primeros 25. Es una corrección importante frente a explicaciones previas: 21 + 21 + 25 + 478 = 545, no 553. Se trabaja con rostro porque puede aportar información no manual; el peso de cada región se ajustó posteriormente en el Transformer.

### Mapa de celdas

| Celda | Qué se hace y por qué |
|---|---|
| 1–2 | Instalar MediaPipe, conectar Drive, leer metadatos e importar OpenCV; fijar T=32. |
| 3 | Descargar/conservar `holistic_landmarker.task` (13,05 MiB). |
| 4 | `seleccionar_indices`, `leer_video_muestreado`: seleccionar índices uniformes y leer/redimensionar RGB. |
| 5 | Comprobar 32 cuadros de GRACIAS y visualizar el muestreo para revisar inicio, movimiento y fin. |
| 6–7 | Inicializar Holistic Landmarker y ensayar detección de un cuadro. |
| 8 | Superponer puntos al vídeo para inspección cualitativa. |
| 9 | Definir cantidades, regiones, índices de hombros y dimensión 2180. |
| 10 | `convertir_landmarks`, `extraer_keypoints_frame`: filtrar coordenadas no finitas, fuera de imagen o pose con visibilidad baja; conservar máscara de validez. |
| 11 | `normalizar_secuencia`: corregir aspecto, centrar hombros y normalizar escala; interpolar centros faltantes. |
| 12 | `procesar_video_geometrico`: unir los 32 cuadros, concatenar coordenadas y máscaras; comprobar formas y valores. |
| 13 | Graficar puntos normalizados en cuatro cuadros. |
| 14 | Piloto estratificado: dos vídeos de cada participante, comprobar calidad y estimar tiempo. |
| 15 | Guardar configuración, definir escritura atómica de NPZ y validación de archivos existentes. |
| 16 | Extraer los 1.000 vídeos con posibilidad de reanudar y registrar errores. |
| 17 | Validar todos los NPZ, estadísticas globales y por usuario, detección de manos y sincronización temporal. |
| 18 | Guardar gráficas de disponibilidad de puntos, distribución y comparación por participante. |

### Procedimiento exacto

1. Muestreo: índices redondeados de una secuencia uniforme desde 0 hasta N−1; se seleccionan 32 cuadros y se convierten BGR→RGB, con resolución 960 × 540. Ejemplo GRACIAS `0000_0000_0000`: [0,2,4,6,7,9,11,13,15,17,19,21,22,24,26,28,30,32,34,36,37,39,41,43,45,47,49,51,52,54,56,58]. Todos los originales tienen al menos 40 cuadros.
2. Regiones: mano izquierda 0:21, mano derecha 21:42, pose 42:67 y rostro 67:545. Pose usa visibilidad mínima 0,5 si está disponible. Coordenadas xyz por punto; los ausentes reciben cero y máscara 0, los válidos máscara 1. No confundir un punto faltante con una coordenada genuinamente cero.
3. Se multiplica X y Z por la relación ancho/alto. En cada cuadro se calcula el centro de hombros; la escala global del vídeo es la mediana de distancias válidas entre hombros. Se interpolan centros faltantes a partir de cuadros válidos. Se resta el centro de hombros de X/Y, divide por escala; Z se divide por escala pero se mantiene relativa a su región. No afirmar reconstrucción 3D métrica ni invariancia completa. Si no hay hombros válidos, se genera error.
4. Se apilan las coordenadas (32,545,3) y máscaras (32,545). Primero se aplanan XYZ a (32,1635) y después se concatenan las 545 máscaras, no se intercalan xyz/máscara originalmente. Resultado float32 (32,2180). Esta disposición debe respetarse en las arquitecturas y en inferencia.

### Resultados y archivos

Primera prueba: 545 puntos retenidos, 100 % de puntos válidos, 2,50 s para GRACIAS. Piloto: 10/10 procesados, 99,232 % de puntos válidos, 3,547 s/vídeo. Extracción completa: 1.000/1.000, 0 errores, 61,30 minutos de ejecución, 374,68 MiB. Validación: 1.000 válidos, 0 diferencias de índices; 99,647 % de puntos válidos en promedio, 3,632 s/vídeo (60,53 min acumulados de procesamiento). Las estadísticas de disponibilidad de región muestran mano izquierda 94,428 %, derecha 97,253 %, pose 100 %, rostro 99,962 % (son los indicadores definidos por el código, no exactitud de detección medida contra anotaciones). La menor detección de manos puede explicar parte de la dificultad, pero no demuestra causalidad.

Archivos `dataset_procesado/keypoints/{video_id}.npz`: `features`, `coordenadas` (normalizadas), `mascaras`, `indices`, `escala`, `class_id`, `participant_id`, `repetition_id`, `tiempo_s`, `version`. Configuración `dataset_procesado/config_geometrica.json` (versión 1, 32 cuadros, 960×540, shoulder_center_median_scale, zero_with_binary_mask). Modelo `modelos_preentrenados/holistic_landmarker.task`. Métricas `prueba_piloto_mediapipe.csv`, `errores_mediapipe.csv`, `estadisticas_geometricas.csv`, `keypoints_por_participante.csv`; figuras `muestreo_temporal.png`, `primera_deteccion_keypoints.png`, `keypoints_normalizados.png`, `deteccion_keypoints_regiones.png`, `deteccion_keypoints_participantes.png`, `distribucion_keypoints_validos.png`.

## 4. Cuaderno 03 — Extracción de características visuales C-RADIOv3

**Objetivo y razón:** obtener una representación complementaria a los puntos geométricos, usando un encoder visual preentrenado y congelado. Se extrae un descriptor por cuadro, no se entrena el modelo RADIO ni se clasifica una seña con RADIO directamente. La sincronización de índices con MediaPipe es imprescindible para la fusión temprana.

### Mapa de celdas

| Celda | Qué se hace y por qué |
|---|---|
| 1–2 | Diagnosticar Python, PyTorch, CUDA y GPU con nvidia-smi. Se disponía de T4. |
| 3 | Instalar timm, einops, transformers, huggingface_hub, safetensors, open_clip_torch. |
| 4 | Cargar metadata.csv, comprobar archivos geométricos y preparar carpetas visuales. |
| 5 | Cargar `c-radio_v3-b` desde Torch Hub (NVlabs/RADIO) con caché en Drive, congelar parámetros. |
| 6 | `leer_frames_sincronizados`: leer exactamente los índices guardados por C02. |
| 7 | Preparar RGB 512×288 y tensores de entrada; comprobar múltiplos de 16; lotes de 8 cuadros. |
| 8–9 | Probar un cuadro, inspeccionar summary y spatial features; graficar embedding. |
| 10–11 | `procesar_video_visual`: extraer summaries de 32 cuadros, comprobar dimensión y sincronía con G. |
| 12 | Piloto con 10 vídeos, dos por participante, comprobar dispersión y tiempo. |
| 13 | Registrar configuración visual y definir escritura/validación de NPZ, sin mezclar versiones. |
| 14 | Extracción masiva con reanudación y registro de errores. |
| 15 | Verificar todos los archivos, etiquetas, índices, valores finitos y variación temporal. |
| 16 | Guardar gráficas de tiempo, variación temporal y mapa de embeddings. |
| 17 | Construir `metadata_multimodal.csv`, comprobando ambos NPZ por vídeo; entrada para entrenamiento. |

### Parámetros y resultados

- Tesla T4, 14,56 GiB disponibles según salida; Python 3.13.16, PyTorch 2.14.1+cu130. 98.254.848 parámetros totales y cero entrenables. Patch 16; resolución preferida 512×512; usamos 512×288 (ancho×alto) para mantener proporción 16:9 y reducir costo. El primer cuadro tiene entrada (1,3,288,512), summary (1,2304), spatial features (1,576,768). Se guardó únicamente el summary float32, no los tokens espaciales.
- La prueba de GRACIAS produjo (32,2304) en 2,595 s, sincronía correcta. Piloto 10/10, 4,675 s/vídeo. Extracción completa: 1.000/1.000, 0 errores, 80,59 min; validación: 1.000 válidos y sincronizados. 262,46 MiB, promedio 4,7975 s/vídeo (79,96 min acumulados). Variación temporal media del embedding 0,1793; demuestra que las representaciones cambian durante el vídeo, no que clasifiquen correctamente.
- Cada NPZ visual contiene `features`, `indices`, IDs, `tiempo_s`, `version`. Configuración `dataset_procesado/config_visual.json`: frozen, summary, dimensión 2304, batch 8, sincronización indices_mediapipe. Caché `modelos_preentrenados/torch_hub` (repositorio y checkpoint descargado de aproximadamente 521 MB).

**Salida clave:** `dataset_procesado/metadata_multimodal.csv`, columnas `video_id,class_id,class_name,participant_id,repetition_id,video_path,geo_path,visual_path`. Los 1.000 pares de rutas se comprueban; C04, C05 y C06 usan esta tabla. Métricas: `prueba_piloto_visual.csv`, `errores_visual.csv`, `estadisticas_visuales.csv`. Figuras `primer_embedding_visual.png`, `tiempo_extraccion_visual.png`, `variacion_temporal_visual.png`, `mapa_embeddings_visual.png`.

## 5. Cuaderno 04 — Arquitectura Transformer LSC: V1, V2 y V3

**Objetivo y razón:** construir tres configuraciones comparables y buscar una capacidad adecuada para el dataset pequeño. Al ver los primeros resultados, reducir dimensionalidad y parámetros, enfatizar regiones de interés y agregar información explícita de movimiento. No se entrenó un gran modelo visual desde cero. La evaluación de V1/V2/V3 se hizo inicialmente en la validación del fold 1, no en los 1.000 vídeos de prueba.

### Protocolo y mapa de celdas

| Celda | Qué se hace y por qué |
|---|---|
| 1 | Preparar PyTorch, seed 42, CPU/GPU disponible, dimensiones y parámetros de entrenamiento. |
| 2 | Cargar NPZ en arrays X_geo, X_visual y etiquetas y crear dataset tensorial. |
| 3 | Construir cinco particiones por participante, sin mezclar participantes entre train/val/test en cada fold; guardar particiones.csv. |
| 4–5 | Escribir `src/modelos.py` con V1 y ensayar forward/contar parámetros. |
| 6–7 | Definir época de entrenamiento/validación y entrenamiento con early stopping, guardado de mejor F1. |
| 8 | Benchmark CPU: 3,64 s/época en prueba, 2 CPU disponibles, un hilo PyTorch. |
| 9–10 | Entrenar las tres modalidades V1 para fold 1 y graficar curvas de pérdida/accuracy/F1. |
| 11–12 | Escribir `src/modelos_v2.py`, comprobar forward y reducción de parámetros. |
| 13–14 | Definir entrenamiento V2 y ejecutarlo para las tres modalidades. |
| 15–16 | Comparar V1/V2, guardar tabla, gráficas y curvas. |
| 17–18 | Escribir `src/modelos_v3.py` con información de movimiento y fusión residual; comprobar dimensiones y parámetros. |
| 19–20 | Entrenar V3 geométrico y multimodal; reutilizar V2 visual (sin modificación de rama visual). |
| 21–22 | Comparar las tres versiones y graficar curvas finales. |

### Diseño de las tres versiones

| Característica | V1 | V2 | V3 |
|---|---|---|---|
| Dimensión interna d | 128 | 64 | 64 |
| Capas Encoder | 2 | 1 | 1 |
| Cabezas autoatención | 4 | 4 | 4 |
| Feedforward | 256 | 128 | 128 |
| Dropout | 0,1 | 0,25 | 0,25 |
| Geometría | Proyección global 2180→128 | Proyección independiente por región | Coordenadas, desplazamientos y referencia local |
| Visión | Proyección 2304→128 | Centrado temporal parcial, 2304→64 | Igual que V2 |
| Multimodal | Concatenar y proyectar | Concatenar y proyectar | Concatenar, proyectar y sumar residual visual |

V1: Linear + LayerNorm por modalidad, concatenación y proyección multimodal, posición aprendida (1,32,d), GELU, pre-normalización, TransformerEncoder, media temporal, Linear de d a 50. Los logits van a entropía cruzada, no aplicar softmax antes de la pérdida. V2 divide G en 545 puntos con cuatro valores (xyz y máscara), proyecta manos 84→20 cada una, pose 100→16, rostro 1912→8, suma 64. El rostro no domina por tener más puntos. Visión usa `v - 0.75 * mean_t(v)` para atenuar contenido estático. V3 toma referencia media de primeros cuatro cuadros válidos (alternativa: media de toda la secuencia si no hay detecciones al inicio). Manos: xyz absolutos normalizados, desplazamiento respecto a referencia, xyz local relativo a muñeca, máscara y máscara local (11 valores/punto). Pose: xyz, delta y máscara (7). Rostro: delta y máscara (4). Proyecciones regionales mantienen 20+20+16+8=64. Fusión V3: `x = v + 0.5 * fusion(concat(g,v))`. No se usó atención cruzada entre ramas; la autoatención temporal es posterior a la fusión.

**Entrenamiento común:** batch 16, máximo 100 épocas, AdamW lr 3×10⁻⁴, weight decay 0,01, CrossEntropyLoss, paciencia 15, seed 42, guardar mejor F1 macro de validación. Dropout en entrenamiento, `eval()` al validar. La retropropagación actualiza parámetros para reducir pérdida. Las condiciones son comparables, no idénticas en capacidad y preprocesamiento interno; por ello la comparación no aísla perfectamente el efecto puro de modalidad.

### Resultados de la validación del fold 1 (C04:21)

| Modalidad | V1 Accuracy / F1 (%) | V2 Accuracy / F1 (%) | V3 Accuracy / F1 (%) | Parámetros V1 / V2 / V3 |
|---|---|---|---|---|
| Geométrica | 16,5 / 12,95 | 28,0 / 22,26 | 32,5 / 24,31 | 555186 / 59346 / 66426 |
| Visual | 34,5 / 30,98 | 41,5 / 37,15 | 41,5 / 37,15 (reuso V2) | 571058 / 186546 / 186546 |
| Multimodal | 29,5 / 23,88 | 29,0 / 23,33 | 33,5 / 27,92 | 883634 / 215378 / 222458 |

Selección para C05: geométrico V3 (66.426), visual V2 (186.546), multimodal V3 (222.458). La visual fue mejor en la validación particular, mientras que la geometría se benefició de la representación temporal explícita y reducción de parámetros. No afirmar que V3 visual fue entrenado aparte. Tiempo de entrenamiento de seleccionados fold 1: G 102,7357 s, V 60,0596 s, M 85,5847 s; no incluye extracción. Se conservan versiones anteriores como evidencia, no son modelos finales de la interfaz.

**Archivos:** `src/modelos.py`, `src/modelos_v2.py`, `src/modelos_v3.py`; `dataset_procesado/particiones.csv`; `checkpoints/v2/fold_1/visual/mejor_modelo.pt`, `checkpoints/v3/fold_1/{geometrico,multimodal}/mejor_modelo.pt`, más checkpoints V1 y versiones no seleccionadas. Historiales, resúmenes JSON y CSV; `resumen_validacion_fold1.csv`, `resumen_validacion_v2_fold1.csv`, `resumen_validacion_v3_fold1.csv`, `comparacion_v1_v2_fold1.csv`, `comparacion_v1_v2_v3_fold1.csv`, curvas y comparaciones PNG en resultados. C05 amplía de fold 1 a los cinco folds y recupera entrenamientos existentes compatibles.

## 6. Cuaderno 05 — Evaluación experimental, estrategias y aprendizaje adaptativo

Es el cuaderno central de investigación. Tiene 46 celdas y documenta por qué no bastaba entrenar un Transformer y cómo se llegó al 98 %. El análisis se divide en fases; no mezclar validación inicial, prueba sin adaptación y evaluación personalizada.

### 6.1. Evaluación base sin adaptación (celdas 1–10)

| Celda | Función y motivo |
|---|---|
| 1 | Recuperar clases V2/V3, semilla, CPU, métricas y carpetas; `crear_modelo(modo)` fija versión seleccionada. |
| 2 | Cargar X_geo (1000,32,2180), X_visual (1000,32,2304), y (1000,), 50 clases. |
| 3 | Leer particiones y verificar protocolo, generar protocolo_final.json. |
| 4 | `calcular_metricas`, `ejecutar_epoca`, `obtener_rutas`: unificar pérdida, entrenamiento y métricas. |
| 5 | `recuperar_entrenamiento` y `entrenar_modelo_final`: reutilizar checkpoint compatible o entrenar desde cero. |
| 6 | Completar 15 combinaciones (5 folds × 3 modelos), registrar mejor época/F1 de validación; 16,37 min de esta ejecución. |
| 7 | `evaluar_modelo_final`: evaluar participante de prueba no usado para train/val del fold, medir top3 y tiempos, guardar predicciones. |
| 8 | Resumir promedio, desviación, mínimos/máximos y rendimiento por participante. |
| 9 | Construir matrices de confusión absolutas y normalizadas por clase para cada modalidad. |
| 10 | F1 por clase, confusiones frecuentes y comparación de categorías. |

Particiones: cada fold usa 600 vídeos de tres participantes en entrenamiento, 200 de otro en validación y 200 de otro en prueba. El participante de prueba rota. No usar split aleatorio por vídeo de una misma persona como si fuera generalización.

| Fold | Entrenamiento | Validación | Prueba |
|---|---|---|---|
| 1 | P2,P3,P4 | P1 | P0 |
| 2 | P0,P3,P4 | P2 | P1 |
| 3 | P0,P1,P4 | P3 | P2 |
| 4 | P0,P1,P2 | P4 | P3 |
| 5 | P1,P2,P3 | P0 | P4 |

Resultados sin adaptación, promedio de los cinco folds (1.000 predicciones fuera de entrenamiento por modelo):

| Modelo | Accuracy | Precision macro | Recall macro | F1 macro | Top-3 | DE Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Geométrico V3 | 42,0 % | 39,90 % | 42,0 % | 36,88 % | 63,4 % | 15,89 pp |
| Visual V2 | 37,6 % | 36,34 % | 37,6 % | 32,04 % | 61,0 % | 7,80 pp |
| Multimodal V3 | 37,3 % | 36,32 % | 37,3 % | 32,27 % | 60,5 % | 8,59 pp |

| Participante de prueba | G | V | M |
|---|---:|---:|---:|
| P0 | 27,0 % | 41,5 % | 30,5 % |
| P1 | 25,5 % | 38,5 % | 37,5 % |
| P2 | 47,0 % | 38,5 % | 51,0 % |
| P3 | 47,0 % | 45,0 % | 38,0 % |
| P4 | 63,5 % | 24,5 % | 29,5 % |

**Hallazgo central:** bajo este protocolo la fusión temprana no supera al modelo geométrico en promedio; en P2 sí resulta superior. Diferencias por participante importantes. El dataset pequeño, variación individual y capacidad del modelo son posibles factores, no causalidad comprobada. Esta comparación responde al objetivo original y debe ocupar un lugar central en la tercera entrega. Métricas: Accuracy = proporción de aciertos; Precision, Recall y F1 se promedian sobre las 50 clases con zero_division=0; Top-3 mide si la etiqueta real está entre las tres clases mejor puntuadas. Dado el balance, recall macro coincide con accuracy. Los promedios macro reportados son medias de métricas por fold/participante y no necesariamente el F1 de todas las predicciones agrupadas.

### 6.2. Ensemble, aumento de datos y regularización (celdas 11–16)

| Celda | Función y motivo |
|---|---|
| 11 | `obtener_probabilidades`, `evaluar_probabilidades`: combinar softmax de las tres redes con pesos iguales sobre validación fold 1. |
| 12 | `aumentar_datos`: variar temporalmente G y V con mismos índices, añadir ruido pequeño sin destruir máscaras. |
| 13 | Comprobar tamaños, perturbaciones y máscaras binarias. |
| 14 | `entrenar_mejorado`: augmentation más label smoothing 0,1, AdamW decay 0,02 y clip de gradiente 1. |
| 15 | Entrenar los tres modelos mejorados solo en fold 1. |
| 16 | Comparar métricas individuales y Ensemble contra originales, conservar resultados. |

El Ensemble inicial es una media de probabilidades de tres clasificadores. Validación fold 1: G 32,5 %, V 41,5 %, M 33,5 %, Ensemble 45 % (F1 40,01 %, Top3 61 %). Para intentar mejorar generalización se usó probabilidad 0,75 de perturbación por muestra; remuestreo temporal sincronizado con gamma=exp(U[-0,25,0,25]), ruido geométrico std 0,01 y ruido visual std 0,02, respetando máscaras. El aumento se aplica al entrenamiento, no a validación. Se introdujeron también suavizado de etiquetas y regularización, por tanto no es un experimento aislado de augmentation puro.

| Modelo | Accuracy original | Accuracy mejorada | F1 original | F1 mejorada |
|---|---:|---:|---:|---:|
| G | 32,5 | 30,5 | 24,31 | 23,07 |
| V | 41,5 | 41,0 | 37,15 | 36,93 |
| M | 33,5 | 34,5 | 27,92 | 28,03 |
| Ensemble | 45,0 | 44,0 | 40,01 | 38,80 |

No se conservó como arquitectura definitiva: disminuyó el rendimiento global del Ensemble aunque M mejoró un punto. No significa que todo aumento de datos sea inútil; solo que esta configuración no mejoró el criterio en el fold examinado.

### 6.3. Aprendizaje contrastivo supervisado (celdas 17–24)

| Celda | Función y motivo |
|---|---|
| 17 | `generar_lotes_contrastivos`: 10 clases × 3 participantes por lote, 30 vídeos/lote, 20 lotes/época. Misma seña de distintos usuarios como positivos. |
| 18 | `perdida_contrastiva`, `forward_con_embedding`: obtener vector antes del clasificador y calcular SupCon supervisado. |
| 19 | Probar logits (30,50), embeddings (30,64), pérdidas finitas y gradientes. |
| 20–21 | Definir entrenador y entrenar G/V/M con pérdida combinada en fold 1. |
| 22–23 | Comparar con originales y augmentation, graficar curvas. |
| 24 | Diagnosticar complementariedad de predicciones originales: contar cuántas redes aciertan cada vídeo. |

Pérdida L = CrossEntropy + 0,3 × SupCon, temperatura 0,1. Se buscaba acercar embeddings de la misma categoría incluso cuando cambia el usuario y separar otras categorías. Resultados de validación fold 1: G 29,5 % (F1 23,09); V 41,5 % (35,15); M 29,5 % (24,41); Ensemble 37,5 % (32,74). Top3 Ensemble 62,5 %. No se conservó porque el accuracy y F1 del Ensemble disminuyeron. El análisis de complementariedad detectó que en 200 muestras acertaban 0 modelos en 81, 1 modelo en 55, 2 modelos en 32 y 3 modelos en 32. En 59,5 % acertaba al menos uno; el Ensemble alcanzaba 45 %. Ese 59,5 % es una cota diagnóstica con conocimiento de la respuesta, no un clasificador operativo.

### 6.4. Prototipos y vecinos por similitud (celdas 25–27)

C25 construye descriptores directamente a partir de G/V preextraídos, no de los embeddings de salida de los Transformer. Usa media y bloques temporales (8 grupos de 4 cuadros), coordenadas locales de manos, movimiento facial y normalización L2. Dimensiones G 14415, V 20736, M 35151. C26 calcula un prototipo por clase a partir del promedio normalizado del train; clasifica por similitud coseno. También calcula por clase la media de las 3 similitudes mayores con ejemplos de entrenamiento (variante de vecinos, no votación KNN global convencional). C27 compara contra Transformer y conserva las gráficas. Razón: comprobar si una estrategia directa de similitud podía ser competitiva con pocos datos.

| Modelo | Prototipos Accuracy / F1 (%) | Vecinos Accuracy / F1 (%) |
|---|---|---|
| G | 17,5 / 12,39 | 19,5 / 12,89 |
| V | 33,5 / 29,90 | 30,0 / 25,97 |
| M | 23,5 / 17,77 | 22,0 / 16,23 |

En ninguno se supera al Ensemble original de 45 % en validación fold 1. Se descartó para la demostración, se conserva en el informe. Esta secuencia de pruebas motivó cambiar el enfoque hacia adaptación personalizada en lugar de aumentar más la complejidad o forzar una mejora universal con cinco participantes.

### 6.5. Adaptación supervisada del clasificador (celdas 28–32)

| Celda | Función y motivo |
|---|---|
| 28 | `cargar_modelo_base`, `extraer_representaciones`, `adaptar_clasificador`, `predecir_adaptado`: cargar red congelada y ajustar solo copia de cabeza. |
| 29 | Comparar cero, uno y dos ejemplos etiquetados por seña sobre las mismas R2–R3 del participante de prueba, cinco folds. |
| 30 | Resumir accuracy, F1, Top3 por modelo y ejemplos; graficar. |
| 31 | Graficar pérdida/recompensa en adaptación de P0. |
| 32 | Guardar tres modelos adaptados de P0 para primera demostración (88 % Ensemble). |

Con un hook previo al clasificador se recupera la representación de dimensión 64 de cada vídeo. Se congela todo lo demás y se copia la cabeza lineal. AdamW lr 0,003, decay 0,01, 30 pasos, entropía cruzada con etiquetas. Con 0 ejemplos se usa la cabeza original; con 1, R0 (50 vídeos); con 2, R0 y R1 (100 vídeos). Prueba fija R2+R3 = 100 vídeos por participante, 500 total. Las repeticiones de adaptación y evaluación no se solapan. La recompensa se registró como +1 si acierta y −1 si falla, media `2*accuracy−1`. La función optimizada es entropía cruzada, no la recompensa: esto es aprendizaje supervisado / transferencia, NO aprendizaje por refuerzo ni aprendizaje durante la presentación.

| Modelo | Accuracy 0 / 1 / 2 ejemplos (%) | F1 0 / 1 / 2 (%) | Top3 0 / 1 / 2 (%) |
|---|---|---|---|
| G | 41,8 / 65,2 / 77,0 | 35,64 / 62,25 / 74,75 | 65,2 / 85,2 / 89,6 |
| V | 37,8 / 58,6 / 78,0 | 30,79 / 53,99 / 74,58 | 61,0 / 81,8 / 91,2 |
| M | 35,2 / 57,6 / 76,4 | 28,46 / 52,05 / 72,21 | 60,6 / 84,4 / 94,0 |
| Ensemble | 55,0 / 75,2 / 89,8 | 48,83 / 70,60 / 88,16 | 74,8 / 91,6 / 98,4 |

La mejora indica el valor de ejemplos del usuario conocido. El 55 % de partida es Ensemble sin adaptación sobre R2–R3 (500), distinto al 45 % de validación fold 1 y distinto a las pruebas individuales sobre 1.000 vídeos. En P0, G 78 %, V 69 %, M 71 %, Ensemble 88 % tras 2 ejemplos; guardados en `checkpoints/adaptativo/participante_0/{modo}_adaptado.pt`.

### 6.6. Fine-Tuning adaptativo y Ensemble ponderado (celdas 33–37)

| Celda | Función y motivo |
|---|---|
| 33 | `fine_tuning_adaptativo`: después de ajustar cabeza, descongelar encoder temporal y clasificador; conservar proyecciones/otras capas congeladas. |
| 34 | Definir siete ternas de pesos, separar R0–R1 de R2–R3, `calibrar_modelos`, `obtener_probs_modelos`, `combinar_probabilidades`. |
| 35 | Seleccionar método y pesos con participante de validación, aplicar al de prueba, evaluar tres configuraciones y guardar checkpoints/configuración. |
| 36 | Resumen global, tablas por participante y gráficas. |
| 37 | Graficar pérdida, exactitud y recompensa del ajuste. |

20 pasos de ajuste, lr encoder 1e-4 y cabeza 3e-4, AdamW decay 0,01, mini-lotes de 16, acumular gradientes de la pérdida sumada dividida por el total de ejemplos antes de cada paso de optimizador, clip 1. `eval()` desactiva dropout pero no el cálculo de gradiente. Se copian modelos y se congelan al finalizar. Se probaron pesos iguales, (0,50;0,25;0,25) y permutaciones, (0,40;0,40;0,20) y permutaciones, siempre G/V/M y suma 1. Se selecciona por (accuracy, F1) usando R2–R3 del participante de validación tras adaptarlo con R0–R1, no directamente por accuracy de prueba. El participante de validación ya se había usado para early stopping de modelos base; no es un conjunto independiente adicional.

| Configuración (500 vídeos R2–R3) | Accuracy | F1 macro | Top3 |
|---|---:|---:|---:|
| Solo cabeza, pesos iguales | 89,8 % | 88,16 % | 98,4 % |
| Fine-Tuning, pesos iguales | 92,8 % | 91,67 % | 98,6 % |
| Método y pesos seleccionados | 93,0 % | 91,91 % | 98,6 % |

P0 92 %, P1 88 %, P2 92 %, P3 95 %, P4 98 % en Ensemble optimizado. Guardados en `checkpoints/optimizacion_adaptativa/participante_{p}/{modo}_final.pt` y `configuracion.json`. El método elegido fue fine_tuning para P0, P1, P2 y P4; clasificador para P3. Este experimento muestra una mejora moderada de la combinación ponderada frente a pesos iguales, y una mejora mayor del ajuste del encoder respecto a solo cabeza.

### 6.7. Adaptación con tres ejemplos (celdas 38–41)

C38 verifica variables necesarias. C39 carga los checkpoints de dos ejemplos y adapta desde los modelos base con R0–R2 (150 vídeos/participante, tres por clase) manteniendo el método y pesos seleccionados previamente. Compara las dos estrategias sobre exactamente la misma R3, 50 vídeos por participante, 250 total. C40 resume accuracy, F1, Top3 y cambios por usuario; C41 identifica errores y recuperaciones. Esto se hizo porque aún quedaban errores frecuentes, incluidos TRISTE y ¿CÓMO? en P0, y había una repetición adicional disponible para calibración. No se puede evaluar R2 como reservada después de incorporarla a calibración.

| Estrategia, mismos 250 vídeos R3 | Accuracy | F1 macro | Top3 |
|---|---:|---:|---:|
| Dos ejemplos y Ensemble optimizado | 92,8 % (232/250) | 90,87 % | 98,4 % |
| Tres ejemplos | 96,0 % (240/250) | 94,93 % | 99,6 % |

Ocho recuperaciones, cero nuevos errores. P0 92→96, P1 88→96, P2 90→94, P3 96→96, P4 98→98. Diez errores restantes, nueve de ellos con respuesta verdadera en Top3. Se guardó `checkpoints/adaptacion_tres_ejemplos/participante_{p}/`. La comparación sobre R3 sí mantiene mismas muestras, pero forma parte de un proceso exploratorio que ya había consultado esas predicciones.

### 6.8. Fine-Tuning profundo, selección y guardado final (celdas 42–46)

C42 implementa `fine_tuning_profundo`: copiar el modelo de tres ejemplos, descongelar todos los parámetros entrenables de la arquitectura Transformer (proyecciones, posición, encoder, fusión cuando existe, cabeza). RADIO y MediaPipe siguen congelados y las entradas son NPZ. 20 pasos adicionales, lr cuerpo 5e-5 y cabeza 3e-4, AdamW decay 0,01, acumulación sobre 150 muestras, mini-lote 16, clip 1, dropout apagado. C43 prueba base vs profundo en validación y elige profundo solo si supera (accuracy,F1). En las cinco validaciones hubo empate, por lo que seleccionó base en las cinco. También evalúa ambas opciones sobre R3 de prueba. C44 genera tablas y gráfica comparativa. C45 diagnostica errores: el sistema seleccionado estricto no cambió, conserva 10 errores; el profundo corrige 5 de esos errores. C46 reproduce la variante profunda, comprueba que cada predicción coincide con C43 (`Predicciones reproducidas: True` en cinco perfiles), congela los 15 modelos y los guarda separadamente para la demostración.

| Variante (250 vídeos R3) | Accuracy | F1 macro promedio | Top3 |
|---|---:|---:|---:|
| Tres ejemplos (base) | 96,0 % | 94,93 % | 99,6 % |
| Selección estricta por validación | 96,0 % | 94,93 % | 99,6 % |
| Variante profunda exploratoria | 98,0 % | 97,60 % | 100,0 % |

El Fine-Tuning profundo recupera TRISTE y ¿CÓMO? de P0, MÁS O MENOS de P1, ¿CUÁNDO? y ¿DÓNDE? de P2. No empeora el conteo por participante. C06:25 confirma las cinco predicciones erróneas definitivas:

| Participante | ID | Real | Predicción |
|---|---|---|---|
| P1 | 0044_0001_0003 | ¿CÓMO? | ¿CÓMO ESTÁS? |
| P2 | 0009_0002_0003 | POCO | MUCHO |
| P3 | 0014_0003_0003 | NIÑO | NIÑA |
| P3 | 0015_0003_0003 | NIÑA | NIÑO |
| P4 | 0009_0004_0003 | POCO | ABUELO |

| Participante | Peso G / V / M | Aciertos / 50 | Accuracy | F1 macro |
|---|---|---:|---:|---:|
| P0 | 0,4 / 0,4 / 0,2 | 50 | 100 % | 100 % |
| P1 | 0,4 / 0,2 / 0,4 | 49 | 98 % | 97,33 % |
| P2 | 1/3 / 1/3 / 1/3 | 49 | 98 % | 97,33 % |
| P3 | 0,2 / 0,4 / 0,4 | 48 | 96 % | 96 % |
| P4 | 0,4 / 0,2 / 0,4 | 49 | 98 % | 97,33 % |
| Media | — | 245 / 250 | 98 % | 97,60 % |

Top3 100 % en los cinco perfiles (la clase correcta siempre aparece en las tres primeras). Precision macro: los valores redondeados de C05:46 son 1,00/0,97/0,97/0,96/0,97 (media aproximada 97,4 %); consultar el CSV antes de reportar precisión exacta. F1 macro promedio sí se confirmó en 97,60 %. **No presentar 98 % como seleccionado a ciegas**: C43 seleccionó 96 % en todos los folds y luego se prefirió variante profunda por resultados exploratorios. Una prueba independiente adicional exigiría nuevos datos reservados antes de decidir y no forma parte del cierre actual. El 100 % de P0 no demuestra 100 % para otras repeticiones/personas.

### 6.9. Rutas de resultados de C05 que deben rescatarse para el informe

Raíz de métricas `resultados/metricas/evaluacion_final/` y de gráficas `resultados/graficas/evaluacion_final/`; los historiales de base también están en `resultados/metricas/`. Consultar `src` y código de cada celda para la ruta exacta. Archivos relevantes:

- Evaluación original: `protocolo_final.json`, `validacion_todos_folds.csv`, `resultados_prueba.csv`, `predicciones_prueba.csv`, `resumen_general.csv`, `accuracy_por_participante.csv`, `matriz_confusion_{modo}.csv`, `matriz_confusion_normalizada_{modo}.csv`, `metricas_por_clase.csv`, `confusiones_frecuentes.csv`. Figuras `comparacion_modelos_final.png`, `accuracy_por_participante.png`, `matriz_confusion_{modo}.png`, `comparacion_f1_por_clase.png`.
- Experimentos no conservados: `ensemble_validacion.csv`, `entrenamiento_mejorado_fold1.csv`, `comparacion_entrenamiento_mejorado.csv`, `entrenamiento_contrastivo_fold1.csv`, `comparacion_contrastiva_{metrica}.csv`, `reconocimiento_prototipos_fold1.csv`, `comparacion_transformer_prototipos.csv`; gráficas homónimas y curvas contrastivas. Checkpoints `entrenamiento_mejorado/`, `entrenamiento_contrastivo/` quedan como evidencia.
- Adaptación: `evaluacion_aprendizaje_adaptativo.csv`, `historial_aprendizaje_adaptativo.csv`, `resumen_aprendizaje_adaptativo.csv`, `optimizacion_adaptativa_final.csv`, `seleccion_ensemble_validacion.csv`, `historial_fine_tuning.csv`, `resumen_optimizacion_final.csv`; figuras `comparacion_aprendizaje_adaptativo.png`, `recompensas_y_penalizaciones.png`, `optimizacion_final_lsc.png`, `optimizacion_por_participante.png`, `aprendizaje_final_fine_tuning.png`.
- Tres ejemplos y profundo: `adaptacion_tres_ejemplos.csv`, `predicciones_tres_ejemplos.csv`, `resumen_dos_tres_ejemplos.csv`, `errores_adaptacion_tres_ejemplos.csv`, `resultados_fine_tuning_profundo.csv`, `predicciones_fine_tuning_profundo.csv`, `historial_fine_tuning_profundo.csv`, `resultados_ensemble_profundo_final.csv`; figuras `comparacion_dos_tres_ejemplos.png`, `comparacion_fine_tuning_profundo.png`.
- **Checkpoint definitivo para interfaz:** `checkpoints/ensemble_profundo_final/participante_{0..4}/` con `geometrico_final.pt`, `visual_final.pt`, `multimodal_final.pt`, `configuracion.json`. Cada checkpoint conserva `model_state_dict`, modo, versión, fold, participante, método `fine_tuning_profundo`, ejemplos_por_sena=3, pesos_ensemble, videos_adaptacion, videos_evaluacion. Config registra R0–R2/R3 y pasos profundos. Los 15 archivos son redes separadas (3 por usuario), no un modelo único universal.

## 7. Cuaderno 06 — Demostración y aplicación HTML5 LSC Vision AI

**Objetivo y razón:** pasar de métricas sobre arrays almacenados a un prototipo que recibe vídeos LSC50, ejecuta extractores y clasifica sin volver a entrenar. Se probaron primero interfaces ipywidgets; luego se implementó HTML5/CSS/JS con Python. Se conservan modos rápido NPZ y completo AVI, porque el costo visual es alto en CPU. La versión final se centra en LSC50, no requiere vídeo externo. El selector de perfil indica qué conjunto de parámetros usar; no realiza reconocimiento de identidad ni infiere automáticamente el participante.

### Mapa exacto de celdas de la versión recibida

| Física C06 | Número usado en el chat | Qué se hace y por qué |
|---:|---:|---|
| 1 | 1 | Drive, imports de modelos V2/V3, CPU, metadata_multimodal.csv y NOMBRES_CLASES. |
| 2 | 2 | Cargar modelos base fold 1 sin adaptación (histórico). |
| 3 | 3 | `reconocer_sena` con modelos base y resultados por modalidad. |
| 4 | 4 | `mostrar_predicciones`, barras de clasificación. |
| 5–6 | 5–6 | Probar un vídeo de P0 y visualizar cuadros originales. |
| 7 | 7 | Primera interfaz ipywidgets de selección de seña. |
| 8–9 | 8–9 | Cargar modelos adaptados de dos ejemplos de P0 y comparar Ensemble. |
| 10 | 10 | Cargar Ensemble optimizado antiguo (93 % promedio); no ejecutar para demostración final. |
| 11 | 11 | `reconocer_final`: función de inferencia definitiva, reutilizada con pesos nuevos. |
| 12–13 | 12–13 | Evaluar R2/R3 de P0 con el modelo anterior (92/100) y primera interfaz final. |
| 14 | 14 | Instalar dependencias MediaPipe y RADIO. |
| 15 | 15 | Importar `src/lsc_video_inferencia.py`, subirlo solo si no existe. |
| 16 | 16 | `lsc.inicializar_extractores(ROOT)` y comprobar que los modelos están congelados. |
| 17 | 17 | Comprobar paridad de preprocesamiento AVI vs NPZ de GRACIAS R2. |
| 18 | 18 | Ensayo de subir un AVI desde PC y extraer características en ese momento. |
| 19 | 19 | Prueba directa inicial de 6 vídeos, cuatro aciertos; motiva volver a C05. |
| 20 | 21 | Cargar Ensemble profundo final P0 (ruta ensemble_profundo_final). |
| 21 | 22 | Evaluar las 50 señas R3 de P0 con NPZ; verificar IDs de adaptación/prueba. |
| 22 | 23 | Probar TRISTE, ¿CÓMO?, GRACIAS y HOLA directamente desde AVI. |
| 23 | 24 | Evaluar los 50 AVI de P0; reanudar con CSV; LIMITE_NUEVOS=None en archivo final. |
| 24 | 25 | `cargar_participante`: cambiar dinámicamente entre los cinco Ensemble sin entrenamiento. |
| 25 | 26 | Reproducir las 250 predicciones NPZ, listar errores, restaurar P0. |
| 26 | 27 | Un AVI de GRACIAS por P1–P4, restaurar P0. |
| 27 | 28 | Guardar el archivo Fullscreen subido en `src/LSC_Vision_AI_Colab.py`. |
| 28 | 29 | Ejecutar script HTML5 desde Drive mediante `exec(compile(...), globals())`. |

### Integración y paridad de extracción

`lsc_video_inferencia.py` reproduce el preprocesamiento de los cuadernos 2 y 3: mismos índices, dimensiones y orden de características. Inicializa MediaPipe y C-RADIOv3 una vez por sesión. En C06:16 aparecen advertencias de versiones (OpenCV y Torch CPU vs GPU) respecto a la extracción original; la paridad debe comprobarse, no ocultarse. C06:17 registra GRACIAS R2: índices iguales, MAE geométrica 0,005006, máscaras coinciden 99,638761 %, MAE visual 8×10⁻⁶, coseno visual medio 1,0 redondeado, predicción GRACIAS en ambos casos, puntuaciones 52,283253 % y 53,788601 %, tiempo 70,47 s. No afirmar identidad exacta de features.

`reconocer_final(features_geo,features_visual)` verifica forma y valores finitos, construye tensores float32 con batch=1, recorre `ORDEN_FINAL` dentro de `torch.inference_mode()`, aplica softmax y suma ponderada `P_final = w_G P_G + w_V P_V + w_M P_M`. Devuelve diccionario `class_id`, `sena`, `puntuacion` en 0–100, `top3` (lista de sena/puntuacion) y `tiempo_ms`. `lsc.reconocer_archivo(ruta_video,reconocer_final)` devuelve `(resultado, frames)` y añade tiempos de geometría, visión, total y calidad de puntos. La puntuación softmax no es una probabilidad calibrada de acierto en el mundo real. En inferencia los parámetros están congelados; las etiquetas se consultan únicamente después de predecir, para comparar y medir.

### Resultados de validación funcional

Primera versión (modelo de 2 ejemplos, no usar para evaluación final): C06:12 P0 92/100 NPZ; C06:19 4/6 AVI, TRISTE y ¿CÓMO? fallaron; media 66,94 s, visual alrededor de 63 s. Motivó retomar C05 y mejorar la adaptación. Tras Fine-Tuning profundo: C06:21 50/50 NPZ R3, duración del bucle aproximadamente 31 s incluyendo lecturas de Drive. La inferencia de las redes en caliente suele ser de pocos ms; primera llamada 141 ms por inicialización. C06:22 cuatro vídeos directos acertados:

| Seña | Puntuación AVI | Tiempo total | Inferencia |
|---|---:|---:|---:|
| TRISTE | 47,833 % | 56,644 s | 7,419 ms |
| ¿CÓMO? | 41,184 % | 55,272 s | 7,193 ms |
| GRACIAS | 78,411 % | 52,138 s | 5,085 ms |
| HOLA | 72,216 % | 52,534 s | 8,225 ms |

C06:23: 50/50 AVI de P0, cero errores, 52,51 s de media por vídeo en CPU. Las 46 nuevas muestras se procesaron priorizando menor puntuación NPZ, con guardado incremental y reutilización de cuatro pruebas ya hechas. TÍO (27,916 %) y ABUELO (30,305 %) tuvieron puntuaciones bajas pero correctas; COMER 95,291 %. C06:25: 245/250, 98 % personalizado reproducido en el cuaderno de demostración. C06:26: GRACIAS de P1 95,395 % / 53,089 s; P2 75,215 % / 51,534 s; P3 71,903 % / 51,444 s; P4 78,467 % / 51,509 s. Se dispone de 54 comprobaciones directas correctas de 54 seleccionadas (50 P0 + 1 de cada otro), no una métrica generalizable de cinco personas. No duplicar las cuatro de C06:22 en el conteo.

### Interfaz HTML5 e incidencias

Primera interfaz HTML5 con JS↔Python callbacks: selección de perfil, modo NPZ/AVI/externo, reproductor, predicción principal, Top3, tiempos, arquitectura, indicadores, historial y CSV. Después se decidió eliminar las tarjetas superiores de métricas, evolución experimental, historial y vídeo externo para respetar alcance y dedicar pantalla a la demostración. Se corrigió color oscuro de títulos, se compactó el reproductor y se ajustó altura al portátil (captura 1359×767); luego se preparó Fullscreen con alternativa de pestaña independiente porque el iframe de Colab puede bloquear Fullscreen API. El archivo de pantalla completa fue subido y guardado con éxito según la última salida de C06:27; C06:28 tiene salida HTML, pero no confirma que el botón funcione en el portátil. No afirmar que se verificó en vivo. Los intentos externos de la versión inicial produjeron puntuaciones bajas y etiquetas no verificadas; fueron pruebas funcionales, no métricas de investigación. La copia local del código Fullscreen se limita a LSC50, filtra R3 y exige 50 clases por perfil. `instalar_interfaz_lsc(ctx)` requiere ROOT, df, cargar_participante, reconocer_final y lsc; registra callbacks de Colab. La alternativa de presentación usa un servidor HTTP local en 127.0.0.1 con ruta aleatoria y `google.colab.kernel.proxyPort`. No se ha comprobado en el navegador real del usuario; no publicar puertos de forma abierta.

Errores y soluciones históricas: `NameError: reconocer_final` → ejecutar definición C06:11; `NameError: lsc` → dependencias e importación C06:14–16; `NameError: ROOT` → montar Drive y reconstruir ROOT; `AssertionError nombre in uploaded` por archivo duplicado `(1).py` → recuperar el nombre real del único archivo en uploaded y guardar en ruta estable. Los `NameError` indican pérdida de variables del entorno de Colab, no pérdida de pesos en Drive. La celda de guardado actual depende de `uploaded` de una subida previa, así que NO es adecuada para un arranque limpio. No ejecutar nuevamente todas las evaluaciones ni la carga de modelos antiguos.

**Archivos C06:** en `resultados/` (no dentro de evaluación_final) `prueba_demostracion_final.csv` (histórica), `prueba_reconocimiento_directo.csv` (histórica), `prueba_ensemble_profundo_final.csv`, `reconocimiento_directo_profundo.csv`, `reconocimiento_directo_50_senas_p0.csv`, `evaluacion_final_cinco_participantes.csv`, `reconocimiento_directo_otros_participantes.csv`. `src/lsc_video_inferencia.py` y `src/LSC_Vision_AI_Colab.py` son imprescindibles para la interfaz y deben respaldarse aparte. El fichero fuente Fullscreen fue cargado como `LSC_Vision_AI_Colab_PantallaCompleta (1).py` y guardado con nombre estable en Drive. Las versiones anteriores son respaldo opcional, no usarlas accidentalmente.

## 8. Continuidad: cuaderno 07 para sustentación (pendiente de crear y probar)

La idea es no repetir manualmente las celdas dispersas ni entrenamientos. El cuaderno 07 debe funcionar desde un runtime nuevo con «Ejecutar todo», salvo posible autorización de Drive. No se ha creado todavía en este respaldo. La mejor ruta es copiar únicamente las celdas necesarias del archivo recibido C06, no seguir a ciegas la numeración histórica del chat. Las clases V2 y V3 están importadas desde Drive en C06:1; las celdas 2–4 son de modelos antiguos y no hacen falta.

| Orden nuevo | Celda física de C06 / búsqueda | Motivo |
|---:|---|---|
| 1 | C06:14 `%pip install -q mediapipe timm einops ...` | Instalar dependencias faltantes (siempre antes de imports). |
| 2 | C06:1 `from modelos_v2 import TransformerLSC_V2` | Montar Drive, ROOT, imports, DEVICE, df y NOMBRES_CLASES. |
| 3 | C06:24 `def cargar_participante(participante):` | Definir cargador definitivo. Llamar `cargar_participante(0)`; reemplaza C06:20 de forma equivalente. |
| 4 | C06:11 `def reconocer_final(` | Definir inferencia con los globals del perfil. |
| 5 | C06:15 `spec.loader.exec_module(lsc)` | Importar módulo existente; preferible fallar con mensaje claro si falta, sin files.upload. |
| 6 | C06:16 `lsc.inicializar_extractores(ROOT)` | Inicializar extractores; verificar 3 modelos congelados. |
| 7 | C06:28 `ruta_interfaz.read_text` | Ejecutar HTML5 de ruta estable, con callbacks activos. |

Puede conservarse C06:20 antes de C06:11 si se prefiere reproducir el arranque probado, pero es redundante si `cargar_participante(0)` funciona. **No copiar C06:27** (subida de interfaz ya realizada), ni C06:2/10 que cargan modelos históricos, ni pruebas 21–23 y 25–26. Verificar antes de presentar los archivos de Drive y un reconocimiento NPZ de P0 y AVI de P0; comprobar botón Fullscreen o enlace de presentación sin cerrar Colab. No garantizar arranque instantáneo: inicializar Drive y RADIO lleva tiempo. Mantener una sesión abierta y una grabación de respaldo; GPU opcional solo si se comprueba compatibilidad, CPU ya validada. En modo rápido la interfaz usa NPZ; no afirmar que extrae visión de nuevo. En modo completo el CPU tarda aproximadamente 52,5 s/vídeo. Prever tiempo de demostración.

Ejemplo de importación limpia (no ejecutado aquí, adaptar al notebook 07 y verificar):

```python
import importlib.util
import sys
ruta_modulo = ROOT / 'src' / 'lsc_video_inferencia.py'
assert ruta_modulo.is_file(), f'Falta {ruta_modulo}'
spec = importlib.util.spec_from_file_location('lsc_video_inferencia', str(ruta_modulo))
lsc = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = lsc
spec.loader.exec_module(lsc)
```

### Estructura de archivos que conviene conservar (incluye históricos)

```text
/content/drive/MyDrive/RECONOCIMIENTO_LSC/
  dataset_original/COLOR_BODY/                  # 1000 AVI
  dataset_procesado/
    metadata.csv
    metadata_multimodal.csv
    classes.json
    particiones.csv
    config_geometrica.json
    config_visual.json
    keypoints/                                 # 1000 NPZ G
    visual_embeddings/                         # 1000 NPZ V
  modelos_preentrenados/
    holistic_landmarker.task
    torch_hub/                                 # caché RADIO
  src/
    modelos.py                                 # V1 histórico
    modelos_v2.py
    modelos_v3.py
    lsc_video_inferencia.py
    LSC_Vision_AI_Colab.py                      # última versión
  checkpoints/
    v2/ y v3/                                  # modelos base, evidencia
    adaptativo/ y optimizacion_adaptativa/      # históricos
    adaptacion_tres_ejemplos/ y adaptacion_profunda/
    ensemble_profundo_final/
      participante_0/ ... participante_4/
        geometrico_final.pt
        visual_final.pt
        multimodal_final.pt
        configuracion.json
  resultados/                                  # CSV y gráficas
  notebooks/ y docs/
```

Para el arranque del cuaderno 07 se requieren principalmente metadata_multimodal.csv, AVI/NPZ, configuraciones de extracción, modelos preentrenados, módulos V2/V3 y los dos scripts de inferencia/interfaz, además de los checkpoints ensemble_profundo_final. Los históricos de entrenamiento, ZIP original y gráficas son evidencia, no dependencias directas de la interfaz. El respaldo textual no reemplaza pesos ni datos. No basta con compartir el notebook 07 a otra cuenta: requerirá acceso a archivos de Drive y dependencias. No compartir permisos públicos innecesarios ni abrir un servidor sin protección para la demostración. Si se pierde acceso a Drive se debe recuperar la carpeta, no volver a entrenar automáticamente.

## 9. Cómo presentar la evolución experimental con rigor

| Estrategia | Conjunto | Accuracy | F1 macro | Top3 |
|---|---|---:|---:|---:|
| Ensemble sin adaptación | 500 R2–R3 | 55,0 % | 48,83 % | 74,8 % |
| 1 ejemplo por clase | 500 R2–R3 | 75,2 % | 70,60 % | 91,6 % |
| 2 ejemplos por clase | 500 R2–R3 | 89,8 % | 88,16 % | 98,4 % |
| Fine-Tuning adaptativo | 500 R2–R3 | 92,8 % | 91,67 % | 98,6 % |
| Ensemble optimizado | 500 R2–R3 | 93,0 % | 91,91 % | 98,6 % |
| Dos ejemplos, mismo R3 | 250 R3 | 92,8 % | 90,87 % | 98,4 % |
| Tres ejemplos | 250 R3 | 96,0 % | 94,93 % | 99,6 % |
| Selección estricta | 250 R3 | 96,0 % | 94,93 % | 99,6 % |
| Fine-Tuning profundo exploratorio | 250 R3 | 98,0 % | 97,60 % | 100,0 % |

La historia del 55→98 % muestra etapas sucesivas con diferente protocolo, no una comparación causal controlada entre todos los puntos. Mostrar además la comparación con las mismas 250 muestras R3 (92,8→96→98), indicando selección exploratoria. En 500 muestras el Ensemble optimizado obtuvo 465 aciertos; en 250 R3, 245. Los resultados individuales base sin adaptación de G/V/M sobre 1.000 muestras deben mostrarse en una tabla separada. No afirmar que la fusión temprana por sí sola causó el aumento del 55 al 98 %. El principal incremento procede de la adaptación etiquetada al usuario; ajustar el encoder y combinar decisiones añade mejoras en el protocolo personalizado.

### Estructura para documento final

Conservar título, introducción, estado del arte y las 25 referencias de la segunda entrega (verificar requisitos de referencias y no inventar bibliografía). Cambiar metodología de futuro a pasado y explicar implementación real: selección LSC50, muestreo, 545 puntos retenidos y 2180 dimensiones, RADIO congelado, V1/V2/V3, particiones, métricas, estrategia de entrenamiento, extensión con Ensemble, adaptación y Fine-Tuning, implementación de inferencia. Incluir resultados de extracción, comparación de arquitectura, evaluación base, experimentos descartados, historia adaptativa, matrices, rendimiento por participante y costo. Discusión: por qué no se confirmó ventaja promedio de fusión temprana, complementariedad, límites de muestra y variación individual, efecto de adaptación y uso reiterado de test. Conclusiones: sistema funcional en LSC50, mejora personalizada exploratoria, no universal; sugerir pruebas independientes futuras sin comprometer nuevos desarrollos. La segunda entrega no exige interfaz, vídeo externo, LSC70, LSC-54, tiempo real ni conversaciones continuas. La interfaz es prototipo demostrativo complementario.

### Sustentación orientativa (10 min / 5 diapositivas, confirmar guía)

1. Problema, objetivo y LSC50 (1 min). 50×5×4, seña aislada, pregunta comparativa.
2. Metodología y arquitectura (2 min). 32 cuadros, MediaPipe y C-RADIOv3, proyecciones, Transformer, fusión temprana frente a Ensemble.
3. Resultados iniciales (2 min). V1/V2/V3 y cinco folds: 42/37,6/37,3 %; explicar que una hipótesis puede no confirmarse; experimentos de augmentation, SupCon y similitud sin mejora de Ensemble.
4. Optimización (3 min). Adaptación de cabeza 55→75,2→89,8; ajuste encoder y pesos 93; tres ejemplos y profundo 98. Mostrar denominadores y 96 de selección estricta; explicar que es aprendizaje supervisado, no refuerzo.
5. Demostración y conclusiones (2 min). Selección aleatoria de R3 de P0 en modo NPZ; un AVI completo si el tiempo y entorno lo permiten (puede iniciar antes de describir resultados, o utilizar grabación claramente identificada). P0 50/50 AVI, 54 comprobaciones directas seleccionadas; límites, no entrenamiento durante inferencia.

### Preguntas probables del profesor y respuesta técnica breve

- ¿Por qué usar 32 cuadros? Tamaño fijo que conserva recorrido temporal y reduce recursos, mismo índice para ambas ramas; no garantiza capturar cada movimiento fino.
- ¿Por qué 2180? 545 retenidos × 3 coordenadas + 545 máscaras. MediaPipe entrega 33 pose pero retenemos 25.
- ¿Por qué RADIO? Encoder visual preentrenado, extrae summary de 2304 por cuadro; se usa congelado por costo y escasez de datos.
- ¿Qué hace Transformer? Autoatención sobre 32 instantes, posiciones aprendidas, media temporal y clasificador 50 clases. No es un LLM ni un traductor generativo.
- ¿Por qué V2/V3? Reducir parámetros y dar relevancia regional/temporal con pocos datos; comparación de validación y no prueba universal de superioridad.
- ¿Qué hace retropropagación? Calcula gradientes de entropía cruzada respecto a parámetros; AdamW actualiza pesos. La recompensa ±1 es solo registro.
- ¿Qué diferencia adaptación y Fine-Tuning? Primero ajustar cabeza con encoder congelado; luego encoder+cabeza; finalmente toda la arquitectura temporal, con tasas menores para el cuerpo. No se ajusta RADIO.
- ¿Qué diferencia fusión temprana y Ensemble? La primera concatena representaciones antes del encoder; la segunda promedia probabilidades de tres clasificadores después de softmax.
- ¿Por qué 98 % si antes 42 %? Diferentes condiciones: base sin ejemplos del nuevo participante vs adaptación con 150 ejemplos de ese participante. No es comparación directa de arquitectura universal.
- ¿Es válido 100 %? Sí como observación de 50 vídeos reservados R3 de P0, no como garantía de acierto universal. Los resultados de prueba se consultaron durante desarrollo y el 98 % se eligió exploratoriamente.
- ¿Por qué tarda 52 segundos? La extracción visual en CPU domina; inferencia temporal de pocos ms. NPZ permite demostrar clasificación rápidamente sin repetir extracción, y AVI verifica todo el flujo.
- ¿Se puede reconocer un vídeo mío? No fue requisito; sin calibración no se conoce rendimiento, y no se garantiza. La última interfaz se limita a LSC50.

## 10. Registro de limitaciones, decisiones y próximos pasos

1. Datos: cinco participantes, 50 clases, 20 muestras/clase; no representan toda LSC. No reconocer frases ni clases fuera de vocabulario. La adaptación usa 150 muestras etiquetadas por usuario, coste de calibración que debe explicitarse.
2. Generalización: separar participantes para base; después personalizar con repeticiones disjuntas. Los pesos de otros perfiles pudieron haber sido entrenados con R3 de otro usuario; combinar perfiles para mejorar artificialmente métricas invalidaría la prueba. No usar nombre de seña como entrada de inferencia.
3. Selección: V1/V2/V3 elegidos en fold 1; pruebas fallidas solo en fold 1. Validación reutilizada para early stopping y pesos. R3 revisada repetidamente; 98 % exploratorio, 96 % estricto según criterio registrado. No seleccionar más sobre R3 ni afirmar validación totalmente independiente.
4. Costo: extracción geométrica ≈61 min, visual ≈81 min con GPU; procesamiento directo CPU ≈52,5 s/vídeo en la versión final. La puntuación no está calibrada. Evitar llamarlo sistema en tiempo real.
5. Trazabilidad: preservar originales, CSV, configuración, scripts y pesos. Las salidas de los notebooks evidencian ejecuciones previas, no garantizan que el entorno actual de Drive esté intacto. No reescribir resultados históricos. Se deben comprobar versiones de dependencias y arranque limpio.
6. Estado final: revisar Fullscreen real, crear y validar cuaderno 07, cerrar interfaz. Preparar documento final y guion usando métricas verificadas. No ampliar investigación ni volver a entrenar para perseguir cinco errores. Conservar este respaldo para nuevo chat junto a los seis notebooks, documento segunda entrega y scripts.

**Mensaje sugerido para iniciar otro chat:** «Estoy desarrollando el proyecto de IA LSC Vision AI de reconocimiento de señas aisladas de LSC50. Adjunto esta memoria técnica y, si hace falta, los notebooks. Léela como contexto de continuidad: no volver a entrenar, no ampliar alcance, mantener 98 % como resultado personalizado exploratorio, preservar comparación original y continuar con el cuaderno 07 / documento final según mi siguiente instrucción. La numeración física de C06 está indicada en la memoria».
