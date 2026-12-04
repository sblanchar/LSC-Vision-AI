# Registro de asistencia de inteligencia artificial — LSC Vision AI

La inteligencia artificial generativa se utilizó como herramienta de apoyo para la planificación técnica, implementación, depuración, interpretación de resultados y documentación del proyecto de reconocimiento de señas aisladas de la Lengua de Señas Colombiana (LSC). Este registro reúne las instrucciones de mayor relevancia para el desarrollo experimental, organizadas por etapas.

**Alcance del registro:** las instrucciones de la sección 1 son reformulaciones retrospectivas que sintetizan las tareas realizadas y sus restricciones técnicas; no son transcripciones literales de conversaciones. La sección 2 contiene solicitudes originales seleccionadas. El registro no es exhaustivo. Se excluyen las consultas de estudio y las instrucciones operativas que no aportan directamente a la metodología experimental.

## 1. Instrucciones técnicas representativas (síntesis retrospectivas)

### 1.1. Preparación del entorno y caracterización de LSC50

- Organizar el proyecto en Google Colab y Google Drive, separando los datos originales, las características procesadas, el código fuente, los checkpoints y los resultados. Preparar un procedimiento que permita continuar la ejecución sin repetir descargas ni perder el progreso.
- Inspeccionar la estructura del dataset LSC50, identificar las modalidades disponibles y seleccionar COLOR_BODY como fuente RGB común de las ramas geométrica y visual. Construir los metadatos con la clase, el participante y la repetición; verificar la distribución de las 1.000 muestras correspondientes a 50 señas, cinco participantes y cuatro repeticiones.

**Evidencia:** cuaderno 01.

### 1.2. Extracción geométrica mediante MediaPipe Holistic

- Implementar un muestreo temporal uniforme de 32 cuadros por video. Extraer los landmarks de ambas manos, pose corporal y rostro con MediaPipe Holistic, conservando las máscaras de detección para representar los puntos ausentes sin inventar coordenadas.
- Aplicar una normalización espacial basada en los hombros y construir una representación de 545 puntos retenidos con coordenadas tridimensionales y máscaras de validez. Verificar que cada secuencia produzca una matriz de dimensiones 32 × 2180, sin valores no finitos, y guardar las características en archivos NPZ comprimidos.
- Validar el procesamiento con un subconjunto antes de extenderlo a los 1.000 videos; generar visualizaciones de los landmarks y registrar errores, tiempos y calidad de detección.

**Evidencia:** cuaderno 02.

### 1.3. Extracción de representaciones visuales

- Incorporar C-RADIOv3-B como extractor visual preentrenado y congelado. Preparar las imágenes RGB con la resolución requerida y obtener un embedding resumen de 2.304 características por cuadro, sin actualizar los parámetros del extractor.
- Mantener los mismos índices temporales utilizados en la rama geométrica y comprobar que las representaciones visuales tengan dimensiones 32 × 2304. Implementar procesamiento por lotes, almacenamiento de resultados y recuperación del avance para gestionar las limitaciones computacionales de Colab.

**Evidencia:** cuaderno 03.

### 1.4. Arquitecturas Transformer y protocolo experimental

- Diseñar tres clasificadores temporales comparables: geométrico, visual y multimodal. Utilizar Transformer Encoder para modelar las relaciones entre cuadros, incorporando información posicional y una capa de clasificación con 50 salidas.
- Construir cinco particiones independientes por participante, con tres participantes para entrenamiento, uno para validación y otro para prueba. Evitar la presencia del mismo participante en más de un subconjunto de una partición y conservar los criterios de evaluación entre modalidades.
- Comparar versiones de las arquitecturas que reduzcan la complejidad y exploren la representación del movimiento. Evaluar proyecciones por regiones corporales, centrado temporal de embeddings, desplazamientos relativos y fusión residual; registrar el número de parámetros y las métricas de validación para justificar la selección de los modelos.

**Evidencia:** cuaderno 04 y scripts `src/modelos*.py`.

### 1.5. Evaluación, fusión y estrategias de mejora

- Evaluar los clasificadores seleccionados mediante exactitud, precisión, recall, F1 macro, Top-3 y matrices de confusión. Analizar el desempeño por participante y diferenciar los resultados de validación de los resultados de prueba.
- Implementar un ensemble mediante combinación de las probabilidades de los tres clasificadores y distinguir esta fusión tardía de la integración de características del modelo multimodal. Comparar su rendimiento con el de cada modalidad individual.
- Explorar aumento de datos temporal sincronizado, regularización, aprendizaje contrastivo supervisado y clasificación por similitud mediante prototipos y vecinos. Mantener un protocolo comparable y documentar también las estrategias que no superen al ensemble.
- Evaluar la adaptación supervisada con uno, dos y tres ejemplos etiquetados por seña del participante objetivo. Comparar ajuste del clasificador, ajuste del encoder y fine-tuning profundo; mantener separadas las muestras destinadas a adaptación y evaluación.
- Diferenciar la selección por validación de los resultados exploratorios obtenidos tras consultar la prueba. No comparar directamente métricas calculadas sobre conjuntos distintos de 500 y 250 muestras.

**Evidencia:** cuaderno 05, `checkpoints/` y `resultados/LSC50/`.

### 1.6. Inferencia y validación funcional

- Construir un procedimiento de inferencia que permita recuperar los checkpoints entrenados y realizar predicciones tanto desde características NPZ como desde videos AVI originales. Reutilizar el preprocesamiento y los extractores empleados durante el desarrollo, sin modificar los pesos en inferencia.
- Verificar la correspondencia entre las predicciones obtenidas por ambos modos de entrada y diferenciar el tiempo de extracción de características del tiempo de clasificación neuronal. Presentar las pruebas funcionales sin confundirlas con una evaluación independiente de generalización.

**Evidencia:** cuaderno 06 y `src/lsc_video_inferencia.py`.

### 1.7. Prototipo de reconocimiento LSC Vision AI

- Integrar los modelos personalizados y sus configuraciones de ensemble en una interfaz de demostración ejecutable en Google Colab. Permitir la selección del perfil y de la entrada, visualizar la seña predicha y las alternativas de mayor puntuación, y gestionar errores de carga.
- Organizar la interfaz para presentar de forma clara los resultados de inferencia y el estado del procesamiento, manteniendo separadas la lógica de reconocimiento y la presentación visual.

**Evidencia:** cuaderno 07 y scripts de interfaz en `src/`.

### 1.8. Evaluación externa complementaria con LSC70

- Diseñar un protocolo de transferencia de LSC50 a LSC70 que reutilice los modelos entrenados sin actualizar sus parámetros. Identificar categorías compartidas, verificar la correspondencia visual de las señas y establecer una prueba piloto antes de ampliar la evaluación.
- Adaptar las secuencias de seis imágenes originales a 32 instantes mediante remuestreo, sin interpretar los cuadros repetidos como nueva información temporal. Reutilizar los extractores geométrico y visual y comprobar las dimensiones, máscaras y sincronización de las características.
- Evaluar las 210 secuencias correspondientes a HOLA, NOMBRE y YO de 70 participantes. Comparar modelos base y personalizados mediante promedio de probabilidades, conservando las 50 categorías originales de salida y reportando por separado las 30 muestras piloto y las 180 adicionales.
- Analizar los errores dirigidos a categorías ajenas al vocabulario compartido. Realizar una evaluación complementaria restringida a tres categorías, manteniendo las 50 salidas originales del modelo y seleccionando únicamente entre los tres identificadores comunes. Reportar ambos escenarios por separado.
- Explorar ponderaciones del ensemble mediante 67 combinaciones, seleccionando pesos con las muestras piloto y evaluándolos sobre las adicionales. Identificar esta optimización como exploratoria, dado que el conjunto externo ya había sido examinado.
- Comprobar la paridad de los embeddings visuales entre CPU y GPU y la estabilidad de las predicciones frente a una nueva extracción geométrica. Conservar los archivos y resultados originales y documentar las limitaciones de reproducibilidad observadas.

**Evidencia:** cuaderno 08 y `resultados/LSC70/`.

### 1.9. Documentación científica y repositorio

- Integrar los resultados y las conclusiones con el documento académico de segunda entrega, conservando la introducción, el estado del arte y las referencias previas. Incorporar el flujo metodológico vertical, visualizaciones del mapeo real de MediaPipe y gráficas legibles.
- Documentar LSC70 como evaluación complementaria y distinguir los protocolos de reconocimiento personalizado, generalización entre participantes y generalización entre datasets. Mantener la trazabilidad de las métricas y evitar atribuciones causales que no hayan sido verificadas experimentalmente.
- Organizar el repositorio con los cuadernos, scripts, checkpoints, resultados, documentación y registro de asistencia de IA, excluyendo datos originales voluminosos y archivos sensibles.

**Evidencia:** `docs/`, documentación y estructura del repositorio.

## 2. Solicitudes originales seleccionadas

Los siguientes extractos conservan la redacción original de solicitudes relacionadas con decisiones metodológicas y documentales. No constituyen el historial completo.

### Extensión a un conjunto de datos externo

> Ya se presento el proyecto y nos fue bien, el profesor nos dijo que ahora intentaramos predecir con el modeloo que ya entrenamos señas de otro dataset (por ejemplo el LSC70) que opinas? seria complicado?, porque me imagino el lo que quiere ver es que tambien predeci con otro dataset

### Alcance de la evaluación externa en el informe

> Y sobre incluir LSC70, si me gustaria dejarlo como una evaluacion externa complementaria

### Requisitos de la documentación final

> Lo que se debia entregar para esta entrega final era el resumen, resultados y conclusiones. Y sobre las referencias tambien estaban bien. Ademas de esas 3 cosas que debo agregar te comente que necesito la arquitectura (diagrama de flujo) me gustaria que este fuera vertical y no horizontal, tambien pues agregar las correciones que nos hizo el profesor en la segunda entrega, y sumado a eso pues de cierta forma documentar o agregar la prueba que hicimos con el otro Dataset que el nos pidio, debe tener un buen hilo conductot y el correcto tiempo verbal

## 3. Verificación y trazabilidad

Las instrucciones reformuladas describen tareas documentadas en los cuadernos y artefactos del proyecto; no deben interpretarse como mensajes originales recuperados ni como prueba de que cada decisión fue formulada inicialmente de esa manera. Los valores experimentales reportados en el informe proceden de las ejecuciones de los cuadernos y los archivos de resultados. La documentación conserva la distinción entre selección por validación, evaluación exploratoria y vocabularios de salida diferentes. Se excluyen credenciales, datos personales y enlaces privados a conversaciones.
