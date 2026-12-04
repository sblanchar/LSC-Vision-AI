# LSC Vision AI

Reconocimiento automático de señas aisladas de la Lengua de Señas Colombiana mediante keypoints, representaciones visuales y Transformers.

Proyecto académico — Ingeniería Mecatrónica, Universidad Nacional de Colombia, Sede La Paz.

## Objetivo y arquitectura

Comparar representaciones geométricas (MediaPipe Holistic), visuales (C-RADIOv3-B congelado) y multimodales. Cada vídeo se representa con 32 cuadros sincronizados: G (32 × 2180) y V (32 × 2304). Tres clasificadores Transformer Encoder generan puntuaciones para 50 clases; un ensemble combina las probabilidades. El prototipo trabaja con señas aisladas, no con traducción continua ni reconocimiento en tiempo real.

![Flujo metodológico](docs/Arquitectura_vertical.png)

## Estructura

| Cuaderno | Función |
|---|---|
| 01 | Preparación del entorno y LSC50 |
| 02 | Preprocesamiento y extracción geométrica |
| 03 | Extracción visual C-RADIOv3-B |
| 04 | Arquitecturas y entrenamiento |
| 05 | Evaluación experimental y personalización |
| 06 | Demostración de reconocimiento |
| 07 | Interfaz de presentación LSC Vision AI |
| 08 | Evaluación externa complementaria LSC70 |

`src/` contiene las arquitecturas, inferencia y la interfaz. `docs/` contiene el informe final y memoria técnica de LSC50. `resultados/LSC50/` y `resultados/LSC70/` organizan los resultados experimentales por dataset. `resultados/resumen_informe.csv` contiene un resumen transcrito del informe. `checkpoints/` contiene los pesos y configuraciones de los experimentos. `prompts/` documenta la asistencia técnica de IA mediante síntesis retrospectivas de las tareas realizadas; no constituye un historial completo de prompts literales.

## Datos

- LSC50: [registro Figshare 27383016](https://figshare.com/articles/dataset/27383016), DOI del artículo 10.1038/s41597-024-04172-5. Se utilizó COLOR_BODY: 1000 vídeos, 50 clases, cinco participantes, cuatro repeticiones.
- LSC70: [Mendeley Data v2](https://data.mendeley.com/datasets/9ssyn8tff5/2), DOI 10.17632/9ssyn8tff5.2. Se utilizaron 210 secuencias de LSC70W (HOLA, NOMBRE, YO), 70 participantes y seis imágenes por secuencia remuestreadas a 32 posiciones.

Los datos originales, características individuales y modelos preentrenados de terceros no se redistribuyen aquí. Consultar sus condiciones de uso y descarga en las fuentes originales.

## Ejecución en Google Colab

1. Crear una carpeta `RECONOCIMIENTO_LSC` en Google Drive (MyDrive) y copiar allí `src/`. Los cuadernos originales utilizan `/content/drive/MyDrive/RECONOCIMIENTO_LSC` como raíz.
2. Abrir los cuadernos 01 a 05, en orden. Ejecutar las instalaciones y las etapas de extracción y entrenamiento que contienen. Una GPU es recomendable para C-RADIOv3-B.
3. Conservar los metadatos, NPZ, configuraciones y checkpoints que generan los cuadernos. Los checkpoints compartidos se encuentran en `checkpoints/`; para utilizarlos, copiar esa carpeta conservando sus subdirectorios a la raíz de trabajo en Drive. Los datasets, características procesadas y extractores preentrenados deben obtenerse o regenerarse mediante los cuadernos originales. Las dependencias de Colab cambian; `requirements.txt` enumera dependencias principales, no un entorno bloqueado y probado.
4. Con los modelos y datos disponibles, ejecutar el cuaderno 06 y después 07 para la demostración. El cuaderno 07 verifica los archivos requeridos antes de iniciar.
5. Para reproducir la extensión externa, abrir el cuaderno 08 de `notebooks/` y ejecutarlo después de preparar los datos, extractores y checkpoints requeridos de LSC50. No se actualizan los parámetros del Transformer en la evaluación externa; el ajuste exploratorio de pesos del ensemble sí utiliza etiquetas del piloto.

Consultar `docs/Entrega_final.pdf` para el protocolo, las métricas y limitaciones. Los cuadernos 01–07 del paquete inicial se distribuyeron sin salidas de ejecución. El cuaderno 08 se incorporó posteriormente desde Colab. Los resultados archivados en `resultados/LSC50/` y `resultados/LSC70/` se conservan como evidencias; los cuadernos mantienen sus rutas originales de trabajo y regeneran sus propios resultados. No se ha probado una ejecución integral desde un entorno limpio.

## Resultados principales

| Evaluación | Exactitud |
|---|---:|
| LSC50, geométrico sin adaptación (5 particiones) | 42,00 % |
| LSC50, adaptación supervisada (selección por validación) | 96,00 % |
| LSC50, ajuste profundo exploratorio | 98,00 % |
| LSC70, geométrico personalizado, 50 salidas | 44,76 % |
| LSC70, ensemble base, vocabulario restringido a tres clases | 90,95 % |

Los protocolos son diferentes: el 98 % se seleccionó después de examinar la prueba y el 90,95 % supone conocer las tres categorías posibles. La evaluación externa no demuestra generalización a las 50 clases en cualquier condición.

## Documentación de experimentos

- [Checkpoints y configuraciones](checkpoints/README.md)
- [Resultados experimentales](resultados/README.md)
- [Registro de asistencia de IA](prompts/README.md)

## Autoría y uso

Proyecto académico de sus autores. No se ha asignado una licencia de redistribución al código; antes de hacerlo, los integrantes deben acordarla y respetar las licencias de los recursos de terceros. Para consultar el informe y los ejemplos, mantener el acceso restringido al equipo y al docente cuando corresponda.
