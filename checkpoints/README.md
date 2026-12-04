# Checkpoints de los modelos

Esta carpeta conserva los pesos entrenados y las configuraciones de las distintas etapas de la investigación en LSC50. Se mantienen las rutas de los cuadernos originales.

| Directorio | Etapa experimental |
|---|---|
| `fold_1` | Arquitecturas iniciales |
| `v2` | Segunda versión de los clasificadores |
| `v3` | Tercera versión y modelos base seleccionados |
| `entrenamiento_mejorado` | Aumento de datos y regularización |
| `contrastivo` | Aprendizaje contrastivo supervisado |
| `adaptativo` | Adaptación supervisada |
| `optimizacion_adaptativa` | Selección del método y pesos de adaptación |
| `adaptacion_tres_ejemplos` | Adaptación con tres ejemplos por seña |
| `adaptacion_profunda` | Experimentos de ajuste profundo |
| `ensemble_profundo_final` | Perfiles personalizados del prototipo final (resultado exploratorio) |

## Modelos para evaluación externa

El cuaderno 08 utiliza los cinco folds geométricos V3, visuales V2 y multimodales V3, además de los cinco perfiles de `ensemble_profundo_final/` (tres modelos por perfil). La inferencia conserva los pesos de los Transformer. Las configuraciones originales del ensemble se guardan junto a los pesos personalizados.

Los cuadernos 04 y 05 documentan el entrenamiento y las estrategias experimentales. Para utilizar los pesos en Colab, conservar los subdirectorios al copiar `checkpoints/` a `/content/drive/MyDrive/RECONOCIMIENTO_LSC/`. Los resultados de 96 % por selección de validación y 98 % exploratorio no son equivalentes a la generalización sin adaptación.

Los archivos deben utilizarse de acuerdo con las condiciones de acceso y uso acordadas por el equipo.
