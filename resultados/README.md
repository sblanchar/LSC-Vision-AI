# Resultados experimentales

Los resultados se organizan por conjunto de datos.

- `LSC50/`: métricas, gráficas, matrices de confusión y comprobaciones funcionales de los cuadernos originales.
- `LSC70/`: métricas y gráficas de la evaluación externa complementaria del cuaderno 08.
- `resumen_informe.csv`: resumen de resultados transcrito del informe, no exportación directa de Colab.

Las carpetas por dataset son archivos de consulta; los cuadernos conservan sus rutas originales de salida en Google Drive. Los archivos NPZ están excluidos por defecto del repositorio y pueden regenerarse mediante los cuadernos.

| Protocolo | Exactitud |
|---|---:|
| LSC50, geométrico sin adaptación | 42,00 % |
| LSC50, tres ejemplos por seña, selección por validación | 96,00 % |
| LSC50, ajuste profundo exploratorio | 98,00 % |
| LSC70, geométrico personalizado, 50 salidas | 44,76 % |
| LSC70, ensemble base uniforme, tres clases permitidas | 90,95 % |

La evaluación externa utiliza 210 secuencias de 70 participantes, correspondientes a HOLA, NOMBRE y YO. El escenario restringido no equivale a reconocer 50 señas. El ajuste posterior de pesos del ensemble utilizó etiquetas del piloto de LSC70 y se reporta como exploratorio. Los resultados de diferentes protocolos no se deben comparar como si pertenecieran a una misma prueba.

Consultar el [informe final](../docs/Entrega_final.pdf) para la discusión y las limitaciones.
