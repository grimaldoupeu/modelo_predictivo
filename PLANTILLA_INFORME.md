# INFORME DE MODELO PREDICTIVO: TIEMPO DE VIAJE EN RUTAS URBANAS

---

## 📋 PORTADA

**UNIVERSIDAD PERUANA UNIÓN**  
Facultad de [Tu Facultad]  
Programa de [Tu Programa]

---

**ANÁLISIS MULTIVARIADO Y MODELAMIENTO PREDICTIVO**  
**Predicción del Tiempo de Viaje en Rutas Urbanas Utilizando Redes Neuronales Artificiales**

**Autor(es):** [Tu Nombre]  
**Curso:** Análisis Multivariado  
**Fecha:** [Fecha de Presentación]  
**Ciclo:** VII

---

## 📑 ÍNDICE

1. [Resumen Ejecutivo](#resumen-ejecutivo)
2. [Introducción](#introducción)
3. [Justificación y Objetivos](#justificación-y-objetivos)
4. [Marco Teórico](#marco-teórico)
5. [Metodología](#metodología)
6. [Datos Utilizados](#datos-utilizados)
7. [Análisis Exploratorio](#análisis-exploratorio)
8. [Preprocesamiento de Datos](#preprocesamiento-de-datos)
9. [Modelo Predictivo](#modelo-predictivo)
10. [Resultados](#resultados)
11. [Interpretación de Resultados](#interpretación-de-resultados)
12. [Conclusiones](#conclusiones)
13. [Recomendaciones](#recomendaciones)
14. [Referencias](#referencias)
15. [Anexos](#anexos)

---

## 1. RESUMEN EJECUTIVO {#resumen-ejecutivo}

### Objetivo del Proyecto
Desarrollar un modelo de Red Neuronal Artificial (RNA) que prediga el tiempo de viaje en rutas urbanas basándose en variables multivariadas relacionadas con las condiciones de tráfico, clima e incidentes viales.

### Hallazgos Principales

**Rendimiento del Modelo:**
- **R² (Coeficiente de Determinación):** [Insertar valor R² del modelo]%
- **MAE (Error Absoluto Medio):** [Insertar valor MAE] minutos
- **RMSE (Raíz del Error Cuadrático Medio):** [Insertar valor RMSE] minutos
- **Confianza Promedio:** [Insertar valor confianza]%

**Variables Más Influyentes:**
1. [Variable más importante]
2. [Variable segunda más importante]
3. [Variable tercera más importante]

### Conclusión
El modelo desarrollado [presenta buen/aceptable/necesita mejora] desempeño en la predicción del tiempo de viaje, explicando el [Insertar R²]% de la variabilidad en los datos. Este modelo [puede/no puede] utilizarse para predicciones confiables en escenarios similares.

---

## 2. INTRODUCCIÓN {#introducción}

### Contexto
El transporte urbano es un aspecto crítico de las ciudades modernas. La predicción precisa del tiempo de viaje es fundamental para:

- Optimizar rutas de transporte público
- Mejorar la experiencia del usuario
- Reducir congestión vehicular
- Planificar mejor el uso del tiempo

### Problema
La predicción del tiempo de viaje es compleja debido a múltiples factores interconectados:
- Hora del día
- Día de la semana
- Condiciones climáticas
- Incidentes viales (accidentes, congestionamientos)
- Volumen de tráfico

### Solución Propuesta
Utilizar técnicas de aprendizaje automático, específicamente Redes Neuronales Artificiales, para construir un modelo predictivo multivariado que considere estos factores simultáneamente.

---

## 3. JUSTIFICACIÓN Y OBJETIVOS {#justificación-y-objetivos}

### Justificación
[Explicar por qué es importante este estudio para tu contexto académico]

### Objetivo General
Desarrollar un modelo predictivo multivariado utilizando Redes Neuronales Artificiales que estime con precisión el tiempo de viaje en rutas urbanas.

### Objetivos Específicos
1. Realizar análisis exploratorio multivariado de los datos de tráfico
2. Identificar las variables más importantes que afectan el tiempo de viaje
3. Construir y entrenar una Red Neuronal Artificial
4. Evaluar el desempeño del modelo
5. Generar predicciones para nuevos escenarios
6. Documentar hallazgos y recomendaciones

---

## 4. MARCO TEÓRICO {#marco-teórico}

### 4.1 Análisis Multivariado

El análisis multivariado es un conjunto de técnicas estadísticas que permite estudiar simultáneamente múltiples variables. En este proyecto se utilizaron:

**Técnicas Aplicadas:**
- **Matriz de Correlaciones:** Identifica relaciones lineales entre variables
- **Distancia de Mahalanobis:** Detecta observaciones anómalas (outliers)
- **Estandarización Z-score:** Normaliza variables a escala común

### 4.2 Redes Neuronales Artificiales

Las Redes Neuronales Artificiales (RNA) son modelos computacionales inspirados en el funcionamiento del cerebro humano.

**Características del Modelo Utilizado:**
- **Tipo:** Red Feedforward Multicapa
- **Función de Activación:** ReLU (capas ocultas), Lineal (salida)
- **Regularización:** Dropout (30% en primera capa, 20% en otras)
- **Optimizador:** Adam
- **Función de Pérdida:** Error Cuadrático Medio (MSE)

**Arquitectura del Modelo:**
```
Entrada (6 características)
    ↓
Capa Densa 128 neuronas + Dropout(0.3)
    ↓
Capa Densa 64 neuronas + Dropout(0.2)
    ↓
Capa Densa 32 neuronas + Dropout(0.2)
    ↓
Capa Densa 16 neuronas
    ↓
Capa Salida (1 neurona - predicción)
```

### 4.3 Evaluación de Modelos de Regresión

**Métricas Utilizadas:**

1. **R² (Coeficiente de Determinación)**
   - Rango: 0 a 1
   - Interpretación: Proporción de varianza explicada
   - Fórmula: R² = 1 - (SS_res / SS_tot)

2. **MAE (Error Absoluto Medio)**
   - Unidad: Minutos
   - Interpretación: Error promedio en valor absoluto
   - Fórmula: MAE = (1/n) × Σ|y_i - ŷ_i|

3. **RMSE (Raíz del Error Cuadrático Medio)**
   - Unidad: Minutos
   - Interpretación: Penaliza errores grandes más que pequeños
   - Fórmula: RMSE = √[(1/n) × Σ(y_i - ŷ_i)²]

---

## 5. METODOLOGÍA {#metodología}

### 5.1 Enfoque General
Se utilizó un enfoque cuantitativo, aplicando técnicas de estadística multivariada y aprendizaje automático.

### 5.2 Fases del Proyecto

**Fase 1: Recopilación y Exploración de Datos**
- Carga de dataset
- Exploración descriptiva
- Identificación de variables

**Fase 2: Análisis Multivariado**
- Análisis de correlaciones
- Detección de outliers
- Análisis de distribuciones

**Fase 3: Preprocesamiento**
- Limpieza de datos
- Estandarización
- División en conjuntos train/test

**Fase 4: Modelamiento**
- Construcción de RNA
- Entrenamiento del modelo
- Validación con Early Stopping

**Fase 5: Evaluación y Predicción**
- Cálculo de métricas
- Generación de predicciones
- Análisis de residuos

---

## 6. DATOS UTILIZADOS {#datos-utilizados}

### 6.1 Fuente de Datos
[Descripción de dónde provinieron los datos]

### 6.2 Características del Dataset

**Tamaño del Dataset:**
- Número de observaciones: [Insertar número de filas]
- Número de características: [Insertar número de columnas]
- Período de recopilación: [Insertar período]

**Variables Incluidas:**

| Variable | Tipo | Rango | Descripción |
|----------|------|-------|-------------|
| hora_dia | Numérica | 0-23 | Hora del día en formato 24h |
| dia_semana | Numérica | 1-7 | Día de la semana (1=Lunes, 7=Domingo) |
| velocidad_promedio | Numérica | [Min-Max] | Velocidad promedio en km/h |
| flujo_vehicular | Numérica | [Min-Max] | Número de vehículos por hora |
| clima | Categórica | 0-1 | Condiciones climáticas (0=Lluvia, 1=Seco) |
| incidentes | Numérica | 0-2 | Número de incidentes viales |
| tiempo_viaje | Numérica | [Min-Max] | Variable objetivo (minutos) |

### 6.3 Calidad de Datos
- Valores faltantes: [Insertar número o porcentaje]
- Outliers detectados: [Insertar número]
- Datos válidos para análisis: [Insertar número]%

---

## 7. ANÁLISIS EXPLORATORIO {#análisis-exploratorio}

### 7.1 Estadísticas Descriptivas

**Medidas Centrales y de Dispersión:**

| Variable | Media | Mediana | Desv. Est. | Mín. | Máx. |
|----------|-------|---------|------------|------|------|
| hora_dia | [valor] | [valor] | [valor] | [valor] | [valor] |
| dia_semana | [valor] | [valor] | [valor] | [valor] | [valor] |
| velocidad_promedio | [valor] | [valor] | [valor] | [valor] | [valor] |
| flujo_vehicular | [valor] | [valor] | [valor] | [valor] | [valor] |
| clima | [valor] | [valor] | [valor] | [valor] | [valor] |
| incidentes | [valor] | [valor] | [valor] | [valor] | [valor] |
| tiempo_viaje | [valor] | [valor] | [valor] | [valor] | [valor] |

### 7.2 Análisis de Correlaciones

**Matriz de Correlación con Tiempo de Viaje:**

| Variable | Correlación | Interpretación |
|----------|-------------|----------------|
| velocidad_promedio | [valor] | [Fuerte/Moderada/Débil] negativa/positiva |
| flujo_vehicular | [valor] | [Fuerte/Moderada/Débil] negativa/positiva |
| clima | [valor] | [Fuerte/Moderada/Débil] negativa/positiva |
| incidentes | [valor] | [Fuerte/Moderada/Débil] negativa/positiva |
| hora_dia | [valor] | [Fuerte/Moderada/Débil] negativa/positiva |
| dia_semana | [valor] | [Fuerte/Moderada/Débil] negativa/positiva |

**Observaciones:**
[Comentar hallazgos principales de la matriz de correlación]

### 7.3 Detección de Outliers

**Método:** Distancia de Mahalanobis
- **Umbral:** [Insertar valor]
- **Outliers Detectados:** [Insertar número]
- **Porcentaje:** [Insertar porcentaje]%

**Acción Tomada:** [Describir si se eliminaron o se mantuvieron]

### 7.4 Distribuciones de Variables

[Descripciones basadas en los gráficos generados]

**Gráfico 1: 1_matriz_correlacion.png**
[Observaciones sobre el patrón de correlaciones]

**Gráfico 2: 2_distribucion_variables.png**
[Observaciones sobre la forma de las distribuciones]

**Gráfico 3: 3_outliers_mahalanobis.png**
[Observaciones sobre la presencia de outliers]

---

## 8. PREPROCESAMIENTO DE DATOS {#preprocesamiento-de-datos}

### 8.1 Limpieza de Datos
- Valores faltantes: [Describir acción]
- Duplicados: [Describir acción]
- Inconsistencias: [Describir acción]

### 8.2 Transformación de Variables

**Estandarización Z-score:**
- Fórmula: z = (x - μ) / σ
- Propósito: Llevar todas las variables a escala común (media=0, desv.est.=1)
- Resultado: Media = [Valor], Desv. Est. = [Valor]

### 8.3 División del Dataset

| Conjunto | Número de Muestras | Porcentaje |
|----------|-------------------|-----------|
| Entrenamiento | [Valor] | 80% |
| Prueba | [Valor] | 20% |
| **Total** | **[Valor]** | **100%** |

---

## 9. MODELO PREDICTIVO {#modelo-predictivo}

### 9.1 Arquitectura del Modelo

**Especificaciones Técnicas:**

| Parámetro | Valor |
|-----------|-------|
| Tipo de Modelo | Red Neuronal Feedforward |
| Número de Capas | 8 |
| Número total de Parámetros | [Insertar valor] |
| Parámetros entrenables | [Insertar valor] |

**Estructura Detallada:**

```
Capa 1 - Entrada
  └─ Entrada: 6 características
  
Capa 2 - Densa
  ├─ Unidades: 128
  ├─ Activación: ReLU
  └─ Parámetros: [Valor]
  
Capa 3 - Regularización
  └─ Dropout: 30%
  
Capa 4 - Densa
  ├─ Unidades: 64
  ├─ Activación: ReLU
  └─ Parámetros: [Valor]
  
Capa 5 - Regularización
  └─ Dropout: 20%
  
Capa 6 - Densa
  ├─ Unidades: 32
  ├─ Activación: ReLU
  └─ Parámetros: [Valor]
  
Capa 7 - Regularización
  └─ Dropout: 20%
  
Capa 8 - Densa
  ├─ Unidades: 16
  ├─ Activación: ReLU
  └─ Parámetros: [Valor]
  
Capa 9 - Salida
  ├─ Unidades: 1
  ├─ Activación: Lineal
  └─ Parámetros: [Valor]
```

### 9.2 Configuración del Entrenamiento

| Parámetro | Valor |
|-----------|-------|
| Optimizador | Adam |
| Función de Pérdida | Error Cuadrático Medio (MSE) |
| Métrica | Mean Absolute Error (MAE) |
| Número máximo de épocas | 200 |
| Tamaño de lote | 32 |
| Validación | 20% del entrenamiento |
| Early Stopping | Paciencia: 20 épocas |

### 9.3 Proceso de Entrenamiento

**Hiperparámetros Finales:**
- Épocas ejecutadas: [Insertar valor]
- Mejor epoch: [Insertar valor]
- Razón de parada: Early Stopping (paciencia agotada)

**Evolución del Entrenamiento:**
[Descripción basada en el gráfico 4_curvas_entrenamiento.png]

---

## 10. RESULTADOS {#resultados}

### 10.1 Métricas de Desempeño

**Conjunto de Entrenamiento:**

| Métrica | Valor |
|---------|-------|
| MSE | [Insertar valor] |
| RMSE | [Insertar valor] minutos |
| MAE | [Insertar valor] minutos |
| R² | [Insertar valor] |

**Conjunto de Prueba:**

| Métrica | Valor |
|---------|-------|
| MSE | [Insertar valor] |
| RMSE | [Insertar valor] minutos |
| MAE | [Insertar valor] minutos |
| R² | [Insertar valor] |

### 10.2 Análisis de Residuos

**Gráfico 5: 5_predicciones_vs_reales.png**

**Panel 1: Predicciones vs Valores Reales**
- Descripción visual: [Describir distribución de puntos]
- Conclusión: [Evaluación de ajuste]

**Panel 2: Análisis de Residuos**
- Descripción: [Patrón de residuos]
- Problemas identificados: [Si los hay]

**Panel 3: Q-Q Plot**
- Normalidad de residuos: [Sí/No]
- Desviaciones observadas: [Descripciones]

**Panel 4: Histograma Normalizado**
- Distribución de residuos: [Normal/Sesgada]
- Media de residuos: [Valor cercano a 0]

### 10.3 Importancia de Características

**Gráfico 6: 6_feature_importance.png**

**Ranking de Variables:**

| Rango | Variable | Importancia | Porcentaje |
|-------|----------|-------------|-----------|
| 1 | [Variable] | [Valor] | [%] |
| 2 | [Variable] | [Valor] | [%] |
| 3 | [Variable] | [Valor] | [%] |
| 4 | [Variable] | [Valor] | [%] |
| 5 | [Variable] | [Valor] | [%] |
| 6 | [Variable] | [Valor] | [%] |

**Interpretación:**
[Explicar qué significa cada ranking]

---

## 11. INTERPRETACIÓN DE RESULTADOS {#interpretación-de-resultados}

### 11.1 Evaluación del Modelo

**Calidad Predictiva:**

El modelo alcanzó un R² de [Valor]%, lo que significa que:
- [Explicación del R²]
- El modelo explica [Valor]% de la variabilidad en el tiempo de viaje
- El error promedio es de ±[Valor] minutos

**Comparación Train vs Test:**
- Diferencia en R²: [Valor]%
- Evaluación: [Sin overfitting/Con posible overfitting/Underfitting]
- Interpretación: [Explicar qué indica]

### 11.2 Factores Más Influyentes

**Variable #1: [Nombre]**
- Importancia: [Valor]%
- Relación con tiempo de viaje: [Descripción]
- Ejemplo: [Caso concreto]

**Variable #2: [Nombre]**
- Importancia: [Valor]%
- Relación con tiempo de viaje: [Descripción]
- Ejemplo: [Caso concreto]

**Variable #3: [Nombre]**
- Importancia: [Valor]%
- Relación con tiempo de viaje: [Descripción]
- Ejemplo: [Caso concreto]

### 11.3 Implicaciones Prácticas

[Explicar qué significan los resultados para el mundo real]

---

## 12. CONCLUSIONES {#conclusiones}

### 12.1 Hallazgos Principales

1. **Sobre el Modelo:**
   - [Conclusión 1]
   - [Conclusión 2]
   - [Conclusión 3]

2. **Sobre los Datos:**
   - [Conclusión 1]
   - [Conclusión 2]

3. **Sobre las Variables:**
   - [Conclusión 1]
   - [Conclusión 2]

### 12.2 Cumplimiento de Objetivos

| Objetivo | ¿Cumplido? | Comentarios |
|----------|-----------|-------------|
| Objetivo 1 | Sí/Parcialmente/No | [Explicación] |
| Objetivo 2 | Sí/Parcialmente/No | [Explicación] |
| Objetivo 3 | Sí/Parcialmente/No | [Explicación] |

### 12.3 Limitaciones

- [Limitación 1]
- [Limitación 2]
- [Limitación 3]

---

## 13. RECOMENDACIONES {#recomendaciones}

### 13.1 Para Mejora del Modelo

1. **Recolección de Más Datos:**
   - [Descripción]
   - Impacto esperado: [Descripción]

2. **Ingeniería de Características:**
   - [Nuevas variables a considerar]
   - Justificación: [Razones]

3. **Ajuste de Hiperparámetros:**
   - [Parámetros a probar]
   - Esperado: [Resultado esperado]

### 13.2 Para Implementación Práctica

1. **Despliegue en Producción:**
   - [Recomendación 1]
   - [Recomendación 2]

2. **Monitoreo Continuo:**
   - [Métrica 1 a monitorear]
   - [Métrica 2 a monitorear]

3. **Actualización del Modelo:**
   - Frecuencia recomendada: [Cada X tiempo]
   - Razones: [Explicación]

### 13.3 Investigación Futura

- [Dirección 1 para investigaciones futuras]
- [Dirección 2 para investigaciones futuras]

---

## 14. REFERENCIAS {#referencias}

### Libros
1. [Referencia 1]
2. [Referencia 2]

### Artículos Científicos
1. [Referencia 1]
2. [Referencia 2]

### Documentación Técnica
1. TensorFlow Documentation: https://www.tensorflow.org/
2. Scikit-learn Documentation: https://scikit-learn.org/
3. Pandas Documentation: https://pandas.pydata.org/

### Otros Recursos
1. [Recurso 1]
2. [Recurso 2]

---

## 15. ANEXOS {#anexos}

### Anexo A: Código del Modelo
[Incluir fragmentos importantes del código o referencia al archivo completo]

### Anexo B: Gráficos Adicionales
- 1_matriz_correlacion.png - Matriz de correlación
- 2_distribucion_variables.png - Distribución de variables
- 3_outliers_mahalanobis.png - Detección de outliers
- 4_curvas_entrenamiento.png - Curvas de aprendizaje
- 5_predicciones_vs_reales.png - Análisis de predicciones
- 6_feature_importance.png - Importancia de características

### Anexo C: Ejemplos de Predicciones

**Ejemplo 1:**
Entrada: 
- Hora: 14:00
- Día: Viernes
- Velocidad: 35 km/h
- Flujo: 150 veh/h
- Clima: Seco
- Incidentes: 0

Predicción: [Valor] minutos (Confianza: [Valor]%)

**Ejemplo 2:**
[Siguiente ejemplo]

### Anexo D: Matrices Completas de Resultados
[Tablas adicionales con resultados detallados]

### Anexo E: Configuración del Entorno
- Python: 3.13
- TensorFlow: [Versión]
- Scikit-learn: [Versión]
- Pandas: [Versión]
- NumPy: [Versión]

---

**Fin del Informe**

---

## 📝 NOTAS DE LLENADO

Para completar este informe, reemplaza los valores entre corchetes `[...]` con:
- Resultados específicos de tu análisis
- Valores de las métricas que generó tu modelo
- Interpretaciones basadas en tus gráficos
- Tus propias observaciones y conclusiones

Asegúrate de:
✓ Insertar los 6 gráficos generados en las secciones correspondientes
✓ Verificar que todos los valores sean consistentes
✓ Revisar ortografía y coherencia
✓ Incluir números de página y referencias cruzadas
✓ Agregar tu nombre, fecha y afiliación institucional