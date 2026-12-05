# Trabajo Práctico Integrador: Predicción de diabetes

**Materia:** Implementación de Modelos de Aprendizaje Automático  
**Especialización:** Métodos Cuantitativos para la Gestión y Análisis de Datos en Organizaciones  
**Universidad:** Facultad de Ciencias Económicas - Universidad de Buenos Aires  
**Docente:** Juana Maria Lopez  
**Estudiantes:** Kuczek Lucio Iván, Marenda Franco Julián, Oberti Nicolás, Piazza Nicolás, Restrepo Ivan Esteban Felipe  
**Año:** 2026

## Descripción del proyecto

Este proyecto consiste en el desarrollo de un modelo de aprendizaje automático para predecir la presencia de diabetes a partir de distintas características de los pacientes.

Se plantea su implementación en un centro de salud ficticio, donde podría utilizarse como herramienta de apoyo para identificar pacientes que requieran una evaluación adicional.

## Conjunto de datos

Se utiliza el conjunto de datos *Pima Indians Diabetes* (https://www.kaggle.com/datasets/gyanashish/healthcare-diabetes), que contiene 768 observaciones, ocho variables predictoras y una variable objetivo (`Outcome`).

Entre las variables se encuentran la glucosa, presión arterial, insulina, índice de masa corporal, edad y antecedentes familiares de diabetes.

## Metodología

El trabajo se desarrolló mediante las siguientes etapas:

1. Análisis exploratorio y evaluación de la calidad de los datos.
2. Identificación y tratamiento de valores faltantes.
3. Separación de los datos en entrenamiento, evaluación y producción.
4. Entrenamiento y comparación de modelos mediante validación cruzada y búsqueda de hiperparámetros.
5. Selección del modelo, priorizando la detección de casos positivos mediante F2.
6. Publicación del modelo mediante MLflow y Streamlit.
7. Simulación del monitoreo con un lote reservado de producción.
8. Interpretación de la importancia de las variables y de predicciones individuales.

## Modelo seleccionado

Se seleccionó un modelo Random Forest con la preparación A, que utiliza las ocho variables predictoras. El preprocesamiento incluye la conversión de ceros potencialmente inválidos en valores faltantes, la imputación mediante la mediana y la estandarización de las variables.

El modelo fue seleccionado mediante validación cruzada estratificada y optimización de hiperparámetros con GridSearchCV, utilizando F2 como métrica principal para priorizar la detección de casos positivos.

El pipeline completo se guardó mediante MLflow, identificado como versión 1.0.0.

Los principales resultados fueron:

| Métrica | Evaluación | Producción |
|---|---:|---:|
| Recall | 84,8 % | 82,5 % |
| F2 | 81,9 % | 77,1 % |
| Accuracy | 83,2 % | 75,9 % |

En el lote simulado de producción, el modelo identificó correctamente 33 de los 40 casos positivos.

## Monitoreo

Se utilizó un lote reservado de 116 registros para simular el funcionamiento en producción.

Se compararon las métricas de evaluación y producción y se analizaron posibles cambios en las distribuciones de las variables mediante la prueba de Kolmogorov-Smirnov.

No se detectaron desvíos estadísticamente significativos en las ocho variables analizadas.

Se definieron criterios de alerta para revisar el modelo ante una caída del recall superior a 10 puntos porcentuales o la detección de cambios significativos en las distribuciones de los predictores.

## Interpretación del modelo

Mediante importancia por permutación se identificaron las variables con mayor influencia sobre el desempeño del Random Forest.

Las principales fueron:

- Glucose
- Age
- BMI
- Insulin

Estos resultados son coherentes con el problema planteado, aunque el modelo presenta limitaciones y debe utilizarse únicamente como apoyo para orientar evaluaciones adicionales.

## Aplicación web

Se desarrolló una aplicación utilizando Streamlit que permite ejecutar el modelo guardado mediante MLflow sin necesidad de volver a entrenarlo.

La aplicación dispone de dos modalidades de uso:

- Predicción individual: permite ingresar manualmente los ocho predictores mediante un formulario y obtener la clasificación estimada por el modelo.
- Predicción por lotes: permite cargar un archivo CSV con múltiples registros, generar las predicciones correspondientes y descargar los resultados en un nuevo archivo CSV.

Además, incorpora una bitácora de predicciones que registra:

- Fecha y hora de ejecución.
- Versión del modelo utilizado.
- Modalidad de predicción.
- Resumen de los datos de entrada.
- Clasificación obtenida.
- Tiempo de ejecución.

La bitácora puede visualizarse y descargarse en formato CSV.

Los registros se almacenan localmente en el entorno de ejecución de Streamlit, por lo que su conservación no está garantizada después de reinicios de la aplicación.

Aplicación publicada: https://diabetes-imaa-2026-v2.streamlit.app/

## Estructura del repositorio

| Archivo o carpeta | Descripción |
|---|---|
| `app.py` | Código Python para la aplicación StreamLit |
| `archive.zip` | Conjunto de datos utilizado |
| `model/` | Modelo guardado y archivos generados mediante MLflow |
| `TFI_Diabetes.ipynb` | Notebook de trabajo |
| `requirements.txt` | Dependencias necesarias para la ejecución |
| `README.md` | Descripción y documentación del proyecto |

## Ejecución del proyecto

Para ejecutar la aplicación localmente:

1. Descargar o clonar este repositorio.
2. Instalar las dependencias ejecutando `pip install -r requirements.txt`.
3. Ejecutar `streamlit run app.py`.
4. Abrir la dirección local proporcionada por Streamlit.

También se puede acceder directamente a la aplicación publicada mediante el enlace anterior.

