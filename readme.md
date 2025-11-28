# Taller de Clasificación: Predicción de Diabetes

Este proyecto fue desarrollado como solución al "Taller: Clasificación con Diabetes Health Indicators" de la Fundación Universitaria los Libertadores. El objetivo es desarrollar un clasificador reproducible para predecir la diabetes, siguiendo el ciclo CRISP-DM.

## Resultados

Se entrenaron y evaluaron dos modelos de clasificación: Regresión Logística y Random Forest. El modelo final seleccionado fue el **Random Forest**, ya que demostró un rendimiento superior en la métrica prioritaria, el **Recall**, para detectar pacientes con diabetes.

- **Recall del Modelo Final (Random Forest): 0.87**
- **Falsos Negativos del Modelo Final: 1594**

## Estructura del Proyecto

- `diabetes_dataset.csv`: El conjunto de datos original utilizado.
- `leerdataset.py`: Script inicial para la exploración y análisis de datos (EDA).
- `train_model.py`: Script principal que contiene el preprocesamiento, entrenamiento, evaluación y comparación de modelos.
- `modelo_diabetes_rf.joblib`: El pipeline final del modelo Random Forest, guardado y listo para ser utilizado.
- `requirements.txt`: (Lo crearemos en el siguiente paso) Archivo que lista las dependencias del proyecto.

## ¿Cómo Ejecutar este Proyecto?

### 1. Requisitos Técnicos
- Python 3.10+
- Git

### 2. Configuración del Entorno
Clona este repositorio y crea un entorno virtual:
```bash
git clone <URL_DE_TU_REPOSITORIO_EN_GITHUB>
cd <NOMBRE_DEL_REPOSITORIO>
python -m venv venv
