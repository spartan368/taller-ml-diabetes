# Taller de Clasificación: Predicción de Diabetes

Este proyecto fue desarrollado como solución al "Taller: Clasificación con Diabetes Health Indicators" de la Fundación Universitaria los Libertadores. El objetivo es desarrollar un clasificador reproducible para predecir la diabetes, siguiendo el ciclo CRISP-DM.

## Resultados

Se entrenaron y evaluaron dos modelos de clasificación: Regresión Logística y Random Forest. El modelo final seleccionado fue el **Random Forest**, ya que demostró un rendimiento superior en la métrica prioritaria, el **Recall**, para detectar pacientes con diabetes.

- **Recall del Modelo Final (Random Forest): 0.87**
- **Falsos Negativos del Modelo Final: 1594**

*Para un análisis detallado del proceso de selección, la exploración de datos y los resultados completos, por favor consulte el notebook en `reports/ANALYSIS.ipynb`.*

## Estructura del Proyecto

- `data/diabetes_dataset.csv`: El conjunto de datos original utilizado.
- `src/train_model.py`: Script principal que contiene el preprocesamiento, entrenamiento, evaluación y comparación de modelos.
- `models/modelo_diabetes_rf.joblib`: El pipeline final del modelo Random Forest, guardado y listo para ser utilizado.
- `reports/ANALYSIS.ipynb`: Jupyter Notebook con el análisis exploratorio de datos (EDA), visualizaciones y conclusiones del proyecto.
- `requirements.txt`: Archivo que lista todas las dependencias de Python para la reproducibilidad del entorno.
- `.gitignore`: Archivo de configuración que le indica a Git qué archivos y carpetas ignorar.

## ¿Cómo Ejecutar este Proyecto?

### 1. Requisitos Técnicos
- Python 3.10+
- Git

### 2. Configuración del Entorno
Clona este repositorio en tu máquina local y crea un entorno virtual:

```bash
git clone https://github.com/spartan368/taller-ml-diabetes.git
cd taller-ml-diabetes
python -m venv venv

## Activa el entorno:

    En Windows (CMD): venv\Scripts\activate

    En Mac/Linux: source venv/bin/activate
### 3. Instalar Dependencias   
-Instala todas las librerías necesarias con el siguiente comando

pip install -r requirements.txt

### 4.Ejecutar el Proyecto

Para ver el análisis completo, abre el proyecto en Visual Studio Code y explora el notebook reports/ANALYSIS.ipynb.

Para re-entrenar el modelo desde cero, puedes ejecutar el script principal desde la terminal (asegúrate de estar en la carpeta raíz del proyecto taller-ml-diabetes):

python src/train_model.py
