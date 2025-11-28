
# %%
# =============================================================================
# FASE 2: PREPARACIÓN DE DATOS
# =============================================================================
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# 1. Cargar los datos
df = pd.read_csv('../data/diabetes_dataset.csv')

# 2. Definir características (X) y objetivo (y)
# Nuestro objetivo 'y' es predecir si alguien fue diagnosticado con diabetes (1) o no (0).
y = df['diagnosed_diabetes']
# Nuestras características 'X' son todas las columnas EXCEPTO el objetivo y la etapa de diabetes,
# que es muy similar al objetivo y podría darnos una pista "injusta".
X = df.drop(columns=['diagnosed_diabetes', 'diabetes_stage'])


# %%
# 3. Dividir los datos en entrenamiento y prueba
# Usaremos 80% para entrenar y 20% para probar.
# stratify=y asegura que la proporción de 0s y 1s sea la misma en ambos conjuntos.
# random_state=42 asegura que la división sea siempre la misma (reproducibilidad).
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Datos divididos:")
print(f"Tamaño de X_train: {X_train.shape}")
print(f"Tamaño de X_test: {X_test.shape}")


# %%
# 4. Crear el pipeline de preprocesamiento
# Identificamos qué columnas son categóricas (texto)
categorical_features = X.select_dtypes(include=['object']).columns

# Creamos un 'transformador' que aplicará OneHotEncoding a las columnas categóricas
# y dejará el resto de columnas (las numéricas) sin tocar ('passthrough').
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ],
    remainder='passthrough'
)

# Por ahora, nuestro pipeline solo contendrá el paso de preprocesamiento.
# Más adelante, añadiremos el modelo aquí mismo.
pipeline = Pipeline(steps=[('preprocessor', preprocessor)])

print("\nPipeline de preprocesamiento creado exitosamente.")
# %%
# =============================================================================
# FASE 3: MODELADO (con Regresión Logística)
# =============================================================================


# 1. Añadimos el clasificador a nuestro pipeline
# El pipeline ahora tiene dos pasos: 'preprocessor' y 'classifier'
# Usamos class_weight='balanced' para atacar el problema del desbalanceo.
# max_iter=1000 es para asegurar que el modelo tenga suficientes iteraciones para converger.
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42))
])


# %%
# 2. ¡Entrenar el pipeline!
# Con una sola línea de código, el pipeline se encarga de todo:
#   - Aplica el preprocesamiento a X_train
#   - Alimenta los datos procesados al modelo para que aprenda de y_train
print("Entrenando el pipeline con Regresión Logística...")
model_pipeline.fit(X_train, y_train)
print("¡Entrenamiento completado!")
# %%
# =============================================================================
# FASE 4: EVALUACIÓN DEL MODELO
# =============================================================================


# 1. Usar el pipeline entrenado para hacer predicciones en el conjunto de prueba
print("Realizando predicciones en el conjunto de prueba...")
y_pred = model_pipeline.predict(X_test)

# 2. Imprimir el reporte de clasificación
# Aquí veremos Precision, Recall y F1-score para cada clase (0 y 1).
# ¡Nos fijaremos especialmente en el 'recall' de la clase 1!
print("\n--- Reporte de Clasificación ---")
print(classification_report(y_test, y_pred))

# 3. Calcular y visualizar la Matriz de Confusión
print("\n--- Matriz de Confusión ---")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Para hacerlo más visual, usamos ConfusionMatrixDisplay
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model_pipeline.classes_)
disp.plot()
plt.title('Matriz de Confusión - Regresión Logística')
plt.show()
# %%
# =============================================================================
# FASE 5: COMPARANDO CON OTRO MODELO (Random Forest)
# =============================================================================
from sklearn.ensemble import RandomForestClassifier

# 1. Creamos un NUEVO pipeline, pero esta vez con un clasificador de Random Forest
print("\n" + "="*50 + "\n")
print("Preparando un modelo de Random Forest...")

rf_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(class_weight='balanced', random_state=42))
])

# 2. Entrenamos el nuevo pipeline
print("Entrenando el pipeline con Random Forest...")
rf_pipeline.fit(X_train, y_train)
print("¡Entrenamiento completado!")

# 3. Evaluamos el nuevo modelo
print("\n--- Reporte de Clasificación (Random Forest) ---")
y_pred_rf = rf_pipeline.predict(X_test)
print(classification_report(y_test, y_pred_rf))

# 4. Visualizamos su Matriz de Confusión
print("\n--- Matriz de Confusión (Random Forest) ---")
cm_rf = confusion_matrix(y_test, y_pred_rf)
disp_rf = ConfusionMatrixDisplay(confusion_matrix=cm_rf, display_labels=rf_pipeline.classes_)
disp_rf.plot()
plt.title('Matriz de Confusión - Random Forest')
plt.show()
# %%
# =============================================================================
# FASE 6: AJUSTE DE UMBRALES
# =============================================================================
from sklearn.metrics import precision_recall_curve, f1_score
import numpy as np

# 1. Obtener las probabilidades de predicción para la clase positiva (diabetes)
# predict_proba nos da la probabilidad para cada clase, nos interesa la segunda columna [:, 1]
y_probs_rf = rf_pipeline.predict_proba(X_test)[:, 1]

# 2. Calcular la curva de precisión-recall
precisions, recalls, thresholds = precision_recall_curve(y_test, y_probs_rf)

# 3. Encontrar el umbral que maximiza el F1-score
# Excluimos el último valor para evitar división por cero
f1_scores = (2 * precisions * recalls) / (precisions + recalls)
# np.nanargmax nos da el índice del F1-score más alto
best_threshold_idx = np.nanargmax(f1_scores[:-1])
best_threshold = thresholds[best_threshold_idx]

print("\n" + "="*50 + "\n")
print(f"El mejor umbral encontrado es: {best_threshold:.4f}")

# 4. Aplicar este nuevo umbral para obtener nuevas predicciones
y_pred_new_threshold = (y_probs_rf >= best_threshold).astype(int)

# 5. Evaluar el rendimiento CON EL NUEVO UMBRAL
print("\n--- Reporte de Clasificación (Random Forest con Umbral Optimizado) ---")
print(classification_report(y_test, y_pred_new_threshold))

# 6. Matriz de confusión con el nuevo umbral
print("\n--- Matriz de Confusión (Random Forest con Umbral Optimizado) ---")
cm_new = confusion_matrix(y_test, y_pred_new_threshold)
disp_new = ConfusionMatrixDisplay(confusion_matrix=cm_new, display_labels=rf_pipeline.classes_)
disp_new.plot()
plt.title('Matriz de Confusión - RF con Umbral Optimizado')
plt.show()
# %%
# =============================================================================
# FASE 7: DEPLOYMENT (SIMULADO)
# =============================================================================
import joblib

# Guardamos nuestro mejor pipeline (el de Random Forest original) en un archivo.
# Este archivo ahora contiene todo nuestro trabajo: el preprocesador y el modelo entrenado.
nombre_archivo_modelo = '../models/modelo_diabetes_rf.joblib'
joblib.dump(rf_pipeline, nombre_archivo_modelo)

print("\n" + "="*50 + "\n")
print(f"¡Proyecto completado! El mejor modelo ha sido guardado como '{nombre_archivo_modelo}'")

# %%
