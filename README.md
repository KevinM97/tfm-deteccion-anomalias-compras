# TFM - Detección temprana de anomalías en compras y facturación

Este repositorio contiene el código fuente y los resultados experimentales del Trabajo Fin de Máster titulado:

**Detección temprana de anomalías en compras y facturación mediante modelos no supervisados y autoencoders: estudio comparativo**

## Autor

Kevin Hernán Mina Puruncajas

## Descripción

El proyecto desarrolla una comparativa de modelos no supervisados para la detección temprana de anomalías en datos tabulares de compras y procurement.

Los modelos evaluados son:

* Isolation Forest
* Local Outlier Factor
* One-Class SVM
* Autoencoder denso

El experimento incluye carga del dataset, preparación de datos, generación de variables derivadas, inyección de anomalías controladas para evaluación, entrenamiento de modelos, cálculo de métricas y exportación de resultados.

## Estructura del repositorio

```text
.
├── Procurement KPI Analysis Dataset.csv
├── README.md
├── requirements_tfm_comparativa.txt
├── run_tfm_comparativa_real.py
├── TFM_capitulo5_comparativa_limpio.html
├── TFM_capitulo5_comparativa_limpio.ipynb
└── tfm_resultados_comparativa/
```

## Dataset

Se utilizó el dataset público **Procurement KPI Analysis Dataset** de Kaggle.

El archivo utilizado debe estar en la carpeta principal del proyecto con el siguiente nombre:

```text
Procurement KPI Analysis Dataset.csv
```

En caso de no incluir el CSV en el repositorio, debe descargarse manualmente desde Kaggle y colocarse en la raíz del proyecto con ese mismo nombre.

## Requisitos

Para ejecutar el proyecto se necesita tener instalado:

* Python 3.10 o superior
* pip
* Jupyter Notebook o Visual Studio Code con extensión de Jupyter

Las dependencias del proyecto se encuentran en el archivo:

```text
requirements_tfm_comparativa.txt
```

## Instalación del entorno virtual

Abrir una terminal en la carpeta principal del proyecto.

En Windows, por ejemplo:

```powershell
cd "D:\Documentos\UNIR Maestria\TFM\src"
```

Crear el entorno virtual:

```powershell
python -m venv env
```

Activar el entorno virtual:

```powershell
.\env\Scripts\activate
```

Actualizar pip:

```powershell
python -m pip install --upgrade pip
```

Instalar las dependencias:

```powershell
pip install -r requirements_tfm_comparativa.txt
```

Registrar el entorno como kernel de Jupyter:

```powershell
python -m ipykernel install --user --name tfm-anomalias --display-name "Python (TFM Anomalias)"
```

## Ejecución desde Jupyter Notebook

Abrir el archivo:

```text
TFM_capitulo5_comparativa_limpio.ipynb
```

Seleccionar el kernel:

```text
Python (TFM Anomalias)
```

Ejecutar las celdas en orden desde el inicio hasta el final.

El cuaderno realiza las siguientes fases:

1. Carga del dataset.
2. Limpieza y preparación de variables.
3. Generación de anomalías controladas.
4. División de datos de entrenamiento y prueba.
5. Entrenamiento de modelos no supervisados.
6. Entrenamiento del Autoencoder.
7. Evaluación mediante métricas.
8. Generación de tablas, gráficos y archivos de resultados.

## Ejecución desde script Python

También se puede ejecutar el experimento desde el script:

```text
run_tfm_comparativa_real.py
```

Con el entorno virtual activado, ejecutar:

```powershell
python run_tfm_comparativa_real.py
```

Si se desea indicar manualmente la ruta del CSV:

```powershell
python run_tfm_comparativa_real.py --csv "Procurement KPI Analysis Dataset.csv"
```

## Resultados generados

Los resultados se almacenan en la carpeta:

```text
tfm_resultados_comparativa/
```

Esta carpeta contiene archivos como:

```text
resultados_modelos.csv
recall_topk.csv
resumen_dataset_experimento.csv
top_anomalias_isolation_forest.csv
top_anomalias_lof.csv
top_anomalias_one_class_svm.csv
top_anomalias_autoencoder.csv
```

También se generan figuras utilizadas en la memoria del TFM, entre ellas:

```text
figura_1_distribucion_clases.png
figura_2_comparacion_metricas.png
figura_3_curvas_roc.png
figura_4_curvas_precision_recall.png
figura_5_tipos_anomalias.png
figura_autoencoder_loss.png
```

## Métricas utilizadas

La comparativa evalúa los modelos mediante:

* Precision
* Recall
* F1-score
* ROC-AUC
* PR-AUC
* Recall@K
* Tiempo de entrenamiento
* Tiempo de predicción

Estas métricas permiten analizar tanto la capacidad de detección como la utilidad operativa del ranking de registros sospechosos.

## Nota metodológica

Los modelos se entrenan sin utilizar etiquetas reales de anomalía, siguiendo un enfoque no supervisado. Debido a que el dataset no contiene etiquetas confirmadas de fraude o anomalía, se generan anomalías controladas únicamente para la fase de evaluación experimental.

La etiqueta generada en el cuaderno se utiliza solo para medir el desempeño de los modelos, no para entrenarlos.

## Exclusiones del repositorio

No se debe subir la carpeta del entorno virtual:

```text
env/
```

Esta carpeta debe estar incluida en `.gitignore`, ya que puede reconstruirse instalando las dependencias desde `requirements_tfm_comparativa.txt`.

## Licencia y uso académico

Este repositorio se utiliza con fines académicos como parte del Trabajo Fin de Máster en Inteligencia Artificial. El código y los resultados se presentan como material complementario para facilitar la reproducibilidad del estudio.
