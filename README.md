# Actividad 05 · Clustering Jerárquico, PCA (Eigenfaces) y NMF

**Universidad Nacional del Altiplano – Puno**  
**Facultad de Ingeniería Mecánica Eléctrica, Electrónica y Sistemas**  
**Escuela Profesional de Ingeniería de Sistemas**  
**Curso:** Aprendizaje Máquina  
**Docente:** Ing. Fernandez Chambi Mayenka  

---

## 📌 Descripción General

Este repositorio contiene el desarrollo práctico de la **Actividad 05**, enfocada en el estudio, implementación y evaluación de tres técnicas fundamentales del **aprendizaje no supervisado** y la **reducción de dimensionalidad** utilizando Python y `scikit-learn`:

1. **Clustering Jerárquico Aglomerativo** aplicado al agrupamiento de documentos de texto sin etiquetas.
2. **Análisis de Componentes Principales (PCA / Eigenfaces)** aplicado a la compresión, reconstrucción y reconocimiento de rostros.
3. **Factorización de Matrices No Negativas (NMF)** combinada con **similitud del coseno** para la extracción de tópicos latentes y recomendación de artículos.

A diferencia de los modelos supervisados, estas técnicas permiten descubrir patrones ocultos, estructuras de agrupación y representaciones compactas directamente a partir de los datos sin depender de etiquetas durante el entrenamiento.

---

## 🎯 Objetivos

* Comprender el funcionamiento matemático y práctico del clustering jerárquico, PCA y NMF.
* Evaluar el impacto de los distintos criterios de enlace (*linkage*) en datos textuales de alta dimensionalidad mediante métricas de validación externa e interna.
* Analizar la capacidad de compresión de PCA en imágenes faciales y evaluar su rendimiento en clasificación sin recurrir a redes neuronales.
* Implementar un motor de recomendación basado en contenido mediante la descomposición de matrices no negativas y similitud angular.

---

## 🔬 Desarrollo Metodológico y Casos de Estudio

### Caso 1: Clustering Jerárquico en *20 Newsgroups* (Procesamiento de Texto)

* **Dataset:** Subconjunto equilibrado de **240 documentos** (60 por categoría) pertenecientes a 4 temáticas bien diferenciadas del corpus *20 Newsgroups*: `comp.graphics`, `rec.autos`, `sci.space` y `talk.politics.mideast`. Se eliminaron cabeceras, pies de página y citas para evitar sesgos.
* **Preprocesamiento y Representación:**
  1. Vectorización mediante **TF-IDF** (`max_features=3000`, filtrando *stop words* en inglés y términos muy raros o demasiado frecuentes).
  2. Reducción de dimensionalidad con **LSA** (*Latent Semantic Analysis* vía `TruncatedSVD` a 50 componentes) y normalización L2 para mitigar la maldición de la dimensionalidad antes de calcular distancias euclidianas.
* **Experimentación:** Se entrenaron modelos de clustering jerárquico aglomerativo ($k = 4$) comparando cuatro criterios de fusión (*linkage*):
  * `ward`: minimiza el incremento de la varianza intra-clúster.
  * `complete`: utiliza la distancia máxima entre elementos de dos grupos.
  * `average`: emplea la distancia promedio entre todos los pares de elementos.
  * `single`: considera la distancia mínima (propenso al efecto encadenamiento o *chaining*).
* **Métricas de Evaluación:**
  * *Externas (contrastadas con etiquetas reales solo al final):* **ARI** (*Adjusted Rand Index*), **NMI** (*Normalized Mutual Information*) y **Homogeneidad**.
  * *Internas:* **Coeficiente de Silueta** y **Correlación Cofenética** (fidelidad del dendrograma respecto a las distancias originales).
* **Hallazgos Principales:** El criterio **`average`** obtuvo el mejor desempeño global (**ARI = 0.366**, **NMI = 0.418**, **Correlación cofenética = 0.552**), logrando aislar con alta pureza tópicos específicos como política (`talk.politics.mideast`, 85%) y espacio (`sci.space`, 74%). Por el contrario, `single` sufrió un severo efecto cadena concentrando el 97.9% de los documentos en un solo clúster (ARI = 0.000).

---

### Caso 2: Eigenfaces con PCA en *Olivetti Faces* (Visión por Computador)

* **Dataset:** *Olivetti Faces* (400 imágenes en escala de grises de $64 \times 64$ píxeles correspondientes a 40 personas distintas, con 10 fotografías por sujeto bajo diferentes expresiones e iluminación).
* **Fundamento y Pipeline:**
  1. Cada imagen de $64 \times 64$ se aplana en un vector de **4,096 características** (píxeles).
  2. Se aplica **PCA** sobre el conjunto de entrenamiento para extraer los autovectores de la matriz de covarianza, denominados ***Eigenfaces***, los cuales capturan los patrones globales de iluminación y rasgos faciales ordenados por varianza explicada.
  3. Se proyectan los rostros al subespacio reducido y se reconstruyen para analizar visual y cuantitativamente la pérdida de información según el número de componentes retenidos.
  4. Finalmente, se entrena un clasificador ligero (como SVM o KNN) sobre las coordenadas comprimidas para identificar personas **sin utilizar redes neuronales**.
* **Resultados:** Se demuestra que una fracción reducida de componentes principales conserva la mayor parte de la varianza de las imágenes, permitiendo reconstrucciones reconocibles y tasas altas de acierto en reconocimiento facial con un costo computacional mínimo.

---

### Caso 3: Sistema de Recomendación con NMF y Similitud del Coseno

* **Dataset:** Corpus textual *20 Newsgroups* vectorizado mediante frecuencias de términos / TF-IDF (matriz no negativa $X \in \mathbb{R}_{\ge 0}^{m \times n}$).
* **Fundamento y Pipeline:**
  1. **Descomposición NMF:** Se factoriza la matriz documento-término en dos matrices con valores estrictamente no negativos: $X \approx W \times H$, donde:
     * $W$ representa el peso de cada **tópico latente** en cada documento.
     * $H$ indica la importancia de cada **palabra clave** dentro de cada tópico.
  2. **Interpretabilidad:** A diferencia de PCA o SVD (que generan valores positivos y negativos), la restricción de no negatividad produce una representación puramente aditiva basada en partes, facilitando la lectura directa de los temas descubiertos.
  3. **Motor de Recomendación:** Dado un artículo de consulta, se calcula la **similitud del coseno** entre su vector de representación temática en $W$ y el resto de documentos del corpus para recuperar y recomendar los artículos más afines semánticamente.

---

## 🛠️ Requisitos y Tecnologías

El proyecto está implementado en **Python 3** y preparado para ejecutarse en **Google Colab** o **Jupyter Notebook**.

### Librerías principales
* `numpy` y `pandas`: álgebra lineal, manipulación de arreglos y estructuración de tablas comparativas.
* `scikit-learn`: `TfidfVectorizer`, `TruncatedSVD`, `PCA`, `NMF`, `cosine_similarity` y métricas de evaluación.
* `scipy`: algoritmos de enlace jerárquico (`linkage`, `fcluster`, `cophenet`, `dendrogram`).
* `matplotlib` y `seaborn`: visualización de dendrogramas, matrices de confusión, mapas de calor y reconstrucción de rostros.

---

## 📂 Estructura del Repositorio

```text
├── WActividad05_Jerarquico_PCA_NMF.ipynb   # Notebook principal con código, visualizaciones y análisis
└── README.md                               # Documentación detallada del proyecto 

## 👥 Integrantes

* **Huanca Chahuara, Cyntia Mariela**
* **Turpo Quispe, Patty Milagros**
* **Carrazco Yupanqui, Edilza Luz**
* **Quispe Hualla, Yuri Florentino**
