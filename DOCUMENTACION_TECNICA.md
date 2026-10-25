# Documentación técnica del proyecto FaceNet

## 1. Propósito

Este proyecto estudia cómo cambia el reconocimiento facial cuando aumenta el
número de imágenes de referencia disponibles para cada identidad. El análisis
se centra en los embeddings producidos por FaceNet y en tres aspectos
relacionados:

1. **Identificación:** asignar una imagen de consulta a una identidad conocida.
2. **Verificación:** decidir si dos imágenes pertenecen a la misma persona.
3. **Geometría estadística:** medir la compactación de una identidad y su
   separación respecto de las demás identidades.

El objetivo no es únicamente obtener una accuracy. Se busca determinar si
agregar más referencias estabiliza la representación de una persona, si mejora
la separación entre identidades y si existe un valor de `N` a partir del cual
el beneficio sea pequeño.

### 1.1. Idea del artículo

El artículo propone estudiar la **geometría estadística del espacio de
embeddings FaceNet bajo variabilidad real**, en lugar de limitarse a reportar
si un sistema reconoce correctamente una imagen. La variable experimental
central es `N`, el número de imágenes de referencia disponibles por identidad.

La pregunta general es cómo cambia, al aumentar `N`, la representación de cada
persona y la capacidad de distinguirla de las demás. El análisis se organiza
en cuatro posibles efectos:

1. reducción o estabilización de la dispersión intra-identidad;
2. aumento o estabilización de la separación inter-identidad;
3. mejora de la verificación e identificación;
4. rendimientos decrecientes y eventual estabilización del umbral de decisión.

La hipótesis de trabajo es que más referencias pueden producir una
representación más estable hasta alcanzar una zona de saturación. Es una
hipótesis que debe contrastarse con las repeticiones y los intervalos de
incertidumbre; no es una conclusión asumida por el diseño.

El aporte pretendido no es presentar FaceNet como un modelo nuevo, sino
caracterizar cuantitativamente el efecto del tamaño de la galería sobre la
geometría de sus representaciones y sobre dos tareas relacionadas pero
distintas: verificación e identificación.

### 1.2. Preguntas de investigación

Las preguntas se formulan así:

**P1. Compactación.** ¿La distancia intra-identidad disminuye o se vuelve más
estable al aumentar `N`? Se estudian `intra_mean`, `intra_std` y la distribución
de distancias a la representación agregada de cada identidad.

**P2. Separabilidad.** ¿Las distancias intra-identidad son menores que las
distancias inter-identidad de forma consistente para cada `N`? Se reportan el
margen `inter - intra`, tamaños de efecto e intervalos, además de la prueba
estadística empleada.

**P3. Saturación.** ¿La identificación mejora hasta una meseta? En particular,
¿el desempeño con `N=6` es prácticamente equivalente al de `N=10` bajo un
margen de relevancia definido previamente?

**P4. Verificación y umbral.** ¿Aumentar `N` mejora AUC y reduce EER? ¿El
umbral aprendido en calibración se estabiliza, además de que se estabilice la
EER?

**P5. Sensibilidad del pipeline.** ¿Las conclusiones se mantienen al cambiar la
métrica de distancia, el agregador de referencias y el detector facial,
manteniendo fijo el modelo FaceNet y el protocolo de evaluación?

Las preguntas P1--P4 son el núcleo geométrico y estadístico. P5 es una
pregunta de robustez del pipeline y no debe confundirse con una comparación de
modelos de reconocimiento.

### 1.3. Enfoque de investigación

El estudio sigue un enfoque **cuantitativo, experimental y comparativo**, con
remuestreo repetido. Para cada identidad se seleccionan `N` imágenes como
referencias y las restantes se reservan como consultas. La misma lógica se
aplica para varios valores de `N`, métricas de distancia, agregadores y
repeticiones, evitando reutilizar una imagen como referencia y consulta dentro
de una misma partición.

El análisis tiene tres niveles:

- **Representación:** extracción de embeddings y construcción de galerías o
  centroides por identidad.
- **Geometría:** distancias intra/inter-identidad, dispersión, margen,
  sensibilidad a outliers y visualizaciones exploratorias.
- **Decisión:** identificación, verificación, ROC/AUC, EER, FPR/FNR y umbrales
  aprendidos únicamente con datos de calibración.

La unidad de resumen debe ser la repetición o la identidad, no cada par como
si fuera independiente. Por ello, los intervalos bootstrap se calculan sobre
repeticiones y las comparaciones estadísticas deben respetar la dependencia
introducida por las imágenes de una misma persona. El resultado principal debe
ser una curva de desempeño frente a `N` con incertidumbre, no una única cifra
aislada.

El diseño también incluye una comparación entre `opencv` y `retinaface`.
Como `MODEL_NAME` permanece en `Facenet`, esta comparación estima la
sensibilidad del pipeline a la detección y alineación del rostro, no la
superioridad de un modelo de reconocimiento sobre otro.

### 1.4. Consideraciones metodológicas

- **Dataset y particiones:** debe confirmarse el número efectivo de identidades
  e imágenes después de las exclusiones. Si el dataset tiene 12 imágenes por
  identidad, los valores altos de `N` dejan pocas consultas y aumentan la
  sensibilidad a la partición.
- **Variabilidad:** iluminación, pose y apariencia pueden aumentar la
  dispersión intra-identidad; un centroide más estable no significa que esa
  variabilidad haya desaparecido.
- **Dependencia estadística:** muchos pares pueden provenir de las mismas
  identidades e imágenes. Los valores `p` deben acompañarse de tamaños de
  efecto e intervalos, y no interpretarse como evidencia suficiente por sí
  solos.
- **Equivalencia:** que una prueba no sea significativa no demuestra que
  `N=6` y `N=10` sean equivalentes. La equivalencia debe evaluarse con un
  margen práctico definido antes del análisis.
- **Umbral:** la estabilización de EER no implica automáticamente la
  estabilización del umbral. Hay que guardar el umbral seleccionado en cada
  repetición y separar calibración de prueba.
- **Métricas:** si los embeddings están normalizados, distancia euclidiana y
  distancia coseno pueden inducir el mismo orden en comparaciones individuales:
  `||x-y||² = 2(1-cos(x,y))`. La normalización de centroides y el agregador
  pueden romper esa equivalencia práctica, por lo que deben documentarse.
- **Generalización:** los intervalos sobre repeticiones describen la
  variabilidad del protocolo, no sustituyen una evaluación con identidades o
  imágenes externas.
- **Reproducibilidad:** cada resultado debe conservar modelo, detector,
  versión de dependencias, semillas, política de detección, contenido del
  dataset y archivos excluidos.

El archivo principal es
[`experimentos_3.py`](./experimentos_3.py). Las funciones y líneas indicadas en
este documento corresponden a la versión actual del archivo; los enlaces con
`#L` funcionan especialmente bien en GitHub o en visores que soportan anclas
de línea.

## 2. Estructura del proyecto

```text
OscarFaceDetectionArticleFinal/
├── experimentos_embeddings.py       # Versión experimental anterior, descartada
├── experimentos_2.py                # Versión experimental anterior, descartada
├── experimentos_3.py                # Experimento relevante y principal
├── requirements.txt                 # Dependencias Python
├── FaceDataset/                     # Dataset grande utilizado recientemente
├── FacesDataSet/                    # Dataset piloto en formato plano
├── resultados/                      # Resultados históricos de versiones anteriores
├── resultados_exp3/                 # Resultado del experimento 3 piloto
├── resultados_exp3_grande/          # Resultado histórico con OpenCV
├── resultados_exp3_grande_retinaface/ # Comparación con RetinaFace
├── resumen_articulo_facenet.md      # Resumen conceptual inicial
├── revision_experimento_3.md        # Revisión metodológica anterior
├── DOCUMENTACION_TECNICA.md        # Este informe
├── README.md
└── OscarInforme (1).pdf
```

Los archivos `experimentos_embeddings.py` y `experimentos_2.py` corresponden a
versiones anteriores que no produjeron resultados satisfactorios. No forman
parte del protocolo ni de las conclusiones de este documento. El análisis
relevante, sus resultados y las referencias de código se basan exclusivamente
en [`experimentos_3.py`](./experimentos_3.py). El dataset contiene imágenes
faciales y debe utilizarse únicamente cuando exista autorización para ello.

## 3. Requisitos

El ambiente requiere Python y las dependencias de
[`requirements.txt`](./requirements.txt):

| Dependencia | Función |
|---|---|
| `deepface` | Interfaz para detectar rostros y obtener embeddings FaceNet. |
| `tensorflow`, `tf-keras` | Ejecución del modelo FaceNet. |
| `opencv-python` | Backend de detección configurado originalmente. |
| `numpy` | Vectores, normalización, semillas y operaciones numéricas. |
| `pandas` | Tablas y archivos CSV. |
| `scipy` | Distancia coseno y funciones científicas. |
| `scikit-learn` | Métricas, ROC/AUC, PCA y t-SNE. |
| `matplotlib`, `seaborn` | Gráficas. |
| `tqdm` | Barras de progreso. |
| `Pillow` | Soporte auxiliar para imágenes. |

En Windows se recomienda crear un ambiente virtual fuera del control de
versiones:

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

La primera ejecución puede descargar el modelo FaceNet y otros recursos de
DeepFace. También se requiere espacio suficiente para el caché de embeddings.

## 4. Datos

### 4.1. Dataset grande

El dataset grande contiene, según los resultados disponibles:

- 75 identidades;
- 898 imágenes;
- 73 identidades con 12 imágenes;
- 2 identidades con 11 imágenes.

El código organiza el dataset mediante
[`list_images_by_person`](./experimentos_3.py#L129). Se aceptan carpetas por
persona y, como alternativa, archivos planos cuyo nombre permite inferir la
identidad. La validación mínima se realiza en
[`validate_dataset`](./experimentos_3.py#L188): una identidad necesita al menos
dos imágenes para mantener una galería y una consulta sin solapamiento.

El archivo `resultados_exp3_grande/experimento3_resumen.json` corresponde a una
ejecución histórica cuyo `dataset_path` era una ruta externa. La carpeta
`FaceDataset/dataset` es la ruta utilizada por la versión actual del código.
Por ello, antes de presentar resultados como finales se debe comprobar que la
ruta, el contenido y el manifiesto de detección correspondan al mismo dataset.

### 4.2. Dataset piloto

`FacesDataSet` contiene el conjunto pequeño utilizado para pruebas iniciales:
aproximadamente 9 identidades y 47 imágenes. Sus resultados se encuentran en
`resultados_exp3` y no deben mezclarse con el experimento grande.

### 4.3. Proceso de generación del dataset

El dataset grande se construye mediante la aplicación de captura ubicada en
[`FaceDataset/face_dataset_app.py`](./FaceDataset/face_dataset_app.py). El
procedimiento de adquisición es el siguiente:

1. Se ejecuta la aplicación desde la carpeta `FaceDataset`:

   ```powershell
   python .\face_dataset_app.py
   ```

2. Se introduce el nombre de una persona. Ese texto se utiliza como etiqueta y
   como nombre de la carpeta donde se almacenarán sus imágenes. La aplicación
   rechaza nombres vacíos, pero la revisión posterior debe confirmar que no
   existan variantes ortográficas de una misma identidad.
3. Se crea `FaceDataset/dataset/<identidad>/` si todavía no existe. La
   aplicación intenta capturar 12 fotografías por identidad.
4. La primera captura válida debe mostrar un rostro frontal detectado por el
   clasificador Haar de OpenCV. Mientras no se capture esa imagen, la tecla
   `ESPACIO` no guarda la fotografía.
5. Después de la imagen frontal se capturan las restantes poses, procurando
   variar orientación, expresión, iluminación y pequeñas condiciones de
   apariencia sin cambiar la identidad. La tecla `ESC` cancela la sesión.
6. Cada imagen se guarda como JPEG con un nombre de la forma:

   ```text
   <identidad>_frontal_1_<AAAAMMDD>_<HHMMSS>_<microsegundos>.jpg
   <identidad>_pose_<n>_<AAAAMMDD>_<HHMMSS>_<microsegundos>.jpg
   ```

   El timestamp evita colisiones entre capturas y conserva información de
   trazabilidad. La etiqueta experimental definitiva se obtiene de la carpeta
   por persona; el nombre del archivo sirve como comprobación adicional.
7. Al terminar una sesión se revisan las imágenes antes de ejecutar el
   experimento: archivo legible, rostro de la identidad correcta, una sola
   persona principal, encuadre útil, iluminación suficiente y ausencia de
   capturas duplicadas o corruptas. La detección de la aplicación es una
   ayuda durante la captura, no sustituye esta revisión humana.

La aplicación incluye dos interfaces equivalentes. Primero intenta mostrar la
ventana de OpenCV; si la ventana no está disponible, utiliza una interfaz
Tkinter con Pillow. Ambas aplican la misma regla de rostro frontal obligatorio,
guardan el mismo formato de archivo y liberan la cámara al finalizar.

#### Inventario y validación antes del experimento

La generación del dataset y la evaluación son etapas distintas. Antes de
extraer embeddings se debe conservar un inventario con, al menos, identidad,
ruta relativa, pose, extensión, tamaño del archivo y estado de revisión. Luego
se ejecuta la validación de
[`experimentos_3.py`](./experimentos_3.py#L129), que agrupa las imágenes por
carpeta y exige al menos dos imágenes por identidad: una referencia y una
consulta. Las imágenes que fallen la detección durante la extracción no deben
reemplazarse silenciosamente; se registran en
`experimento3_detection_failures.json` y se aplican según la política
`DETECTION_FAILURE_POLICY`.

Para documentar una ejecución se recomienda registrar:

- fecha de captura y fecha de procesamiento;
- número de identidades y fotografías por identidad;
- imágenes descartadas y motivo del descarte;
- distribución de poses, iluminación y condiciones de captura;
- versión de Python, dependencias, modelo, detector y semillas;
- ruta exacta del dataset y hash o manifiesto de sus archivos.

Con el inventario disponible, `FaceDataset/dataset` contiene 78 carpetas, de
las cuales 75 tienen imágenes y 3 están vacías. El conjunto efectivo contiene
75 identidades y 898 imágenes: 73 identidades tienen 12 imágenes y 2 tienen
11. Las carpetas vacías no deben contarse como identidades experimentales.
Además, `N=12` no puede dejar una consulta independiente para todas las
identidades con imágenes, por lo que el experimento ajusta los valores
evaluables de `N`. Esta restricción debe mencionarse al interpretar cualquier
resultado.

#### Relación con la validez del estudio

Las fotografías proceden de sesiones de captura organizadas por identidad, por
lo que varias imágenes de una misma persona comparten cámara, entorno y
momento. Esto permite estudiar variabilidad de pose y apariencia dentro de una
identidad, pero limita la generalización a otras cámaras, ambientes o
poblaciones. Además, una imagen frontal detectada por Haar no garantiza que
sea la mejor referencia ni que todas las poses posteriores sean detectables
por el backend usado en FaceNet. El protocolo debe informar por separado:

- imágenes capturadas;
- imágenes legibles e incluidas;
- imágenes excluidas por revisión;
- imágenes excluidas por fallo de detección;
- imágenes finalmente usadas en cada repetición.

No se deben mover, renombrar ni sobrescribir las fotografías originales para
formar particiones. Las particiones de galería y consulta se generan
aleatoriamente a partir de las rutas existentes y las semillas del experimento,
manteniendo la trazabilidad del archivo fuente.

## 5. Configuración principal

La configuración se encuentra al inicio de
[`experimentos_3.py`](./experimentos_3.py#L30):

```python
MODEL_NAME = "Facenet"
DETECTOR_BACKEND = "opencv"
ENFORCE_DETECTION = True
DETECTION_FAILURE_POLICY = "exclude"
N_VALUES = [1, 2, 3, 4, 6, 8, 10, 12]
REPETITIONS = 30
DISTANCE_METRICS = ["cosine", "euclidean"]
GALLERY_AGGREGATORS = ["mean", "min", "median"]
```

El valor `N=12` solo se ejecuta si cada identidad conserva al menos 13
imágenes, porque siempre debe quedar como mínimo una imagen de consulta. En el
dataset grande disponible, el código ajusta automáticamente la lista a:

```text
N = 1, 2, 3, 4, 6, 8, 10
```

El ajuste se realiza en
[`run_experiment`](./experimentos_3.py#L1020).

## 6. Detección, embeddings y backends

FaceNet no compara directamente las imágenes. Primero se localiza el rostro,
se alinea y se transforma en un vector numérico o **embedding**. Ese flujo se
implementa en [`extract_embedding`](./experimentos_3.py#L213):

```python
DeepFace.represent(
    img_path=image_path,
    model_name="Facenet",
    detector_backend=DETECTOR_BACKEND,
    enforce_detection=ENFORCE_DETECTION,
    align=True,
)
```

`DETECTOR_BACKEND` cambia principalmente el **detector facial**, no el modelo
FaceNet. En las dos ejecuciones se mantiene `MODEL_NAME="Facenet"` y se cambia
el detector:

- `opencv`: ejecución original;
- `retinaface`: comparación con un detector generalmente más robusto ante
  variaciones de pose, escala e iluminación, aunque más lento y con requisitos
  adicionales.

La comparación de dos backends permite separar dos preguntas:

1. ¿Cómo se comporta FaceNet con el pipeline original?
2. ¿Cuánto cambia el resultado cuando se mejora la localización del rostro?

No se trata de comparar dos modelos de reconocimiento distintos. Para una
comparación de modelos habría que cambiar `MODEL_NAME`; aquí se conserva
FaceNet para aislar el efecto del detector y del preprocesamiento.

Con `enforce_detection=True`, una imagen sin detección válida no genera un
embedding silencioso. La política actual `exclude` registra el fallo en
[`experimento3_detection_failures.json`](./resultados_exp3_grande/experimento3_detection_failures.json)
y excluye la imagen. Si alguna identidad queda con menos de dos imágenes, el
experimento se detiene. Esta decisión evita mezclar embeddings de rostros
detectados con vectores generados a partir de regiones no verificadas.

El caché se construye en
[`build_or_load_embeddings`](./experimentos_3.py#L225) y se invalida cuando
cambian el dataset, el modelo, el detector, la política de detección o las
rutas de las imágenes.

## 7. Cómo ejecutar la comparación

La ejecución original conserva:

```text
DETECTOR_BACKEND = "opencv"
OUTPUT_DIR = "resultados_exp3_grande"
```

Para RetinaFace, las líneas comentadas de
[`experimentos_3.py`](./experimentos_3.py#L43) pueden activarse:

```python
DETECTOR_BACKEND = "retinaface"
OUTPUT_DIR = "resultados_exp3_grande_retinaface"
```

La carpeta de salida evita mezclar cachés, CSV, JSON y PNG de ambos
experimentos. La metadata de cada resumen conserva el backend utilizado.

También se pueden usar variables de entorno:

```powershell
$env:EXP3_DETECTOR_BACKEND = "retinaface"
$env:EXP3_OUTPUT_DIR = "resultados_exp3_grande_retinaface"
python .\experimentos_3.py
Remove-Item Env:EXP3_DETECTOR_BACKEND
Remove-Item Env:EXP3_OUTPUT_DIR
```

## 8. Flujo del experimento

Para cada combinación de métrica, agregador, `N` y repetición:

1. Se cargan y validan las imágenes por identidad.
2. Se extraen o recuperan los embeddings.
3. Se seleccionan `N` referencias por persona para formar la galería.
4. Las imágenes restantes se convierten en consultas.
5. Cada consulta se clasifica como una identidad conocida.
6. Se calculan distancias a centroides para estudiar la geometría.
7. Se construyen pares positivos y negativos para verificación.
8. Las consultas se separan en calibración y prueba.
9. El umbral de Youden se aprende con calibración.
10. ROC, AUC, EER y accuracy de verificación se calculan en prueba.
11. Los resultados se agregan por repetición y se guardan en CSV, JSON y PNG.

Las semillas se derivan mediante SHA-256 en
[`stable_seed`](./experimentos_3.py#L104), de modo que no dependan de la
aleatorización interna de `hash()` de Python.

## 9. Definiciones esenciales

### Embedding

Vector numérico que representa una imagen facial en un espacio donde imágenes
de la misma identidad deberían quedar relativamente próximas.

### Galería

Conjunto de imágenes de referencia disponibles para reconocer identidades.

### Consulta

Imagen que no se incluye en la galería y cuya identidad se intenta predecir.

### Par positivo

Comparación entre una consulta y una referencia de la misma persona.

### Par negativo

Comparación entre una consulta y una referencia de una persona diferente. En la
versión actual se utilizan todas las referencias negativas disponibles en la
galería; la implementación está en
[`build_verification_scores`](./experimentos_3.py#L464).

### Distancia coseno y euclidiana

La distancia coseno mide diferencia angular entre vectores. La euclidiana mide
la longitud del segmento entre ellos. En ambos casos, valores menores indican
mayor proximidad.

### Agregador

Regla que resume las distancias entre una consulta y varias referencias:

- `mean`: promedio;
- `min`: distancia mínima;
- `median`: mediana.

El agregador interviene en **identificación**, no en la separabilidad por
centroides. Por ello, las filas de separabilidad contienen
`aggregator_applied=False`.

### Identificación y verificación

La identificación responde “¿cuál de las identidades conocidas es?”. La
verificación responde “¿estas dos imágenes son de la misma persona?”. Una
accuracy alta de identificación no implica necesariamente una AUC alta de
verificación, porque son tareas y protocolos distintos.

### AUC, EER y umbral

- **AUC:** área bajo la curva ROC; resume la capacidad de separar pares
  positivos y negativos.
- **EER:** punto aproximado donde la tasa de falsos positivos y la tasa de
  falsos negativos son similares; menor es mejor.
- **Umbral de Youden:** umbral que maximiza `TPR - FPR` en calibración.

## 10. Resultados disponibles

### 10.1. OpenCV

Los resultados históricos están en
[`resultados_exp3_grande`](./resultados_exp3_grande). Para `N=10`, algunos
valores guardados son:

| Configuración | Accuracy | AUC | EER |
|---|---:|---:|---:|
| `cosine` + `min` | 0.843 | 0.760 | 0.310 |
| `cosine` + `mean` | 0.514 | 0.761 | 0.310 |
| `euclidean` + `min` | 0.823 | 0.760 | 0.309 |

El contraste entre `min` y `mean` muestra que la regla de agregación cambia
fuertemente la identificación. No demuestra por sí solo que FaceNet sea mejor
para verificación.

### 10.2. RetinaFace

La comparación se encuentra en
[`resultados_exp3_grande_retinaface`](./resultados_exp3_grande_retinaface).
Para `N=10`, el resumen disponible registra:

| Configuración | Accuracy | AUC | EER |
|---|---:|---:|---:|
| `cosine` + `min` | 0.879 | 0.927 | 0.148 |
| `cosine` + `mean` | 0.766 | 0.927 | 0.148 |
| `euclidean` + `min` | 0.878 | 0.928 | 0.147 |
| `euclidean` + `mean` | 0.785 | 0.928 | 0.147 |

Estos números deben considerarse resultados comparativos del pipeline
RetinaFace y no una prueba de superioridad universal. La comparación final
debe usar el mismo dataset, las mismas semillas, el mismo protocolo y el mismo
criterio de exclusión en ambos backends.

La fuente principal de estos valores es
`experimento3_resumen.json`; los resultados por repetición están en
`experimento3_metrics_por_repeticion.csv`.

## 11. Archivos de resultados

| Archivo | Contenido |
|---|---|
| `experimento3_resumen.json` | Metadata, resumen por configuración y métricas agregadas. |
| `experimento3_metrics_por_repeticion.csv` | Accuracy, precisión, recall y F1 de cada repetición. |
| `experimento3_separabilidad.csv` | Distancias intra/inter, margen y sensibilidad a outliers. |
| `experimento3_convergencia.csv` | Dispersión intra-centroide y pruebas estadísticas agrupadas. |
| `experimento3_detection_failures.json` | Imágenes no detectadas, errores y política aplicada. |
| `embeddings_facenet_cache.json` | Caché técnico de embeddings; no es un resultado estadístico. |

## 12. Por qué se generan tantas gráficas

Cada gráfica responde a una pregunta distinta. El conjunto evita reducir el
experimento a una única métrica que podría ocultar efectos importantes:

- la accuracy muestra clasificación;
- la ROC muestra separación entre pares;
- la EER muestra el equilibrio de errores;
- las curvas de margen muestran geometría;
- los heatmaps comparan distancias y agregadores;
- las matrices de confusión muestran qué identidades se confunden;
- PCA y t-SNE ofrecen una vista exploratoria, no una prueba estadística.

Las gráficas se generan en
[`run_experiment`](./experimentos_3.py#L1285) y las funciones individuales se
encuentran en el bloque de visualización de
[`experimentos_3.py`](./experimentos_3.py#L650).

## 13. Interpretación de cada gráfica

| Gráfica | Qué representa | Cómo interpretarla |
|---|---|---|
| `exp3_accuracy_vs_n_*` | Accuracy media al aumentar `N`. | Una curva ascendente indica mejora de identificación. Las barras muestran variabilidad entre repeticiones. |
| `exp3_eer_vs_n_*` | EER según `N`. | Descenso indica menor error de verificación. Debe revisarse junto con sus intervalos. |
| `exp3_roc_por_n_*` | TPR frente a FPR para cada `N`. | Curvas más cercanas a la esquina superior izquierda y AUC mayor indican mejor separación de pares. |
| `exp3_margin_vs_n_*` | `inter - intra`. | Margen positivo y creciente favorece separación, pero no prueba por sí solo mejor identificación. |
| `exp3_intra_violin_*` | Distribución de distancias intra por `N`. | Distribuciones más bajas o compactas indican consultas más próximas a su centroide. |
| `exp3_outlier_sensitivity_*` | Razón entre máxima y mediana distancia intra. | Valores altos indican sensibilidad a consultas atípicas. |
| `exp3_heatmap_accuracy_N*.png` | Accuracy por métrica y agregador para un `N`. | Permite detectar qué combinación es responsable de una mejora. |
| `exp3_heatmap_eer_N*.png` | EER por métrica y agregador. | Permite comparar verificación, aunque el agregador no necesariamente participa en esta parte. |
| `exp3_convergencia_centroide_*` | Variación de las distancias al centroide. | Una disminución sugiere estabilización de la representación agregada. |
| `exp3_confusion_*` | Identidad real frente a identidad predicha. | Las celdas fuera de la diagonal muestran confusiones sistemáticas. |
| `exp3_pca.png` | Proyección lineal de embeddings a dos componentes. | Separaciones visibles son descriptivas; la ausencia de separación en dos componentes no prueba fracaso en el espacio completo. |
| `exp3_tsne.png` | Proyección no lineal orientada a vecindades. | Los grupos cercanos son exploratorios y dependen de la semilla y los parámetros de t-SNE. |

Las versiones actuales de PCA y t-SNE muestran los puntos con transparencia,
marcan el centroide de cada identidad y usan etiquetas cortas (`I01`, `I02`,
...). La correspondencia se guarda en:

```text
exp3_pca_identity_labels.csv
exp3_tsne_identity_labels.csv
```

Las coordenadas completas se encuentran en
`exp3_pca_coordinates.csv` y `exp3_tsne_coordinates.csv`.

### 13.1. Cómo leer las curvas

Las gráficas deben leerse comparando simultáneamente el eje horizontal (`N`),
la tendencia central y la variabilidad. No basta con que una línea termine más
arriba: hay que comprobar si la diferencia es consistente entre repeticiones y
si los intervalos de confianza se separan.

#### Accuracy frente a `N`

- **Curva ascendente y con incrementos cada vez menores:** indica que más
  referencias ayudan a la identificación, pero que aparece saturación. Es el
  patrón compatible con un tamaño de galería eficiente.
- **Curva ascendente sin saturación visible:** el máximo `N` evaluado todavía
  podría ser insuficiente para identificar un punto de rendimientos
  decrecientes. No permite afirmar que el último valor sea óptimo.
- **Curva plana:** añadir referencias no cambia sustancialmente la
  identificación bajo ese detector, métrica y agregador.
- **Curva irregular o con descensos:** el efecto de `N` puede depender de la
  selección de imágenes, del pequeño número de consultas restantes o de la
  variabilidad del detector. Debe revisarse la dispersión por repetición antes
  de atribuirlo a una propiedad del modelo.
- **Intervalos muy superpuestos:** la diferencia visual no basta para afirmar
  una mejora. Debe analizarse la diferencia emparejada entre repeticiones.

En los resultados disponibles, la accuracy de identificación crece claramente
con `N` para el agregador `min`. Con RetinaFace y distancia coseno pasa de
aproximadamente `0.635` en `N=1` a `0.844` en `N=6` y `0.879` en `N=10`.
Con OpenCV pasa aproximadamente de `0.479` a `0.787` y `0.843`. Esto apoya la
idea de que más referencias ayudan a la identificación, aunque el aumento
entre `N=6` y `N=10` todavía no es cero y no demuestra que `N=6` sea
equivalente a `N=10`.

#### ROC y AUC

- **Curva más cercana a la esquina superior izquierda:** mejor separación
  entre pares positivos y negativos.
- **AUC cercana a `0.5`:** comportamiento similar al azar.
- **AUC claramente mayor que `0.5`:** existe capacidad de ordenamiento, pero
  la utilidad práctica depende del umbral y de los costos de error.
- **AUC estable mientras la accuracy aumenta:** la representación ya separa
  razonablemente los pares, pero disponer de más referencias mejora la regla
  de identificación de una galería concreta; no son resultados
  contradictorios.
- **AUC que aumenta con `N`:** las referencias adicionales mejoran también la
  separabilidad de verificación. Debe comprobarse que el cambio supere la
  variabilidad de las repeticiones.

En los resultados actuales, AUC permanece cerca de `0.76` con OpenCV y cerca
de `0.93` con RetinaFace a lo largo de los valores de `N`. Por tanto, el
efecto más visible de aumentar `N` aparece en identificación, mientras que la
calidad de separación de pares cambia poco. La diferencia entre backends es
mucho más marcada en verificación que el efecto de `N` dentro de cada backend.

#### EER frente a `N`

- **EER descendente:** disminuye el error de verificación y hay evidencia de
  mejora en la decisión binaria.
- **EER plana:** aumentar `N` no cambia de forma relevante el equilibrio entre
  falsos positivos y falsos negativos.
- **EER ascendente:** el resultado puede deberse a variabilidad muestral,
  selección de consultas o a una peor calibración; no debe interpretarse
  automáticamente como que más referencias perjudican al modelo.
- **EER estable y umbral estable:** hay evidencia más completa de saturación.
  Si solo EER es estable, no puede afirmarse que el umbral se haya estabilizado.

La EER disponible se mantiene aproximadamente entre `0.147` y `0.150` con
RetinaFace, y entre `0.308` y `0.314` con OpenCV. Esto sugiere una mejora
importante asociada al detector en este experimento, pero una influencia
pequeña de `N` sobre la verificación. La interpretación debe acompañarse de
los intervalos y de los umbrales por repetición.

#### Margen inter--intra

- **Margen positivo:** en promedio, las distancias entre identidades son
  mayores que las distancias dentro de una identidad.
- **Margen creciente:** la separación promedio mejora al aumentar `N`.
- **Margen positivo pero plano:** existe separación, pero más referencias no
  la amplían de manera apreciable.
- **Margen negativo o con gran solapamiento:** la geometría no separa bien las
  identidades bajo esa configuración.

El margen es una estadística resumida. Un margen positivo puede coexistir con
muchos errores si las distribuciones tienen colas o solapamiento importante.
Por eso debe leerse junto con violines, cuantiles, AUC y matrices de confusión.

#### Violines intra-identidad y convergencia del centroide

- **Distribución que se desplaza hacia abajo:** las consultas están más cerca
  de la representación de su identidad.
- **Distribución más estrecha:** hay menor variabilidad entre repeticiones o
  consultas, según la unidad usada por la gráfica.
- **Cola superior larga:** existen imágenes atípicas; conviene revisar pose,
  iluminación, calidad de captura y detección.
- **Centroide que se estabiliza pero distribución intra no baja:** la media de
  referencias se estima con más estabilidad, pero la variabilidad natural de
  las imágenes sigue presente.
- **Dispersión que baja solo porque quedan pocas consultas:** el aparente
  beneficio puede ser un efecto del tamaño de muestra. Debe informarse cuántas
  consultas quedan para cada `N`.

#### Heatmaps

Un heatmap debe compararse por filas y columnas, no solo buscando el color más
extremo:

- en accuracy, valores mayores son mejores;
- en EER, valores menores son mejores;
- una mejora localizada en `min` indica dependencia de la regla de
  identificación, no necesariamente del embedding;
- colores similares entre coseno y euclidiana son esperables si los embeddings
  están normalizados;
- una configuración que gana en accuracy pero pierde en EER puede estar
  optimizando identificación y no verificación. Deben reportarse como
  resultados distintos, no promediarse en una única conclusión.

En los resultados actuales, `min` supera ampliamente a `mean` en accuracy de
identificación para `N=10` (aproximadamente `0.843` frente a `0.514` con
OpenCV y `0.879` frente a `0.766` con RetinaFace), mientras que AUC y EER son
prácticamente iguales entre agregadores. Esto indica que el agregador afecta
principalmente la identificación, tal como establece el diseño del código,
pero no constituye evidencia de que `min` sea universalmente mejor.

#### Matrices de confusión

- **Diagonal dominante:** la mayoría de las consultas se asignan
  correctamente.
- **Una celda fuera de la diagonal repetida:** posible confusión sistemática
  entre dos identidades o un problema específico de las imágenes.
- **Errores concentrados en una fila:** una identidad tiene consultas difíciles
  o una galería poco representativa.
- **Errores repartidos:** puede existir una limitación general del pipeline.

La matriz debe normalizarse o acompañarse de conteos, porque las diferencias en
el número de consultas pueden hacer que una celda grande parezca más grave.
Una confusión visual no demuestra similitud física entre personas; también
puede reflejar iluminación, pose, o fallos de detección y alineación.

#### PCA y t-SNE

- **Grupos separados en PCA:** evidencia descriptiva de separación en las dos
  componentes mostradas, no una prueba en el espacio completo.
- **Grupos separados en t-SNE pero no en PCA:** puede existir estructura local,
  aunque t-SNE puede crear separación visual por su objetivo de preservar
  vecindades.
- **Grupos mezclados en ambas:** señal de dificultad exploratoria, pero no
  permite concluir por sí sola que la clasificación fallará.
- **Forma o agrupación que cambia entre ejecuciones:** revisar semilla y
  parámetros; no tratar la figura como evidencia robusta.

### 13.2. Lectura integrada de los resultados actuales

La interpretación más defendible del experimento disponible es la siguiente:

1. **El número de referencias beneficia principalmente a la identificación.**
   La accuracy aumenta de forma marcada desde `N=1` hasta `N=10`, sobre todo
   con `min`. El incremento continúa después de `N=6`, por lo que los datos
   disponibles no justifican declarar `N=6` como óptimo o equivalente a `N=10`.
2. **La verificación parece estar dominada por el detector facial.** RetinaFace
   obtiene AUC aproximadamente `0.927` y EER aproximadamente `0.148`,
   mientras OpenCV obtiene AUC aproximadamente `0.760` y EER aproximadamente
   `0.310` en `N=10`. Esto es evidencia a favor del pipeline con RetinaFace en
   el dataset y protocolo evaluados, no una generalización universal.
3. **El agregador cambia la tarea de identificación más que la verificación.**
   `min` mejora la selección de identidad, pero los valores de AUC y EER son
   similares entre agregadores porque la separabilidad se calcula sin aplicar
   ese agregador.
4. **No debe resumirse el estudio con una única métrica.** Una conclusión
   completa debe indicar simultáneamente detector, `N`, distancia, agregador,
   tarea, métrica, intervalo y número de consultas.

La redacción de resultados debería seguir esta secuencia: describir el patrón,
cuantificarlo, indicar su incertidumbre y luego explicar qué hipótesis apoya o
no apoya. Por ejemplo: “La accuracy aumentó de X a Y al pasar de `N=1` a
`N=10`, mientras AUC permaneció aproximadamente constante; esto sugiere una
mejora de identificación por la construcción de la galería, no necesariamente
una mejora de separabilidad de pares”. Deben evitarse frases como “el modelo
converge” o “`N=6` es óptimo” si no se ha evaluado formalmente la convergencia o
la equivalencia.

## 14. Gráficas prioritarias

Para una lectura rápida, el orden recomendado es:

1. `experimento3_resumen.json`, para conocer el dataset, backend y métricas.
2. `exp3_accuracy_vs_n_*`, para estudiar identificación.
3. `exp3_roc_por_n_*` y `exp3_eer_vs_n_*`, para verificación.
4. `exp3_margin_vs_n_*` y `exp3_convergencia_centroide_*`, para geometría.
5. Matrices de confusión, para localizar identidades problemáticas.
6. PCA y t-SNE, como material visual exploratorio.

PCA y t-SNE no deben utilizarse como evidencia principal de rendimiento. La
conclusión debe basarse primero en las métricas tabulares, sus intervalos y la
comparación por repetición.

## 15. Estadística y reproducibilidad

El experimento utiliza 30 repeticiones por combinación. La separabilidad se
resume por identidad y posteriormente por repetición, evitando tratar todos los
pares derivados de una misma identidad como observaciones independientes. La
prueba de inversión de signos y la corrección Benjamini–Hochberg se calculan
en [`statistical_test_intra_inter`](./experimentos_3.py#L590).

Los intervalos bootstrap se calculan sobre repeticiones. Por tanto, describen
la variabilidad del protocolo de remuestreo y no sustituyen una evaluación con
identidades nuevas o un conjunto externo.

## 16. Límites de interpretación

Los resultados no permiten afirmar, sin análisis adicional, que:

- `N=6` sea óptimo o equivalente a `N=10`;
- un backend sea universalmente superior;
- una proyección 2D demuestre separabilidad en el espacio original;
- una AUC cercana a cierto valor sea suficiente para producción;
- una accuracy de identificación determine por sí sola la calidad de
  verificación;
- los intervalos bootstrap representen toda la población de posibles
  identidades;
- `min` sea siempre preferible a `mean` o `median`.

La comparación entre backends debe reportar también imágenes excluidas,
tiempo de ejecución, detector, modelo, caché utilizado y contenido exacto del
dataset.

## 17. Sugerencias para fortalecer el aporte matemático

Las siguientes extensiones pueden convertir el estudio de una comparación
experimental en una contribución matemática más explícita. Deben presentarse
como resultados demostrados o como trabajo futuro según la evidencia
disponible.

### 17.1. Definir formalmente la representación de una identidad

Sea `x_ij` el embedding de la imagen `j` de la identidad `i`, y sea

```text
mu_i(N) = (1/N) sum_{j=1}^N x_ij
```

el centroide de la galería. Conviene especificar si el centroide se normaliza
después del promedio y definir la distancia de una consulta `x` a la identidad
mediante `d(x, mu_i(N))`. Esto separa matemáticamente la variabilidad de las
imágenes de la incertidumbre de estimar el centroide.

### 17.2. Medir convergencia y rendimiento marginal

Además de graficar una métrica frente a `N`, se puede definir el cambio
incremental:

```text
Delta_N = M(N+1) - M(N)
```

para una métrica `M`, y estudiar si `Delta_N` tiende a cero. También puede
definirse un tamaño de galería recomendado como el menor `N` que satisface
simultáneamente un margen de desempeño y una estabilidad estadística
previamente fijados.

### 17.3. Separar dispersión, separación y riesgo de decisión

El margen `inter - intra` es útil, pero puede ocultar solapamiento entre
distribuciones. El aporte sería más sólido si reportara, para cada `N`,
cuantiles, tamaños de efecto e intervalos de confianza, además de AUC/EER.
Una formulación complementaria es el riesgo esperado:

```text
R(tau) = c_FN * FNR(tau) + c_FP * FPR(tau)
```

donde los costos `c_FN` y `c_FP` deben declararse. Así, el umbral deja de ser
solo un valor optimizado por Youden y se interpreta según una función de
pérdida explícita.

### 17.4. Modelar la curva de saturación

Si los resultados muestran rendimientos decrecientes, puede ajustarse un
modelo parsimonioso, por ejemplo una curva exponencial de saturación:

```text
M(N) = M_inf - a exp(-bN)
```

o una ley de potencia. El ajuste debe incluir incertidumbre, validación y
comparación con un modelo nulo o lineal. La constante `b` podría interpretarse
como una tasa de estabilización, pero solo si el ajuste es adecuado y no se
extrapola más allá del rango observado.

### 17.5. Tratar la selección de referencias como un problema de estimación

Las 30 repeticiones pueden analizarse como realizaciones de un estimador
`mu_i(N)`. Sería valioso comparar el sesgo y la varianza del centroide, o
estudiar cómo cambia la distancia esperada de una consulta al centroide al
aumentar `N`. Este análisis debe distinguir entre imágenes intercambiables y
casos con cambios temporales, pose o iluminación estructurados.

### 17.6. Comparar `N=6` y `N=10` mediante equivalencia

Para sostener una afirmación de equivalencia, se debe fijar un margen
`epsilon` con significado práctico y construir un intervalo de confianza para
la diferencia emparejada:

```text
M(10) - M(6)
```

El procedimiento debe respetar las mismas semillas o particiones cuando el
contraste sea emparejado. Reportar solo `p > 0.05` no es suficiente.

### 17.7. Resultado matemático mínimo recomendado

Como fortalecimiento realista, el artículo debería incluir al menos:

1. una definición formal del centroide y de las distancias intra/inter;
2. una definición de estabilidad o rendimiento marginal en función de `N`;
3. un criterio reproducible para seleccionar el `N` recomendado;
4. intervalos de incertidumbre y un análisis de equivalencia para las
   comparaciones clave;
5. un teorema, proposición o derivación verificable solo si sus supuestos se
   cumplen, por ejemplo la equivalencia entre distancia coseno y euclidiana
   para embeddings unitarios.

Si los datos no permiten una demostración general, es preferible presentar
estas formulaciones como un marco estadístico del experimento y no declarar un
teorema universal sobre FaceNet.
