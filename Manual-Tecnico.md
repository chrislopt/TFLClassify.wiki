# Manual Tecnico - Find cat 🐱

## 1.Teoría


### 1.0 Clasificación de imágenes

![](https://lh3.googleusercontent.com/ieYnVYxQ0WfQmN42iOboaZW0dQlw3AyVEy0j5uDd97pvvY58aS-a6Cmp0kgssF4ZKx_xox-5uagxlek7byr_PZDps94DjBjmZtHD9neu1vTGQ2ycPJ3QBvDhDl0WdJ2cKs1zfUKrKHvHy07Evg-dKtr3fFPu0fqfNrpMLuGMWX60gQ9eSkx-Gz49ugHfAQcwo4ktPx0X4upoZxpLlCF9dQioPE3rOZepC2nxR6NnBCgQfQRMyoLv3nDPApLOPTD2WJCUwNuhEtvj_JSGa5r93V2QjPdmPcf4dJ-A5i6ijcT19JdKdMtQD9_Z0lczfC1IM1lZ3E-onlUbhaL7PyEWd2pXOaOe1M0mDTKxqPNB32fh8vbbs5hmTJWwqCmhywSu9UCaClFHGhWgtUInQC44L6Y-lN_rfKTPTLMlA71jZ_0hOVxHI-qzKKrZXPU-xtcFWy3sL5hNbEaSepxoLgByNOg2vvKJ7fy9m02cv34cQuwHSMm5sNmotqBYOYQIPWAr8i_liAzhOlSET6edXsIq_iHqRc0UO3ikQAUtcaDdpKeOxOLlq7Il7A64jAq413YlTjLt78sl6Vqa_Z-jYjTbju4t23PoBhOgcC9RfI0bQT6MtmDgm3DcVo6ELJlLtwNOShF_qWc7lQL-Wv7sWZUSA92cHIsVXSii3jLibH4uPfXcrdIXk5e1C1J6nlWUzJayaiOAaY-8QXeI7qeEK_VIS5E0aYlqVkBObPDO7dvFOCGbzzNnMEqR48h33xzCptsQz9HHNuCTkibLDhDUAUcifvdj6_RBEC3QDZyrMKyo3IjK993Ur7xnIIWev0GZTmuEM9MXYwbE7D6e5lvTT3TY7XSUHARrlMf5GNFiomYq=w439-h220-no?authuser=0)

Las aplicaciones móviles son unas de las fuentes mas importantes de obtención de datos gracias a la cantidad de sensores con los que cuenta, por lo cual se usan ampliamente para poder alimentar aplicaciones de deep learning. Sin embargo hasta ahora, los dispositivos móviles no habían sido capaces de ejecutar aplicaciones de deep learning ya que normalmente eran ejecutadas en ambientes con GPUs de gran rendimiento en plataformas cloud.

La clasificación de imágenes es un problema matemático supervisado: Al seleccionar un conjunto de categorías objetivo (objetos para reconocer en una imagen) y entrenar dicho modelo para que reconozca estas categorías usando ejemplos de imágenes que están categorizadas. Los primeros modelos de visión artificial alimentaban el modelo con datos de píxeles sin procesar. Sin embargo, los metadatos de píxeles por sí solos no brindan una representación suficientemente estable para adaptarse a las muchas formas diferentes de los objetos capturados en una imagen. La posición del objeto, si esta volteado, si tiene zoom, el fondo detrás de él, la luz ambiental, el ángulo de la cámara, si el objeto esta desenfocado o no y la distancia focal causan fluctuaciones en los datos de píxeles sin procesar; Estas diferencias son enorme para corregirlas calculando un promedio ponderado de los valores RGB de un píxel.


### 1.1 Google Colab
Google Colaboratory (tambien conocido como Colab) es un entorno gratuito para portátiles Jupyter que se ejecuta en la nube y almacena sus portátiles en Google Drive. Colab fue originalmente un proyecto interno de Google; se hizo un intento de abrir todo el código y trabajar más directamente en sentido ascendente, lo que condujo al desarrollo de la extensión de Google Chrome "Open in Colab", pero esto finalmente terminó y el desarrollo de Colab continuó internamente. A partir de octubre de 2019, la interfaz de usuario de Colaboratory solo permite la creación de cuadernos con kernels de Python 2 y Python 3; sin embargo, un portátil existente cuya especificación de kernel sea IR o Swift también funcionará, ya que tanto R como Swift están instalados en el contenedor.

### 1.2 Ventajas Google Colab
Colab, te permite programar y ejecutar Python en tu navegador con las siguientes ventajas:

* No requiere configuración
* Da acceso gratuito a GPUs
* Permite compartir contenido fácilmente
* Colab puede facilitar tu trabajo, ya seas estudiante, científico de datos o investigador de IA.

### 1.3 Limites de recurso Google Colab
Los recursos de Colab no están garantizados ni son ilimitados, y los límites de uso a veces varían. Estas restricciones son necesarias para que Colab pueda ofrecer recursos sin coste adicional. 

A los usuarios que quieran disfrutar de un acceso más fiable a mejores recursos puede que les interese suscribirse a Colab Pro.

Para poder ofrecer recursos informáticos sin coste adicional, Colab necesita tener flexibilidad para ajustar los límites de uso y la disponibilidad de hardware sobre la marcha. Los recursos disponibles en Colab pueden variar con el tiempo para adaptarse a las fluctuaciones de la demanda, así como para atender el crecimiento general y otros factores.

Es posible que algunos usuarios quieran superar los límites de recursos que permite Colab. Colab Pro y Pro+ proporcionan acceso prioritario a GPUs más rápidas, cuadernos de mayor duración y más memoria. Nuestro objetivo a largo plazo es seguir ofreciendo una versión sin coste adicional de Colab mientras continuamos creciendo de una manera sostenible para satisfacer las necesidades de nuestros usuarios.

### 1.4 TensorFlow Lite
TensorFlow Lite tiene API para aplicaciones móviles o dispositivos integrados para generar e implementar modelos de TensorFlow. Estos modelos están comprimidos y optimizados para ser más eficientes y tener un mayor rendimiento en dispositivos de menor capacidad.

### 1.5 Ventajas TensorFlow Lite
* Ligero: Permite la inferencia de modelos de aprendizaje automático en el propio dispositivo con un tamaño binario pequeño y un arranque / inicialización rápidos.
* Multiplataforma: Está diseñado para ejecutarse en muchas plataformas diferentes, empezando por Android e iOS.
* Rápido: Ha sido optimizado para dispositivos móviles, incluyendo unos tiempos de carga del modelo considerablemente mejores y compatibilidad con aceleración de hardware.

### 1.6 Desventajas TensorFlow Lite
* Es necesario reformatear el nombre de carpetas e imagenes para que tengan un orden en concreto (si se ocupa Google Golab).

### 2. Requisitos y Dependencias en el notebook de Colab
### 2.0 Prerequisitos
Para ejecutar este ejemplo, primero debemos hacer una copia de este cuaderno.

[Cats Classification](https://colab.research.google.com/drive/1ACw_EGSvVIk4MZ6xQTpBs44Dfs-m4_mH#scrollTo=Gb7qyhNL1yWt)
Haz clic en "Copiar a Drive" en la parte superior de este cuaderno.
#### 2.1 Requisitos de hardware

No se necesita ningún hardware en particular: todo se puede completar con Google Colab en el navegador.

#### 2.2 Dependencias
Las dependencias e imports en el notebook de Google Colab son:


``!pip install -q tflite-model-maker``

``!sudo apt-get install libportaudio2``

``!pip install sounddevice``

``import sounddevice as sd``

``from tflite_model_maker import image_classifier``

``from tflite_model_maker.image_classifier import DataLoader``


#### 2.2 Dependencias en el proyecto Android 
En la aplicación mobil se importaran las siguientes librerias

`import org.tensorflow.lite.examples.classification.activities.RazaActivity`

`import org.tensorflow.lite.examples.classification.ml.CatsModel`

`import org.tensorflow.lite.examples.classification.ui.RecognitionAdapter`

`import org.tensorflow.lite.examples.classification.util.YuvToRgbConverter`

`import org.tensorflow.lite.examples.classification.viewmodel.Recognition`

`import org.tensorflow.lite.examples.classification.viewmodel.RecognitionListViewModel`

`import org.tensorflow.lite.gpu.CompatibilityList`

`import org.tensorflow.lite.support.image.TensorImage`

`import org.tensorflow.lite.support.model.Model`




Y en el graddle de la app del proyecto se deben importar

`implementation 'org.tensorflow:tensorflow-lite-support:0.1.0-rc1'`

`implementation 'org.tensorflow:tensorflow-lite-gpu:2.3.0'`

`implementation 'org.tensorflow:tensorflow-lite-metadata:0.1.0-rc1'`


O su respectiva versión superior

### 3. Implentación en Colab y Android Studio
#### 3.1 Modelo en Colab

Previamente subido el .zip de las imagenes con el dataset modificado de Gatos de [CatsBreedsDataset](https://www.kaggle.com/datasets/ma7555/cat-breeds-dataset)

Sincronizar drive en google colab


`from google.colab import drive `

`drive.mount('/content/drive')`


Descomprimir la carpeta con las imágenes

`!unzip "/content/drive/MyDrive/Notas de Play Libros/images.zip" -d "/content" `


Ubicar image_path con la ruta de nuestra carpeta descomprimida

`image_path = '/content/images'`


Cargar y dividir en data de entrenamientos y de prueba

`data = DataLoader.from_folder(image_path)`

`datos_entrenamiento, datos_pruebas = datos['train_data'], datos['test_data']`

`data = DataLoader.from_folder(image_path)`

`train_data, test_data = data.split(0.9)`


Luego se utliza el metodo create de la libreria

`tflite_model_maker.image_classifier `

y se pasa como parametros el numero de epochs en este caso se entrena con 50 epochs.


`model = image_classifier.create(train_data, epochs=50)`

Se evalua el modelo.

`loss, accuracy = model.evaluate(test_data)`

Se exporta el modelo Tensorflow Lite

`model.export(export_dir='.')`

Por ultimo, se descarga el modelo entrenado


`from google.colab import files`

`files.download('model.tflite') `