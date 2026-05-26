FractureDetect AI

Sistema Inteligente de Detección de Fracturas Óseas y Asistente Médico con Inteligencia Artificial

![Python](https://img.shields.io/badge/Python-3.11-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-DeepLearning-orange)
![Flask](https://img.shields.io/badge/Flask-WebApp-black)
![AI](https://img.shields.io/badge/AI-Medical-green)
![Status](https://img.shields.io/badge/Status-Completed-success)

---

 Descripción

FractureDetect AI es una plataforma médica inteligente desarrollada con Deep Learning para el análisis de radiografías óseas.

El sistema permite:

*  Detectar fracturas óseas
*  Analizar imágenes radiográficas
*  Clasificar regiones anatómicas (7 clases )
*  Integrar un chatbot médico inteligente
*  Realizar predicciones en tiempo real
*  Visualizar resultados clínicos modernos

El modelo fue entrenado utilizando el dataset MURA v1.1 de Stanford mediante técnicas de Transfer Learning y Fine Tuning con MobileNetV2.

---

 Tecnologías Utilizadas

* Python
* Flask
* TensorFlow / Keras
* MobileNetV2
* OpenCV
* NumPy
* HTML / CSS / JavaScript
* NLP Chatbot
* Bootstrap

---

 Inteligencia Artificial

El modelo implementa:

* Transfer Learning
* Fine Tuning en 2 fases
* Data Augmentation
* Clasificación multiclase
* Redes Neuronales Convolucionales (CNN)

Arquitectura utilizada:

```python
MobileNetV2 + Dense Layers + Dropout
```

---

Dataset utilizado:

### MURA v1.1 — Stanford University

 Características del Sistema

✅ Detección de fracturas óseas
✅ Interfaz médica moderna
✅ Dashboard clínico interactivo
✅ Análisis de radiografías
✅ Chatbot médico integrado
✅ Predicción en tiempo real
✅ Sistema basado en IA

---

## 📸 Capturas del Sistema

### Dashboard Principal
<img width="1256" height="705" alt="image" src="https://github.com/user-attachments/assets/5d9e9242-6cf7-453b-99b3-319212f6ac2b" />


### Resultado del Análisis
<img width="1220" height="640" alt="image" src="https://github.com/user-attachments/assets/3381946c-760f-4e75-ba60-296a8585b775" />


---

## Instalación

```bash
git clone https://github.com/AlejitoB/FractureDetectAI.git

cd FractureDetectAI

pip install -r requirements.txt

python app.py
```

---

##  Entrenamiento del Modelo

El modelo fue entrenado utilizando:

* Dataset MURA Stanford
* GPU Google Colab T4
* TensorFlow
* MobileNetV2
* Fine Tuning
* Data Augmentation

---

##  Chatbot Médico

El sistema incluye un chatbot inteligente capaz de:

* responder preguntas médicas básicas
* orientar al usuario
* asistir durante el análisis radiológico
* mejorar la experiencia clínica del sistema

---

##  Estructura del Proyecto

```txt
FractureDetectAI/
│
├── app.py
├── chatbot_nlp.py
├── requirements.txt
├── README.md
│
├── modelo/
├── static/
├── templates/
├── entrenamiento/
└── dataset/
```

---

 Autor

Robert Alejandro Beru Patiño
Ingeniería de Sistemas

---


Optimizado para futuras mejoras clínicas e integración con IA médica avanzada.
Se espera complementar con mas tipos de fracturas oseas y etiquetado con YOLOv8 : )
