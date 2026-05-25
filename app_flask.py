# ============================================================
# app_flask.py
# Backend Flask - FractureDetect AI
# Modelos: deteccion fractura + parte del cuerpo MURA
# Ejecutar con: python app_flask.py
# ============================================================

import os
import json
import base64
import numpy as np
from io import BytesIO
from PIL import Image
from flask import Flask, request, jsonify, render_template
from chatbot_nlp import chatbot

app = Flask(__name__)

BASE = os.path.dirname(os.path.abspath(__file__))

import tensorflow as tf

print("Cargando modelos...")

# modelo 1 - fractura vs normal
modelo1  = tf.keras.models.load_model(os.path.join(BASE, 'mejor_modelo.keras'))
meta1    = json.load(open(os.path.join(BASE, 'model_metadata.json')))
indices1 = meta1.get('class_indices', {'fractured': 0, 'not fractured': 1})

# modelo 3 - parte del cuerpo MURA
modelo3  = tf.keras.models.load_model(os.path.join(BASE, 'modelo_mura_final.keras'))
meta3    = json.load(open(os.path.join(BASE, 'metadata_mura.json')))
indices3 = meta3.get('class_indices', {})
clases3  = meta3.get('clases', [])

print("Modelos cargados correctamente")

# ============================================================
# PREDICCION
# ============================================================

def preprocesar(imagen):
    img = imagen.convert('RGB').resize((224, 224))
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)

def predecir_fractura(imagen):
    arr          = preprocesar(imagen)
    score        = float(modelo1.predict(arr, verbose=0)[0][0])
    idx_fractura = indices1.get('fractured', 0)
    prob_frac    = score if idx_fractura == 1 else 1.0 - score
    prob_norm    = 1.0 - prob_frac
    es_fractura  = prob_frac >= 0.5
    confianza    = prob_frac * 100 if es_fractura else prob_norm * 100
    return {
        'fractura_detectada': bool(es_fractura),
        'confianza'         : round(confianza, 2),
        'prob_fractura'     : round(prob_frac * 100, 2),
        'prob_normal'       : round(prob_norm * 100, 2),
    }

def predecir_parte(imagen):
    arr   = preprocesar(imagen)
    probs = modelo3.predict(arr, verbose=0)[0]
    idx   = int(np.argmax(probs))
    clase = next((n for n, i in indices3.items() if i == idx),
                 clases3[idx] if idx < len(clases3) else "Desconocido")
    return {
        'parte'    : clase,
        'confianza': round(float(probs[idx]) * 100, 2),
        'todas'    : {n: round(float(probs[i]) * 100, 2) for n, i in indices3.items()}
    }

# ============================================================
# RUTAS
# ============================================================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analizar', methods=['POST'])
def analizar():
    try:
        data      = request.get_json()
        img_data  = data['imagen'].split(',')[1]
        img_bytes = base64.b64decode(img_data)
        imagen    = Image.open(BytesIO(img_bytes))

        res1 = predecir_fractura(imagen)
        res3 = None

        if res1['fractura_detectada']:
            res3 = predecir_parte(imagen)

        respuesta_auto = chatbot.responder(
            "que resultado dio el modelo",
            res1, None, res3
        )

        return jsonify({
            'success'       : True,
            'modelo1'       : res1,
            'modelo3'       : res3,
            'respuesta_chat': respuesta_auto
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/chat', methods=['POST'])
def chat():
    try:
        data      = request.get_json()
        pregunta  = data.get('pregunta', '')
        res1      = data.get('resultado1')
        res3      = data.get('resultado3')
        respuesta = chatbot.responder(pregunta, res1, None, res3)
        return jsonify({'success': True, 'respuesta': respuesta})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
