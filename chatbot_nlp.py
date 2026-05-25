# ============================================================
# chatbot_nlp.py
# Chatbot con NLP usando sentence-transformers
# Encuentra la respuesta mas similar semanticamente
# a la pregunta del usuario
# ============================================================

from sentence_transformers import SentenceTransformer, util
import torch

# ============================================================
# BASE DE CONOCIMIENTO MEDICO
# cada entrada tiene: pregunta de referencia + respuesta
# el transformer busca la mas similar a lo que pregunta el usuario
# ============================================================

BASE_CONOCIMIENTO = [

    # fractura por impacto
    {
        "pregunta": "que es una fractura por impacto o conminuta",
        "respuesta": (
            "Fractura por Impacto\n\n"
            "Es causada por una fuerza directa de alta energia sobre el hueso. "
            "Incluye fracturas conminutas (el hueso se fragmenta), por compresion y por aplastamiento.\n\n"
            "Causas: accidentes de transito, caidas de gran altura, golpes directos.\n\n"
            "Sintomas: dolor intenso, deformidad visible, inflamacion severa, posibles fragmentos oseos.\n\n"
            "Tratamiento: casi siempre requiere cirugia con placas, tornillos o clavos intramedulares.\n\n"
            "Recuperacion: 12 a 24 semanas. Requiere rehabilitacion fisica.\n\n"
            "Gravedad: Alta. Cirugia frecuentemente necesaria."
        )
    },

    # fractura por torsion
    {
        "pregunta": "que es una fractura espiral oblicua por torsion o rotacion",
        "respuesta": (
            "Fractura por Torsion\n\n"
            "Producida por fuerzas de rotacion sobre el hueso. "
            "Incluye fracturas espirales, oblicuas y longitudinales.\n\n"
            "Causas: giros bruscos con el pie fijo, caidas con rotacion, accidentes deportivos.\n\n"
            "Sintomas: dolor agudo al rotar la extremidad, inflamacion, moretones.\n\n"
            "Tratamiento: yeso si no hay desplazamiento. Cirugia con clavos o placas si hay desplazamiento.\n\n"
            "Recuperacion: 8 a 20 semanas segun el hueso afectado.\n\n"
            "Gravedad: Media a Alta. Depende del desplazamiento."
        )
    },

    # fractura incompleta
    {
        "pregunta": "que es una fractura incompleta greenstick tallo verde hairline capilar",
        "respuesta": (
            "Fractura Incompleta\n\n"
            "El hueso no se rompe completamente. Incluye fracturas en tallo verde (greenstick) "
            "tipicas en niños, y fracturas capilares (hairline) por uso repetitivo.\n\n"
            "Causas: caidas en niños (huesos flexibles), sobrecarga en atletas.\n\n"
            "Sintomas: dolor moderado que aumenta con la actividad, inflamacion leve.\n\n"
            "Tratamiento: yeso o ferula. Raramente requiere cirugia.\n\n"
            "Recuperacion: 4 a 8 semanas. Pronostico excelente.\n\n"
            "Gravedad: Baja a Media. Cirugia raramente necesaria."
        )
    },

    # fractura compleja
    {
        "pregunta": "que es una fractura compleja avulsion dislocacion patologica intraarticular",
        "respuesta": (
            "Fractura Compleja\n\n"
            "Fracturas con compromiso articular o mecanismos complejos. "
            "Incluye avulsion, dislocacion, intra-articular y patologica.\n\n"
            "Causas: traccion muscular brusca, luxaciones, osteoporosis, cancer oseo.\n\n"
            "Sintomas: dolor intenso, deformidad articular, incapacidad total de movimiento.\n\n"
            "Tratamiento: evaluacion urgente. Generalmente cirugia con fijacion interna.\n\n"
            "Recuperacion: 16 a 32 semanas. Rehabilitacion prolongada.\n\n"
            "Gravedad: Alta. Cirugia casi siempre necesaria."
        )
    },

    # codo
    {
        "pregunta": "fractura de codo elbow hueso del codo",
        "respuesta": (
            "Fractura de Codo (XR_ELBOW)\n\n"
            "El codo puede sufrir varios tipos de fractura:\n\n"
            "• Supracondilea: fractura sobre el condilo del humero. Muy frecuente en niños tras caidas.\n"
            "• Cabeza de radio: fractura en la parte proximal del radio. Comun en adultos por caidas.\n"
            "• Olecranon: fractura del extremo posterior del cubito. Por golpe directo o caida.\n\n"
            "Sintomas: dolor intenso, incapacidad para doblar el codo, inflamacion.\n\n"
            "Tratamiento: yeso en fracturas simples, cirugia con agujas o placas en fracturas complejas.\n\n"
            "Recuperacion: 4 a 12 semanas segun gravedad."
        )
    },

    # muñeca
    {
        "pregunta": "fractura de muñeca wrist radio distal colles",
        "respuesta": (
            "Fractura de Muñeca (XR_WRIST)\n\n"
            "La fractura mas comun en la muñeca es la Fractura de Colles:\n\n"
            "• Fractura del radio distal con desplazamiento hacia atras.\n"
            "• Tipica de caidas con la mano extendida para amortiguar el golpe.\n"
            "• Muy frecuente en mujeres mayores de 50 años con osteoporosis.\n\n"
            "Sintomas: dolor en muñeca, deformidad en dorso, inflamacion, dificultad para mover dedos.\n\n"
            "Tratamiento: yeso 4-6 semanas. Cirugia si hay desplazamiento severo.\n\n"
            "Recuperacion: 6 a 12 semanas. La rehabilitacion es fundamental."
        )
    },

    # mano
    {
        "pregunta": "fractura de mano hand metacarpiano falanges dedos",
        "respuesta": (
            "Fractura de Mano (XR_HAND)\n\n"
            "Las fracturas de mano incluyen:\n\n"
            "• Metacarpianos: los 5 huesos largos de la mano. La fractura del 5to metacarpiano "
            "(fractura del boxeador) es muy comun.\n"
            "• Falanges: huesos de los dedos. Frecuentes en deportes de contacto.\n"
            "• Escafoides: hueso del carpo, dificil de diagnosticar en radiografia inicial.\n\n"
            "Sintomas: dolor, inflamacion, dificultad para cerrar el puño.\n\n"
            "Tratamiento: ferula o yeso 4-6 semanas. Cirugia si hay desplazamiento.\n\n"
            "Recuperacion: 4 a 8 semanas."
        )
    },

    # hombro
    {
        "pregunta": "fractura de hombro shoulder humero proximal clavicula",
        "respuesta": (
            "Fractura de Hombro (XR_SHOULDER)\n\n"
            "Las fracturas de hombro mas comunes son:\n\n"
            "• Humero proximal: fractura en la parte superior del humero. "
            "Frecuente en adultos mayores por caidas.\n"
            "• Clavicula: hueso del hombro, fractura muy comun en ciclistas y contacto deportivo.\n"
            "• Escapula: poco frecuente, requiere trauma de alta energia.\n\n"
            "Sintomas: dolor intenso, incapacidad para levantar el brazo, inflamacion.\n\n"
            "Tratamiento: cabestrillo 4-6 semanas en fracturas simples. Cirugia en fracturas complejas.\n\n"
            "Recuperacion: 6 a 16 semanas segun gravedad."
        )
    },

    # humero
    {
        "pregunta": "fractura de humero humerus brazo",
        "respuesta": (
            "Fractura de Humero (XR_HUMERUS)\n\n"
            "El humero es el hueso del brazo entre el hombro y el codo:\n\n"
            "• Humero proximal: cerca del hombro. Comun en adultos mayores.\n"
            "• Diafisis humeral: cuerpo del hueso. Por trauma directo o torsion.\n"
            "• Humero distal: cerca del codo. Fracturas supracondileas frecuentes en niños.\n\n"
            "Sintomas: dolor, incapacidad para mover el brazo, posible daño al nervio radial.\n\n"
            "Tratamiento: ferula funcional en fracturas de diafisis. Cirugia en fracturas complejas.\n\n"
            "Recuperacion: 8 a 16 semanas."
        )
    },

    # antebrazo
    {
        "pregunta": "fractura de antebrazo forearm radio cubito",
        "respuesta": (
            "Fractura de Antebrazo (XR_FOREARM)\n\n"
            "El antebrazo tiene dos huesos: radio y cubito:\n\n"
            "• Fractura de ambos huesos: la mas comun en el antebrazo por trauma directo.\n"
            "• Fractura de Monteggia: fractura del cubito con luxacion de cabeza de radio.\n"
            "• Fractura de Galeazzi: fractura del radio con luxacion de cubito distal.\n\n"
            "Sintomas: dolor, deformidad, incapacidad para rotar el antebrazo.\n\n"
            "Tratamiento: cirugia con placas y tornillos en adultos. Yeso en niños.\n\n"
            "Recuperacion: 10 a 20 semanas."
        )
    },

    # dedo
    {
        "pregunta": "fractura de dedo finger falange",
        "respuesta": (
            "Fractura de Dedo (XR_FINGER)\n\n"
            "Las fracturas de dedos son muy comunes en deportes y accidentes:\n\n"
            "• Falange proximal, media o distal.\n"
            "• Fractura de la placa volar: lesion en la base de la falange media.\n"
            "• Fractura por avulsion del tendon extensor: dedo en martillo.\n\n"
            "Sintomas: dolor, inflamacion, deformidad del dedo, dificultad para doblarlo.\n\n"
            "Tratamiento: entablillado 3-4 semanas. Cirugia si hay desplazamiento o rotacion.\n\n"
            "Recuperacion: 3 a 6 semanas."
        )
    },

    # tratamiento
    {
        "pregunta": "cual es el tratamiento para una fractura cirugia yeso recuperacion",
        "respuesta": (
            "Tratamiento de Fracturas\n\n"
            "Depende del tipo y gravedad:\n\n"
            "• Inmovilizacion: yeso o ferula para fracturas simples sin desplazamiento.\n"
            "• Reduccion cerrada: el medico alinea los fragmentos sin cirugia.\n"
            "• Cirugia ORIF: reduccion abierta y fijacion interna con placas y tornillos.\n"
            "• Clavos intramedulares: para fracturas de huesos largos como tibia y femur.\n"
            "• Fijacion externa: para fracturas muy complejas o con heridas abiertas.\n\n"
            "Siempre es necesario consultar a un medico ortopedista para el tratamiento adecuado."
        )
    },

    # modelo ia
    {
        "pregunta": "como funciona el modelo de inteligencia artificial cnn mobilenetv2 fine tuning",
        "respuesta": (
            "Sistema de IA - FractureDetect\n\n"
            "Este sistema usa 3 modelos de deep learning:\n\n"
            "Modelo 1 - Deteccion (99% accuracy):\n"
            "• Arquitectura: MobileNetV2 preentrenado en ImageNet\n"
            "• Dataset: Bone Fracture Binary Classification (10,581 imagenes)\n"
            "• Tarea: clasificar radiografia como fracturada o normal\n\n"
            "Modelo 2 - Tipo de fractura (43% accuracy):\n"
            "• Dataset: Bone Fracture Split Classification\n"
            "• Tarea: clasificar en 4 grupos (impacto, torsion, incompleta, compleja)\n\n"
            "Modelo 3 - Parte del cuerpo (94% accuracy):\n"
            "• Dataset: MURA v1.1 Stanford (40,000+ imagenes)\n"
            "• Tarea: identificar codo, muñeca, mano, hombro, humero, antebrazo o dedo\n\n"
            "Todos usan fine-tuning en 2 fases:\n"
            "Fase 1: base congelada, se entrena solo la cabeza nueva\n"
            "Fase 2: se descongelan las ultimas capas con learning rate muy pequeño"
        )
    },

    # que es fractura
    {
        "pregunta": "que es una fractura osea como ocurre",
        "respuesta": (
            "Que es una Fractura\n\n"
            "Una fractura es la ruptura parcial o total de un hueso. "
            "Puede ocurrir por:\n\n"
            "• Traumatismo directo: golpe sobre el hueso.\n"
            "• Fuerza indirecta: torsion o angulacion del miembro.\n"
            "• Fatiga o estres: uso repetitivo que supera la resistencia del hueso.\n"
            "• Enfermedad: osteoporosis, cancer o infeccion que debilita el hueso.\n\n"
            "El diagnostico se realiza con radiografia (rayos X). "
            "En casos complejos se usa tomografia (TAC) o resonancia magnetica (RM)."
        )
    },

    # primeros auxilios
    {
        "pregunta": "que hacer si hay fractura primeros auxilios emergencia",
        "respuesta": (
            "Primeros Auxilios ante una Fractura\n\n"
            "1. Inmovilizar la zona afectada — no mover el miembro fracturado.\n"
            "2. Aplicar hielo envuelto en tela — reduce inflamacion y dolor.\n"
            "3. No intentar reducir la fractura — puede empeorar la lesion.\n"
            "4. Elevar el miembro si es posible — reduce la inflamacion.\n"
            "5. Acudir a urgencias inmediatamente.\n\n"
            "Si hay herida abierta (fractura expuesta):\n"
            "• Cubrir con tela limpia sin presionar.\n"
            "• Es una emergencia medica — llamar ambulancia.\n\n"
            "No dar medicamentos sin prescripcion medica."
        )
    }
]

# ============================================================
# CLASE CHATBOT NLP
# ============================================================

class ChatbotNLP:
    """
    Chatbot que usa sentence-transformers para encontrar
    la respuesta mas semanticamente similar a la pregunta.
    """

    def __init__(self):
        print("Cargando modelo de lenguaje...")
        # modelo multilingue que funciona en español
        self.modelo = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

        # codificar todas las preguntas de referencia
        self.preguntas_ref = [item['pregunta'] for item in BASE_CONOCIMIENTO]
        self.respuestas    = [item['respuesta'] for item in BASE_CONOCIMIENTO]
        self.embeddings    = self.modelo.encode(self.preguntas_ref, convert_to_tensor=True)
        print("Chatbot NLP listo")

    def responder(self, pregunta_usuario, resultado_m1=None, resultado_m2=None, resultado_m3=None):
        """
        Encuentra la respuesta mas similar semanticamente.
        Si hay resultados de los modelos, prioriza la respuesta
        sobre el diagnostico.
        """

        # si hay resultado de modelo y el usuario pregunta por el diagnostico
        palabras_diagnostico = ["que tiene", "que salio", "que detecto", "resultado",
                                 "que fractura", "que tipo", "que parte", "que hueso",
                                 "que encontro", "dime", "explica"]

        if resultado_m1 and any(p in pregunta_usuario.lower() for p in palabras_diagnostico):
            return self._respuesta_diagnostico(resultado_m1, resultado_m2, resultado_m3)

        # saludos
        saludos = ["hola", "buenas", "hey", "buenos dias", "buenas tardes", "buenas noches", "hi", "hello"]
        if any(s in pregunta_usuario.lower() for s in saludos):
            return (
                "Hola! Soy el asistente de FractureDetect.\n\n"
                "Puedo ayudarte con:\n"
                "• El resultado del analisis de la radiografia\n"
                "• Informacion sobre la parte del cuerpo detectada\n"
                "• Tipos de fractura y tratamientos\n"
                "• Como funcionan los modelos de IA\n\n"
                "Sube una radiografia o escribe tu pregunta."
            )

        # buscar por similitud semantica
        embedding_pregunta = self.modelo.encode(pregunta_usuario, convert_to_tensor=True)
        similitudes = util.cos_sim(embedding_pregunta, self.embeddings)[0]
        idx_mejor   = int(torch.argmax(similitudes))
        score       = float(similitudes[idx_mejor])

        # si la similitud es muy baja, respuesta generica
        if score < 0.3:
            return (
                "No entendi bien tu pregunta. Puedes preguntarme sobre:\n\n"
                "• El resultado de la radiografia analizada\n"
                "• Tipos de fractura (impacto, torsion, incompleta, compleja)\n"
                "• Partes del cuerpo (codo, muñeca, mano, hombro...)\n"
                "• Tratamientos y recuperacion\n"
                "• Como funciona el modelo de IA"
            )

        return self.respuestas[idx_mejor]

    def _respuesta_diagnostico(self, res1, res2, res3):
        """Genera respuesta completa con los 3 resultados."""

        if not res1.get('fractura_detectada'):
            return (
                "El modelo no detecta fractura en esta radiografia.\n\n"
                f"Probabilidad de fractura: {res1.get('prob_fractura', 0):.1f}%\n"
                f"Probabilidad normal: {res1.get('prob_normal', 0):.1f}%\n\n"
                "Si hay dolor persistente consulta a un medico — "
                "algunas fracturas capilares no son visibles en radiografias convencionales."
            )

        respuesta = (
            f"Se detecto fractura en la radiografia.\n\n"
            f"Confianza: {res1.get('confianza', 0):.1f}%\n"
        )

        if res3 and res3.get('parte'):
            parte = res3['parte']
            conf3 = res3['confianza']
            respuesta += f"Parte del cuerpo: {parte} ({conf3:.1f}% confianza)\n"

            # buscar info de esa parte automaticamente
            embedding = self.modelo.encode(f"fractura de {parte}", convert_to_tensor=True)
            sims      = util.cos_sim(embedding, self.embeddings)[0]
            idx       = int(torch.argmax(sims))
            info_parte = self.respuestas[idx]
            respuesta += f"\n{info_parte}"

        if res2 and res2.get('tipo'):
            respuesta += f"\n\nTipo de fractura: {res2['tipo']} ({res2['confianza']:.1f}% confianza)"

        respuesta += "\n\nRecuerda: este sistema es una herramienta de apoyo. Acude a un medico para el diagnostico definitivo."
        return respuesta


# instancia global
chatbot = ChatbotNLP()