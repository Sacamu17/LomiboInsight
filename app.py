import gradio as gr
from transformers import pipeline

# Cargar el modelo de emociones en inglés
emotion_pipeline = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base", top_k=1)

# Lista de preguntas estructuradas
questions = [
    "How have you been feeling about your studies lately?",
    "Is there anything in class that’s making you feel stressed or confused?",
    "Do you feel supported by your classmates or teachers?",
    "What would help you feel more comfortable or motivated at school?"
]

# Estado conversacional del chatbot
conversation_state = {"step": 0, "greeted": False}

def lomibot_chat(user_input):
    # Acceso a variables de estado
    global conversation_state

    # Detectar emoción
    emotion_result = emotion_pipeline(user_input)
    label = emotion_result[0][0]['label'].lower()
    score = emotion_result[0][0]['score']

    # Determinar semáforo y respuesta emocional
    if label in ['joy', 'love', 'surprise']:
        color = '🟢 Green'
        emotion = 'positive'
        emotion_reply = "I'm glad to hear that! 😊"
    elif label in ['anger', 'sadness', 'fear', 'disgust']:
        color = '🔴 Red'
        emotion = 'negative'
        emotion_reply = "I'm sorry you're feeling this way. You're not alone, and I'm here to help. ❤️"
    elif label == 'neutral':
        color = '🟡 Yellow'
        emotion = 'neutral'
        emotion_reply = "Thank you for sharing. Let's keep talking."
    else:
        color = '⚪ Unknown'
        emotion = 'unknown'
        emotion_reply = "Hmm, I'm not quite sure how you're feeling, but I'm here for you."

    # Primer saludo e inicio de conversación
    if not conversation_state["greeted"]:
        conversation_state["greeted"] = True
        bot_message = (
            "👋 Hello! I'm **LomiBot**, your assistant for this subject. "
            "I'm here to support you and to check in on how you're feeling. "
            "Let's start with a short conversation.\n\n"
            f"🤖 First question: {questions[0]}"
        )
        conversation_state["step"] += 1
    else:
        # Continuar con preguntas siguientes
        step = conversation_state["step"]
        if step < len(questions):
            next_question = questions[step]
            bot_message = f"{emotion_reply}\n\n🤖 Next question: {next_question}"
            conversation_state["step"] += 1
        else:
            bot_message = f"{emotion_reply}\n\n✅ That's the end of our check-in. Thank you for sharing with me today. 🌟"

    # Mensaje final al usuario
    return (
        f"Detected emotion: {label.capitalize()} ({emotion})\n"
        f"Confidence: {score:.2f}\n"
        f"Status: {color}\n\n"
        f"{bot_message}"
    )

# Interfaz Gradio
gr.Interface(
    fn=lomibot_chat,
    inputs="text",
    outputs="text",
    title="LomiBot – Your Emotional Support Assistant",
    description="Chat with LomiBot. He’ll check how you're feeling and help guide you."
).launch()
