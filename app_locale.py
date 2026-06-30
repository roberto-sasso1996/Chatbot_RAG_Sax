import gradio as gr
from answerer import RAGAnswerer

bot = RAGAnswerer()

def chat_fn(message, history):
    for partial in bot.stream_answer(message, history):
        yield partial

demo = gr.ChatInterface(
    fn=chat_fn,
    title="Chatbot Sax",
    examples=[
        "Qual è la procedura per il reset password?",
        "Cos'e un RDBMS?",
    ]
)

demo.launch()