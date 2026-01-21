import gradio as gr
from answerer import RAGAnswerer

bot = RAGAnswerer()

def chat_fn(message, history):
    return bot.answer(message)

demo = gr.ChatInterface(
    fn=chat_fn,
    title="Chatbot Sax",
    examples=[
        "Cos'è PHP?",
        "Come funziona il ciclo for in PHP?",
        "Cos'è un container?",
        "Quando non dovrei usare Docker?"
    ]
)

demo.launch()