import gradio as gr
from rag import build_rag_chain

chain = build_rag_chain()

def chat_fn(message, history):
    answer = chain.invoke(message)
    return answer

demo = gr.ChatInterface(
    fn=chat_fn,
    title="Chatbot Sax",
    examples=[
        "Qual è la procedura per il reset password?",
        "Cos'e un RDBMS?",
    ]
)

demo.launch()