from dotenv import load_dotenv
load_dotenv()

from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

INDEX_DIR = "faiss_index"

def build_rag_chain():
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)

    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Sei un assistente basato su documenti. Rispondi SOLO usando il contesto.\n"
         "Se il contesto non contiene la risposta, di' chiaramente: "
         "'Mi dispiace, non ho trovato informazioni sufficienti nel contesto.'\n"
         "Contesto:\n{context}"),
        ("human", "{question}")
    ])

    def format_docs(docs):
        return "\n\n".join(d.page_content for d in docs)

    chain = (
        {
            "context": retriever | format_docs,
            "question": lambda x: x
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain

if __name__ == "__main__":
    chain = build_rag_chain()
    while True:
        q = input("\nTu: ")
        if q.lower() in ("exit", "quit"):
            break
        print("\nBot:", chain.invoke(q))