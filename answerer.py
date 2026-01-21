from dotenv import load_dotenv
load_dotenv()

from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from router import build_router

BASE_INDEX_DIR = "faiss_index"

class RAGAnswerer:
    def __init__(self):
        self.router = build_router()
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Sei un assistente basato su documenti.\n"
             "Rispondi SOLO usando il contesto.\n"
             "Se il contesto è irrilevante o insufficiente, rispondi: "
             "'Mi dispiace, non ho trovato informazioni sufficienti nel contesto.'\n"
             "Contesto:\n{context}"),
            ("human", "{question}")
        ])
        self.embeddings = OpenAIEmbeddings()
        self._stores = {}  

    def _load_vectorstore(self, manuale: str):
        if manuale in self._stores:
            return self._stores[manuale]
        path = f"{BASE_INDEX_DIR}/{manuale}"
        vs = FAISS.load_local(path, self.embeddings, allow_dangerous_deserialization=True)
        self._stores[manuale] = vs
        return vs

    @staticmethod
    def _format_docs_and_sources(docs):
        context = "\n\n".join(d.page_content for d in docs)

        sources = []
        for d in docs:
            src = d.metadata.get("source", "unknown")
            page = d.metadata.get("page", None)
            if page is not None:
                sources.append(f"- {src} (pag. {page + 1})")
            else:
                sources.append(f"- {src}")

        seen = set()
        sources_unique = []
        for s in sources:
            if s not in seen:
                seen.add(s)
                sources_unique.append(s)

        return context, "\n".join(sources_unique)

    def answer(self, question: str) -> str:
        manuale = self.router.invoke({"question": question}).strip()
        if manuale not in ("manuale1", "manuale2", "manuale3"):
            manuale = "manuale1"

        vectorstore = self._load_vectorstore(manuale)

        query = f"Definizione e spiegazione introduttiva: {question}"
        retriever = vectorstore.as_retriever(search_kwargs={"k": 8 if manuale == "manuale3" else 6})

        docs = retriever.invoke(query)
        context, sources = self._format_docs_and_sources(docs)

        answer = (self.prompt | self.llm | StrOutputParser()).invoke({
            "context": context,
            "question": question
        })

        return (
            f"📌 Manuale scelto: {manuale}\n\n"
            f"{answer}\n\n"
            f"🔎 Fonti:\n{sources if sources else '- (nessuna)'}"
        )