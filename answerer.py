import os
from dotenv import load_dotenv
load_dotenv()

from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage

from router import build_router

BASE_INDEX_DIR = "faiss_index"
MANUALI_VALIDI = ("manuale1", "manuale2", "manuale3")


class IndexNotFoundError(RuntimeError):
    """Indice FAISS mancante: va eseguito ingest.py."""


class RAGAnswerer:
    def __init__(self):
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError(
                "OPENAI_API_KEY non impostata. Configurala nel file .env prima di avviare l'app."
            )

        mancanti = [
            m for m in MANUALI_VALIDI
            if not os.path.isdir(os.path.join(BASE_INDEX_DIR, m))
        ]
        if mancanti:
            raise IndexNotFoundError(
                f"Indice FAISS mancante per: {', '.join(mancanti)}. "
                "Esegui 'python ingest.py' per generarlo prima di avviare l'app."
            )

        self.router = build_router()
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Sei un assistente basato su documenti.\n"
             "Rispondi SOLO usando il contesto.\n"
             "Se il contesto è irrilevante o insufficiente, rispondi: "
             "'Mi dispiace, non ho trovato informazioni sufficienti nel contesto.'\n"
             "Contesto:\n{context}"),
            MessagesPlaceholder("chat_history"),
            ("human", "{question}")
        ])
        self.condense_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Riformula l'ultima domanda dell'utente come domanda autonoma e completa, "
             "usando la cronologia della conversazione per risolvere riferimenti impliciti "
             "(es. 'e per Docker invece?'). Se la domanda è già autonoma, restituiscila invariata. "
             "Rispondi SOLO con la domanda riformulata, senza commenti."),
            MessagesPlaceholder("chat_history"),
            ("human", "{question}")
        ])
        self.embeddings = OpenAIEmbeddings()
        self._stores = {}
        self._route_cache = {}

    @staticmethod
    def _to_messages(history):
        """Converte la history di Gradio (lista di coppie utente/bot) in messaggi LangChain."""
        messages = []
        for turn in history or []:
            user_msg, bot_msg = turn[0], turn[1]
            if user_msg:
                messages.append(HumanMessage(content=user_msg))
            if bot_msg:
                messages.append(AIMessage(content=bot_msg))
        return messages

    def _condense_question(self, question: str, chat_history) -> str:
        if not chat_history:
            return question
        return (self.condense_prompt | self.llm | StrOutputParser()).invoke({
            "question": question,
            "chat_history": chat_history
        }).strip()

    def _route(self, question: str) -> str:
        key = question.strip().lower()
        if key in self._route_cache:
            return self._route_cache[key]

        manuale = self.router.invoke({"question": question}).strip()
        if manuale not in MANUALI_VALIDI:
            manuale = "manuale1"

        self._route_cache[key] = manuale
        return manuale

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

    def _retrieve(self, question: str):
        manuale = self._route(question)
        vectorstore = self._load_vectorstore(manuale)

        query = f"Definizione e spiegazione introduttiva: {question}"
        retriever = vectorstore.as_retriever(search_kwargs={"k": 8 if manuale == "manuale3" else 6})

        docs = retriever.invoke(query)
        context, sources = self._format_docs_and_sources(docs)
        return manuale, context, sources

    def answer(self, question: str, history=None) -> str:
        if not question or not question.strip():
            return "⚠️ Scrivi una domanda prima di inviare."

        try:
            chat_history = self._to_messages(history)
            standalone_question = self._condense_question(question, chat_history)
            manuale, context, sources = self._retrieve(standalone_question)

            answer = (self.prompt | self.llm | StrOutputParser()).invoke({
                "context": context,
                "question": question,
                "chat_history": chat_history
            })

            return (
                f"📌 Manuale scelto: {manuale}\n\n"
                f"{answer}\n\n"
                f"🔎 Fonti:\n{sources if sources else '- (nessuna)'}"
            )
        except IndexNotFoundError as e:
            return f"⚠️ {e}"
        except Exception:
            return (
                "⚠️ Si è verificato un errore durante l'elaborazione della risposta "
                "(es. problema di connessione o di configurazione). Riprova tra poco."
            )

    def stream_answer(self, question: str, history=None):
        """Genera la risposta in streaming, un frammento di testo alla volta."""
        if not question or not question.strip():
            yield "⚠️ Scrivi una domanda prima di inviare."
            return

        try:
            chat_history = self._to_messages(history)
            standalone_question = self._condense_question(question, chat_history)
            manuale, context, sources = self._retrieve(standalone_question)

            partial = f"📌 Manuale scelto: {manuale}\n\n"
            yield partial

            chain = self.prompt | self.llm | StrOutputParser()
            for token in chain.stream({
                "context": context,
                "question": question,
                "chat_history": chat_history
            }):
                partial += token
                yield partial

            partial += f"\n\n🔎 Fonti:\n{sources if sources else '- (nessuna)'}"
            yield partial
        except IndexNotFoundError as e:
            yield f"⚠️ {e}"
        except Exception:
            yield (
                "⚠️ Si è verificato un errore durante l'elaborazione della risposta "
                "(es. problema di connessione o di configurazione). Riprova tra poco."
            )