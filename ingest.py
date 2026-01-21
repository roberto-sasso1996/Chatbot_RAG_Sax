import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

BASE_DATA_DIR = "data/kb"
BASE_INDEX_DIR = "faiss_index"

MANUALI = {
    "manuale1": {"chunk_size": 800, "chunk_overlap": 120},  
    "manuale2": {"chunk_size": 650, "chunk_overlap": 110},  
    "manuale3": {"chunk_size": 450, "chunk_overlap": 100},  
}

def load_docs_from_folder(folder_path: str, manuale: str):
    docs = []
    for filename in os.listdir(folder_path):
        path = os.path.join(folder_path, filename)

        if filename.lower().endswith(".pdf"):
            loaded = PyPDFLoader(path).load()
        elif filename.lower().endswith(".txt"):
            loaded = TextLoader(path, encoding="utf-8").load()
        else:
            continue

        for d in loaded:
            d.metadata["manuale"] = manuale
            d.metadata["source"] = filename
            
            if "page" not in d.metadata:
                d.metadata["page"] = None

        docs.extend(loaded)

    return docs

def ingest_one(manuale: str, settings: dict):
    data_dir = os.path.join(BASE_DATA_DIR, manuale)
    index_dir = os.path.join(BASE_INDEX_DIR, manuale)

    documents = load_docs_from_folder(data_dir, manuale)
    if not documents:
        print(f"⚠️ {manuale}: nessun documento trovato in {data_dir}")
        return

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings["chunk_size"],
        chunk_overlap=settings["chunk_overlap"]
    )
    chunks = splitter.split_documents(documents)

    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)

    os.makedirs(index_dir, exist_ok=True)
    vectorstore.save_local(index_dir)

    print(f"✅ {manuale}: indicizzati {len(chunks)} chunk -> {index_dir}/")

def main():
    for manuale, settings in MANUALI.items():
        ingest_one(manuale, settings)

if __name__ == "__main__":
    main()