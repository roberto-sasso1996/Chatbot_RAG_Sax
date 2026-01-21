# Chatbot RAG Sax (Retrieval Augmented Generation) 🤖📚

Chatbot contestuale basato su **RAG**: risponde alle domande utilizzando una **Knowledge Base** (documenti `.txt` e/o `.pdf`) tramite **semantic search** + generazione con LLM.

✅ Se l’informazione **non è presente nei documenti**, il bot risponde in modo “professionale” dichiarando che non ha contesto sufficiente.

![Chatbot SQL Demo](assets/chatbot-sql-demo.png)

---

## ✨ Funzionalità
- Ingestione di documenti (TXT / PDF)
- Split in chunk + embedding
- Vector store **FAISS**
- Retrieval dei chunk più rilevanti (top-k)
- Generazione risposta con LLM usando **solo** il contesto recuperato
- Modalità CLI (terminale)
- (Opzionale) UI locale con Gradio

---

## 🧱 Architettura

1. **User Question**
2. **Retriever** (ricerca semantica su FAISS)
3. **Prompt Builder** (Domanda + Contesto)
4. **LLM** (genera risposta basata sui documenti)
5. **Output**

---

## ✅ Requisiti
- Python **3.10+**
- Una API Key OpenAI

---

## 🚀 Setup (da 0)

### 1) Clona il repository
```bash
git clone https://github.com/<username>/<repo>.git
cd <repo>