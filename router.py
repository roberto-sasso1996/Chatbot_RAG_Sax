from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

def build_router():
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Devi scegliere quale manuale usare per rispondere.\n"
         "manuale1 = FAQ/Policy/Documentazione generale\n"
         "manuale2 = PHP\n"
         "manuale3 = Docker\n"
         "Rispondi SOLO con: manuale1 o manuale2 o manuale3."),
        ("human", "{question}")
    ])

    return prompt | llm | StrOutputParser()