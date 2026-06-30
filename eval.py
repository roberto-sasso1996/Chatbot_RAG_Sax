"""
Valutazione manuale del chatbot RAG.

Esegue un set di domande di prova e verifica che:
1) il router scelga il manuale atteso
2) venga recuperata almeno una fonte
3) la risposta non sia un errore di sistema

Uso:
    python eval.py
"""

from answerer import RAGAnswerer

TEST_CASES = [
    {"question": "Come posso creare un account?", "expected_manuale": "manuale1"},
    {"question": "Ho dimenticato la password, cosa posso fare?", "expected_manuale": "manuale1"},
    {"question": "Il servizio è gratuito?", "expected_manuale": "manuale1"},
    {"question": "Come funziona il ciclo for in PHP?", "expected_manuale": "manuale2"},
    {"question": "Cos'è una variabile in PHP?", "expected_manuale": "manuale2"},
    {"question": "Cos'è un container Docker?", "expected_manuale": "manuale3"},
    {"question": "Quando non dovrei usare Docker?", "expected_manuale": "manuale3"},
]


def run():
    bot = RAGAnswerer()
    total = len(TEST_CASES)
    routing_ok = 0
    answer_ok = 0

    for case in TEST_CASES:
        question = case["question"]
        expected = case["expected_manuale"]

        response = bot.answer(question)
        actual_manuale = bot._route(question)

        is_routing_correct = actual_manuale == expected
        is_answer_valid = not response.startswith("⚠️") and "Fonti:\n- (nessuna)" not in response

        routing_ok += is_routing_correct
        answer_ok += is_answer_valid

        status_routing = "OK" if is_routing_correct else "FAIL"
        status_answer = "OK" if is_answer_valid else "FAIL"

        print(f"[routing:{status_routing}] [risposta:{status_answer}] "
              f"\"{question}\" -> atteso={expected}, ottenuto={actual_manuale}")

    print("\n--- Riepilogo ---")
    print(f"Routing corretto: {routing_ok}/{total}")
    print(f"Risposte valide:  {answer_ok}/{total}")


if __name__ == "__main__":
    run()
