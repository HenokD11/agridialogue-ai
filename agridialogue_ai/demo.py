"""Try the module on invented examples: python -m agridialogue_ai.demo"""
from __future__ import annotations

import json

from .assistant import Assistant
from .roles import Role, User

SCENARIOS = [
    {"title": "Thin stand", "text": "Wheat plants are yellow and short. What is wrong?", "decision_type": "diagnosis"},
    {"title": "Leaf spots", "text": "Maize leaves have brown spots. What is the cause?", "decision_type": "diagnosis"},
    {"title": "Sell now or wait", "text": "Should I sell my teff now or store it for a better price?", "decision_type": "market"},
    {"title": "Trader offer", "text": "A trader offers a low price for wheat. Should I sell?", "decision_type": "market"},
    {"title": "Urea on wheat", "text": "How much urea or DAP should I buy for my plot?", "decision_type": "input_investment"},
]
STUDIO = [{
    "id": "demo-1", "title": "Teff storage", "status": "l2_agreed", "metadata": {"crop": "teff"},
    "decisionContext": {"decision_type": "market"},
    "turns": [{"role": "user", "text": "Should I sell teff now?"},
              {"role": "assistant", "intent": "advise", "text": "If you can store it dry, sell part now and keep part."}],
}]
FIELD = [
    {"id": "f1", "text": "Expert: What price is the trader offering?", "crop": "teff", "decision_type": "market",
     "trust": "not_approved", "expert_questions": ["What price is the trader offering?"], "good_for_questions": True},
    {"id": "f2", "text": "Expert: Are the leaves yellow in patches?", "crop": "wheat", "decision_type": "diagnosis",
     "trust": "not_approved", "expert_questions": ["Are the leaves yellow in patches?"], "good_for_questions": True},
] * 15


def demo_assistant() -> Assistant:
    return Assistant.train(SCENARIOS, STUDIO, FIELD)


def main() -> None:
    assistant = demo_assistant()
    farmer = User("demo", Role.FARMER, consent=True)
    for text in ("Should I sell my teff now?", "How much urea should I put on my wheat?",
                 "How much urea for my maize?", "የስንዴ ሰብሌ ደካማ ነው", "The dealer sold me an unlabelled powder for teff"):
        print(f"\n{text}\n{json.dumps(assistant.respond(farmer, [text]), ensure_ascii=False, indent=2)}")


if __name__ == "__main__":
    main()
