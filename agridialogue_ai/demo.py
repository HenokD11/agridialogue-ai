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


def demo_module():
    """The version 0.3.0 flow with word-count stand-ins for the language models and a mock rate service."""
    import zlib

    import numpy as np

    from .bot_adapter import AdvisoryModule, ApprovedAnswer
    from .hafas import MockHafas
    from .improved import EmbeddingRouter, NextDetailPlanner

    def embed(texts, query=False):
        out = np.zeros((len(texts), 256))
        for row, text in enumerate(texts):
            for word in text.lower().split():
                out[row, zlib.crc32(word.strip("?.,").encode()) % 256] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)

    texts, kinds = [s["text"] for s in SCENARIOS] * 5, [s["decision_type"] for s in SCENARIOS] * 5
    target, none = [{"diagnosis": "symptom", "market": "market", "input_investment": "soil"}[k] for k in kinds], [set()] * len(kinds)
    planner = NextDetailPlanner().fit(kinds, ["teff"] * len(kinds), none, none, none, [0] * len(kinds), embed(texts), target)
    answer = ApprovedAnswer("demo-1", "Should I sell teff now?", STUDIO[0]["turns"][1]["text"], "teff")
    return AdvisoryModule(embed, EmbeddingRouter().fit(embed(texts), kinds), planner, approved=[answer], hafas=MockHafas())


def main() -> None:
    farmer, module = User("demo", Role.FARMER, consent=True), demo_module()
    print("Version 0.3.0 (invented data, stand-ins for the models, mock rates)")
    for text in ("Should I sell teff now?", "My wheat leaves are yellow", "How much urea for my wheat?", "How much urea for my maize?",
                 "Which herbicide for my teff?", "My ox drank the herbicide"):
        r = module.handle(text, farmer, place=(11.0, 38.0))
        print(f"\n> {text}\n  {r.action} ({r.reason}): {r.text}")
    print("\n\nVersion 0.1.0, kept for comparison")
    assistant = demo_assistant()
    for text in ("Should I sell my teff now?", "How much urea should I put on my wheat?",
                 "How much urea for my maize?", "የስንዴ ሰብሌ ደካማ ነው", "The dealer sold me an unlabelled powder for teff"):
        print(f"\n{text}\n{json.dumps(assistant.respond(farmer, [text]), ensure_ascii=False, indent=2)}")


if __name__ == "__main__":
    main()
