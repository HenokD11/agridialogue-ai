"""Local multilingual E5 embeddings. Optional: needs torch and transformers, and a model folder on disk."""
from __future__ import annotations

import numpy as np

TASK = "Given a farming question, retrieve advisory conversations about the same problem"


class Embedder:
    def __init__(self, folder: str, device: str | None = None) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        kind = torch.float16 if self.device == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.model = AutoModel.from_pretrained(folder, local_files_only=True, dtype=kind).to(self.device).eval()

    def encode(self, texts: list[str], query: bool = False, batch: int = 64) -> np.ndarray:
        if query:
            texts = [f"Instruct: {TASK}\nQuery: {t}" for t in texts]
        order = np.argsort([-len(t) for t in texts])
        out = None
        with self.torch.inference_mode():
            for start in range(0, len(texts), batch):
                pick = order[start:start + batch]
                enc = self.tok([texts[i] for i in pick], max_length=512, truncation=True, padding=True,
                               return_tensors="pt").to(self.device)
                hidden = self.model(**enc).last_hidden_state.float()
                mask = enc["attention_mask"][..., None]
                vec = (hidden * mask).sum(1) / mask.sum(1)
                vec = self.torch.nn.functional.normalize(vec, dim=1).cpu().numpy()
                if out is None:
                    out = np.zeros((len(texts), vec.shape[1]), dtype=np.float32)
                out[pick] = vec
        return out
