from __future__ import annotations
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def _by_group(rows):
    g = {}
    for i, r in enumerate(rows):
        g.setdefault(r.group, []).append(i)
    return g


def baseline_scores(rows, name: str, group_questions: dict | None = None) -> np.ndarray:
    scores = np.zeros(len(rows))
    for group, idx in _by_group(rows).items():
        texts = [rows[i].text for i in idx]
        if name == "recency":
            s = [rows[i].traj.get("f_recency", 0.0) for i in idx]
        elif name == "memorybank":
            n = len(idx)
            denom = max(1, n - 1)
            s = [float(np.exp(-10.0 * (n - 1 - pos) / denom)) for pos in range(n)]
        elif name == "content_salience":
            vec = TfidfVectorizer(stop_words="english", min_df=1).fit(texts)
            T = vec.transform(texts)
            s = cosine_similarity(T, np.asarray(T.mean(axis=0))).ravel()
        else:
            raise ValueError(f"unknown baseline {name!r}")
        scores[idx] = s
    return scores


def dense_scores(rows, group_questions: dict | None = None,
                 model: str = "BAAI/bge-small-en-v1.5", query_aware: bool = False,
                 embed=None) -> np.ndarray:
    if embed is None:
        embed = _st_embedder(model)
    scores = np.zeros(len(rows))
    for group, idx in _by_group(rows).items():
        U = embed([rows[i].text for i in idx])
        if query_aware:
            qs = (group_questions or {}).get(group, [])
            if not qs:
                continue
            scores[idx] = cosine_similarity(U, embed(qs)).max(axis=1)
        else:
            scores[idx] = cosine_similarity(U, U.mean(axis=0, keepdims=True)).ravel()
    return scores


def _st_embedder(model):
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(model)
    return lambda texts: np.asarray(enc.encode(list(texts), normalize_embeddings=True))


_LL_INFORMATIVE = [
    "The meeting is scheduled for March 14 at 9am in Room 402 with the finance team.",
    "Her passport number is X1234567 and it expires in June 2027.",
    "The server crashed due to a null pointer exception at line 233 of auth.py.",
]
_LL_FILLER = [
    "yeah ok sure haha right whatever",
    "um well i mean you know like anyway",
    "thanks bye see you later cool nice",
]


def _mean_keep_prob(mdl, tok, device, texts, cls, max_length=256):
    import torch
    enc = tok(texts, return_tensors="pt", truncation=True, max_length=max_length,
              padding=True).to(device)
    with torch.no_grad():
        p = mdl(**enc).logits.softmax(-1)[..., cls]
    m = enc["attention_mask"].float()
    return ((p * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy()


def _calibrate_keep_index(mdl, tok, device) -> int:
    import numpy as np
    sep = []
    for cls in (0, 1):
        info = _mean_keep_prob(mdl, tok, device, _LL_INFORMATIVE, cls).mean()
        fill = _mean_keep_prob(mdl, tok, device, _LL_FILLER, cls).mean()
        sep.append(info - fill)
    return int(np.argmax(sep))


def llmlingua_compressor(model="microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"):
    import torch
    from llmlingua import PromptCompressor
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    return PromptCompressor(model_name=model, use_llmlingua2=True, device_map=device)


def llmlingua_scores(rows, model="microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank",
                     batch_size: int = 32, max_length: int = 512, comp=None) -> np.ndarray:
    import torch
    comp = comp or llmlingua_compressor(model)
    device = next(comp.model.parameters()).device
    mdl, tok = comp.model, comp.tokenizer
    mdl.eval()
    if tok.pad_token is None:
        tok.pad_token = tok.sep_token or tok.eos_token or tok.unk_token
    keep = _calibrate_keep_index(mdl, tok, device)

    texts = [r.text if r.text.strip() else " " for r in rows]
    scores = np.zeros(len(rows))
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i:i + batch_size], return_tensors="pt", truncation=True,
                      max_length=max_length, padding=True).to(device)
            p_keep = mdl(**enc).logits.softmax(-1)[..., keep]
            mask = enc["attention_mask"].float()
            unit = (p_keep * mask).sum(1) / mask.sum(1).clamp(min=1)
            scores[i:i + unit.shape[0]] = unit.float().cpu().numpy()
    return scores
