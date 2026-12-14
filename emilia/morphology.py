"""Optional Korean morpheme analysis for grammar-card retrieval."""
from functools import lru_cache
import re

from .particles import particle_for


@lru_cache(maxsize=1)
def _analyzer():
    try:
        from kiwipiepy import Kiwi
    except ImportError:
        return None
    return Kiwi(num_workers=1)


def grammar_cues(text):
    analyzer = _analyzer()
    if analyzer is None:
        return {}
    cues = {}
    for phrase in re.findall(r"[가-힣]+(?: +[가-힣]+)*", text):
        tokens = analyzer.tokenize(phrase)
        for previous, current in zip(tokens, tokens[1:]):
            if previous.tag not in {"NNG", "NNP", "XSN"} or previous.end != current.start:
                continue
            role = {"을": "object", "를": "object", "이": "subject", "가": "subject"}.get(current.form)
            if not role or current.end < len(phrase) and phrase[current.end] != " ":
                continue
            expected = particle_for(previous.form, role)
            if expected and expected != current.form:
                candidate = phrase[:current.start] + expected + phrase[current.end:]
                tag = "JKO" if role == "object" else "JKS"
                if any(t.start == current.start and t.tag == tag for t in analyzer.tokenize(candidate)):
                    cues[role] = 65
        for token in tokens:
            if token.tag == "JKO":
                cues["object"] = max(cues.get("object", 0), 45)
            elif token.tag == "JKS":
                cues["subject"] = max(cues.get("subject", 0), 45)
            elif token.tag == "JKB" and token.form in {"에", "에서"}:
                cues["destination"] = 28
                cues["action_place"] = 28
            elif token.tag == "EP" and token.form in {"었", "았", "였"}:
                cues["past"] = 25
            elif token.tag == "EC" and token.form in {"어서", "아서", "여서"}:
                cues["reason"] = 35
            elif token.tag == "ETM" and token.form == "던":
                cues["retrospective_modifier"] = 48
    return cues
