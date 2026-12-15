"""Build assistant-only training labels from the tutor's production prompt."""
import csv
from difflib import SequenceMatcher
import re

from .retrieval import GrammarIndex
from .routing import normalize, route
from .tutor import grounded_messages, load_default_cards

TURN_END = "<turn|>"
EMPTY_THOUGHT = "<|channel>thought\n<channel|>"


def load_cases(path, dev):
    with path.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if len(rows) != len({row["family_id"] for row in rows}):
        raise ValueError("Training families must be unique across splits")
    questions = [(row["family_id"], row["question"]) for row in rows]
    questions.extend((row["question_id"], row["question"]) for row in dev)
    korean = [(identifier, "".join(re.findall(r"[가-힣]", normalize(question))))
              for identifier, question in questions]
    for index, (identifier, text) in enumerate(korean[:len(rows)]):
        if not text:
            raise ValueError(f"Missing Hangul in {identifier}")
        for other, candidate in korean[index + 1:]:
            if text == candidate or SequenceMatcher(None, text, candidate).ratio() >= 0.88:
                raise ValueError(f"Possible shared example: {identifier} / {other}")
    for row in rows:
        if row["split"] not in {"train", "validation"} or not row["answer"].strip():
            raise ValueError(f"Invalid split or target for {row['family_id']}")
    return rows


def encode_example(renderer, tokenizer, messages, target, max_length):
    options = {"tokenize": False, "enable_thinking": False}
    prompt = renderer.apply_chat_template(messages, add_generation_prompt=True, **options)
    full = renderer.apply_chat_template(
        [*messages, {"role": "assistant", "content": target}], add_generation_prompt=False, **options
    )
    base = prompt.removesuffix(EMPTY_THOUGHT)
    assistant_turn = full.removeprefix(base).removesuffix("\n")
    if not full.startswith(base) or assistant_turn != target + TURN_END:
        raise ValueError("Gemma chat template lost the expected assistant boundary")
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    ids = tokenizer.encode(prompt + assistant_turn, add_special_tokens=False)
    turn_end_ids = tokenizer.encode(TURN_END, add_special_tokens=False)
    if len(turn_end_ids) != 1 or ids[-1] != turn_end_ids[0]:
        raise ValueError("Assistant turn has no EOS token")
    if ids[:len(prompt_ids)] != prompt_ids or len(ids) <= len(prompt_ids) + 1:
        raise ValueError("Assistant tokens are empty or overlap prompt tokens")
    if len(ids) > max_length:
        raise ValueError(f"Example would be truncated at {max_length} tokens")
    return {"input_ids": ids, "attention_mask": [1] * len(ids),
            "labels": [-100] * len(prompt_ids) + ids[len(prompt_ids):]}


def prepare_examples(rows, renderer, tokenizer, max_length):
    index = GrammarIndex(load_default_cards())
    for row in rows:
        request = route(row["question"])
        task = {"C": "correct", "G": "explain"}[row["task"]]
        if request.clarification or task not in request.tasks:
            raise ValueError(f"Production router misses {row['family_id']}")
        cards = index.search(request)
        yield row, encode_example(
            renderer, tokenizer, grounded_messages(request, cards), row["answer"], max_length
        )


def collate(features, padding_id):
    width = max(len(row["input_ids"]) for row in features)
    padding = {"input_ids": padding_id, "attention_mask": 0, "labels": -100}
    return {name: [row[name] + [pad] * (width - len(row[name])) for row in features]
            for name, pad in padding.items()}
