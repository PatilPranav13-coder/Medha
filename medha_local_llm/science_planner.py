"""Learn solution forms and operand roles from worked answers using sparse text classifiers."""

from __future__ import annotations

import math
import hashlib
import re
import unicodedata
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

import torch

from .science_mathcheck import check_math, complete_math

NUMBER = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
EXPRESSION = re.compile(
    rf"(?P<a>{NUMBER})\s*(?P<op>[*/+-])\s*(?P<sqrt>sqrt\(\s*)?(?P<b>{NUMBER})\s*\)?\s*(?:=|~|≈)\s*{NUMBER}"
)

# Lexical features use no externally trained embeddings. Values are masked so the classifier
# has to use the words and units around a number rather than memorizing an operand pair.
MEASURE = re.compile(r"(?<![\w.^])[-+]?(?:\d+(?:\.\d+)?|\.\d+)")
LEX = re.compile(r"[a-zμω]+(?:[23])?(?:/[a-zμω]+(?:[23])?)*|[-+]?(?:\d+(?:\.\d+)?|\.\d+)|[%/]")
SPELLING = {
    "metres": "m",
    "meters": "m",
    "metre": "m",
    "meter": "m",
    "seconds": "s",
    "second": "s",
    "minutes": "min",
    "minute": "min",
    "hours": "h",
    "hour": "h",
    "litres": "l",
    "liters": "l",
    "volts": "v",
    "amperes": "a",
    "amps": "a",
    "newtons": "n",
    "grams": "g",
    "milligrams": "mg",
    "millimetres": "mm",
    "millimeters": "mm",
    "centimetres": "cm",
    "centimeters": "cm",
    "joules": "j",
    "kelvins": "k",
    "watts": "w",
    "ohms": "ohm",
    "ω": "ohm",
}


def norm(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold().replace("−", "-").replace("µ", "μ")


def tokens(text: str) -> list[str]:
    result = []
    for word in LEX.findall(norm(text)):
        if word[0] in "-+.0123456789":
            word = "#"
        else:
            word = SPELLING.get(word, word)
        result.append(word)
    return result


def features(question: str) -> tuple[str, ...]:
    words = tokens(question)
    result = {"w:" + w for w in words}
    result.update("b:" + a + " " + b for a, b in zip(words, words[1:]))
    result.update("s:" + a + " " + b for a, b in zip(words, words[2:]))
    for word in set(words):
        if len(word) >= 4:
            padded = "^" + word + "$"
            result.update("c:" + padded[i : i + 3] for i in range(len(padded) - 2))
    return tuple(sorted(result))


def mentions(question: str) -> list:
    return list(MEASURE.finditer(norm(question)))


def role_features(question: str, match, i: int, count: int, topic: str) -> tuple[str, ...]:
    text = norm(question)
    before = tokens(text[: match.start()])[-6:][::-1]
    after = tokens(text[match.end() :])[:6]
    features = set()
    for name, window in (("L", before), ("R", after)):
        for pos, word in enumerate(window):
            features.add(f"{name}{pos}:{word}")
            features.add(f"{name}:{word}")
        features.update(f"{name}:{a}_{b}" for a, b in zip(window, window[1:]))
    features.add(f"pos:{i}/{count}")
    return tuple(sorted({f"r:{s}" for s in features} | {f"r:{topic}:{s}" for s in features}))


class LinearText:
    """Class-balanced multinomial logistic regression fitted with full-batch Adagrad."""

    def __init__(self, state: dict):
        self.state = state
        self.names = state["names"]
        self.lookup = {f: i for i, f in enumerate(state["vocabulary"])}
        self.scales = state["scales"]
        self.weights = state["weights"]
        self.bias = state["bias"]

    def encode(self, terms: tuple[str, ...]) -> tuple[list[int], list[float]]:
        ids = sorted({self.lookup[t] for t in terms if t in self.lookup})
        vals = [self.scales[i] for i in ids]
        length = math.sqrt(sum(x * x for x in vals)) or 1.0
        return ids, [v / length for v in vals]

    def scores(self, terms: tuple[str, ...]) -> torch.Tensor:
        idx, vals = self.encode(terms)
        if not idx:
            return self.bias.clone()
        return self.bias + torch.mv(self.weights[idx].T, torch.tensor(vals))

    def predict(self, terms: tuple[str, ...]) -> tuple[str, float]:
        probs = self.scores(terms).softmax(0)
        winner = int(probs.argmax())
        return self.names[winner], float(probs[winner])

    @classmethod
    def fit(cls, docs: list[tuple[str, ...]], labels: list[str]) -> LinearText:
        names = sorted(set(labels))
        df = Counter(t for doc in docs for t in doc)
        vocab = sorted(t for t, n in df.items() if n >= 2)
        scales = [
            (1 + min(3, math.log((len(docs) + 1) / (df[t] + 1))))
            * (0.38 if t.startswith("c:") else 0.65 if t.startswith("s:") else 1)
            for t in vocab
        ]
        state = {
            "names": names,
            "vocabulary": vocab,
            "scales": scales,
            "weights": torch.zeros(len(vocab), len(names)),
            "bias": torch.zeros(len(names)),
        }
        classifier = cls(state)
        if len(names) == 1:
            return classifier
        indices, values, offsets = [], [], [0]
        for doc in docs:
            cols, vals = classifier.encode(doc)
            indices.extend(cols)
            values.extend(vals)
            offsets.append(len(indices))
        x = torch.sparse_csr_tensor(
            torch.tensor(offsets), torch.tensor(indices), torch.tensor(values), size=(len(docs), len(vocab))
        )
        xt = x.transpose(0, 1).to_sparse_csr()
        y = torch.tensor([names.index(k) for k in labels])
        yhot = torch.nn.functional.one_hot(y, len(names)).float()
        # Square-root weighting prevents common branches from drowning rare worked forms.
        importance = y.bincount(minlength=len(names)).float().rsqrt()[y].unsqueeze(1)
        importance /= importance.sum()
        w, b = classifier.weights, classifier.bias
        acc = torch.full_like(w, 1e-7)
        bacc = torch.full_like(b, 1e-6)
        for _ in range(50):
            error = ((torch.sparse.mm(x, w) + b).softmax(1) - yhot) * importance
            grad = torch.sparse.mm(xt, error) + 0.00008 * w
            gb = error.sum(0)
            acc.addcmul_(grad, grad)
            bacc.addcmul_(gb, gb)
            w.addcdiv_(grad, acc.sqrt(), value=-0.5)
            b.addcdiv_(gb, bacc.sqrt(), value=-0.2)
        return classifier


def parse_target(topic: str, answer: str) -> tuple[str, dict, tuple[str, ...]]:
    match = EXPRESSION.search(answer)
    if match is None:
        return answer, {"type": "text", "answer": answer}, ()
    op = "sqrt" if match["sqrt"] else match["op"]
    principle = answer[: match.start()].strip()
    unit = answer[match.end() :].strip().rstrip(".").strip()
    pattern = {"type": "formula", "principle": principle, "operator": op, "unit": unit}
    return f"{topic}|{op}|{unit}|{principle}", pattern, (match["a"], match["b"])


class SciencePlanner:
    """The saved model contains classifier weights and learned output forms, never test keys."""

    def __init__(self, state: dict):
        if state.get("version") != 1:
            raise ValueError("Unsupported scientific planner format.")
        self.state = state
        self.topic = LinearText(state["topic"])
        self.form = {k: LinearText(v) for k, v in state["form"].items()}
        self.role = LinearText(state["role"])
        self.patterns = state["patterns"]

    @classmethod
    def fit(cls, training: list[dict]) -> SciencePlanner:
        all_docs, topics, role_docs, roles = [], [], [], []
        form_docs = defaultdict(list)
        form_labels = defaultdict(list)
        patterns = {}
        for record in training:
            q, answer = (m["content"] for m in record["messages"][1:])
            topic = record["topic"]
            form, pattern, operands = parse_target(topic, answer)
            doc = features(q)
            all_docs.append(doc)
            topics.append(topic)
            form_docs[topic].append(doc)
            form_labels[topic].append(form)
            patterns[form] = pattern
            if operands:
                spans = mentions(q)
                values = [Decimal(m.group()) for m in spans]
                targets = [Decimal(s) for s in operands]
                if targets[0] == targets[1] or any(values.count(v) != 1 for v in targets):
                    continue
                for i, (span, value) in enumerate(zip(spans, values, strict=True)):
                    role_docs.append(role_features(q, span, i, len(spans), topic))
                    roles.append(
                        "left" if value == targets[0] else "right" if value == targets[1] else "unused"
                    )
        return cls(
            {
                "version": 1,
                "topic": LinearText.fit(all_docs, topics).state,
                "form": {k: LinearText.fit(v, form_labels[k]).state for k, v in form_docs.items()},
                "role": LinearText.fit(role_docs, roles).state,
                "patterns": patterns,
            }
        )

    def propose(self, question: str) -> dict:
        doc = features(question)
        topic, topic_p = self.topic.predict(doc)
        form, form_p = self.form[topic].predict(doc)
        pattern = self.patterns[form]
        trace = {
            "topic": topic,
            "topic_score": topic_p,
            "form_score": form_p,
            "accepted": False,
            "source": "decoder",
            "expression": None,
            "arithmetic": "unchecked",
        }
        # These gates are fixed before inspecting the evaluation outputs; scores are uncalibrated.
        threshold = self.state.get("explanation_threshold", 0.48) if pattern["type"] == "text" else 0.48
        if min(topic_p, form_p) < threshold:
            return trace
        if pattern["type"] == "text":
            return {**trace, "accepted": True, "source": "learned_explanation", "answer": pattern["answer"]}
        spans = mentions(question)
        if not 2 <= len(spans) <= 8:
            return trace
        probs = [
            self.role.scores(role_features(question, s, i, len(spans), topic)).log_softmax(0)
            for i, s in enumerate(spans)
        ]
        left, right = (self.role.names.index(s) for s in ("left", "right"))
        pairs = sorted(
            (
                (float(p[left] + q[right]), i, j)
                for i, p in enumerate(probs)
                for j, q in enumerate(probs)
                if i != j
            ),
            reverse=True,
        )
        _, i, j = pairs[0]
        op = pattern["operator"]
        if op != "*" and (pairs[0][0] - pairs[1][0] < 0.35):
            return trace
        a, b = spans[i].group(), spans[j].group()
        expression = f"{a} / sqrt({b})" if op == "sqrt" else f"{a} {op} {b}"
        value = complete_math(question, expression)
        if value is None:
            return trace
        unit = " " + pattern["unit"] if pattern["unit"] else ""
        answer = f"{pattern['principle']} {expression} ≈ {value}{unit}."
        checked = check_math(question, answer)
        # Only a positive verdict may authorize a formula. Explanatory error
        # strings can change and unknown units must not accidentally pass.
        if checked["status"] != "arithmetic_verified":
            return trace
        return {
            **trace,
            "accepted": True,
            "source": "learned_formula",
            "expression": expression,
            "result": value,
            "arithmetic": "expression_evaluated",
            "unit_check": checked["status"],
            "before_arithmetic": f"{pattern['principle']} {expression}{unit}.",
            "answer": checked["answer"],
        }

    @classmethod
    def load(cls, path: Path) -> SciencePlanner:
        return cls(torch.load(path, map_location="cpu", weights_only=True))

    @classmethod
    def load_paired(cls, path: Path, checkpoint: Path) -> SciencePlanner:
        with checkpoint.open("rb") as stream:
            identity = hashlib.file_digest(stream, "sha256").hexdigest()
        planner = cls.load(path)
        if planner.state.get("checkpoint_sha256") != identity:
            raise ValueError("Scientific planner and decoder checkpoint belong to different runs.")
        return planner


def resolve_answer(planner: SciencePlanner, question: str, raw: str) -> dict:
    proposed = planner.propose(question)
    raw_check = check_math(question, raw)
    answer = proposed["answer"] if proposed["accepted"] else raw_check["answer"]
    return {"raw_check": raw_check, "plan": proposed, "answer": answer}


SCIENCE_SYSTEM = "Answer the science question. Give the result and a brief reason."


@torch.inference_mode()
def scientific_reply(net, tokenizer, planner: SciencePlanner, question: str) -> dict:
    ids = tokenizer.encode_chat(
        [{"role": "system", "content": SCIENCE_SYSTEM}, {"role": "user", "content": question}],
        add_assistant_prompt=True,
    )
    budget = min(72, net.config.block_size - len(ids))
    if budget < 1:
        raise ValueError("The full question exceeds the scientific checkpoint's context window.")
    device = net.token_embedding.weight.device
    generated = net.generate(
        torch.tensor([ids], dtype=torch.long, device=device),
        budget,
        temperature=1.0,
        top_k=1,
        top_p=1.0,
        eos_token_id=tokenizer.eos_token_id,
    )
    tail = generated[0, len(ids) :].tolist()
    end = tail.index(tokenizer.eos_token_id) if tokenizer.eos_token_id in tail else len(tail)
    return resolve_answer(planner, question, tokenizer.decode(tail[:end]))
