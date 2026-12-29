"""Learn multilingual question intent and span retrieval from authored conversations."""

from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from medha_local_llm import local_examples, recall_data, remember, train, train_pointer, transfer_data
from medha_local_llm.model import load_checkpoint
from medha_local_llm.nivo_transfer import digest
from medha_local_llm.span_pointer import SpanPointer, candidates, pack, query_ids


def labels() -> tuple[dict[str, int], dict[str, str]]:
    questions: dict[str, int] = {}
    contexts: dict[str, str] = {}
    observations = set()
    examples = train_pointer.examples()
    rows = local_examples.name_rows()
    _, valid = transfer_data.dialogue_datasets()
    recall_data.validate(rows, valid)
    for row in rows:
        examples.append(tuple(row[i]["content"] for i in (0, 2, 4, 5)))
    for first, second, q, answer in examples:
        observations.update((first, second))
        if not answer or any(ch.isdigit() for ch in answer):
            questions.setdefault(q, 0)
            continue
        matches = [i for i, text in enumerate((first, second), 1) if answer in text]
        if len(matches) != 1:
            continue
        turn = matches[0]
        source = (first, second)[turn - 1]
        if questions.setdefault(q, turn) != turn or contexts.setdefault(source, answer) != answer:
            raise ValueError("Ambiguous supervision.")
    # Positive spans give shorter and longer negative alternatives in unsegmented text.
    for names, forms in (
        (
            "和也 春 美月 春樹 太一 愛莉 隆 明日香 大和 優 希望 美穂",
            (
                "{}と呼びます。",
                "呼び名を{}にする。",
                "彼を{}と呼ぼう。",
                "私は{}です。",
                "{}に変えます。",
                "次から{}に変更して。",
                "私は{}と名乗ります。",
                "次は{}。",
                "{}に決定。",
                "{}に訂正。",
                "{}に改名。",
                "{}に修正してください。",
            ),
        ),
        (
            "明轩 小雪 清 张文 悦 宁 安琪 海洋 冬 阳光 云飞 陈勇",
            (
                "可以叫我{}吗？",
                "同学叫我{}。",
                "叫我{}就好。",
                "我叫{}。",
                "改叫{}。",
                "叫{}吧。",
                "从今天起叫{}吧。",
                "以后改叫{}好吗？",
                "你叫我{}。",
                "以后也叫我{}。",
                "大家都叫我{}。",
                "麻烦叫我{}。",
            ),
        ),
    ):
        for name in names.split():
            for form in forms:
                contexts[form.format(name)] = name
    for lang, lesson in remember.LESSONS.items():
        greeting, ask, alternative, follow = remember.PRACTICE[lang]
        for topic in (lesson.python, lesson.algebra):
            for template in (ask, alternative, *lesson.questions[:4]):
                example = template.format(topic[0])
                observations.update((example, greeting + " " + example))
                questions.setdefault(example, 0)
        observations.update((greeting, follow))
        questions.setdefault(follow, 0)
        for q in lesson.questions[:4]:
            observations.update(q.format(topic[0]) for topic in (lesson.python, lesson.algebra))
        observations.update(lesson.followups[:4])
    for text in sorted(observations):
        contexts.setdefault(text, "")
    return questions, contexts


def fit(head: SpanPointer, steps: int = 500) -> dict:
    if steps < 1:
        raise ValueError("Positive update count required.")
    questions, sources = labels()
    q = [torch.tensor(query_ids(text), dtype=torch.long) for text in questions]
    queries = torch.nn.utils.rnn.pad_sequence(q, batch_first=True)
    intents = torch.tensor(list(questions.values()))
    items, labels_for_source = [], []
    for text, answer in sources.items():
        part = candidates(text)
        if part is None:
            if answer:
                raise ValueError("No span in a positive training example.")
            continue
        items.append(part)
        labels_for_source.append(part.spans.index(answer) + 1 if answer else 0)
    context, shape = pack(items)
    targets = torch.tensor(labels_for_source)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.014)
    head.train()
    for _ in range(steps):
        i = torch.randint(len(queries), (48,))
        j = torch.randint(len(items), (48,))
        loss = F.cross_entropy(head.question_scores(queries[i]), intents[i])
        loss = loss + F.cross_entropy(head(context[j], shape[j]), targets[j])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    head.eval()
    data = json.dumps([questions, sources], sort_keys=True, ensure_ascii=False).encode()
    return {
        "steps": steps,
        "seed": 42,
        "batch_size_per_task": 48,
        "learning_rate": 0.014,
        "questions": len(queries),
        "negative_questions": int((intents == 0).sum()),
        "source_messages": len(items),
        "negative_sources": int((targets == 0).sum()),
        "corpus_sha256": hashlib.sha256(data).hexdigest(),
        "parameters": sum(p.numel() for p in head.parameters()),
    }


def attach(source: Path, path: Path) -> dict:
    before = digest(source)
    model, vocab = load_checkpoint(source, "cpu")
    if vocab.version != 3 or model.word_pointer is None or isinstance(model.word_pointer, SpanPointer):
        raise ValueError("Use a v3 checkpoint with a first-generation word pointer.")
    torch.manual_seed(42)
    model.word_pointer = SpanPointer(vocab)
    info = {
        "warm_start_sha256": before,
        "span_pointer": fit(model.word_pointer),
        "depth": len(model.blocks),
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    train._publish(path, model, vocab, False, info)
    restored, tokenizer = load_checkpoint(path, "cpu")
    if (
        before != digest(source)
        or tokenizer.state() != vocab.state()
        or not isinstance(restored.word_pointer, SpanPointer)
    ):
        raise ValueError("Unable to verify the span checkpoint.")
    weights = restored.state_dict()
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, weights[key], atol=0, rtol=0)
    return {"training": info, "checkpoint_sha256": digest(path)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(attach(args.source, args.out), indent=2))
