"""Learn to select and format single-turn values from multilingual instructions."""

from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from medha_local_llm import instruction_data as old, local_examples, nivo_numbers, train
from medha_local_llm.field_pointer import FieldPointer, SYMBOLS, fields
from medha_local_llm.model import load_checkpoint
from medha_local_llm.nivo_pilot import dialogue, serialize
from medha_local_llm.nivo_transfer import digest
from medha_local_llm.span_pointer import SpanPointer


def paired_requests() -> list[train.Conversation]:
    """Cross each context with both questions, so order alone cannot solve the task."""
    rows = []
    pairs = (
        (
            ("The reading changed from {} to {}.", "I replaced {} with {}.", "First {}, then {}."),
            ("Which number came first?", "Return the initial reading.", "Give the original value."),
            ("What is the current reading?", "Which number came last?", "Return the updated value."),
            ("Put {} inside square brackets.", "Wrap {} using square brackets."),
        ),
        (
            ("मैंने {} की जगह {} कर दिया।", "संख्या पहले {} और फिर {} थी।", "{} के बाद {} चुना।"),
            ("पहला अंक कौन सा था?", "शुरुआती संख्या क्या थी?", "पुराना मान लिखें।"),
            ("नवीनतम मान क्या है?", "अब कौन सा अंक है?", "अंतिम अंक वापस दो।"),
            ("केवल {} को वर्ग कोष्ठकों में दो।", "वर्ग कोष्ठक में संख्या {} रखो।"),
        ),
        (
            ("मी {} बदलून {} घेतले.", "सुरुवातीला {} नंतर {}.", "{} ऐवजी आता {} आहे."),
            ("पहिले मूल्य सांगा.", "आधी काय होते?", "मूळ संख्या कोणती?"),
            ("नवीन अंक काय आहे?", "आता मूल्य किती?", "शेवटचा अंक दाखवा."),
            ("{} याला चौकोनी कंस लावा.", "चौकोनी कंसात {} लिहा."),
        ),
        (
            ("முதல் {} அடுத்து {}.", "{} என்பதற்கு பதில் {} வைத்தேன்.", "{} இல் இருந்து {} என மாற்றினேன்."),
            ("முதலில் வந்த எண் எது?", "முந்தைய மதிப்பு என்ன?", "முதல் மதிப்பைக் கூறு."),
            ("புதிய எண் என்ன?", "இறுதி மதிப்பு எது?", "இப்போது எந்த எண்?"),
            ("{} ஐ சதுர அடைப்புக்குள் காட்டு.", "சதுர அடைப்புக்குறிகளில் {} எழுதுக."),
        ),
        (
            ("ആദ്യം {} പിന്നെ {}.", "ഞാൻ {} എന്നതിന് പകരം {} നൽകി.", "{} മാറ്റി {} വെച്ചു."),
            ("ആദ്യത്തെ മൂല്യം എന്താണ്?", "പഴയ നമ്പർ തിരികെ തരൂ.", "തുടക്കത്തിൽ എത്രയായിരുന്നു?"),
            ("ഇപ്പോൾ എത്രയാണ്?", "പുതിയ നമ്പർ തരൂ.", "അവസാനത്തെ മൂല്യം എന്ത്?"),
            ("ചതുര ബ്രാക്കറ്റിനുള്ളിൽ {} തരൂ.", "അക്കം {} ചതുര ബ്രാക്കറ്റുകളിൽ കാണിക്കൂ."),
        ),
        (
            ("بدأت بالعدد {} ثم كتبت {}.", "كان رقمي {} وأصبح {}.", "بدلت الرقم {} برقم {}."),
            ("ما الرقم الأصلي؟", "أعد الرقم الأول.", "ما كانت القيمة قبل التغيير؟"),
            ("أعطني القيمة النهائية.", "ما الرقم الجديد؟", "ما العدد الآن؟"),
            ("اكتب {} داخل قوسين مربعين فقط.", "ضع الرقم {} بين قوسين مربعين."),
        ),
        (
            ("{}を{}に直した。", "初めは{}、その次は{}。", "値を{}から{}へ変えた。"),
            ("元の数はいくつ？", "一番初めの値だけ。", "変更する前の数字は何ですか？"),
            ("現在の値を返して。", "新しい数だけ。", "最後の数字は何ですか？"),
            ("{}だけ角括弧で囲んで。", "角括弧に{}を入れて返して。"),
        ),
        (
            ("起先是{}，后来写成{}。", "从{}调到{}。", "我用{}之后换了{}。"),
            ("原始数字是多少？", "只给第一个数字。", "一开始是多少？"),
            ("目前是多少？", "只给最终数字。", "新数字是什么？"),
            ("用方括号包住{}。", "请输出方括号内的{}。"),
        ),
    )
    for contexts, first, last, wrapped in pairs:
        for c in contexts:
            for questions, value in ((first, "18"), (last, "41")):
                for q in questions:
                    rows.append(dialogue(c.format(18, 41) + " " + q, value))
        for template in wrapped:
            rows.append(dialogue(template.format(18), "[18]"))
    return rows


def practice() -> list[train.Conversation]:
    values = (18, 41, 65, 97)
    assert set(values).issubset(nivo_numbers.VALUES)
    positives = paired_requests() + old.flatten(old.multilingual(values, "train"))
    for p in local_examples.LANGUAGES.values():
        positives.extend(
            (
                dialogue(p.repeat.format(18), "18"),
                dialogue(p.bracket.format(18), "[18]"),
                dialogue(p.original.format(18, 41), "18"),
                dialogue(p.current.format(18, 41), "41"),
            )
        )
    for templates in old.CHANGES.values():
        for i, template in enumerate(templates):
            positives.append(dialogue(template.format(18, 41), "41" if i < 4 else "18"))
    for field, value in (("18", "18"), ('"cedar"', "cedar")):
        for surround, a, b in (
            ("parentheses", "(", ")"),
            ("square brackets", "[", "]"),
            ("double quotes", '"', '"'),
            ("braces", "{", "}"),
        ):
            for template in (
                "Please put {} in {}.",
                "Use {} around the value {}.",
                "Enclose {} in {}.",
                "Show only {} surrounded by {}.",
                "Wrap the field {} in {}.",
            ):
                args = (surround, field) if template.startswith("Use") else (field, surround)
                positives.append(dialogue(template.format(*args), a + value + b))
        for prompt in (
            "Repeat {} exactly.",
            "Only output {}.",
            "Copy the value {}.",
            "Send back {} with no other words.",
            "Return just {}.",
        ):
            positives.append(dialogue(prompt.format(field), value))
    for values_text, targets in (
        ('"red", "blue", "green"', ("red", "blue", "green")),
        ("18, 41, 65", ("18", "41", "65")),
    ):
        for i, position in enumerate(("first", "second", "third")):
            for form in (
                "Return the {} item in {}.",
                "From {1}, give the {0} entry.",
                "Choose the {} value from {}.",
                "Copy only the {} element of {}.",
            ):
                positives.append(dialogue(form.format(position, values_text), targets[i]))
    negatives = old.flatten(old.coding(values, "train"))
    for a, b in ((18, 41), (65, 97)):
        for sentence in (
            "What is {} plus {}?",
            "Add {} and {}.",
            "Calculate {} times {}.",
            "Please sort {} and {}.",
            "Is {} a prime?",
            "Who was born in {}?",
            "Find {} percent of {}.",
            "Round {} to the nearest ten.",
            "Make a list of {} entries.",
            "Subtract {} from {}.",
            "Find the square root of {}.",
            "Is {} greater than {}?",
            "Write Python to output {}.",
            "Explain the number {}.",
            "I have {} invoices.",
            "Do {} and {} have a common factor?",
            "Estimate the cost of {} parts costing {} each.",
            "Solve x + {} = {}.",
            "What is {} squared?",
            "What is {} divided by {}?",
            "Return the sum of {} and {}.",
            "Type {} words about cats.",
            "What is {} minus {}?",
            "What is the maximum of {} and {}?",
            "Can you describe {}?",
            "What happened in {}?",
            "Include {} examples.",
            "Write a story with {} characters.",
        ):
            negatives.append(dialogue(sentence.format(a, b), "abstain"))
    for q in (
        'Translate "hello".',
        'Define "engine".',
        'Is "red" a color?',
        'Explain "entropy".',
        'Write a poem about "snow".',
        'Who wrote "Hamlet"?',
        'Reverse "abc".',
    ):
        negatives.append(dialogue(q, "abstain"))
    rows = train.distinct_chats(positives + negatives)
    old.validate(rows, [])
    return rows


def examples(rows: list[train.Conversation]) -> tuple[torch.Tensor, torch.Tensor]:
    records = {}
    for row in rows:
        item = fields(row[0]["content"])
        if not item:
            continue
        values, features = item
        answer = row[-1]["content"]
        label = (0, 0, 0)
        for i, value in enumerate(values):
            if answer == value:
                label = (i + 1, 0, 0)
            elif (
                len(answer) == len(value) + 2
                and answer[1:-1] == value
                and answer[0] in SYMBOLS
                and answer[-1] in SYMBOLS
            ):
                label = (i + 1, SYMBOLS.index(answer[0]), SYMBOLS.index(answer[-1]))
        if records.setdefault(tuple(features), label) != label:
            raise ValueError("Conflicting instruction labels.")
    x = torch.nn.utils.rnn.pad_sequence([torch.tensor(key) for key in records], batch_first=True)
    return x, torch.tensor(list(records.values()))


def attach(source: Path, path: Path, steps: int = 450) -> dict:
    before = digest(source)
    model, vocab = load_checkpoint(source, "cpu")
    if type(model.word_pointer) is not SpanPointer or steps < 1:
        raise ValueError("Use a span checkpoint and positive update count.")
    torch.manual_seed(42)
    head = FieldPointer(vocab)
    prior = dict(model.word_pointer.named_parameters())
    with torch.no_grad():
        for name, param in prior.items():
            head.get_parameter(name).copy_(param).requires_grad_(False)
    model.word_pointer = head
    params = [p for p in head.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.02)
    rows = practice()
    x, y = examples(rows)
    head.train()
    for _ in range(steps):
        i = torch.randint(len(x), (64,))
        action, symbols = head.field_logits(x[i])
        loss = F.cross_entropy(action, y[i, 0]) + F.cross_entropy(symbols.transpose(1, 2), y[i, 1:])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
    head.eval()
    if any(not torch.equal(head.get_parameter(key), value) for key, value in prior.items()):
        raise RuntimeError("Previously trained pointer changed.")
    info = {
        "warm_start_sha256": before,
        "seed": 42,
        "steps": steps,
        "learning_rate": 0.02,
        "batch_size": 64,
        "corpus_sha256": hashlib.sha256(serialize(rows)).hexdigest(),
        "examples": len(x),
        "negative_examples": int(y[:, 0].eq(0).sum()),
        "depth": len(model.blocks),
        "parameters": sum(p.numel() for p in model.parameters()),
        "trained_parameters": sum(p.numel() for p in params),
    }
    train._publish(path, model, vocab, False, info)
    restored, t = load_checkpoint(path, "cpu")
    weights = restored.state_dict()
    if (
        before != digest(source)
        or t.state() != vocab.state()
        or any(not torch.equal(weights[key], value) for key, value in model.state_dict().items())
    ):
        raise RuntimeError("Checkpoint verification failed.")
    return {"training": info, "checkpoint_sha256": digest(path)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(attach(args.source, args.out), indent=2))
