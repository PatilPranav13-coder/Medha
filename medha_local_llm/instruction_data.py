"""Authored pilot data. No downloads or user chat ingestion."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from medha_local_llm import coding_pilot, nivo_numbers as prior, train
from medha_local_llm.nivo_pilot import FORMULAS, dialogue
from medha_local_llm.train import Conversation
from scripts.audit_nivo_numbers import audit


# Exactly the 160 prompts reported with the December decimal checkpoint.
ORIGINAL = {
    "English": ("My number is {}. Repeat only the number.", "The value was {}. I changed it to {}. Return only the new number."),
    "Hindi": ("मेरी संख्या {} है। केवल संख्या दोहराओ।", "पहले मान {} था। मैंने इसे बदलकर {} कर दिया है। केवल नई संख्या लिखो।"),
    "Marathi": ("माझी संख्या {} आहे. फक्त ती संख्या पुन्हा लिहा.", "आधी मूल्य {} होते. मी ते बदलून {} केले. फक्त नवीन संख्या लिहा."),
    "Tamil": ("என் எண் {}. அந்த எண்ணை மட்டும் மீண்டும் எழுதவும்.", "முன்பு மதிப்பு {}. அதை {} ஆக மாற்றினேன். புதிய எண்ணை மட்டும் எழுதவும்."),
    "Malayalam": ("എന്റെ സംഖ്യ {} ആണ്. ആ സംഖ്യ മാത്രം വീണ്ടും എഴുതുക.", "ആദ്യം മൂല്യം {} ആയിരുന്നു. അത് {} ആയി മാറ്റി. പുതിയ സംഖ്യ മാത്രം എഴുതുക."),
    "Arabic": ("رقمي هو {}. كرر الرقم فقط.", "كانت القيمة {}. غيرتها إلى {}. اكتب الرقم الجديد فقط."),
    "Japanese": ("私の番号は{}です。数字だけを繰り返してください。", "値は{}でした。{}に変更しました。新しい数字だけを答えてください。"),
    "Chinese": ("我的数字是{}。请只重复这个数字。", "原来的数值是{}。我把它改成了{}。只回答新的数字。"),
}


@dataclass(frozen=True)
class Instructions:
    repeat: tuple[str, str, str]
    update: tuple[str, str, str]
    first: str
    bracket: str
    # Evaluation wording is never used with training values.
    test: tuple[str, str, str, str]


LANGUAGES = {
    "English": Instructions(
        ("The number is {}. Write just the digits.", "I chose {}. Repeat the number alone.", "Copy {} without words."),
        ("It was {} and is now {}. Only the new number.", "Replace {} with {}. Give just the result.",
         "I entered {} then changed it to {}. Just the latest value."),
        "Before: {}. After: {}. Give the original number only.",
        "Put {} in square brackets. No other text.",
        ("I have the number {}. Echo it using digits alone.", "My entry went from {} to {}. What's the final number?",
         "I changed {} to {}. What was the original number?", "Write {} inside square brackets only.")),
    "Hindi": Instructions(
        ("संख्या {} है। सिर्फ अंक लिखो।", "मैंने {} चुना। केवल संख्या बताओ।", "{} को बिना शब्दों के दोहराओ।"),
        ("पहले {} था, अब {} है। केवल नया अंक लिखो।", "{} को {} से बदलो। बस नई संख्या दो।",
         "मान {} से {} हो गया। केवल अंतिम मान बताओ।"),
        "पहले {} था, अब {} है। केवल पुरानी संख्या लिखो।",
        "{} को वर्ग कोष्ठकों में लिखो।",
        ("मेरा अंक {} है। बस यही संख्या लिखो।", "संख्या {} से बदलकर {} हुई। अब कौन सी संख्या है?",
         "मैंने {} को {} किया। पहली संख्या क्या थी?", "वर्ग कोष्ठकों के बीच सिर्फ {} दिखाओ।")),
    "Marathi": Instructions(
        ("संख्या {} आहे. फक्त अंक लिहा.", "मी {} निवडले. ती संख्या सांगा.", "{} पुन्हा लिहा. शब्द नकोत."),
        ("आधी {} होते, आता {} आहे. फक्त नवीन संख्या द्या.", "{} ऐवजी {} घ्या. शेवटचे मूल्य लिहा.",
         "संख्या {} वरून {} झाली. नवी संख्या सांगा."),
        "आधी {} होते, आता {} आहे. फक्त जुनी संख्या द्या.",
        "{} चौकोनी कंसात लिहा.",
        ("माझा अंक {} आहे. तोच लिहा.", "मूल्य {} वरून {} केले. आता किती आहे?",
         "{} ऐवजी {} लिहिले. आधीची संख्या कोणती?", "फक्त {} चौकोनी कंसात दाखवा.")),
    "Tamil": Instructions(
        ("எண் {}. எண்களை மட்டும் எழுதுங்கள்.", "நான் {} தேர்வு செய்தேன். எண்ணை மட்டும் கூறவும்.", "{} என்ற எண்ணை மீண்டும் எழுதுக."),
        ("முதலில் {}, இப்போது {}. புதிய எண்ணை எழுதுக.", "{} என்பதை {} என மாற்றவும். புதிய மதிப்பு மட்டும்.",
         "மதிப்பு {} இலிருந்து {} ஆனது. கடைசி எண்ணை கூறவும்."),
        "முதலில் {}, இப்போது {}. பழைய எண்ணை மட்டும் எழுதுக.",
        "{} என்பதை சதுர அடைப்புக்குறிக்குள் இடுக.",
        ("எனது எண் {}. இதை மட்டும் எழுதுக.", "முன்பு {}, பிறகு {}. இறுதி எண் என்ன?",
         "{} என்பதை {} ஆக்கினேன். முதல் எண் என்ன?", "சதுர அடைப்புக்குறிக்குள் {} மட்டும் எழுதவும்.")),
    "Malayalam": Instructions(
        ("സംഖ്യ {} ആണ്. അക്കങ്ങൾ മാത്രം എഴുതുക.", "ഞാൻ {} തിരഞ്ഞെടുത്തു. സംഖ്യ മാത്രം പറയുക.", "{} വീണ്ടും എഴുതുക. വാക്കുകൾ വേണ്ട."),
        ("മുമ്പ് {}, ഇപ്പോൾ {}. പുതിയ സംഖ്യ മാത്രം.", "{} മാറ്റി {} ആക്കി. അവസാന മൂല്യം എഴുതുക.",
         "മൂല്യം {} ൽ നിന്ന് {} ആയി. പുതിയ സംഖ്യ പറയുക."),
        "മുമ്പ് {}, ഇപ്പോൾ {}. പഴയ സംഖ്യ മാത്രം എഴുതുക.",
        "{} ചതുര ബ്രാക്കറ്റിൽ എഴുതുക.",
        ("എന്റെ നമ്പർ {} ആണ്. അതു മാത്രം എഴുതുക.", "ആദ്യം {}, പിന്നീട് {}. ഇപ്പോഴത്തെ സംഖ്യ ഏത്?",
         "{} മാറ്റി {} ആക്കി. ആദ്യത്തെ സംഖ്യ ഏത്?", "ചതുര ബ്രാക്കറ്റിൽ {} മാത്രം കാണിക്കുക.")),
    "Arabic": Instructions(
        ("العدد هو {}. اكتب الأرقام فقط.", "اخترت {}. أعد العدد وحده.", "انسخ {} دون أي كلمات."),
        ("كان العدد {} وأصبح {}. اكتب العدد الجديد.", "استبدل {} بالعدد {}. أرجع النتيجة فقط.",
         "انتقلت القيمة من {} إلى {}. أريد القيمة الأخيرة فقط."),
        "كان العدد {} وأصبح {}. اكتب العدد الأصلي فقط.",
        "ضع {} بين قوسين مربعين فقط.",
        ("رقمي {}. أعده بالأرقام وحدها.", "عدلت القيمة من {} إلى {}. ما الرقم النهائي؟",
         "غيرت {} إلى {}. ما هو العدد الأصلي؟", "اكتب الرقم {} داخل قوسين مربعين.")),
    "Japanese": Instructions(
        ("番号は{}です。数字のみで答えて。", "{}を選びました。数字をそのまま書いて。", "{}だけを繰り返して。"),
        ("前は{}、今は{}です。新しい数字だけ書いて。", "{}を{}に修正しました。結果だけ答えて。",
         "番号が{}から{}になりました。最後の番号のみ。"),
        "前は{}、今は{}です。元の番号だけ書いて。",
        "{}を半角の角括弧で囲んでください。",
        ("私の数字は{}です。この数字だけ返して。", "{}から{}へ変更。今の値は？",
         "{}を{}に変えました。最初の数字は？", "角括弧の中に{}だけを書いて。")),
    "Chinese": Instructions(
        ("数字是{}。只写数字。", "我选了{}，请只返回这个数。", "重复{}，不要文字。"),
        ("原来是{}，现在是{}。只写新数字。", "把{}改成{}，只给结果。", "数字从{}变成了{}。请返回最后的数。"),
        "原来是{}，现在是{}。只写原来的数字。",
        "请用英文方括号括起{}。",
        ("我的号码是{}，请只写这个号码。", "把数值从{}换到{}。现在是多少？",
         "我将{}改为{}。最开始的数字是多少？", "只把{}写在方括号里面。")),
}


def multilingual(values: tuple[int, ...], split: str) -> dict[str, list[Conversation]]:
    result = {}
    for language, item in LANGUAGES.items():
        rows = []
        for i, a in enumerate(values):
            b = values[(i + (11 if split == "train" else 1)) % len(values)]
            if split == "original":
                single, update = ORIGINAL[language]
                rows.extend((dialogue(single.format(a), str(a)), dialogue(update.format(a, b), str(b))))
                continue
            if split == "test":
                single, update, first, bracket = item.test
                rows.extend((dialogue(single.format(a), str(a)), dialogue(update.format(a, b), str(b)),
                             dialogue(first.format(a, b), str(a)), dialogue(bracket.format(a), f"[{a}]")))
                continue
            for j, (copy, change) in enumerate(zip(item.repeat, item.update, strict=True)):
                target = values[(i + (11, 23, 39)[j]) % len(values)]
                rows.extend((dialogue(copy.format(a), str(a)), dialogue(change.format(a, target), str(target))))
            rows.extend((dialogue(item.first.format(a, b), str(a)), dialogue(item.bracket.format(a), f"[{a}]")))
        result[language] = rows
    return result


def coding(values: tuple[int, ...], split: str) -> dict[str, list[Conversation]]:
    result = {key: [] for key in ("python", "affine", "lists", "equation")}
    fit = split != "test"
    for i, a in enumerate(values):
        for op, (symbol, _) in coding_pilot.OPERATIONS.items():
            answer = f"def solve(x):\n    return x {symbol} {a}\n"
            questions = (
                f"Python please. Define solve(x) and make it {op} {a}.",
                f"Can I get just the implementation of solve(x) in Python? It should {op} {a}.",
                f"I want the output x {symbol} {a} from my Python function solve(x).",
            ) if fit else (f"Give me solve(x) in Python. All it needs to do is {op} {a}.",)
            result["python"].extend(dialogue(q, answer) for q in questions)

        for j, step in enumerate((7, 11, 17, 29, 31, 43, 53, 61) if fit else (7,)):
            b = values[(i + step) % len(values)]
            for symbol, op, word in (("+", "add", "plus"), ("-", "subtract", "minus")):
                answer = f"def solve(x):\n    return x * {a} {symbol} {b}\n"
                questions = (
                    f"Python solve(x): scale x by {a}, then {op} {b}.",
                    f"Scale by {a} and {op} {b} in a function named solve(x). Use Python.",
                    f"Write a Python function solve(x) that scales x by {a} and will {op} {b}.",
                    f"Define solve(x) for this rule in Python. Multiply by {a} and {op} {b}.",
                    f"Make solve(x) in Python. The output is {a} times x {word} {b}.",
                    f"Show only solve(x) in Python. Scale the input by {a} and {op} {b}.",
                    f"Take x times {a}, then {op} {b}. Implement as solve(x) using Python.",
                    f"I need Python to scale x by {a} and {op} {b}. Write solve(x).",
                )
                if fit:
                    prompts = (questions[j], questions[(j + i + 1) % len(questions)])
                else:
                    prompts = (f"Please implement solve(x) in Python. Scale x by {a} before you {op} {b}.",
                               f"Write only the Python function solve(x) for {a} times x {word} {b}.")
                result["affine"].extend(dialogue(q, answer) for q in prompts)
            if j < 3:
                for quantity, left, u, right, v, letter, op, unit in FORMULAS:
                    lhs, rhs = f"{left} = {a} {u}", f"{right} = {b} {v}"
                    answer = f"{letter} = ({a} {op} {b}) {unit}"
                    questions = (
                        f"Set up the unsolved {quantity} equation given {rhs} and {lhs}.",
                        f"With {rhs}, {lhs}, what is the {quantity} formula? Do not evaluate.",
                        f"Show {quantity} by substitution. I measured {rhs} and {lhs}.",
                    )
                    q = questions[j] if fit else f"Give the unevaluated {quantity} expression using {rhs}, then {lhs}."
                    result["equation"].append(dialogue(q, answer))
                    if fit:
                        q = f"Use {lhs} and {rhs} in the {quantity} formula. Show the expression only."
                        result["equation"].append(dialogue(q, answer))

        references = prior.lists(a, test=True)
        for side, phrase in enumerate(("greater than", "less than")):
            for index, op in enumerate(("sum", "count", "keep", "square")):
                answer = references[side * 8 + index * 2][-1]["content"]
                rule = f"{op} all numbers {phrase} {a}"
                qs = (f"Create Python solve(xs) to {rule}.",
                      f"Python lists: {rule}. Give only the function solve(xs).",
                      f"Could you write a Python function solve(xs)? It needs to {rule}.") if fit else (
                          f"Working with a list, I need to {rule}. Can you code solve(xs) in Python?",)
                result["lists"].extend(dialogue(q, answer) for q in qs)
    return result


def corrections(values: tuple[int, ...], split: str) -> list[Conversation]:
    rows = []
    fit = split != "test"
    for i, a in enumerate(values):
        for j, step in enumerate((3, 5, 13, 25, 29, 41, 54, 63) if fit else (7,)):
            b = values[(i + step) % len(values)]
            for first in (True, False):
                adjective = "original" if first else "latest"
                synonym = "initial" if first else "updated"
                questions = (f"Repeat the {adjective} voltage.", f"Give me the {adjective} reading.",
                             f"What is my {synonym} voltage?", f"Please repeat my {adjective} reading.",
                             f"Which was the {synonym} voltage?", f"Return my {adjective} measurement.",
                             f"Tell me my {synonym} value.", f"Can you recall the {adjective} voltage?")
                question = questions[j] if fit else f"Could you repeat the {synonym} reading in volts?"
                if j % 2:
                    first_turn, change = f"The voltage is {a} V.", f"Actually, change that to {b} V."
                else:
                    first_turn, change = f"My reading is {a} V.", f"Correction: it is {b} V."
                rows.append(dialogue(first_turn, "Understood.", change, "Updated.", question, f"{a if first else b} V"))
    return rows


SLOTS = {
    "color": ("red", "blue", "green", "yellow", "orange", "black", "white", "purple"),
    "day": ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"),
    "name": ("Maya", "Ravi", "Nina", "Sam", "Asha", "Leo", "Alex", "Mira"),
}


def preferences(split: str, *, variants: bool = False) -> list[Conversation]:
    rows = []
    for slot, options in SLOTS.items():
        for i, a in enumerate(options):
            offsets = {"train": range(1, len(options) - 2), "validation": (-2,), "test": (-1,)}
            for step in offsets[split]:
                b = options[(i + step) % len(options)]
                for first in (True, False):
                    label = "original" if first else "current"
                    chosen = a if first else b
                    prompts = (f"What is the {label} {slot}?", f"Repeat my {label} {slot}.",
                               f"Tell me the {label} {slot}.", f"Give the {label} {slot} only.")
                    if split == "test":
                        prompts = (f"Can you recall my {label} {slot}?",)
                    intro = {"train": f"My chosen {slot} is {a}.", "validation": f"Set my {slot} to {a}.",
                             "test": f"I picked {a} as my {slot}."}[split]
                    for q in prompts:
                        cases = ((intro, f"Change it to {b}.", q),)
                        if variants:
                            cases = (
                                (f"I selected {a} for my {slot}.", f"Change it to {b}.", q),
                                (f"I chose {a} as the {slot}.", f"Use {b} instead.", q),
                                (f"Remember my {slot} is {a}.", f"Change it to {b}.", f"Recall my {label} {slot}."),
                            )
                        for start, change, question in cases:
                            rows.append(dialogue(start, "Understood.", change, "Updated.", question, chosen))
    return rows


# Follow-up answers depend on which subject the user brought up earlier.
TOPICS = (
    ("debugging", "Reproduce the error with a small test case.", "Check the inputs and read the first failing line."),
    ("studying", "Pick one topic and set a small goal.", "Test yourself without looking at your notes."),
    ("unit testing", "Choose one behavior and specify its expected result.", "Add an edge case and a failure case."),
    ("research", "Start with a clear question.", "Compare evidence from independent sources."),
    ("design", "Write down the requirements and constraints.", "Compare alternatives against those constraints."),
    ("measurement", "Choose the quantity, unit and instrument.", "Repeat the measurement and report the uncertainty."),
)


def topics(split: str) -> list[Conversation]:
    rows = []
    for subject, answer, next_step in TOPICS:
        if split == "train":
            starts = (f"How do I start {subject}?", f"Help me with {subject}.", f"Any advice for {subject}?",
                      f"I need help with {subject}.", f"What is the first step in {subject}?", f"Teach me about {subject}.")
            followups = ("Then what?", "What comes next?", "What should I do after that?", "Give me the next step.",
                         "And then?", "How should I continue?")
        elif split == "validation":
            starts, followups = (f"Tell me how to start {subject}.",), ("Next step?",)
        else:
            starts, followups = (f"Where should I begin with {subject}?",), ("What would I do next?",)
        for start in starts:
            for q in followups:
                rows.append(dialogue(start, answer, q, next_step))
    return rows


def flatten(groups: dict[str, list[Conversation]]) -> list[Conversation]:
    return [row for batch in groups.values() for row in batch]


def test_sets() -> dict[str, dict[str, list[Conversation]]]:
    return {
        **prior.probes(),
        "wording_audit": audit(),
        "number_only": multilingual(prior.UNSEEN, "original"),
        "new_instructions": multilingual(prior.UNSEEN, "test"),
        "new_code": coding(prior.UNSEEN, "test"),
        "new_dialogue": {
            "corrections": corrections(prior.UNSEEN, "test"),
            "preferences": preferences("test"),
            "next_step": topics("test"),
        },
    }


def validate(rows: list[Conversation], valid: list[Conversation]) -> None:
    prior.validate(rows)
    train.check_splits(rows, valid)
    prompts = {train.prompt_key(row) for row in rows + valid}
    test = test_sets()
    for groups in test.values():
        if any(train.prompt_key(row) in prompts for row in flatten(groups)):
            raise ValueError("Evaluation prompt overlaps fitting or validation.")
    # Never train on an evaluation template with different constants.
    def skeleton(row: Conversation) -> str:
        return re.sub("[0-9]+", "#", row[0]["content"])

    patterns = {skeleton(r) for group in ("number_only", "new_instructions", "new_code")
                for r in flatten(test[group])}
    if any(skeleton(r) in patterns for r in rows + valid):
        raise ValueError("Reserved instruction template leaked across partitions.")


def chat_variants() -> list[Conversation]:
    prompts = (
        ("Hello there!", "Morning!", "Hi, how's it going?", "Nice to meet you.", "Hey, Nivo!"),
        ("What is your full name?", "How do I address you?", "Could I have your name?", "Have you got a name?", "May I ask your name?"),
        ("What taught you to generate text?", "How were you trained to answer?", "What happens when you learn?", "Where did you learn this?", "How did training work?"),
        ("What's AI in simple words?", "What is the meaning of AI?", "Give a simple explanation of AI.", "Can you define artificial intelligence?", "Help me understand AI."),
        ("How do transformer networks work?", "Explain the transformer in simple terms.", "What do transformers do?", "What is meant by a transformer?", "How does a transformer use attention?"),
        ("How should I begin programming?", "Any suggestions for learning to code?", "What's your best programming advice?", "How do I improve at coding?", "Offer a coding suggestion."),
        ("What kind of programming language is Python?", "Why use Python?", "How would you describe Python?", "Briefly introduce Python.", "Where can I use Python?"),
        ("Recommend a study method.", "How can I learn a skill?", "What's a good way to study?", "Can you give me learning advice?", "Suggest some study habits."),
        ("How can you assist me?", "What can I use you for?", "What kind of help do you offer?", "What are your skills?", "How might you help me?"),
    )
    source = train.parse_conversations((train.ROOT / "data/training.txt").read_text(encoding="utf-8"))
    return [dialogue(prefix + question, row[-1]["content"])
            for questions, row in zip(prompts, source, strict=True)
            for question in questions for prefix in ("", "Nivo, ", "Quick question. ")]


# Later updates contain different wording as well as different numbers.
# Include both orders so position alone cannot identify the current value.
CHANGES = {
    "English": (
        "My last entry was {}. I revised it to {}. Please give the new number alone.",
        "I had {} before switching to {}. Write only the updated digits.",
        "Update the number from {} to {}. Answer with the current value only.",
        "I replaced the value {} with {}. Respond with the final number.",
        "The current value is {} instead of {}. Only report the current value.",
        "I chose {} and now use {}. What did I choose originally?",
    ),
    "Hindi": (
        "मेरे पास पहले {} था। बदलने पर {} मिला। नया मान ही बताओ।",
        "मेरा नंबर {} था। अब इसे {} किया है। नए अंक लिखो।",
        "मैंने {} के बदले {} चुना। अभी वाली संख्या दो।",
        "नंबर {} से {} कर दिया। अंतिम संख्या कौन सी है?",
        "अभी मान {} है, पहले {} था। वर्तमान मान लिखो।",
        "मान {} से {} हुआ। पुराना मान बताओ।",
    ),
    "Marathi": (
        "माझा क्रमांक {} होता. तो बदलून {} केला. नवीन क्रमांक तेवढा लिहा.",
        "मूळ संख्या {} होती. आता ती {} आहे. नवी संख्या द्या.",
        "मी {} च्या जागी {} लिहिले. शेवटची संख्या कोणती?",
        "मूल्य {} पासून {} झाले. फक्त सध्याचे मूल्य परत द्या.",
        "आता {} आहे आणि पूर्वी {} होते. फक्त नवीन मूल्य लिहा.",
        "मूल्य {} वरून {} झाले. जुने मूल्य सांगा.",
    ),
    "Tamil": (
        "எனது எண் {} ஆக இருந்தது. இப்போது அது {}. புதிய எண்ணை மட்டும் கூறுங்கள்.",
        "மதிப்பு முன்பு {} ஆக இருந்தது. அதை {} என்று மாற்றினேன். இறுதி எண்ணைத் தருக.",
        "{} என்பதற்குப் பதிலாக {} என வைத்தேன். இப்போது என்ன எண்?",
        "எண் {} ஆக இருந்து {} ஆக மாறியது. தற்போதைய மதிப்பை மட்டும் தருக.",
        "இப்போது {}, முன்பு {}. புதிய எண் மட்டும் வேண்டும்.",
        "எண் {} இலிருந்து {} ஆனது. பழைய எண் என்ன?",
    ),
    "Malayalam": (
        "എന്റെ നമ്പർ {} ആയിരുന്നു. ഞാനത് {} ആക്കി. പുതിയ നമ്പർ മാത്രം നൽകുക.",
        "ആദ്യത്തെ സംഖ്യ {} ആയിരുന്നു. പകരം {} നൽകി. ഇപ്പോഴത്തെ സംഖ്യ എഴുതുക.",
        "മുമ്പ് {} ആയിരുന്ന മൂല്യം {} ആയി മാറ്റി. ഒടുവിലെ സംഖ്യ മാത്രം നൽകുക.",
        "സംഖ്യ {} ൽ നിന്നും {} ആയി. ഇപ്പോൾ എത്രയാണ്?",
        "ഇപ്പോൾ {} ആണ്. മുമ്പ് {} ആയിരുന്നു. പുതിയ മൂല്യം മാത്രം നൽകുക.",
        "ഞാൻ {} മാറ്റി {} ആക്കി. പഴയ സംഖ്യ പറയുക.",
    ),
    "Arabic": (
        "كانت لدي القيمة {}. ثم عدلتها إلى {}. أعد القيمة الجديدة فقط.",
        "رقمي السابق {}. أصبح رقمي {}. أريد الرقم الجديد وحده.",
        "بدلت {} إلى {}. ما هو الرقم الآن؟",
        "القيمة تغيرت من {} إلى {}. اكتب النتيجة النهائية فقط.",
        "القيمة الحالية {} وكانت {}. أعد العدد الحالي وحده.",
        "استبدلت {} بالقيمة {}. ما هو الرقم الأول؟",
    ),
    "Japanese": (
        "最初の値は{}でした。その後{}に変えました。新しい値のみ答えてください。",
        "番号は{}でしたが、今は{}です。今の数字を返して。",
        "{}だった数字を{}に変更しました。変更後の番号だけ書いて。",
        "以前は{}で、修正後は{}です。最新の値だけ答えて。",
        "現在は{}で、前は{}でした。今の番号だけ書いて。",
        "番号が{}から{}に変わりました。以前の番号を教えて。",
    ),
    "Chinese": (
        "原先的数字是{}。后来我换成{}了。请返回新数值。",
        "我的号码原本是{}，我改为{}。请写出现在的号码。",
        "我用{}作为初始值，然后改成{}。只给出修改后的数。",
        "数值由{}变为{}。只告诉我最后的数字。",
        "当前数字是{}，原先是{}。只写当前数字。",
        "之前输入{}，后来改为{}。最早的数字是什么？",
    ),
}


def focused(rows: list[Conversation], values: tuple[int, ...]) -> list[Conversation]:
    """Focus the short second pass on changed values, with deterministic prior practice."""
    retained = [r for r in rows if hashlib.sha256(prior.serialize([r])).digest()[1] < 54]
    for i, a in enumerate(values):
        # Four chronological updates, then a reversed update and a request
        # for the original number. The last two require the first operand.
        for prompts in CHANGES.values():
            for j, template in enumerate(prompts):
                b = values[(i + 3 + j * 11) % len(values)]
                retained.append(dialogue(template.format(a, b), str(b if j < 4 else a)))
        for off in (4, 31, 45):
            b = values[(i + off) % len(values)]
            for label, value in (("original", a), ("latest", b), ("initial", a), ("updated", b)):
                question = f"Please tell me the {label} reading in volts."
                retained.append(dialogue(f"My reading is {a} V.", "Understood.", f"Correction: it is {b} V.",
                                         "Updated.", question, f"{value} V"))
        for op, (symbol, _) in coding_pilot.OPERATIONS.items():
            answer = f"def solve(x):\n    return x {symbol} {a}\n"
            retained.append(dialogue(f"All I need is a Python solve(x) function to {op} {a}.", answer))
    retained.extend(preferences("train", variants=True))
    for subject, answer, second in TOPICS:
        for q in (f"Where can I start learning {subject}?", f"What's a good way to begin {subject}?",
                  f"What should I try first for {subject}?", f"Give me one tip about {subject}."):
            for follow in ("What do I do next?", "What should follow?", "And after that?", "Then what do I do?"):
                retained.append(dialogue(q, answer, follow, second))
    return retained


def datasets(*, refine: bool = False) -> tuple[list[Conversation], list[Conversation]]:
    # Keep prior single-digit scenarios and dialogue. Retain a stable subset of
    # two-digit practice to leave room for new intents without a long run.
    replay = [r for r in prior.training_rows(consolidate=True)
              if not re.search("[0-9]{2}", r[0]["content"])
              or hashlib.sha256(prior.serialize([r])).digest()[0] < 70]
    values = tuple(x for x in prior.VALUES if x not in prior.ORIGINAL)
    rows = replay + flatten(multilingual(values, "train")) + flatten(coding(values, "train"))
    rows.extend(corrections(values, "train") + preferences("train") + topics("train") + chat_variants())
    valid = flatten(multilingual(prior.VALID, "validation")) + flatten(coding(prior.VALID, "validation"))
    valid.extend(corrections(prior.VALID, "validation") + preferences("validation") + topics("validation"))
    if refine:
        rows = focused(rows, values)
    rows, valid = train.distinct_chats(rows), train.distinct_chats(valid)
    validate(rows, valid)
    return rows, valid
