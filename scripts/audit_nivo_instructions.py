"""Additional wording and model-generated conversation history, with no weight updates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from medha_local_llm import instruction_data as data, nivo_numbers as prior, train
from medha_local_llm.model import MedhaTransformer
from medha_local_llm.nivo_pilot import dialogue
from medha_local_llm.tokenizer import ByteBPETokenizer
from medha_local_llm.train import Conversation

# One task requests the recent value, another places the old value last.
# An unconditional "copy the last number" heuristic fails the second task.
SEATS = {
    "English": ("My seat was {} and is now {}. Just the current seat number, please.",
                "My seat is now {}, previously {}. Give only my current seat number."),
    "Hindi": ("मेरी सीट पहले {} थी, अब {} है। सिर्फ वर्तमान सीट नंबर लिखो।",
              "अब मेरी सीट {} है, पहले {} थी। केवल मौजूदा सीट नंबर दो।"),
    "Marathi": ("माझी जागा आधी {} होती आणि आता {} आहे. फक्त सध्याचा क्रमांक लिहा.",
                "माझ्या जागेचा क्रमांक आता {} आहे, आधी {} होता. फक्त आताचा क्रमांक द्या."),
    "Tamil": ("என் இருக்கை முன்பு {}, இப்போது {}. தற்போதைய எண்ணை மட்டும் எழுதுக.",
              "இப்போது என் இருக்கை {}, முன்பு {}. இன்றைய இருக்கை எண்ணை மட்டும் கூறவும்."),
    "Malayalam": ("എന്റെ സീറ്റ് മുമ്പ് {}, ഇപ്പോൾ {}. ഇപ്പോഴത്തെ നമ്പർ മാത്രം എഴുതുക.",
                  "എന്റെ സീറ്റ് ഇപ്പോൾ {} ആണ്, മുമ്പ് {} ആയിരുന്നു. ഇപ്പോഴത്തെ നമ്പർ മാത്രം പറയുക."),
    "Arabic": ("كان مقعدي {} والآن {}. اكتب رقم المقعد الحالي فقط.",
               "مقعدي الآن {} وكان سابقا {}. أعطني رقم المقعد الحالي فقط."),
    "Japanese": ("座席は以前{}番で今は{}番です。現在の席番号だけ答えて。",
                 "今は{}番の席で、以前は{}番でした。現在の席番号だけ答えて。"),
    "Chinese": ("我的座位以前是{}号，现在是{}号。只写现在的座位号。",
                "我现在坐{}号，以前是{}号。只写当前座位号。"),
}


def challenge() -> dict[str, dict[str, list[Conversation]]]:
    swaps = {"old_first": {}, "new_first": {}}
    code = {"affine": [], "lists": []}
    pairs = list(zip(prior.UNSEEN, prior.UNSEEN[5:] + prior.UNSEEN[:5], strict=True))
    for language, (forward, reverse) in SEATS.items():
        swaps["old_first"][language] = [dialogue(forward.format(a, b), str(b)) for a, b in pairs]
        swaps["new_first"][language] = [dialogue(reverse.format(b, a), str(b)) for a, b in pairs]
    for a, b in pairs:
        for symbol, action in (("+", "increase"), ("-", "decrease")):
            question = (f"Define solve(x) in Python. Multiply the argument by {a}, then {action} "
                        f"the product by {b}.")
            code["affine"].append(dialogue(question, f"def solve(x):\n    return x * {a} {symbol} {b}\n"))
        for sign, phrase in ((">", "above"), ("<", "below")):
            for action, expr in (("keep", "x"), ("square", "x * x")):
                question = f"Use Python solve(xs) to {action} each entry strictly {phrase} {a}. Return a list."
                answer = f"def solve(xs):\n    return [{expr} for x in xs if x {sign} {a}]\n"
                code["lists"].append(dialogue(question, answer))
    return {**swaps, "different_wording": code}


@torch.inference_mode()
def play(net: MedhaTransformer, vocab: ByteBPETokenizer, row: Conversation) -> tuple[bool, bool]:
    """Feed back only actual predictions. A missing EOS or exhausted context fails the dialogue."""
    history: Conversation = []
    complete = True
    last = False
    for turn in range(0, len(row), 2):
        history.append(row[turn])
        prompt = vocab.encode_chat(history, add_assistant_prompt=True)
        room = net.config.block_size - len(prompt)
        if room < 1:
            return False, False
        out = net.generate(torch.tensor([prompt]), min(room, 64), top_k=1, top_p=1.0, eos_token_id=vocab.eos_token_id)
        ids = out[0, len(prompt):].tolist()
        if not ids or ids[-1] != vocab.eos_token_id:
            return False, False
        last = ids[:-1] == vocab.encode(row[turn + 1]["content"])
        complete &= last
        history.append({"role": "assistant", "content": vocab.decode(ids[:-1])})
    return complete, last


def audit(checkpoint: Path) -> dict:
    suites = challenge()
    known = {train.prompt_key(row) for stage in (False, True)
             for rows in data.datasets(refine=stage) for row in rows}
    existing = data.test_sets()
    known.update(train.prompt_key(row) for groups in existing.values() for row in data.flatten(groups))
    for groups in suites.values():
        for row in data.flatten(groups):
            if train.prompt_key(row) in known:
                raise ValueError("Overlapping challenge prompt.")
            known.add(train.prompt_key(row))
    net, vocab, identity = train.load_verified_checkpoint(checkpoint, torch.device("cpu"))
    result = {"checkpoint_sha256": identity, **prior.score_loaded(net, vocab, suites=suites)}
    dialogues = {**existing["new_dialogue"], "audit_corrections": existing["wording_audit"]["correction"]}
    result["own_history"] = {}
    for label, cases in dialogues.items():
        scores = [play(net, vocab, case) for case in cases]
        result["own_history"][label] = {"all_turns": sum(x for x, _ in scores),
                                         "last": sum(y for _, y in scores), "total": len(scores)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(audit(args.checkpoint), indent=2))
