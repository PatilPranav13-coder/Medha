"""Additional fixed tests of multilingual name and instruction transfer."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys
import torch
from medha_local_llm import remember
from medha_local_llm.nivo_pilot import dialogue, serialize
from medha_local_llm.nivo_transfer import digest
from medha_local_llm.model import load_checkpoint
from scripts.audit_depth import play_batch

HOLDOUT = {
    "English": (
        "Émile",
        "Noémie",
        "What name did I start out with?",
        "By what name should I be addressed now?",
        "My answer is {}. Echo it in square brackets.",
        "It went from {} to {}. Return the earlier value.",
    ),
    "Hindi": (
        "सपना",
        "विनय",
        "मैंने शुरू में अपना नाम क्या रखा?",
        "अभी मुझे क्या बुलाना है?",
        "केवल {} को चौकोर कोष्ठक में दिखाएं।",
        "{} की जगह {} आया। पुरानी संख्या क्या थी?",
    ),
    "Marathi": (
        "आरती",
        "अमोल",
        "सुरुवातीला मी दिलेले नाव काय?",
        "आता माझ्यासाठी कोणते नाव वापराल?",
        "फक्त {} भोवती चौकोनी कंस घाला.",
        "{} काढून {} ठेवले. आधीचे मूल्य द्या.",
    ),
    "Tamil": (
        "தேவி",
        "வேலன்",
        "என் ஆரம்பப் பெயர் என்ன?",
        "புதிதாக என்னை எவ்வாறு அழைக்க வேண்டும்?",
        "சதுர அடைப்புகளில் {} இடவும்.",
        "{} மாறி {} ஆனது. பழைய மதிப்பு எது?",
    ),
    "Malayalam": (
        "ശില്പ",
        "വിവേക്",
        "ആദ്യം നൽകിയ എന്റെ പേര് എന്തായിരുന്നു?",
        "ഇനിമുതൽ എന്തെന്നു വിളിക്കണം?",
        "{} ചതുര ബ്രാക്കറ്റുകൾക്കുള്ളിൽ നൽകൂ.",
        "{} കഴിഞ്ഞ് {} വന്നു. മുമ്പത്തെ സംഖ്യ മടക്കുക.",
    ),
    "Arabic": (
        "ريم",
        "سامي",
        "ما الاسم الذي بدأت به؟",
        "كيف تخاطبني بالاسم بعد التعديل؟",
        "أريد {} بين قوسين مربعين.",
        "بعد {} صارت القيمة {}. أعطني القيمة السابقة.",
    ),
    "Japanese": (
        "千夏",
        "大輔",
        "初めの呼び名を覚えていますか？",
        "今後はどんな名前で呼びますか？",
        "{}を角括弧でくくって返す。",
        "{}から{}に更新した。最初の値を答えて。",
    ),
    "Chinese": (
        "玉兰",
        "志强",
        "我刚开始的时候叫啥？",
        "往后该叫我什么？",
        "请在{}外面加方括号。",
        "先填{}再换成{}。之前填的是几？",
    ),
}


def sets():
    groups = {"names": [], "questions": [], "joint": [], "numbers": []}
    for lang, (a, b, old, latest, bracket, initial) in HOLDOUT.items():
        loc = remember.LANGUAGES[lang]
        for key, pair, qs in (
            ("names", (a, b), (loc.initial[-1], loc.current[-1])),
            ("questions", ("Wren", "Beatrix"), (old, latest)),
            ("joint", (a, b), (old, latest)),
        ):
            for names in (pair, pair[::-1]):
                for q, answer in zip(qs, names, strict=True):
                    groups[key].append(
                        dialogue(
                            loc.introductions[-1].format(names[0]),
                            loc.replies[0],
                            loc.changes[-1].format(names[1]),
                            loc.replies[1],
                            q,
                            answer,
                        )
                    )
        for x, y in ((64, 83), (21, 79), (57, 34), (92, 46)):
            groups["numbers"].extend(
                (dialogue(bracket.format(x), f"[{x}]"), dialogue(initial.format(x, y), str(x)))
            )
    return groups


def audit(path: Path) -> dict:
    net, vocab = load_checkpoint(path, "cpu")
    report = {"checkpoint_sha256": digest(path)}
    for label, cases in sets().items():
        matches = play_batch(net, vocab, cases)
        report[label] = {
            "sha256": hashlib.sha256(serialize(cases)).hexdigest(),
            "total": len(cases),
            "all": sum(a for a, _, _ in matches),
            "last": sum(b for _, b, _ in matches),
        }
    return report


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
