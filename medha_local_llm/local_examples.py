"""Locally authored practice for spelling, intent and multilingual response formats."""

from __future__ import annotations

from typing import NamedTuple
from medha_local_llm import instruction_data as old, nivo_numbers, recall_data, remember, train
from medha_local_llm.nivo_pilot import dialogue
from medha_local_llm.train import Conversation


class Practice(NamedTuple):
    spellings: str
    start: str
    change: str
    first: tuple[str, ...]
    latest: tuple[str, ...]
    repeat: str
    original: str
    current: str
    bracket: str


LANGUAGES = {
    "English": Practice(
        "Zoë André René Élodie Álvaro Lucía",
        "I'd like you to call me {}.",
        "Please address me as {} now.",
        (
            "Which name was given at the beginning?",
            "What did I initially ask you to call me?",
            "Can you recall the name that came before the change?",
            "What was my first choice of name?",
        ),
        (
            "What should you call me from now on?",
            "Which is the most recent name?",
            "Which name do I use these days?",
            "How would you address me now?",
        ),
        "Reply with the digits {} and nothing else.",
        "I moved from {} to {}. What was the starting value?",
        "I started at {}, then switched to {}. Give the final value.",
        "Enclose the number {} in square brackets.",
    ),
    "Hindi": Practice(
        "सुमन कविता मनोज राधा ईशा नितिन",
        "आप मुझे {} कहें।",
        "अब मुझे {} कहिए।",
        (
            "शुरुआत में मैंने कौन सा नाम दिया?",
            "मेरा सबसे पहला नाम क्या था?",
            "पहली बार क्या नाम बताया?",
            "पुराना नाम याद है?",
        ),
        ("अब किस नाम से पुकारोगे?", "मेरा नया नाम क्या है?", "मुझे अब क्या कहकर बुलाना चाहिए?", "मेरा मौजूदा नाम बताओ।"),
        "मेरी संख्या {} है। केवल अंक दो।",
        "पहले {} फिर {} लिखा। शुरू का अंक बताओ।",
        "{} के बदले {} रखा। आखिरी संख्या बताओ।",
        "अंक {} को वर्ग कोष्ठक में रखो।",
    ),
    "Marathi": Practice(
        "अंजली सागर रोहन श्रेया नेहा स्वप्नील",
        "तुम्ही मला {} म्हणा.",
        "आता मला {} म्हणा.",
        ("सर्वात पहिले नाव कोणते?", "माझे आधीचे नाव काय होते?", "मी पहिल्यांदा कोणते नाव दिले?", "जुने नाव आठवते का?"),
        ("आता कोणत्या नावाने बोलवणार?", "माझे नवीन नाव काय आहे?", "आता मला काय म्हणाल?", "आजचे नाव सांगाल का?"),
        "माझी संख्या {} आहे. फक्त ती द्या.",
        "{} ते {} बदलले. सुरुवातीचे मूल्य काय?",
        "{} नंतर {} घेतले. शेवटची संख्या द्या.",
        "अंक {} चौकोनी कंसात दाखवा.",
    ),
    "Tamil": Practice(
        "கயல் ரவி அமுதா செல்வன் நிலா அருண்",
        "என்னை {} என்று கூப்பிடு.",
        "இனி என்னை {} என்று அழை.",
        (
            "முதலில் கூறிய பெயர் எது?",
            "என் பழைய பெயர் என்ன?",
            "ஆரம்பத்தில் வைத்த பெயர் எது?",
            "முந்தைய பெயரைச் சொல்ல முடியுமா?",
        ),
        (
            "இனி என்னை என்னவென்று அழைப்பீர்கள்?",
            "எனது புதிய பெயர் எது?",
            "இப்போது என்னை எப்படி கூப்பிடுவாய்?",
            "தற்போது என்ன பெயர்?",
        ),
        "எனது எண் {} ஆகும். எண் மட்டும் தருக.",
        "{} இலிருந்து {} மாறியது. தொடக்க எண் எது?",
        "{} பின்னர் {} ஆனது. இறுதி எண்ணைக் கூறு.",
        "எண் {} சதுர அடைப்புக்குறிக்குள் வர வேண்டும்.",
    ),
    "Malayalam": Practice(
        "സൂര്യ രവി അനിത അജയ് നീന മായ",
        "എന്നെ {} എന്നു വിളിക്കൂ.",
        "ഇനി എന്നെ {} എന്ന് വിളിക്കൂ.",
        ("ഞാൻ ആദ്യം പറഞ്ഞ പേരെന്ത്?", "ആദ്യമായി നൽകിയ പേര് എന്ത്?", "മുമ്പുള്ള പേരേതാണ്?", "എന്റെ പഴയ പേര് പറയൂ."),
        ("ഇനി എന്നെ എങ്ങനെ വിളിക്കണം?", "പുതിയ പേരെന്താണ്?", "ഇപ്പോൾ ഏത് പേരിൽ വിളിക്കും?", "ഇനി ഉപയോഗിക്കേണ്ട പേര് ഏത്?"),
        "എന്റെ സംഖ്യ {}. ഇത് മാത്രം നൽകൂ.",
        "{} പിന്നീട് {} ആയി. ആദ്യ സംഖ്യ എന്ത്?",
        "{} എന്നത് {} ആയി മാറി. അവസാനം എത്ര?",
        "അക്കം {} ചതുര ബ്രാക്കറ്റിൽ ഇടൂ.",
    ),
    "Arabic": Practice(
        "منى سليم ندى ليلى ياسمين خالد",
        "يمكنك أن تناديني {}.",
        "نادني باسم {} بدلا من ذلك.",
        ("ما اسمي في البداية؟", "بأي اسم بدأت؟", "كيف عرّفت نفسي أولا؟", "ماذا كان اسمي من قبل؟"),
        ("ماذا ستسميني من الآن؟", "بأي اسم تناديني حاليا؟", "كيف ستناديني بعد التغيير؟", "ما هو اسمي الجديد؟"),
        "اكتب العدد {} فقط.",
        "كان {} ثم صار {}. ما العدد الأول؟",
        "من {} إلى {}. ما العدد الأخير؟",
        "أحط {} بقوسين مربعين.",
    ),
    "Japanese": Practice(
        "太郎 葵 結衣 健一 直美 春香",
        "私は{}といいます。",
        "これからは{}にして。",
        (
            "最初に名乗った名前は何ですか？",
            "変更前は何でしたか？",
            "初めに何と呼んでほしいと言った？",
            "前の呼び名を教えて。",
        ),
        (
            "これから何と呼べばいいですか？",
            "今はどう呼んでくれますか？",
            "新しい呼び名は何ですか？",
            "現在の私の名前を言って。",
        ),
        "数字の{}だけを返して。",
        "{}を{}に変更した。元の数字は？",
        "{}の次に{}を選んだ。最後の値は何？",
        "数字{}を角括弧に入れて。",
    ),
    "Chinese": Practice(
        "小明 雨欣 文浩 芳 子涵 春梅",
        "大家叫我{}。",
        "以后叫我{}吧。",
        ("我最早用什么名字？", "我起初叫什么？", "我一开始说的是哪个名字？", "之前的称呼是什么？"),
        ("以后你要怎么称呼我？", "接下来叫我什么？", "我现在用哪个名字？", "新的称呼是什么？"),
        "号码是{}。只回答号码。",
        "由{}改成{}。原先的数是多少？",
        "先是{}后来为{}。最后是多少？",
        "用方括号包住数字{}。",
    ),
}


def name_rows() -> list[Conversation]:
    rows = []
    for lang, p in LANGUAGES.items():
        loc = remember.LANGUAGES[lang]
        names = p.spellings.split() + list(recall_data.PRACTICE[:6])
        for i, first in enumerate(names):
            second = names[(i + 5) % len(names)]
            for j, intro in enumerate((*loc.introductions[:2], p.start)):
                change = (*loc.changes, p.change)[(i + j) % 4]
                for questions, answer in ((p.first, first), (p.latest, second)):
                    for q in questions:
                        rows.append(
                            dialogue(
                                intro.format(first),
                                loc.replies[0],
                                change.format(second),
                                loc.replies[1],
                                q,
                                answer,
                            )
                        )
    return rows


def practice(*, legacy_starter: bool = False) -> list[Conversation]:
    from medha_local_llm import depth_tune

    values = tuple(n for n in nivo_numbers.VALUES if n not in nivo_numbers.ORIGINAL)[::6]
    rows = depth_tune.practice()
    rows.extend(old.flatten(old.multilingual(values, "train")))
    for p in LANGUAGES.values():
        for i, a in enumerate(values):
            b = values[(i + 5) % len(values)]
            rows.extend(
                [
                    dialogue(p.repeat.format(a), str(a)),
                    dialogue(p.original.format(a, b), str(a)),
                    dialogue(p.current.format(a, b), str(b)),
                    dialogue(p.bracket.format(a), f"[{a}]"),
                ]
            )
    for row in name_rows()[::8]:
        rows.extend((row[:2], row[:4]))
    if legacy_starter:
        # Reproduce the pre-rename research fixture without changing the
        # bundled starter text or the name used by the running application.
        for row in rows:
            for message in row:
                if message["role"] == "assistant":
                    message["content"] = message["content"].replace("Nivaru", "Nivo")
    return train.distinct_chats(rows)
