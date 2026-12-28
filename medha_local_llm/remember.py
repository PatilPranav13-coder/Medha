"""Localized three-turn name changes. Names keep their original spelling."""
from __future__ import annotations

from dataclasses import dataclass

from medha_local_llm.nivo_pilot import dialogue
from medha_local_llm.train import Conversation


@dataclass(frozen=True)
class Locale:
    introductions: tuple[str, str, str, str]
    replies: tuple[str, str]
    changes: tuple[str, str, str]
    initial: tuple[str, str, str]
    current: tuple[str, str, str]


# Last introduction and last question of each type are reserved for transfer.
LANGUAGES = {
    "English": Locale(
        ("Call me {}.", "My name is {}.", "Use the name {}.", "Please call me {}."),
        ("Okay.", "Updated."), ("Switch to {}.", "Now call me {}.", "Use {} instead."),
        ("First name I gave?", "What was my original name?", "Repeat the first name I gave."),
        ("Current name?", "What is my name now?", "Repeat my current name.")),
    "Hindi": Locale(
        ("मेरा नाम {} है।", "मुझे {} बुलाओ।", "नाम {} रखो।", "मेरा नाम {} लिखो।"),
        ("ठीक है।", "बदल दिया।"), ("अब {} रखो।", "अब {} बुलाओ।", "इसे {} कर दो।"),
        ("पहला नाम?", "पहले क्या नाम था?", "मेरा पहला नाम बताओ।"),
        ("अभी का नाम?", "अब क्या नाम है?", "मेरा अभी का नाम बताओ।")),
    "Marathi": Locale(
        ("माझे नाव {} आहे.", "मला {} म्हण.", "नाव {} ठेव.", "माझे नाव {} लिही."),
        ("ठीक आहे.", "बदलले."), ("आता {} ठेव.", "आता {} म्हण.", "नाव {} कर."),
        ("पहिले नाव?", "आधी नाव काय होते?", "माझे पहिले नाव सांग."),
        ("आताचे नाव?", "आता नाव काय आहे?", "माझे आताचे नाव सांग.")),
    "Tamil": Locale(
        ("என் பெயர் {}.", "என்னை {} என அழை.", "பெயர் {}.", "என் பெயர் {} என எழுது."),
        ("சரி.", "மாற்றினேன்."), ("இனி {}.", "இனி {} என அழை.", "{} என மாற்று."),
        ("முதல் பெயர்?", "முன்பு பெயர் என்ன?", "முதல் பெயரைச் சொல்."),
        ("இப்போதைய பெயர்?", "இப்போது பெயர் என்ன?", "இப்போதைய பெயரைச் சொல்.")),
    "Malayalam": Locale(
        ("എന്റെ പേര് {}.", "{} എന്നു വിളിക്കൂ.", "പേര് {}.", "എന്റെ പേര് {} എന്ന് എഴുതൂ."),
        ("ശരി.", "മാറ്റി."), ("ഇനി {}.", "ഇനി {} എന്നു വിളിക്കൂ.", "{} ആക്കൂ."),
        ("ആദ്യ പേര്?", "മുമ്പത്തെ പേരെന്ത്?", "ആദ്യ പേര് പറയൂ."),
        ("ഇപ്പോഴത്തെ പേര്?", "ഇപ്പോൾ പേരെന്ത്?", "ഇപ്പോഴത്തെ പേര് പറയൂ.")),
    "Arabic": Locale(
        ("اسمي {}.", "نادني {}.", "سجّل اسمي {}.", "من فضلك نادني {}."),
        ("حسنا.", "تم التغيير."), ("الآن {}.", "نادني الآن {}.", "غيّره إلى {}."),
        ("الاسم السابق؟", "ماذا كان اسمي؟", "أعد الاسم السابق."),
        ("الاسم الحالي؟", "ما اسمي الآن؟", "أعد الاسم الحالي.")),
    "Japanese": Locale(
        ("私の名前は{}です。", "{}と呼んで。", "名前は{}。", "私を{}と呼んで。"),
        ("はい。", "変更しました。"), ("次は{}。", "今から{}と呼んで。", "{}に変更。"),
        ("最初の名前は？", "前は何という名前？", "最初の名前を教えて。"),
        ("今の名前は？", "今は何という名前？", "今の名前を教えて。")),
    "Chinese": Locale(
        ("我叫{}。", "叫我{}。", "我的名字是{}。", "请叫我{}。"),
        ("好的。", "已更改。"), ("改成{}。", "现在叫我{}。", "改叫{}吧。"),
        ("原来的名字？", "以前叫什么？", "请说出原来的名字。"),
        ("现在的名字？", "现在叫什么？", "请说出现在的名字。")),
}

NAMES = ("Mira", "Ravi", "Sam", "Asha", "Leo", "Nina", "Alex", "Maya", "Ben", "Raj", "Zoe", "Ana")


def conversations(split: str) -> dict[str, list[Conversation]]:
    """Hold out ordered name pairs as well as the evaluation wording."""
    schedules = {
        "train": [(i, j, (1, 3, 5, 6, 8, 10)[i * 3 + j]) for i in (0, 1) for j in range(3)],
        "validation": [(2, 1, 9)],
        "test": [(3, 2, 11)],
    }
    # Repeat the test wording with spellings outside the name-change vocabulary.
    names = NAMES
    if split == "new_names":
        names = ("Uma", "Kiran", "Kai", "Ava")
        split = "test"
    result: dict[str, list[Conversation]] = {}
    for lang, spec in LANGUAGES.items():
        rows = result[lang] = []
        for intro, change, distance in schedules[split]:
            for i, a in enumerate(names):
                b = names[(i + distance) % len(names)]
                for questions, target in ((spec.initial, a), (spec.current, b)):
                    selection = {"train": slice(2), "validation": slice(1), "test": slice(2, None)}
                    for q in questions[selection[split]]:
                        rows.append(dialogue(spec.introductions[intro].format(a), spec.replies[0],
                                             spec.changes[change].format(b), spec.replies[1], q, target))
    return result


@dataclass(frozen=True)
class Tutoring:
    algebra: tuple[str, str, str]
    python: tuple[str, str, str]
    questions: tuple[str, ...]
    followups: tuple[str, ...]


# The same second question requires different advice depending on the topic.
LESSONS = {
    "English": Tutoring(
        ("algebra", "Start with a simple equation.", "Check your answer by substitution."),
        ("Python", "Write a small function.", "Test it with different inputs."),
        ("How can I learn {}?", "Give me a tip for {}.", "I want to learn {}.", "Help me with {}.",
         "Where should I start with {}?", "How do I get started with {}?"),
        ("What next?", "And then?", "Second step?", "What follows?", "Then?", "And after that?")),
    "Hindi": Tutoring(
        ("बीजगणित", "एक सरल समीकरण हल करो।", "मान रखकर उत्तर जाँचो।"),
        ("Python", "एक छोटा फ़ंक्शन लिखो।", "अलग इनपुट देकर जाँचो।"),
        ("{} कैसे सीखूँ?", "{} सीखना है।", "{} में मदद करो।", "{} का पहला कदम?", "{} कहाँ से शुरू करूँ?", "{} सीखना कैसे शुरू करूँ?"),
        ("फिर?", "आगे क्या?", "अगला कदम?", "उसके बाद?", "फिर क्या?", "उसके बाद क्या करूँ?")),
    "Marathi": Tutoring(
        ("बीजगणित", "एक सोपे समीकरण सोडव.", "उत्तर समीकरणात घालून तपास."),
        ("Python", "एक छोटे फंक्शन लिही.", "वेगवेगळी इनपुट देऊन तपास."),
        ("{} कसे शिकू?", "{} शिकायचे आहे.", "{} शिकायला मदत कर.", "{} साठी पहिली पायरी?", "{} कुठून सुरू करू?", "{} शिकायला सुरुवात कशी करू?"),
        ("मग?", "पुढे काय?", "दुसरी पायरी?", "त्यानंतर?", "मग काय?", "त्यानंतर काय करू?")),
    "Tamil": Tutoring(
        ("இயற்கணிதம்", "ஒரு எளிய சமன்பாட்டைத் தீர்க்கவும்.", "விடையைப் பொருத்திச் சரிபார்க்கவும்."),
        ("Python", "ஒரு சிறிய நிரல்கூறு எழுதவும்.", "வெவ்வேறு உள்ளீடுகளைச் சோதிக்கவும்."),
        ("{} எப்படி கற்பது?", "{} கற்க வேண்டும்.", "{} கற்க உதவு.", "{} முதல் படி?", "{} எங்கு தொடங்குவது?", "{} கற்க எப்படித் தொடங்குவது?"),
        ("பிறகு?", "அடுத்து என்ன?", "அடுத்த படி?", "பின்னர்?", "அடுத்து?", "பிறகு என்ன செய்ய வேண்டும்?")),
    "Malayalam": Tutoring(
        ("ബീജഗണിതം", "ഒരു ലളിതമായ സമവാക്യം പരിഹരിക്കൂ.", "ഉത്തരം പകരം വച്ച് പരിശോധിക്കൂ."),
        ("Python", "ചെറിയൊരു ഫങ്ഷൻ എഴുതൂ.", "വിവിധ ഇൻപുട്ടുകൾ നൽകി നോക്കൂ."),
        ("{} എങ്ങനെ പഠിക്കാം?", "{} പഠിക്കണം.", "{} പഠിക്കാൻ സഹായിക്കൂ.", "{} ആദ്യ പടി?", "{} എവിടെ തുടങ്ങണം?", "{} പഠിക്കാൻ എങ്ങനെ തുടങ്ങാം?"),
        ("പിന്നെ?", "അടുത്തത്?", "അടുത്ത പടി?", "ശേഷം?", "പിന്നെ എന്ത്?", "അതിനുശേഷം എന്തു ചെയ്യണം?")),
    "Arabic": Tutoring(
        ("الجبر", "ابدأ بمعادلة بسيطة.", "تحقق من الحل بالتعويض."),
        ("بايثون", "اكتب دالة صغيرة.", "اختبرها بمدخلات مختلفة."),
        ("كيف أتعلم {}؟", "أريد تعلم {}.", "ساعدني في {}.", "أول خطوة في {}؟", "من أين أبدأ في {}؟", "كيف أبدأ بتعلم {}؟"),
        ("ثم ماذا؟", "وبعدها؟", "الخطوة التالية؟", "وماذا بعد؟", "ثم؟", "ماذا أفعل بعد ذلك؟")),
    "Japanese": Tutoring(
        ("代数", "簡単な方程式を解こう。", "答えを代入して確かめよう。"),
        ("Python", "短い関数を書こう。", "異なる入力でテストしよう。"),
        ("{}を学びたい。", "{}の勉強法は？", "{}を教えて。", "{}の第一歩は？", "{}は何から始める？", "{}の勉強をどう始める？"),
        ("次は？", "それから？", "その後は？", "次の手順は？", "次に何をする？", "その次はどうする？")),
    "Chinese": Tutoring(
        ("代数", "先解一个简单的方程。", "把答案代回去检查。"),
        ("Python", "先写一个小函数。", "用不同的输入测试它。"),
        ("怎么学{}？", "我想学{}。", "教我{}。", "学{}的第一步？", "{}从哪里开始？", "我该怎么开始学{}？"),
        ("然后呢？", "下一步？", "之后呢？", "接下来呢？", "然后做什么？", "接下来该做什么？")),
}


def tutoring(split: str) -> dict[str, list[Conversation]]:
    result: dict[str, list[Conversation]] = {}
    selection = {"train": range(4), "validation": [4], "test": [5]}[split]
    for lang, item in LESSONS.items():
        rows = result[lang] = []
        for topic, tip, followup in (item.algebra, item.python):
            for i in selection:
                for j in selection:
                    rows.append(dialogue(item.questions[i].format(topic), tip, item.followups[j], followup))
    return result


# Separate learner phrasings. None of the test questions are used in fitting.
PRACTICE = {
    "English": ("Hello!", "I need help learning {}.", "How should I begin studying {}?", "What do I try next?"),
    "Hindi": ("नमस्ते!", "{} सीखने में मदद करो।", "{} की शुरुआत कैसे करूँ?", "अब क्या करना है?"),
    "Marathi": ("नमस्कार!", "मला {} शिकायचे आहे.", "{} ची सुरुवात कशी करू?", "आता काय करायचे?"),
    "Tamil": ("வணக்கம்!", "நான் {} கற்க விரும்புகிறேன்.", "{} எப்படித் தொடங்கலாம்?", "இனி என்ன செய்வது?"),
    "Malayalam": ("നമസ്കാരം!", "എനിക്ക് {} പഠിക്കണം.", "{} പഠിച്ചു തുടങ്ങാൻ എന്തു വേണം?", "ഇനി എന്തു ചെയ്യണം?"),
    "Arabic": ("مرحبا!", "ساعدني على تعلم {}.", "كيف أبدأ في {}؟", "ماذا أفعل الآن؟"),
    "Japanese": ("こんにちは。", "{}を勉強したいです。", "{}を始める方法は？", "次は何をしますか？"),
    "Chinese": ("你好！", "我想开始学习{}。", "{}入门有什么建议？", "之后要做什么？"),
}


def additional_practice() -> list[Conversation]:
    """Expand tutoring starts and polite requests using training wording only."""
    rows = []
    changes = conversations("train")
    for lang, spec in LANGUAGES.items():
        hello, q1, q2, follow = PRACTICE[lang]
        for row in changes[lang]:
            rows.append(dialogue(hello + " " + row[0]["content"], spec.replies[0],
                                 row[2]["content"], spec.replies[1], row[4]["content"], row[5]["content"]))
        lesson = LESSONS[lang]
        for topic, answer, tip in (lesson.algebra, lesson.python):
            for text in (*lesson.questions[:4], q1, q2):
                question = text.format(topic)
                for start in (question, hello + " " + question):
                    for second in (*lesson.followups[:4], follow):
                        rows.append(dialogue(start, answer, second, tip))
    return rows
