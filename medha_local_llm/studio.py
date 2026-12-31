"""Opt-in skill dispatch for the local Nivo chat endpoint. No file or code execution."""

from __future__ import annotations

import builtins
import keyword
import re
import zlib

from .studio_files import attachment, document
from .studio_image import render
from .studio_model import Studio, words

Result = dict[str, str | dict[str, str]]
FORMATS = {"pdf": "pdf", "word": "docx", "docx": "docx", "markdown": "md", "txt": "txt", "plain text": "txt"}
ACTION = re.compile(
    r"^(?:(?:(?:can|could|would) you|please) )*(?:make|create|write|generate|export|save|turn|convert|give|prepare|put|produce)\b",
    re.I,
)
FORMAT = re.compile(r"\b(pdf|word(?: document| file)|docx|markdown|txt|plain text)\b", re.I)
DRAW = re.compile(r"^(?:(?:(?:can|could|would) you|please) )*(?:draw|illustrate|paint|sketch|render)\b", re.I)
IMAGE = re.compile(r"\b(?:image|picture|illustration|painting|landscape|png|wallpaper|poster)\b", re.I)
FOLLOW = re.compile(
    r"(?:please )?(?:what (?:now|next|should I do next)|how (?:do I start|can I start)|(?:give|show) me (?:an|one) example|an example|for example|any advice|tell me more|what else|go on|next step|continue|any tips|yes please)(?: please)?[?!. ]*",
    re.I,
)
CODE = re.compile(r"\b(python|javascript|js|function|program|code|implement)\b", re.I)
# Domain constraints only. Task selection and response text come from the weights.
SCENE_TERMS = {
    "mountain",
    "alpine",
    "peak",
    "peaks",
    "desert",
    "dune",
    "dunes",
    "ocean",
    "sea",
    "seascape",
    "seaside",
    "coast",
    "coastal",
}
TEACH = re.compile(
    r"\b(?:explain|teach|example|about|learn|what is|how (?:does|do)|guide|notes|overview|basics|help|studying|study)\b",
    re.I,
)
SUBJECTS = {
    "binary",
    "transformer",
    "attention",
    "photosynthesis",
    "plant",
    "gradient",
    "descent",
    "ohm",
    "ohms",
    "voltage",
    "resistance",
    "current",
    "water",
    "hydrological",
    "evaporation",
    "condensation",
}
NAME = re.compile(r"\b(?:called|named)\s+([A-Za-z_]\w{0,39})\b", re.ASCII | re.I)


def export_text(fmt: str, body: str) -> Result:
    try:
        file = document(fmt, body)
    except ValueError as exc:
        return {"reply": str(exc)}
    return {"reply": "Your document is ready to download.", "file": file}


def study(net: Studio, topic: str, variant: int = 0) -> str | None:
    if not SUBJECTS.intersection(words(topic)):
        return None
    k = net.predict("chat", topic)
    if k and net.topics[k] in {f"chat/{i}" for i in range(9, 15)}:
        return net.writer.decode(k, variant)
    return None


def export_request(net: Studio, text: str, previous: str) -> Result | None:
    header, sep, body = text.partition(":")
    match = FORMAT.search(header)
    if not match or not ACTION.match(header):
        return None
    fmt = FORMATS[
        match.group().lower().split()[0] if match.group().lower().startswith("word") else match.group().lower()
    ]
    if sep:
        # Keep the body verbatim apart from the optional separator space.
        return export_text(fmt, body.removeprefix(" "))
    if re.search(r"\b(?:that|it|this|previous|last|above|your (?:reply|answer))\b", header, re.I):
        if previous:
            return export_text(fmt, previous)
        return {"reply": "Send the text to include in the document first."}
    topic = re.split(r"\b(?:about|on|explaining|covering)\b", header, maxsplit=1, flags=re.I)
    if len(topic) == 2:
        intro = study(net, topic[-1])
        example = study(net, topic[-1], 1)
        if intro and example:
            return export_text(fmt, intro + "\n\n" + example)
    return {
        "reply": "I need the document text. Try “Create a PDF” followed by a colon and your text, or ask for a guide on binary search."
    }


def picture(net: Studio, text: str) -> Result:
    terms = set(words(text))
    index = net.predict("image", text) if SCENE_TERMS & terms else 0
    if not index or terms.intersection(
        {"face", "person", "people", "dog", "cat", "portrait", "photo", "photorealistic", "logo"}
    ):
        return {"reply": "I can illustrate mountains, deserts and oceans. Pick one of those scenes and a time of day."}
    scene = net.topics[index].split("/")[1]
    style = "sunset"
    if terms.intersection({"night", "moon", "midnight", "moonlit", "starry"}):
        style = "night"
    elif terms.intersection({"dawn", "morning", "sunrise"}):
        style = "dawn"
    elif terms.intersection({"day", "noon", "daylight", "sunny"}):
        style = "day"
    data = render(net.art, scene, style, seed=zlib.crc32(text.encode()))
    description = {"night": "at night", "day": "in daylight", "sunset": "at sunset", "dawn": "at dawn"}[style]
    return {"reply": f"An illustration of the {scene} {description}.", "file": attachment("png", data)}


def program(net: Studio, text: str) -> Result | None:
    # A function identifier is the only copied code slot. No code is run here.
    named = NAME.search(text)
    request = NAME.sub("", text)
    terms = set(words(request))
    if "c++" in request.casefold() or "c#" in request.casefold():
        return None
    if ("python" in terms and ({"javascript", "js"} & terms)) or re.search(
        r"\b(?:java|c\+\+|sql|rust|typescript|golang|without|except|instead|recursive|recursion|ignore|exclude|only|not)\b|\d|[<>=]",
        request,
        re.I,
    ):
        return None
    if not terms.intersection(
        {
            "duplicate",
            "deduplicate",
            "unique",
            "repeated",
            "distinct",
            "repeat",
            "reverse",
            "backward",
            "palindrome",
            "gcd",
            "divisor",
            "euclid",
            "factor",
            "vowel",
            "factorial",
            "mean",
            "average",
            "flatten",
            "nested",
            "fibonacci",
            "square",
            "squared",
            "prime",
            "primality",
            "binary",
            "sorted",
        }
    ):
        return None
    if "reverse" in terms and not terms.intersection({"word", "text", "string", "character"}):
        return None
    index = net.predict("code", request)
    if not index:
        return None
    js = bool({"javascript", "js"} & terms)
    source = net.writer.decode(index, int(js))
    if not source:
        return None
    if named:
        name = named[1]
        reserved = set(
            "Set Math Array RangeError arguments eval let const var function new this default export switch null "
            "throw true false case catch debugger delete do enum extends finally implements import instanceof "
            "interface package private protected public static super throw typeof void yield await undefined".split()
        )
        if name in vars(builtins) or keyword.iskeyword(name) or name in reserved:
            return {"reply": "Please choose a different function name."}
        source = re.sub(r"^((?:def|function) )\w+(?=\()", lambda m: m[1] + name, source, count=1)
    return {"reply": source, "file": attachment("js" if js else "py", (source + "\n").encode())}


def respond(net: Studio, text: str, previous_user: str = "", previous_answer: str = "") -> Result | None:
    request = text.strip().replace("’", "'")
    if not request or len(text) > 2000:
        return None
    if not re.search(r"\b(?:not|never|don't|avoid)\b", request.partition(":")[0], re.I):
        exported = export_request(net, text.lstrip(), previous_answer)
        if exported:
            return exported
        if DRAW.match(request) or (ACTION.match(request) and IMAGE.search(request)):
            return picture(net, request)
    if len(request) > 300 or not request.isascii():
        return None
    if FOLLOW.fullmatch(request) and previous_user:
        prior = previous_user.strip().replace("’", "'")
        if len(prior) > 300 or not prior.isascii() or FORMAT.search(prior) or DRAW.match(prior):
            return None
        topic = net.predict("chat", prior)
        if topic and previous_answer == net.writer.decode(topic, 0):
            reply = net.writer.decode(topic, 1)
            return {"reply": reply} if reply else None
        return None
    if CODE.search(request) and not re.search(
        r"\b(?:learn|teach|beginner|debug|debugging|bug|crashing|error|new to|why)\b", request, re.I
    ):
        return program(net, request)
    if re.search(
        r"\d|[<>=]|(?:\b(?:translate|print|return|copy|repeat|echo|exactly|only|don't|never|not|ignore|instead|write|code in)\b)",
        request,
        re.I,
    ):
        return None
    if not re.search(r"\b(?:i|my|me|interview|lonely|overwhelmed|help|workload)\b", request, re.I) and not TEACH.search(
        request
    ):
        return None
    k = net.predict("chat", request)
    if not k:
        return None
    # General definitions and open-ended advice already have a base path.
    # Use the new study material for explicit lessons and study plans.
    if net.topics[k] in {f"chat/{i}" for i in range(9, 15)}:
        if not (
            re.search(r"\b(?:teach|lesson|guide|notes|tutorial|overview|learn)\b", request, re.I)
            and SUBJECTS.intersection(words(request))
        ):
            return None
    if net.topics[k] == "chat/7" and not {"plan", "schedule", "exam", "revision", "prepare", "better"}.intersection(
        words(request)
    ):
        return None
    answer = net.writer.decode(k, int(bool(previous_answer) and net.writer.decode(k, 0) == previous_answer))
    return {"reply": answer} if answer else None
