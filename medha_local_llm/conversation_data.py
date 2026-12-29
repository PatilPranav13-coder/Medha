"""Authored practice pairs. A row has one response and several ways of prompting it."""

from __future__ import annotations

from medha_local_llm.inference_data import examples
from medha_local_llm.inference_pointer import ABSTAIN

# Each family has five formulations. The dialogue model learns which one
# fits an utterance and how to generate the associated BPE sequence.
DATA = (
    (
        ("You're welcome!", "thanks|thank you|hey thank you|cheers|thanks mate|thanks a ton"),
        (
            "Glad that helped.",
            "that really helped me|thanks for helping|thanks for the support|thanks for the advice|thank you for your help today|thanks for your help|that helped|it helped a ton|this was helpful",
        ),
        (
            "Anytime. Let me know how it goes.",
            "thanks so much|thanks a million|thanks heaps|thank you very much|thanks a lot for this",
        ),
        (
            "I'm glad it makes sense now.",
            "that makes sense now|thanks I understand|I get it now|ah now I understand|got it thank you",
        ),
        (
            "Happy to help.",
            "I appreciate it|appreciate your help|thank you for this|thanks for that|thanks again|many thanks",
        ),
    ),
    (
        ("Bye for now!", "bye|goodbye|bye now|goodbye then|okay bye bye|all right bye|okay goodbye"),
        ("See you later!", "see you|see ya|see you tomorrow|catch you later|see you in a bit"),
        ("Take care. Talk soon!", "talk later|talk to you later|catch you soon|talk to you tomorrow|see you soon"),
        ("Take care out there.", "gotta go|time to leave|I have to go|I'm heading out|got to run|okay time to go"),
        (
            "See you next time.",
            "until next time|I'm off now|catch you next time|that's all for now|bye for now|I'm signing off",
        ),
    ),
    (
        (
            "Which part is unclear?",
            "I'm confused|this is confusing|confused again|confused about it|a bit confused|I'm getting confused|I am confused|that's confusing",
        ),
        (
            "Let's slow down. Where did I lose you?",
            "you lost me|I feel lost|lost me there|I'm lost|that lost me|you've lost me",
        ),
        (
            "Want to go over an example together?",
            "I don't get it|I don't understand|this doesn't make sense|I just don't get it|I don't get this",
        ),
        (
            "Let's break it down. What have you tried?",
            "I'm stuck|I am stuck|I'm a bit stuck|I got stuck|stuck again|I can't work it out",
        ),
        (
            "Which part should we try a different way?",
            "I'm still confused|still not following|I still don't get it|I'm not following|I still feel lost|sorry I'm not following|I am still lost|still stuck",
        ),
    ),
    (
        (
            "That sounds tough. What happened?",
            "today was rough|it's been rough|what a rough day|it's been a hard day|I had a bad day|today was hard",
        ),
        (
            "I'm sorry. Do you want to talk about it?",
            "I'm feeling down|I feel so sad|feeling low|I'm sad|I'm feeling blue|I feel awful|I am feeling down",
        ),
        (
            "That sounds tough. Can you take a break?",
            "I'm worn out|I am exhausted|I'm exhausted|I'm really tired|I'm so tired|I'm drained",
        ),
        (
            "I'm here to listen. What's on your mind?",
            "I'm stressed|I feel overwhelmed|so stressed out|I'm anxious|I feel alone|I'm worried",
        ),
        (
            "I'm sorry today has been so hard.",
            "today was terrible|a really tough day|today was awful|I had a tough day|today was a nightmare",
        ),
    ),
    (
        (
            "Nice! What made the difference?",
            "it works now|I got it working|it finally worked|I finally got it|I made it work",
        ),
        (
            "Well done figuring it out!",
            "I figured it out|I solved it|I got the answer|I found the solution|I solved this",
        ),
        ("Nice work sticking with it.", "I fixed it|I fixed the bug|I finally fixed this|I fixed that|I've fixed it"),
        ("Congrats! You did it.", "I did it|I made it|I really did it|we did it|we made it"),
        (
            "Great news! How does it feel?",
            "I finished|I just finished it|all done|I passed|I finished the project|I got the job",
        ),
    ),
    (
        ("Hi! How's it going?", "hi|hi there|hello|hello there|hi nivo"),
        ("Hey! What's on your mind?", "hey|yo|hey there|hey friend|hey nivo"),
        ("Morning! Any plans for today?", "good morning|morning|morning nivo|good morning nivo"),
        ("Good to see you again. What's new?", "hey I'm back|I'm back|hello again|hi again|back again"),
        ("Hello! What would you like to work on?", "hello nivo|hey can we chat|hi can we talk|let's chat|can we talk"),
    ),
    (
        ("Want a quick riddle or a new idea?", "I'm bored|I feel bored|so bored|I'm a bit bored|bored today"),
        ("What usually gets you curious?", "nothing is interesting|nothing seems fun|I'm not interested in anything"),
        ("We could make up a story together.", "give me something fun|I need something fun|let's do something fun"),
        ("What do you feel like doing?", "nothing to do|I have nothing to do|I don't know what to do"),
        ("How about a little word game?", "let's play|let's play a game|I want to play something|a game sounds fun"),
    ),
)


def practice() -> list[tuple[str, int, int]]:
    rows = [
        (utterance, i, j)
        for i, group in enumerate(DATA, 1)
        for j, (_, prompts) in enumerate(group)
        for utterance in prompts.split("|")
    ]
    negatives = [
        "which day is it",
        "today is the day",
        "it is Friday",
        "use that day",
        "select a different day",
        "thanks but I have another question",
        "nice work fixing this code",
        "I got it wrong",
        "I didn't solve it",
        "I didn't fix it",
        "I failed the test",
        "I feel better now",
        "that did not work",
        "nothing worked",
        "my code stopped working",
        "my cat is tired",
        "my friend is feeling sad",
        "I want to fix my error",
        "I solved half of it",
        "the computer is stuck",
        "someone said hello",
        "I have a question about today",
        "give me help",
        "make this better",
        "I can talk later about the project",
        "I need to know how to do it",
        "thanks but that didn't help",
        "the day is over",
        "I am not sad",
        "I'm not bored",
        "hi I want to learn about math",
        "I know how to do it",
        "I am going to work",
        "I am on a train",
        "can you teach me",
        "could you help me",
        "read the first paragraph",
        "I get an error",
        "check it again",
        "hi run the tests",
        "what a nice day",
        "show me how",
        "I want to know more",
        "I have a new idea",
    ]
    negatives.extend(s for k, s, y, _ in examples() if k == "opening" and y == ABSTAIN)
    return rows + [(text, 0, -1) for text in dict.fromkeys(negatives)]
