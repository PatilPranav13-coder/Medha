"""Original synthetic clauses for continuing the web pilot. No benchmark answers are training inputs."""

from __future__ import annotations

import random
from itertools import combinations

from .train_web_requirements import PHRASES, corpus
from .web_requirements import MAX_WORDS, TAGS, words

EXPANSIONS = {
    "accounts": (
        "sign up",
        "logins",
        "sign ins",
        "register",
        "account",
        "user authentication",
        "authenticate",
        "member profiles",
        "password login",
        "create accounts",
        "log on",
    ),
    "storage": (
        "store records",
        "databases",
        "data retention",
        "persistent storage",
        "save data",
        "offline storage",
        "persist",
        "remember changes",
        "keep data on restart",
        "saved entries",
    ),
    "search": ("lookup", "look up", "find", "query", "keyword queries", "search box", "full text searches"),
    "filters": ("refine results", "restrict results", "narrow down", "filter by category", "refine", "facets"),
    "dashboard": ("summary panel", "status overview", "overview screen", "statistics dashboard", "metrics page"),
    "projects": ("project", "workspaces", "track projects", "manage projects", "project planning"),
    "tasks": ("task", "task list", "to do list", "to do items", "checklists", "task board", "todo", "action items"),
    "editing": ("edits", "revise", "change records", "adjust entries", "edit entries", "change", "corrections"),
    "responsive": (
        "mobile",
        "phone layout",
        "responsive design",
        "fit mobile screens",
        "resizing",
        "flexible layout",
        "tablet support",
        "adapt to phones",
        "resize",
    ),
    "api": ("endpoint", "REST API", "web service", "JSON API", "application programming interface", "HTTP routes"),
}
# Words preceding a labelled phrase and words following it are independently
# sampled. Matched pairs force the same feature to occur under both polarities.
INCLUDE = (
    "add",
    "implement",
    "support",
    "enable",
    "keep",
    "include",
    "we want",
    "use",
    "allow",
    "please build",
    "we need",
    "give us",
    "people can",
    "visitors should",
    "let members",
    "only",
)
EXCLUDE = (
    "skip",
    "no",
    "omit",
    "avoid",
    "do not include",
    "disable",
    "remove",
    "leave out",
    "don't add",
    "we don't need",
    "exclude",
    "without",
    "we should not require",
    "drop",
    "do not use",
    "no need for",
)
WANTED = (
    "is required",
    "is important",
    "is needed",
    "should stay",
    "must be included",
    "is essential",
    "should be enabled",
    "is part of the brief",
    "belongs in scope",
    "will be useful",
)
UNWANTED = (
    "is unnecessary",
    "is not needed",
    "should be excluded",
    "is forbidden",
    "is not required",
    "should be disabled",
    "is outside the scope",
    "is unwanted",
    "must be omitted",
    "must be removed",
)
SUBJECTS = (
    "recipe journal",
    "sports club",
    "rental service",
    "museum map",
    "event finder",
    "community page",
    "library site",
    "garden guide",
    "online store",
    "work tracker",
    "student directory",
    "team portal",
)
NEUTRAL = (
    "keep it simple",
    "show a short introduction",
    "use a clean style",
    "make navigation clear",
    "include example content",
    "provide short instructions",
    "let people print pages",
    "use friendly colors",
)
JOIN = ("and", "but", "also", "then", "and please", "while", "")


# The pilot was prone to tagging prepositions in short clauses. Also expose
# these words in ordinary non-feature contexts with varied content nouns.
LEADS = (
    "tell us about",
    "a guide on",
    "on the homepage of",
    "show times in",
    "articles on",
    "list details of",
    "give people information about",
    "where can anyone read about",
    "share a link to",
    "to help new readers on",
    "put a picture of",
    "we are building an example for",
    "please open",
    "display the schedule on",
    "add a section to",
    "use illustrations of",
    "the club has asked for",
    "include notes from",
    "our group is working on",
)
NOUNS = (
    "concerts",
    "airports",
    "libraries",
    "exhibitions",
    "notices",
    "architecture",
    "products",
    "concert venues",
    "paintings",
    "wildlife",
    "collections",
    "workshops",
    "schools",
    "shops",
    "artwork",
    "guides",
    "local events",
    "restaurant menus",
    "city parks",
    "events",
    "weekly meetings",
    "jobs",
    "science",
    "stories",
    "venues",
    "transit",
    "opening hours",
    "articles",
    "audio",
    "games",
    "maps",
    "places",
    "retail",
    "team members",
)
QUALIFIERS = (
    "on a single page",
    "on this screen",
    "next to the map",
    "in one place",
    "in a tab",
    "in our store",
    "on demand",
    "for all people",
    "on the left",
    "to visitors",
    "on a website",
    "by date",
    "of the selected item",
    "on the page",
    "in the top bar",
    "at the top",
    "in the main menu",
    "for our members",
    "in each section",
    "on most devices",
    "when available",
    "for new users",
    "in a form",
    "in this area",
    "on the home screen",
    "on this site",
)


def protected_words() -> set[str]:
    """Keep feature spans and exclusion cues intact during unknown-word training."""
    phrases = [phrase for group in (PHRASES, EXPANSIONS) for values in group.values() for phrase in values]
    cues = (*phrases, *EXCLUDE, *UNWANTED, "or", "mistake", "keep")
    return {word for phrase in cues for word in words(phrase)}


def curriculum(seed: int = 902) -> list[tuple[list[str], list[int]]]:
    rng = random.Random(seed)
    base, _ = corpus()
    # Recover eligible positive pairs from v1 training data only.
    pairs = {frozenset(pair) for _, y in base for pair in combinations(set(y) - {0}, 2)}
    examples = {tuple(x): y for x, y in base}

    def add(parts: list[str], targets: list[int]) -> None:
        key = tuple(parts)
        if len(parts) > MAX_WORDS or len(parts) != len(targets):
            raise ValueError("Invalid training length.")
        if examples.setdefault(key, targets) != targets:
            raise ValueError("Conflicting supervision.")

    def phrase(tag: int) -> list[str]:
        key = TAGS[tag]
        return words(rng.choice(PHRASES[key] + EXPANSIONS[key]))

    for _ in range(6000):
        n = rng.randint(1, 5)
        tags = rng.sample(range(1, len(TAGS)), n)
        positives: set[int] = set()
        x = words("for our " + rng.choice(SUBJECTS)) if rng.random() < 0.6 else []
        y = [0] * len(x)
        for i, tag in enumerate(tags):
            requested = rng.random() < 0.67 and all(frozenset((tag, t)) in pairs for t in positives)
            if requested:
                positives.add(tag)
            before, after = (INCLUDE, WANTED) if requested else (EXCLUDE, UNWANTED)
            join = words(rng.choice(JOIN) or "and") if i else []
            prefix, suffix = (
                (words(rng.choice(before)), []) if rng.random() < 0.65 else ([], words(rng.choice(after)))
            )
            chunk = join + prefix + phrase(tag)
            x.extend(chunk + suffix)
            y.extend([0] * (len(chunk) - 1) + [tag if requested else 0] + [0] * len(suffix))
        if rng.random() < 0.25:
            x.extend(words(rng.choice(NEUTRAL)))
            y.extend([0] * (len(x) - len(y)))
        add(x, y)

    for tag in range(1, len(TAGS)):
        for _ in range(100):
            name = phrase(tag)
            stem = words(rng.choice(SUBJECTS)) + name
            for choices, label in ((WANTED, tag), (UNWANTED, 0)):
                tail = words(rng.choice(choices))
                add(stem + tail, [0] * (len(stem) - 1) + [label] + [0] * len(tail))
            mention = (
                words(
                    rng.choice(
                        (
                            "a tutorial about",
                            "explain how to use",
                            "display the word",
                            "write a guide to",
                            "print the label",
                            "a help page about",
                        )
                    )
                )
                + name
            )
            add(mention, [0] * len(mention))
    for _ in range(4500):
        prefix = words(rng.choice(LEADS) + " " + rng.choice(NOUNS))
        tail = words(rng.choice(QUALIFIERS))
        tag = rng.randrange(1, len(TAGS))
        feature = phrase(tag)
        kind = rng.randrange(4)
        if kind == 0:
            add(prefix + tail, [0] * (len(prefix) + len(tail)))
        elif kind == 1:
            name = prefix + words("and " + rng.choice(INCLUDE)) + feature
            add(name + tail, [0] * (len(name) - 1) + [tag] + [0] * len(tail))
        else:
            name = prefix + words("where") + feature
            phrase_end = WANTED if kind == 2 else UNWANTED
            suffix = words(rng.choice(phrase_end)) + tail
            add(name + suffix, [0] * (len(name) - 1) + [tag if kind == 2 else 0] + [0] * len(suffix))
    # Add free combinations of unlabelled context and real feature requests.
    # This breaks the incidental correlation between feature positions and labels.
    for _ in range(3000):
        tag = rng.randrange(1, len(TAGS))
        prefix = words(
            rng.choice(("in a new", "on the", "as an example in the", "with this", "for a", "within a"))
            + " "
            + rng.choice(SUBJECTS)
        )
        feature = phrase(tag)
        tail = words(
            rng.choice(
                (
                    "would be useful",
                    "is something to keep",
                    "is needed for staff",
                    "should be available",
                    "must be supported",
                    "would help users",
                )
            )
        )
        forbidden = words(
            rng.choice(
                (
                    "is something to avoid",
                    "will not be used",
                    "is not necessary",
                    "is something to skip",
                    "would be a mistake",
                    "should not be included",
                )
            )
        )
        x = prefix + feature
        add(x + tail, [0] * (len(x) - 1) + [tag] + [0] * len(tail))
        add(x + forbidden, [0] * (len(x) + len(forbidden)))
    # A particle on its own is a poor feature anchor. Supervise the verb in
    # phrasal verbs so the two directions can disambiguate the particle.
    for text, labels in examples.items():
        for i in range(1, len(text)):
            if labels[i] and text[i] in {"in", "on", "up", "down"}:
                labels[i - 1], labels[i] = labels[i], 0
    return [(list(x), y) for x, y in examples.items()]
