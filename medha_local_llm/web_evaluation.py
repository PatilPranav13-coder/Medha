"""Fixed evaluation after v1 development. No training examples may come from this file."""

from __future__ import annotations

# Labels describe the requested behavior, including paraphrases with no matching
# token in the training vocabulary. Compare entire sets, including false positives.
TRANSFER = [
    ("Readers should be able to search the archive and filter by author's surname.", ["search", "filters"]),
    ("Build a class calendar with no accounts, just responsive pages.", ["responsive"]),
    (
        "Give each designer a dashboard, projects and an editable task list.",
        ["dashboard", "projects", "editing", "tasks"],
    ),
    ("A members area needs authentication. Store the profiles in SQLite.", ["accounts", "storage"]),
    ("This should work well on small screens, with no signup or database.", ["responsive"]),
    ("An API that lets people update tasks without a dashboard.", ["api", "editing", "tasks"]),
    ("No editing. Only search and category filters for a catalogue.", ["search", "filters"]),
    ("We need a mobile friendly events board and saved records.", ["responsive", "storage"]),
    ("Publish train timetables via JSON routes. Exclude login.", ["api"]),
    ("A gallery should have navigation, maps and captions.", []),
    (
        "Users can sign in to track projects on a dashboard and modify assignments.",
        ["accounts", "projects", "dashboard", "editing", "tasks"],
    ),
    ("Show my projects in an overview panel, omit task tracking.", ["projects", "dashboard"]),
    ("I want an API, but the site should have no search or filtering.", ["api"]),
    ("A searchable inventory with durable records and registration.", ["search", "storage", "accounts"]),
    ("A list of hiking trails, no accounts, no filters, no signup.", []),
    (
        "Make the school website adaptive and include authentication, editing and storage.",
        ["responsive", "accounts", "editing", "storage"],
    ),
    ("Let customers look up train tickets and refine matches by price.", ["search", "filters"]),
    ("People should be able to create a personal account.", ["accounts"]),
    ("Remember entries after the program restarts.", ["storage"]),
    ("The layout must resize for phones and tablets.", ["responsive"]),
    ("Provide an HTTP endpoint to list all deliveries.", ["api"]),
    ("Allow members to change an existing entry.", ["editing"]),
    ("It must be possible to manage multiple workstreams as separate projects.", ["projects"]),
    ("Support a to-do list for each department.", ["tasks"]),
    ("No one should have to log in.", []),
    ("Don't add a dashboard or search.", []),
    ("Keep the login button but remove all filters.", ["accounts"]),
    ("The demo uses the label 'database' as a heading only.", []),
    ("Create documentation describing an API, with no live service.", []),
    ("Public landing page, no persistent sessions, no registration.", []),
]
