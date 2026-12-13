"""Frozen diagnostic requests for the second web planner. Keep out of the training pipeline."""

from __future__ import annotations

# Written after launching the matched runs. These test partial coverage,
# unfamiliar terminology and multi-clause instructions beyond the generator.
FRESH = [
    ("Design a visitor directory with search, but skip signup for now.", ["search"]),
    ("On our booking page add filters and an API. I do not want a dashboard.", ["filters", "api"]),
    ("We run a clinic. Authentication is essential, but we need no analytics overview.", ["accounts"]),
    ("Use SQLite for the book inventory. Give librarians a way to edit titles.", ["storage", "editing"]),
    ("For the orchestra, projects and task lists should stay. Remove the dashboard.", ["projects", "tasks"]),
    ("Build a mobile friendly menu with category filters, without an API.", ["responsive", "filters"]),
    ("The event calendar needs to work nicely on a phone and support text search.", ["responsive", "search"]),
    ("Provide an endpoint for a client to modify assignments.", ["api", "editing", "tasks"]),
    ("Users must register, then they can create projects and track tasks.", ["accounts", "projects", "tasks"]),
    ("Editing is not required. We need login, search and an overview panel.", ["accounts", "search", "dashboard"]),
    ("Build a map with a legend and directions to our office.", []),
    ("Please skip the database and logins. I still need a responsive UI.", ["responsive"]),
    ("An anonymous shop page with search but without filters or a dashboard.", ["search"]),
    ("We need a project board. Users can revise to-do items.", ["projects", "tasks", "editing"]),
    ("On the portal a dashboard is required. An API is not needed.", ["dashboard"]),
    ("Build a catalogue using persistent storage plus a JSON API and filters.", ["storage", "api", "filters"]),
    ("Do not add registration or passwords. Just use a searchable list.", ["search"]),
    ("An itinerary page with no logins, search or editing.", []),
    ("I want to edit stored records. The database must survive a restart.", ["editing", "storage"]),
    (
        "Use an API to list projects, allow filtering and include mobile layouts.",
        ["api", "projects", "filters", "responsive"],
    ),
    ("I need a how-to article about authentication, no user accounts.", []),
    ("Create a glossary explaining what an API does.", []),
    ("Please show 'search' in the header as plain text, nothing clickable.", []),
    ("We considered a dashboard, then decided against it.", []),
    ("Change the theme to green and keep all copy static.", []),
    ("Just a mock screenshot of a login screen. Nobody signs in.", []),
    ("The database course has a syllabus and a list of books.", []),
    ("A public poster with the words 'task management' as its title.", []),
    ("Search the archive by title and narrow the list to one language.", ["search", "filters"]),
    ("Let authors correct previously published entries.", ["editing"]),
    ("I should be able to register myself and return as a signed-in visitor.", ["accounts"]),
    ("Persist every change to disk so work survives the next launch.", ["storage", "editing"]),
    ("Make the layout fluid across tablets and handsets.", ["responsive"]),
    ("Let the warehouse export its stock through a REST endpoint.", ["api"]),
    ("I want separate workspaces for different client engagements.", ["projects"]),
    ("Give every team member a personal checklist.", ["tasks"]),
    ("Show today's key numbers together on a metrics page.", ["dashboard"]),
    ("Allow lookups by email address.", ["search"]),
    ("Staff should be allowed to make corrections from their mobile devices.", ["editing", "responsive"]),
    ("Offer selection by type and price range.", ["filters"]),
]


def contrasts() -> list[tuple[str, list[str]]]:
    # Consecutive examples have identical prefixes but opposite requirements.
    subjects = {
        "accounts": "registration",
        "storage": "storage",
        "search": "search",
        "filters": "filtering",
        "dashboard": "a dashboard",
        "projects": "project tracking",
        "tasks": "task management",
        "editing": "editing",
        "responsive": "a responsive design",
        "api": "an API",
    }
    frames = [
        ("For the new version", "is required by our team", "is not required by our team"),
        ("After the redesign", "must be included in the release", "must be removed from the release"),
        ("In this first milestone", "is something we need", "is something we don't need"),
    ]
    pairs = []
    for label, subject in subjects.items():
        for start, yes, no in frames:
            pairs.extend([(f"{start} {subject} {yes}.", [label]), (f"{start} {subject} {no}.", [])])
    return pairs


# Written after freezing the v2 optimizer, corpus and spelling policy. Keep the
# original cases and labels fixed when reporting follow-up experiments.
CONFIRMATION = [
    (
        "I run a tree nursery. Buyers need to search the catalog by name and filter by height.",
        ["search", "filters"],
    ),
    ("Come up with a chess league site. Leave out player accounts but keep a dashboard.", ["dashboard"]),
    ("A very simple wedding invitation. Just the schedule, address and an RSVP link.", []),
    ("Can we let editors modify yesterday's match reports without building a public API?", ["editing"]),
    ("For our repair shop, let mechanics log in and pick up tasks from a shared queue.", ["accounts", "tasks"]),
    ("The science fair needs a site that looks good on narrow phone screens.", ["responsive"]),
    ("Search is important for festival visitors. Registration is unnecessary.", ["search"]),
    ("A volunteer roster with persistence and a REST interface for our mobile app.", ["storage", "api"]),
    ("Add a dashboard for each project but do not implement a to-do list.", ["dashboard", "projects"]),
    ("Write an introduction to database indexing. No interactive tools, just prose.", []),
    ("We host contests. People should be able to sign up and edit their own profiles.", ["accounts", "editing"]),
    ("Use a responsive layout with a search box. No category filters yet.", ["responsive", "search"]),
    ("A page explaining the word dashboard to new car owners.", []),
    ("Connect to the library system by exposing an HTTP endpoint for book searches.", ["api", "search"]),
    ("The site has to remember all expenses after the browser closes.", ["storage"]),
    (
        "Give us a work tracker with separate project boards, assignments and revision controls for editing.",
        ["projects", "tasks", "editing"],
    ),
    ("The front desk asked for filtering. We decided to omit it.", []),
    ("Volunteers should see only upcoming shifts when they select a date range.", ["filters"]),
    ("Skip user registration and exclude persistent storage. All I need is an API.", ["api"]),
    ("I want a way to find recipes from the title alone. Don't require passwords.", ["search"]),
    ("A reading list for the class with checkboxes for work they need to finish.", ["tasks"]),
    (
        "Build a directory of doctors. Editing is essential and it needs to adapt to phones.",
        ["editing", "responsive"],
    ),
    ("A dashboard must be removed from our second release. Leave the search tool in place.", ["search"]),
    ("The only page should display a bakery phone number and a photograph of the store.", []),
    (
        "We need accounts, a database, and filtering for a used furniture exchange.",
        ["accounts", "storage", "filters"],
    ),
    ("Allow tutors to organize coursework into projects. An overview panel would help.", ["projects", "dashboard"]),
    ("Our weather journal should use SQLite but visitors must not be able to edit records.", ["storage"]),
    ("A static list of links to courses on application programming interfaces.", []),
    ("Can customers register with an email address and come back to log in later?", ["accounts"]),
    ("Report today's donations, visitor counts and pending orders together in one summary view.", ["dashboard"]),
]
