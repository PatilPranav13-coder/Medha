# Nivaru Studio: reviewed experiment-tracker template

This is a bounded software-building workflow. It creates a complete FastAPI,
SQLite, HTML/CSS/JavaScript application from a reviewed template, then supports
file editing, immutable revision snapshots, restoration, and ZIP export.
The user's name and brief personalize data and escaped text. Additional features
requested in the brief are not automatically implemented.

## Integration

Include `app.studio.router.router` in the canonical FastAPI app. The Next.js page
is `/studio`. It uses the existing account session and research project selector.
Projects are stored as `Artifact(kind="studio_project")`; no separate database or
new migration is required. Every route scopes both artifact and project ownership.

Main routes under `/api/studio`:

- `GET /templates`
- `GET|POST /projects/{project_id}/apps`
- `GET|DELETE /apps/{app_id}`
- `PATCH /apps/{app_id}/files` with `expected_revision`
- `POST /apps/{app_id}/delete-file` with `expected_revision`
- `POST /apps/{app_id}/restore` with old revision and `expected_revision`
- `GET /apps/{app_id}/export?revision=N`
- `GET /apps/{app_id}/preview?revision=N`

Source paths reject traversal, absolute paths, platform device filenames,
case collisions, file/directory collisions, and reserved manifest/Git paths.
Limits: 96 KiB per file, 256 KiB current source, 50 files, 25 revisions,
4 MiB serialized archive per app, 20 apps, and 10 MiB serialized archives per user.
History is never silently pruned. Save conflicts return 409. Revision hashes are
computed from the sorted file hashes; the export manifest includes exact byte counts.

## Execution boundary

The API never runs source, installs dependencies, starts a server, or invokes a
shell. Preview uses a small HTML allowlist, no navigable/executable elements,
and a network-blocking CSP. The client iframe has an empty `sandbox` permission
set: no scripts, forms, popups, or same-origin access. Preview is static HTML/CSS;
the downloaded application supplies the functional frontend and backend.

The repository test generates the fixed original template in temporary storage
and runs its three API tests without network access. User-edited versions are
explicitly marked unexecuted. Users run the exported tests locally after reviewing
their changes. Any future execution endpoint must use a separately provisioned,
resource-limited worker and must not fall back to the API host.
