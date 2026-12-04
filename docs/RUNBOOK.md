# Medha Operations Runbook

Use this runbook for the single-worker launch stack. Keep a copy of `.env`, the latest verified backup, and the deployed Git revision in the operator's private records. Never paste user content or invite codes into logs or incident notes.

## Start and restart

```sh
docker compose up -d --build app caddy backup
docker compose ps
docker compose logs --tail 100 app
```

`/healthz` checks process liveness. `/readyz` checks whether the selected brain is reachable. If the local brain profile is enabled, start it privately and pull the owner-selected tag before app startup:

```sh
docker compose --profile local-brain up -d ollama
docker compose exec ollama ollama pull <owner-selected-model-tag>
docker compose restart app
```

Do not expose Ollama's port publicly. Keep exactly one API worker while SQLite and the in-memory rate limiter are in use.

## Maintenance and kill switch

The app accepts persistent runtime flags in SQLite:

```sh
docker compose exec app python -m medha_admin flags set maintenance true
docker compose exec app python -m medha_admin flags set signups_enabled false
docker compose exec app python -m medha_admin flags set read_only true
```

The `MEDHA_MAINTENANCE`, `MEDHA_SIGNUPS_ENABLED`, and `MEDHA_READ_ONLY` environment variables remain deployment defaults. Use maintenance to stop normal chat and account changes, then verify the expected 503 response. Reopen by setting `maintenance false` after the incident is resolved.

## Account administration

```sh
docker compose exec app python -m medha_admin users list
docker compose exec app python -m medha_admin users disable USER_ID
docker compose exec app python -m medha_admin users enable USER_ID
docker compose exec app python -m medha_admin users delete USER_ID
docker compose exec app python -m medha_admin feedback --limit 100
docker compose exec app python -m medha_admin metrics
```

Disabling an account revokes its current sessions. Deletion permanently removes the selected account's database rows and uploaded files, so verify the user ID before running it. Individuals can sign up for Free. To set up a lab or enterprise, use the workspace provisioning command in the README. Its owner can then issue and revoke email-addressed invitations from **Workspaces**.

## Backup, restore, and rollback

The Compose backup service writes one consistent SQLite snapshot each day and keeps seven. To take one now:

```sh
docker compose exec app python scripts/backup.py create --database /data/medha.sqlite3 --destination /data/backups --keep 7
```

Restore only to a new path. The script rejects an existing target:

```sh
docker compose exec app python scripts/backup.py restore --backup /data/backups/medha-YYYYMMDDTHHMMSSffffffZ.sqlite3 --target /data/restore-check.sqlite3
```

Check `PRAGMA integrity_check` on the restored database and verify a small non-sensitive operational count before promotion. Preserve the current database and backup until the owner verifies the restored service. For rollback, enable maintenance, redeploy the previous known-good revision, and only restore data when a schema/data incompatibility requires it. Restore to a new file and switch paths deliberately; never overwrite the only database or backup.

## Incident response

Follow [the incident runbook](INCIDENT_RESPONSE.md). Capture timestamps, request IDs, deployed revision, and aggregate status only. If credentials may have been exposed, rotate them and revoke relevant sessions. Legal notification deadlines are marked for owner confirmation with a lawyer.
