"""Exercise the actual staging and production Compose configuration offline."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ComposeEnvironmentTests(unittest.TestCase):
    def test_private_environment_files_are_excluded_from_build_context(self):
        rules = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        for pattern in (".env", ".env.*", "**/.env", "**/.env.*"):
            self.assertIn(pattern, rules)

    @unittest.skipUnless(shutil.which("docker"), "Docker Compose is required to render the two stacks")
    def test_selected_environment_isolates_invites_keys_ports_images_and_data(self):
        # Render two fresh fixture files. Never read or print an operator's actual environment file.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copyfile(ROOT / "docker-compose.yml", root / "docker-compose.yml")
            ambient = {key: value for key, value in os.environ.items() if not key.startswith(
                ("MEDHA_", "COMPOSE_", "GRIEVANCE_", "SENTRY_", "BRAVE_", "OLLAMA_")
            )}
            specs = [("release-a", ".env", "192.0.2.1"), ("release-b", ".env.staging", "192.0.2.2")]
            for project, filename, address in specs:
                lines = [f"MEDHA_DOMAIN={project}.example.test", f"MEDHA_BOOTSTRAP_INVITE_CODE=fixture-{project}",
                         f"MEDHA_HTTP_BIND={address}:80", f"MEDHA_HTTPS_BIND={address}:443"]
                if filename == ".env":
                    lines.append("BRAVE_API_KEY=production-fixture")
                (root / filename).write_text("\n".join(lines) + "\n", encoding="utf-8")
            for project, filename, address in specs:
                with self.subTest(project=project):
                    command = ["docker", "compose", "-p", project]
                    if filename != ".env":
                        command += ["--env-file", filename]
                    result = subprocess.run(command + ["config", "--format", "json"], cwd=root, env=ambient,
                                            capture_output=True, text=True, check=True, timeout=30)
                    config = json.loads(result.stdout)
                    app = config["services"]["app"]
                    settings = app["environment"]
                    self.assertEqual(settings["MEDHA_BOOTSTRAP_INVITE_CODE"], f"fixture-{project}")
                    expected_key = "production-fixture" if filename == ".env" else None
                    self.assertEqual(settings.get("BRAVE_API_KEY"), expected_key)
                    self.assertEqual(app["image"], f"{project}-app:local")
                    self.assertEqual(config["services"]["backup"]["image"], app["image"])
                    self.assertEqual(config["volumes"]["medha_data"]["name"], f"{project}_medha_data")
                    caddy = config["services"]["caddy"]
                    self.assertEqual(caddy["environment"]["MEDHA_DOMAIN"], f"{project}.example.test")
                    self.assertEqual({(port["host_ip"], port["target"], port["protocol"]) for port in caddy["ports"]},
                                     {(address, 80, "tcp"), (address, 443, "tcp"), (address, 443, "udp")})
