"""Offline resolution. Projects can request reviewed leaf releases by exact pin only."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass

from app.factory.builds import BuildError
from app.factory.profiles.acquire import APPROVED

PDF_REQUIREMENT = "pypdf==" + APPROVED["pypdf"]["version"]


@dataclass(frozen=True, slots=True)
class Resolution:
    pdf: bool

    def requirements_lock(self) -> str:
        return PDF_REQUIREMENT + " --hash=sha256:" + APPROVED["pypdf"]["sha256"] + "\n" if self.pdf else ""

    def provenance(self) -> dict:
        selected = {"typescript": APPROVED["typescript"]}
        if self.pdf:
            selected["pypdf"] = APPROVED["pypdf"]
        return selected


def resolve(files: dict[str, str]) -> Resolution:
    """Do not interpret pip option syntax, includes, markers, extras or build backends."""
    requested = []
    for line in files.get("requirements.txt", "").splitlines():
        text = line.strip()
        if text and not text.startswith("#"):
            requested.append(text)
    if "pyproject.toml" in files:
        try:
            doc = tomllib.loads(files["pyproject.toml"])
        except (ValueError, RecursionError):
            raise BuildError("Malformed pyproject.toml.") from None
        project = doc.get("project", {})
        if (set(doc) - {"project"} or not isinstance(project, dict)
                or set(project) - {"name", "version", "description", "dependencies"}
                or not isinstance(project.get("dependencies", []), list)):
            raise BuildError("Only static project metadata and reviewed dependencies are supported.")
        requested.extend(project.get("dependencies", []))
    if not requested:
        return Resolution(False)
    if requested != [PDF_REQUIREMENT]:
        raise BuildError("Declare only " + PDF_REQUIREMENT + " once, without options, or use the standard library.")
    if any(path.casefold().split("/")[0] in {"pypdf.py", "pypdf"} for path in files):
        raise BuildError("Source must not shadow the locked PDF dependency.")
    return Resolution(True)
