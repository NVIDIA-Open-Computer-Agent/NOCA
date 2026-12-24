# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Skills: packaged know-how the agent loads when a step needs it.

Each skill is a directory holding SKILL.md: YAML frontmatter and Markdown
instructions (the Agent Skills format that pydantic-ai-harness also reads).

    ---
    name: media-conversion
    description: When to use it; shown in the catalog.
    kind: planning            # planning: changes how a task is split into steps
                              # execution: how to do something within a step
    profiles: [terminal_use]  # executor profiles that see it
    ---
    Instructions. An optional "## Verification" section says how to check the result;
    a planning skill's optional "## Planning" section is shown to the planner.

The planner sees the catalog and assigns skills to steps. Executors get their
step's assigned skills in their instructions, and see the rest of their profile's
catalog as Pydantic AI deferred capabilities they load with `load_capability`.
The assessor gets the Verification sections of each step's assigned skills.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic_ai.capabilities import Capability

SKILLS_DIR = Path(__file__).parent / "skills"
# Deployments that accept skill uploads keep them outside the installed package,
# whose code must stay immutable, and name that directory here.
SKILLS_DIR_ENV = "NOCA_SKILLS_DIR"
PROFILES = ("computer_use", "browser_use", "terminal_use")
KINDS = ("planning", "execution")
_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_MAX_DESCRIPTION = 1024
_FRONTMATTER = re.compile(r"\A---\n(.*?)\n---\n?(.*)\Z", re.DOTALL)
MAX_ASSIGNED = 3


class SkillError(ValueError):
    pass


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    kind: str
    profiles: tuple[str, ...]
    body: str

    def section(self, title: str) -> str:
        """The body's "## <title>" section, up to the next level-2 heading."""
        match = re.search(rf"^## +{re.escape(title)}\s*$", self.body, re.MULTILINE)
        if match is None:
            return ""
        rest = self.body[match.end():]
        following = re.search(r"^## ", rest, re.MULTILINE)
        return (rest[:following.start()] if following else rest).strip()

    @property
    def verification(self) -> str:
        return self.section("Verification")

    @property
    def planning_notes(self) -> str:
        return self.section("Planning") if self.kind == "planning" else ""

    @property
    def instructions(self) -> str:
        return f"# Skill: {self.name}\n\n{self.body}" if self.body else f"# Skill: {self.name}"


def parse_skill(path: Path) -> Skill:
    match = _FRONTMATTER.match(path.read_text(encoding="utf-8").replace("\r\n", "\n"))
    if match is None:
        raise SkillError(f"{path}: expected YAML frontmatter between --- lines")
    try:
        meta = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError:
        raise SkillError(f"{path}: invalid YAML frontmatter") from None
    if not isinstance(meta, dict):
        raise SkillError(f"{path}: frontmatter must be a mapping")
    name = str(meta.get("name") or path.parent.name)
    if name != path.parent.name or len(name) > 64 or not _NAME.fullmatch(name):
        raise SkillError(f"{path}: name must match its directory and use lowercase letters, digits and hyphens")
    description = str(meta.get("description") or "").strip()
    if not description or len(description) > _MAX_DESCRIPTION:
        raise SkillError(f"{path}: description is required (at most {_MAX_DESCRIPTION} characters)")
    kind = meta.get("kind", "execution")
    if kind not in KINDS:
        raise SkillError(f"{path}: kind must be one of {', '.join(KINDS)}")
    profiles = meta.get("profiles", list(PROFILES))
    if isinstance(profiles, str):
        profiles = [profiles]
    if not profiles or any(p not in PROFILES for p in profiles):
        raise SkillError(f"{path}: profiles must be a non-empty list from {', '.join(PROFILES)}")
    return Skill(name, description, kind, tuple(dict.fromkeys(profiles)), match.group(2).strip())


def load_library(directory: Path | None = None) -> dict[str, Skill]:
    """Every skill under `directory` (default: the packaged skills), by name. Invalid skills fail loudly."""
    return _load(directory or skills_directory())


def skills_directory() -> Path:
    """The default skill directory: a configured upload directory, else the packaged skills."""
    # Resolved per call, so the packaged directory can be replaced (for example in tests).
    configured = os.environ.get(SKILLS_DIR_ENV)
    return Path(configured) if configured else SKILLS_DIR


@lru_cache(maxsize=8)
def _load(directory: Path) -> dict[str, Skill]:
    if not directory.is_dir():
        return {}
    skills = [parse_skill(child / "SKILL.md") for child in sorted(directory.iterdir())
              if (child / "SKILL.md").is_file()]
    return {skill.name: skill for skill in skills}


def skills_for(profile: str, directory: Path | None = None) -> list[Skill]:
    return [skill for skill in load_library(directory).values() if profile in skill.profiles]


def deferred_capabilities(skills: list[Skill]) -> list[Capability]:
    """Each skill as a deferred capability: listed in the catalog, loaded with load_capability."""
    return [Capability(id=skill.name, description=skill.description, instructions=skill.instructions,
                       defer_loading=True) for skill in skills]


def catalog(directory: Path | None = None) -> list[dict]:
    """What the planner sees: each skill's name, description, kind and profiles,
    plus the planning notes of planning skills. Never the full instructions."""
    entries = []
    for skill in load_library(directory).values():
        entry = {"name": skill.name, "description": skill.description, "kind": skill.kind,
                 "profiles": list(skill.profiles)}
        if skill.planning_notes:
            entry["planning_notes"] = skill.planning_notes
        entries.append(entry)
    return entries


def check_assignment(names: list[str], profile: str, directory: Path | None = None) -> None:
    """Raise ValueError unless every assigned skill exists and serves the step's profile."""
    library = load_library(directory)
    if len(names) > MAX_ASSIGNED:
        raise ValueError(f"Assign at most {MAX_ASSIGNED} skills to a step")
    if len(set(names)) != len(names):
        raise ValueError("Assigned skills must be unique")
    for name in names:
        if name not in library:
            raise ValueError(f"Unknown skill {name!r}; assign only skills from the catalog")
        if profile not in library[name].profiles:
            raise ValueError(f"Skill {name!r} is not available to {profile} steps")


def assigned_instructions(names, directory: Path | None = None) -> str:
    """Full text of a step's assigned skills, for its executor's instructions."""
    library = load_library(directory)
    texts = [library[name].instructions for name in names if name in library]
    if not texts:
        return ""
    return ("\n\nSkills assigned to this step (guidance, not evidence of the target's state):\n\n"
            + "\n\n".join(texts))


def verification_checks(names, directory: Path | None = None) -> dict[str, str]:
    """Each assigned skill's Verification section, for the assessor."""
    library = load_library(directory)
    return {name: library[name].verification for name in names
            if name in library and library[name].verification}
