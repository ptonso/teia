from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
import tomllib

from teia.core.plugin import DISTRIBUTION_NAME


COMMAND_NAME = "init"
HELP = "Make a folder a teia plugin and link the agent skills into it, or check it with --check."
DESCRIPTION = """Make a folder a teia plugin and link the agent skills into it.
Creates only what is missing and never overwrites a file. Safe to run again."""
EPILOG = """creates:
  pyproject.toml
  hydra_plugins/<package>_searchpath.py   registers src/<package>/conf
  src/<package>/__init__.py
  src/<package>/conf/                     your configs
  src/<package>/node/                     your components
  .claude/skills/, .agents/skills/        links, added to .gitignore

<package> is NAME with - replaced by _."""

AGENT_DIRS = (".claude", ".agents")
GITIGNORE_HEADER = "# teia-managed skill links (absolute symlinks into the installed package; `teia init` recreates them)"


def register_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(
        COMMAND_NAME,
        help=HELP,
        description=DESCRIPTION,
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        usage="teia init [-h] [--name NAME] [--license SPDX] [path]\n       teia init --check [--publish] [--namespace PKG] [path]",
    )
    parser.add_argument("path", nargs="?", default=".", help="project folder (default: .)")
    create = parser.add_argument_group("create")
    create.add_argument("--name", help="distribution name, lowercase [a-z][a-z0-9_-]* (default: [project].name in pyproject.toml, else the folder name)")
    create.add_argument("--license", metavar="SPDX", help="license written to a new pyproject.toml (default: Apache-2.0)")
    check = parser.add_argument_group("check")
    check.add_argument("--check", action="store_true", help="report every plugin rule the folder violates; writes nothing")
    check.add_argument("--publish", action="store_true", help="also fail on what blocks publishing")
    check.add_argument("--namespace", metavar="PKG", help="package that holds the plugin's Python (default: from the name)")
    parser.set_defaults(_teia_handler=lambda args: run(args, parser.error))
    return parser


def run(args: argparse.Namespace, error: Callable[[str], None]) -> int:
    if args.check and (args.name or args.license):
        error("--name and --license cannot be used with --check")
    if not args.check and (args.publish or args.namespace):
        error("--publish and --namespace need --check")
    return _check(args) if args.check else _create(args)


def _check(args: argparse.Namespace) -> int:
    from teia.core.plugin import check

    findings = check(Path(args.path), publish=args.publish, namespace=args.namespace)
    for finding in findings:
        print(finding)
    errors = sum(finding.level == "error" for finding in findings)
    print(f"{errors} error(s), {len(findings) - errors} warning(s)")
    return 1 if errors else 0


def _create(args: argparse.Namespace) -> int:
    from teia.core.plugin import scaffold

    root = Path(args.path).resolve()
    name = _distribution_name(root, args.name)
    for path, created in scaffold(root, name, args.license or "Apache-2.0"):
        print(f"{'created' if created else 'kept   '}  {path.relative_to(root)}{'/' if path.is_dir() else ''}")
    linked = _link_skills(root)
    _gitignore_links(root, linked)
    print(f"linked   skills: {', '.join(sorted({link.name for link in linked}))}")

    package = name.replace("-", "_")
    target = "" if args.path == "." else f" {args.path}"
    license_step = "" if any(root.glob("LICENSE*")) else "add a LICENSE file, then "
    print(f"\nconfigs:     src/{package}/conf/\ncomponents:  src/{package}/node/")
    print(f"next:        {license_step}pip install -e {args.path} && teia init --check{target}")
    return 0


def _distribution_name(root: Path, name: str | None) -> str:
    pyproject = root / "pyproject.toml"
    declared = tomllib.loads(pyproject.read_text(encoding="utf-8")).get("project", {}).get("name") if pyproject.is_file() else None
    if name and declared and name != declared:
        raise SystemExit(f"error: --name {name} conflicts with [project].name {declared!r} in {pyproject}")
    if name or declared:
        return name or declared
    if not DISTRIBUTION_NAME.fullmatch(root.name):
        raise SystemExit(f"error: folder name {root.name!r} is not a valid distribution name; pass --name")
    return root.name


def _skills_root() -> Path:
    root = Path(__file__).resolve().parents[2] / "skills"
    if not root.is_dir():
        raise FileNotFoundError(f"teia skills directory is missing from the installation: {root}")
    return root


def _skills_roots() -> list[Path]:
    """teia's own skills, then those of every installed plugin: a ``skills/`` folder beside its registered ``conf/``."""
    from teia.core.config.layers import plugin_conf_layers

    roots = [_skills_root(), *(layer.path.parent / "skills" for layer in plugin_conf_layers())]
    return list(dict.fromkeys(root.resolve() for root in roots if root.is_dir()))


def _link_skills(project_root: Path) -> list[Path]:
    """Symlink each ``skills/<name>/`` holding a ``SKILL.md`` into every agent skills dir.

    Links are absolute so a pip-installed package stays the single source of truth. Dangling
    symlinks left by removed skills are dropped, and a real file or directory is never replaced.
    """
    skill_dirs = sorted((p for root in _skills_roots() for p in root.iterdir() if (p / "SKILL.md").is_file()), key=lambda p: p.name)
    names = [p.name for p in skill_dirs]
    clashes = sorted({name for name in names if names.count(name) > 1})
    if clashes:
        raise ValueError(f"two installed packages ship a skill with the same name: {clashes}")
    linked: list[Path] = []
    for agent_dir in AGENT_DIRS:
        dest = project_root / agent_dir / "skills"
        dest.mkdir(parents=True, exist_ok=True)

        for stale in (p for p in dest.iterdir() if p.is_symlink() and not p.exists()):
            stale.unlink()

        for skill_dir in skill_dirs:
            link = dest / skill_dir.name
            if link.is_symlink():
                link.unlink()
            elif link.exists():
                print(f"Warning: {link} already exists and is not a symlink managed by teia.")
                continue
            link.symlink_to(skill_dir)
            linked.append(link)
    return linked


def _gitignore_links(project_root: Path, links: list[Path]) -> None:
    gitignore = project_root / ".gitignore"
    existing = gitignore.read_text(encoding="utf-8").splitlines() if gitignore.exists() else []
    entries = [link.relative_to(project_root).as_posix() for link in links]
    missing = [entry for entry in entries if entry not in existing]
    if not missing:
        return
    header = [] if GITIGNORE_HEADER in existing else [GITIGNORE_HEADER]
    text = "\n".join([*existing, *header, *missing]) + "\n"
    gitignore.write_text(text, encoding="utf-8")
