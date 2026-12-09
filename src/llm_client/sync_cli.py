"""CLI tool to sync llm-client and its upstream SDK (e.g. google-genai) across sibling uv projects."""

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

_DEFAULT_UPGRADE_PACKAGES = ("google-genai", "llm-client")
_LLM_CLIENT_REF_RE = re.compile(r"\bllm[-_]client\b", re.IGNORECASE)


@dataclass
class ProjectSyncResult:
    """Outcome of syncing a single consumer project."""

    project: str
    path: Path
    success: bool
    duration_s: float = 0.0
    before: Dict[str, Optional[str]] = field(default_factory=dict)
    after: Dict[str, Optional[str]] = field(default_factory=dict)
    commands: List[List[str]] = field(default_factory=list)
    error: Optional[str] = None


def _default_workspace_root() -> Path:
    env_root = os.getenv("LLM_CLIENT_WORKSPACE_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()

    # When installed editable from <root>/llm-client/src/llm_client/sync_cli.py, parents[3] is <root>
    here = Path(__file__).resolve()
    if len(here.parents) >= 4:
        repo_dir = here.parents[2]
        workspace_root = here.parents[3]
        if (repo_dir / "pyproject.toml").is_file() and workspace_root.is_dir():
            return workspace_root
    return Path.cwd().resolve()


def _find_site_packages(project_dir: Path) -> Optional[Path]:
    for venv_name in (".venv", "venv"):
        venv_dir = project_dir / venv_name
        win_sp = venv_dir / "Lib" / "site-packages"
        if win_sp.is_dir():
            return win_sp
        lib_dir = venv_dir / "lib"
        if lib_dir.is_dir():
            for sp in sorted(lib_dir.glob("python*/site-packages")):
                if sp.is_dir():
                    return sp
    return None


def _read_installed_versions(project_dir: Path, packages: Sequence[str]) -> Dict[str, Optional[str]]:
    versions: Dict[str, Optional[str]] = {pkg: None for pkg in packages}
    sp = _find_site_packages(project_dir)
    if sp is None:
        return versions

    for pkg in packages:
        norm = re.sub(r"[-_.]+", "_", pkg).lower()
        for dist_info in sorted(sp.glob("*.dist-info")):
            stem = dist_info.name[:-len(".dist-info")]
            if "-" not in stem:
                continue
            dist_name, dist_ver = stem.rsplit("-", 1)
            if re.sub(r"[-_.]+", "_", dist_name).lower() == norm:
                versions[pkg] = dist_ver
                break
    return versions


def discover_consumer_projects(
    root: Path,
    *,
    exclude_names: Optional[Set[str]] = None,
    only_projects: Optional[Sequence[str]] = None,
) -> List[Path]:
    """Find immediate child directories under `root` whose pyproject.toml references llm-client."""
    excluded = {name.lower() for name in (exclude_names or {"llm-client"})}
    selected = {name.strip().lower() for name in (only_projects or []) if name.strip()}

    projects: List[Path] = []
    if not root.is_dir():
        return projects

    for child in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not child.is_dir():
            continue
        lower_name = child.name.lower()
        if lower_name in excluded:
            continue
        if selected and lower_name not in selected:
            continue
        pyproject = child / "pyproject.toml"
        if not pyproject.is_file():
            continue
        try:
            text = pyproject.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if _LLM_CLIENT_REF_RE.search(text):
            projects.append(child)
    return projects


def _build_clean_env() -> Dict[str, str]:
    env = dict(os.environ)
    env.pop("VIRTUAL_ENV", None)
    env.pop("CONDA_PREFIX", None)
    return env


def sync_project(
    project_dir: Path,
    *,
    upgrade_packages: Sequence[str] = _DEFAULT_UPGRADE_PACKAGES,
    all_extras: bool = True,
    dry_run: bool = False,
    uv_bin: str = "uv",
) -> ProjectSyncResult:
    """Upgrade specified packages in uv.lock and sync the project's local virtual environment."""
    pkgs = [p.strip() for p in upgrade_packages if p and p.strip()]
    tracked = list(dict.fromkeys([*pkgs, "llm-client", "google-genai"]))
    before = _read_installed_versions(project_dir, tracked)

    lock_cmd = [uv_bin, "lock"]
    for pkg in pkgs:
        lock_cmd.extend(["--upgrade-package", pkg])
    sync_cmd = [uv_bin, "sync"] + (["--all-extras"] if all_extras else [])
    commands = [lock_cmd, sync_cmd]

    if dry_run:
        return ProjectSyncResult(
            project=project_dir.name,
            path=project_dir,
            success=True,
            before=before,
            after=dict(before),
            commands=commands,
        )

    env = _build_clean_env()
    t_start = time.time()
    for cmd in commands:
        proc = subprocess.run(
            cmd,
            cwd=str(project_dir),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
            return ProjectSyncResult(
                project=project_dir.name,
                path=project_dir,
                success=False,
                duration_s=time.time() - t_start,
                before=before,
                after=_read_installed_versions(project_dir, tracked),
                commands=commands,
                error=f"{' '.join(cmd)} failed: {err_msg}",
            )

    return ProjectSyncResult(
        project=project_dir.name,
        path=project_dir,
        success=True,
        duration_s=time.time() - t_start,
        before=before,
        after=_read_installed_versions(project_dir, tracked),
        commands=commands,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-sync-all",
        description="Sync llm-client metadata and upstream SDKs (e.g. google-genai) across sibling uv projects.",
    )
    parser.add_argument(
        "--root",
        default=None,
        help="Workspace root containing consumer projects (default: parent of editable llm-client repo or CWD).",
    )
    parser.add_argument(
        "-p",
        "--projects",
        nargs="+",
        default=None,
        help="Optional subset of project folder names to sync (e.g. zeniora content_engine).",
    )
    parser.add_argument(
        "--upgrade-package",
        dest="upgrade_packages",
        action="append",
        default=None,
        help="Package name(s) to upgrade in uv.lock (repeatable; defaults to google-genai and llm-client).",
    )
    parser.add_argument(
        "--no-extras",
        action="store_true",
        help="Run 'uv sync' without '--all-extras'.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List discovered projects and commands without modifying any lockfile or environment.",
    )
    parser.add_argument(
        "--uv-bin",
        default="uv",
        help="Path or executable name for uv (default: uv).",
    )
    return parser


def _fmt_ver_delta(pkg: str, before: Dict[str, Optional[str]], after: Dict[str, Optional[str]]) -> str:
    b = before.get(pkg) or "-"
    a = after.get(pkg) or "-"
    return f"{pkg}={a}" if b == a else f"{pkg}={b}->{a}"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    root = Path(args.root).expanduser().resolve() if args.root else _default_workspace_root()
    upgrade_packages = tuple(args.upgrade_packages) if args.upgrade_packages else _DEFAULT_UPGRADE_PACKAGES

    if not args.dry_run and shutil.which(args.uv_bin) is None:
        print(f"[error] uv executable not found: {args.uv_bin}", file=sys.stderr)
        return 2

    projects = discover_consumer_projects(root, only_projects=args.projects)
    if not projects:
        print(f"No consumer projects referencing llm-client found under: {root}")
        return 0

    print(f"Workspace root: {root}")
    print(f"Target projects ({len(projects)}): {', '.join(p.name for p in projects)}")

    ok_count = 0
    fail_count = 0
    for proj in projects:
        res = sync_project(
            proj,
            upgrade_packages=upgrade_packages,
            all_extras=not args.no_extras,
            dry_run=args.dry_run,
            uv_bin=args.uv_bin,
        )
        if args.dry_run:
            ok_count += 1
            cmds_str = " && ".join(" ".join(c) for c in res.commands)
            print(
                f"[DRY-RUN] {res.project}: "
                f"{_fmt_ver_delta('llm-client', res.before, res.after)}, "
                f"{_fmt_ver_delta('google-genai', res.before, res.after)} | {cmds_str}"
            )
            continue

        if res.success:
            ok_count += 1
            print(
                f"[OK] {res.project} ({res.duration_s:.1f}s): "
                f"{_fmt_ver_delta('llm-client', res.before, res.after)}, "
                f"{_fmt_ver_delta('google-genai', res.before, res.after)}"
            )
        else:
            fail_count += 1
            print(f"[FAILED] {res.project} ({res.duration_s:.1f}s): {res.error}", file=sys.stderr)

    print(f"Summary: {ok_count}/{len(projects)} succeeded, {fail_count} failed.")
    return 0 if fail_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
