"""Create labels, milestones and issues from docs/issues.yaml using the GitHub CLI.

    gh auth login                                   # once, on your machine
    python scripts/create_issues.py --dry-run       # preview
    python scripts/create_issues.py --only M1       # only the issues of milestone "M1 - ..." (one milestone at a time)
    python scripts/create_issues.py --assign m1=handle1,m2=handle2,m3=handle3,m4=handle4,m5=handle5

Safe to re-run: existing labels are updated, existing milestones and issues (same title) are skipped.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def gh(*args: str, dry: bool = False, input_text: str | None = None) -> str:
    if dry:
        print("  [dry-run] gh", " ".join(args))
        return ""
    r = subprocess.run(["gh", *args], capture_output=True, text=True, input=input_text)
    if r.returncode != 0:
        sys.exit(f"gh {' '.join(args)} failed:\n{r.stderr}")
    return r.stdout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(ROOT / "docs" / "issues.yaml"))
    ap.add_argument("--assign", default="", help="m1=handle,m2=handle,... (optional)")
    ap.add_argument("--only", default="", help='milestone title prefix, e.g. "M1" (default: all)')
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    dry = args.dry_run
    spec = yaml.safe_load(Path(args.file).read_text(encoding="utf-8"))
    if args.only:
        spec["issues"] = [i for i in spec["issues"] if i["milestone"].startswith(args.only)]
        used = {i["milestone"] for i in spec["issues"]}
        spec["milestones"] = [m for m in spec["milestones"] if m["title"] in used]
        if not spec["issues"]:
            sys.exit(f"no issues for milestone prefix '{args.only}'")
    assignees = dict(p.split("=", 1) for p in args.assign.split(",") if "=" in p)

    repo = "OWNER/REPO" if dry else json.loads(gh("repo", "view", "--json", "nameWithOwner"))["nameWithOwner"]
    print(f"Repository: {repo}")

    print("Labels")
    owner_labels = {f"owner:m{i}": "ededed" for i in range(1, 6)} | {"owner:all": "ededed"}
    for name, color in {**spec["labels"], **owner_labels}.items():
        gh("label", "create", name, "--color", color, "--force", dry=dry)

    print("Milestones")
    existing_ms: set[str] = set()
    if not dry:
        out = gh("api", f"repos/{repo}/milestones?state=all&per_page=100")
        existing_ms = {m["title"] for m in json.loads(out or "[]")}
    for m in spec["milestones"]:
        if m["title"] in existing_ms:
            continue
        gh("api", f"repos/{repo}/milestones", "-f", f"title={m['title']}", "-f", f"due_on={m['due']}T23:59:59Z", dry=dry)

    print("Issues")
    existing: set[str] = set()
    if not dry:
        out = gh("issue", "list", "--state", "all", "--limit", "500", "--json", "title")
        existing = {i["title"] for i in json.loads(out or "[]")}
    created = 0
    for it in spec["issues"]:
        if it["title"] in existing:
            print(f"  skip (exists): {it['title']}")
            continue
        cmd = ["issue", "create", "--title", it["title"], "--body", it["body"].strip(), "--milestone", it["milestone"]]
        for lab in [*it.get("labels", []), f"owner:{it['owner']}"]:
            cmd += ["--label", lab]
        if it["owner"] in assignees:
            cmd += ["--assignee", assignees[it["owner"]]]
        gh(*cmd, dry=dry)
        created += 1
        print(f"  created: {it['title']}")
    print(f"Done. {created} issue(s) created.")


if __name__ == "__main__":
    main()
