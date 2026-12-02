"""Fail if a file that .gitignore keeps private is tracked, or was ever committed
on this branch.

Internal notes (ARCHITECTURE.md, BACKLOG.md, CHANGELOG.md, docs/ pages,
research notes) are kept out of this public repository by .gitignore. Ignoring a
file does not stop ``git add -f``, or a file tracked before the rule existed, so
CI checks two things:

1. No tracked file matches an ignore rule.
2. For a pull request, no commit on the branch added or changed such a file,
   even if a later commit removed it. Merging would publish that commit, and
   the file with it.

The rules come from .gitignore on the BASE branch as well as the branch's own,
so a pull request cannot pass by deleting the rule it breaks.

Run locally, before pushing, with:

    python ci/check_public_files.py --base origin/main
"""

import argparse
import os
import subprocess
import sys
import tempfile


def git(*args, stdin=None):
    out = subprocess.run(
        ["git", *args], input=stdin, capture_output=True, text=True, encoding="utf-8"
    )
    # check-ignore exits 1 when nothing matches, which is the good case.
    if out.returncode not in (0, 1):
        sys.exit(f"git {' '.join(args)} failed:\n{out.stderr}")
    return out.stdout


def lines(text):
    return [line for line in text.splitlines() if line.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--base",
        default=None,
        help="the branch a pull request merges into, e.g. origin/main. Without it, "
        "only the files tracked now are checked.",
    )
    args = ap.parse_args()

    with tempfile.NamedTemporaryFile("w", suffix=".gitignore", delete=False) as f:
        if args.base:
            f.write(git("show", f"{args.base}:.gitignore"))
        rules = f.name
    try:
        ignored = ["-c", f"core.excludesFile={rules}"]
        problems = []

        tracked = lines(git(*ignored, "ls-files", "--cached", "--ignored", "--exclude-standard"))
        problems += [f"tracked: {p}" for p in tracked]

        if args.base:
            touched = sorted(
                set(
                    lines(
                        git(
                            "log",
                            "--format=",
                            "--name-only",
                            "--diff-filter=d",
                            f"{args.base}..HEAD",
                        )
                    )
                )
            )
            # NUL-separated (-z): on Windows a text pipe turns "\n" into "\r\n", and
            # git would then look up "CHANGELOG.md\r" and find no rule for it.
            out = git(
                *ignored, "check-ignore", "--no-index", "--stdin", "-z", stdin="\0".join(touched)
            )
            hits = [p for p in out.split("\0") if p]
            problems += [f"committed on this branch: {p}" for p in hits]
    finally:
        os.unlink(rules)

    if problems:
        print("These files are kept out of the public repository by .gitignore:\n")
        print("\n".join(f"  {p}" for p in problems))
        print(
            "\nUntrack them with `git rm --cached <file>`. If an earlier commit on "
            "this branch added one, rewrite the branch (for example, squash it) so "
            "no commit contains the file. See CONTRIBUTING.md."
        )
        return 1
    print("No private files tracked or committed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
