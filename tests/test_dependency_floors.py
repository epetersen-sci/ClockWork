"""ci/constraints-minimum.txt pins exactly the floors pyproject.toml declares.

CI installs that file to prove the floors are real. If the two drift apart, CI
tests some other set of versions and a false floor ships unnoticed.
"""

import re
import tomllib

from packaging.requirements import Requirement
from packaging.version import Version

from conftest import REPO_ROOT


def _declared_floors():
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    floors = {}
    for spec in project["project"]["dependencies"]:
        req = Requirement(spec)
        lows = [s.version for s in req.specifier if s.operator in (">=", "==")]
        assert lows, f"{req.name} has no floor; every runtime dependency needs one"
        floors[req.name.lower()] = Version(lows[0])
    return floors


def _pinned():
    pins = {}
    for line in (REPO_ROOT / "ci" / "constraints-minimum.txt").read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            name, version = re.split(r"==", line)
            pins[name.strip().lower()] = Version(version.strip())
    return pins


def test_every_dependency_is_pinned_at_its_floor():
    floors, pins = _declared_floors(), _pinned()
    assert set(pins) == set(floors), (
        f"missing from constraints: {sorted(set(floors) - set(pins))}; "
        f"not a dependency: {sorted(set(pins) - set(floors))}"
    )
    for name, floor in floors.items():
        # A post-release is the floor itself (netCDF4 1.7.1 only ever shipped
        # as 1.7.1.post1/.post2), so compare the release part.
        assert pins[name].release[: len(floor.release)] == floor.release, (
            f"{name}: constraints pin {pins[name]}, pyproject's floor is {floor}"
        )


def test_the_scikit_posthocs_floor_keeps_games_howell_on_every_core():
    """The app splits Games-Howell over worker processes only on the
    scikit-posthocs release it copies (core/games_howell_split.py). A floor below
    that lets an install keep an older release, where a large comparison runs on
    one core: 0.2.0 shipped with a 0.17.1 floor, and an env that already had
    0.17.1 kept it and its statistics looked hung."""
    from clockwork.core import games_howell_split

    floor = _declared_floors()["scikit-posthocs"]
    copied = Version(games_howell_split.COPIED_FROM)
    assert floor.release[:2] == copied.release[:2], (
        f"scikit-posthocs floor {floor} is not the {games_howell_split.COPIED_FROM} "
        "series games_howell_split copies: raise both together"
    )
