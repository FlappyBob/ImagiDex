"""Clip selections for evaluating part of a library: all | n:K | clip:<stem> | file:<path>."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path


def _select(train: list[tuple[str, str]], held: list[tuple[str, str]], spec: str | None) -> tuple[list[str], list[str]]:
    """(train stems, held-out stems) kept by ``spec``; entries are (stem, object) in dataset order.

    None / "all": everything. "n:K": the first K training clips by stem plus the held-out clips of their objects.
    "clip:<stem>": that clip alone, as training clip. "file:<path>": the stems listed one per line, in their own split.
    """
    if spec in (None, "", "all"):
        return [s for s, _ in train], [s for s, _ in held]
    kind, _, arg = spec.partition(":")
    known = {s for s, _ in train} | {s for s, _ in held}
    if kind == "n":
        k = int(arg)
        if k <= 0:
            raise ValueError(f"clips {spec}: K must be positive")
        keep = set(sorted(s for s, _ in train)[:k])
        objs = {o for s, o in train if s in keep}
        out = [s for s, _ in train if s in keep], [s for s, o in held if o in objs]
    elif kind == "clip":
        if arg not in known:
            raise ValueError(f"clips {spec}: unknown clip {arg}")
        out = [arg], []
    elif kind == "file":
        lines = [ln.split("#")[0].strip() for ln in Path(arg).read_text().splitlines()]
        want = [ln for ln in lines if ln]
        unknown = [s for s in want if s not in known]
        if unknown:
            raise ValueError(f"clips {spec}: unknown clips {unknown[:5]}{' ...' if len(unknown) > 5 else ''}")
        w = set(want)
        out = [s for s, _ in train if s in w], [s for s, _ in held if s in w]
    else:
        raise ValueError(f"clips {spec}: expected all, n:K, clip:<stem> or file:<path>")
    if not out[0] and not out[1]:
        raise ValueError(f"clips {spec}: no clip selected")
    return out


def select_clips(d, spec: str | None):
    """The Dataset restricted to the clips ``spec`` selects (see _select); object_dirs keeps the used objects in order."""
    if spec in (None, "", "all"):
        return d
    stem = lambda c: Path(c.path).stem  # noqa: E731
    by_stem = {stem(c): c for c in [*d.train, *d.held_out]}
    tr, ho = _select([(stem(c), c.object) for c in d.train], [(stem(c), c.object) for c in d.held_out], spec)
    train, held = [by_stem[s] for s in tr], [by_stem[s] for s in ho]
    used = {c.object for c in [*train, *held]}
    return replace(d, train=train, held_out=held, object_dirs={k: v for k, v in d.object_dirs.items() if k in used})

