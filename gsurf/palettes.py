"""
The colours given to categories by hand, and the categories switched off, kept
from one run to the next.

A unit recoloured from a legend is a decision about how that unit reads, and
it is taken again every time the sheet is opened unless something keeps it.
Kept here, one entry per layer, and read back over whatever else would have
coloured it: over the wheel, and over the project's renderer too. The project
being changed later does not undo a choice made in gSurf -- the colour picked
by hand is the newer word on that unit, and the one most likely to have been
picked for the section and not for the map in QGIS.

Only the categories actually recoloured are stored. The rest keep coming from
the project or the wheel, so a renderer edited in QGIS still gets through for
every unit nobody touched here.

The categories switched off are kept the same way, and with the same
precedence: what was switched off here last time replaces what the project
says is off. Unlike the colours they are kept whole, as the set that was off,
because switching one unit back on is as much a decision as switching it off.

A layer is known by its file, its layer inside the file and the field it is
categorised by: the colours are one per value of one column, and under another
column they would be a palette for values that are not there.
"""

from __future__ import annotations

import json
from pathlib import Path

SETTINGS_NAME = "palettes"
KEY = "custom_colors"


def store():
    """
    Where the colours are kept, or None where nothing should be written.

    Off-screen is the checks' mode, and a palette written there would turn up
    in the next real run; `windows.settings_for` makes the same call for the
    windows' geometry.
    """

    from .windows import settings_for

    return settings_for(SETTINGS_NAME)


def layer_key(path, layer, category_field):
    try:
        path = Path(path).resolve()
    except OSError:
        path = Path(path)

    return json.dumps([str(path), layer or "", category_field or ""])


def _read(settings):
    if settings is None:
        return {}

    raw = settings.value(KEY, "")

    try:
        kept = json.loads(raw) if raw else {}
    except (TypeError, ValueError):
        return {}

    return kept if isinstance(kept, dict) else {}


def _entry(kept, key):
    """
    One layer's entry, as `{"colors": {...}, "hidden": [...]}`.

    The first version kept the colours alone, as the entry itself; an entry with
    neither key is read as one of those.
    """

    entry = kept.get(key)

    if not isinstance(entry, dict):
        return {}

    if "colors" not in entry and "hidden" not in entry:
        return {"colors": entry}

    return entry


def custom_colors(path, layer, category_field, settings=None):
    """The colours picked by hand for this layer, as `{value: (r, g, b)}`."""

    if not category_field:
        return {}

    entry = _entry(_read(settings), layer_key(path, layer, category_field))
    stored = entry.get("colors")

    if not isinstance(stored, dict):
        return {}

    colours = {}

    for value, colour in stored.items():
        try:
            colours[str(value)] = tuple(float(c) for c in colour[:3])
        except (TypeError, ValueError):
            continue

    return colours


def hidden(path, layer, category_field, settings=None):
    """
    The categories left off the map last time, or None if nothing was kept.

    None and not an empty list: a layer last left with everything on has said
    so, and that has to win over a project that switches some off.
    """

    if not category_field:
        return None

    entry = _entry(_read(settings), layer_key(path, layer, category_field))
    stored = entry.get("hidden")

    if not isinstance(stored, list):
        return None

    return [str(value) for value in stored]


def _update(source, settings, change):
    if settings is None or not source.category_field:
        return

    kept = _read(settings)
    key = layer_key(source.path, source.layer, source.category_field)

    entry = dict(_entry(kept, key))
    change(entry)

    if entry.get("colors") or "hidden" in entry:
        kept[key] = entry
    else:
        kept.pop(key, None)

    settings.setValue(KEY, json.dumps(kept))


def remember(source, value, colour, settings=None):
    """Keeps one category's colour for the layer `source` reads."""

    def change(entry):
        colours = dict(entry.get("colors") or {})
        colours[str(value)] = [float(c) for c in colour[:3]]
        entry["colors"] = colours

    _update(source, settings, change)


def forget(source, value, settings=None):
    """Lets one category's colour come from the project or the wheel again."""

    def change(entry):
        colours = dict(entry.get("colors") or {})
        colours.pop(str(value), None)
        entry["colors"] = colours

    _update(source, settings, change)


def remember_hidden(source, settings=None):
    """Keeps which of the layer's categories are off, the whole set of them."""

    if not source.colors:
        return

    def change(entry):
        entry["hidden"] = sorted(str(value) for value in source.hidden if value is not None)

    _update(source, settings, change)
