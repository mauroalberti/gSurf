"""
The contacts a polygon map draws, and the plane each stretch of them holds.

A geological map stores the units, not the contacts: the contact is whatever
two polygons of different units share. But it is the contact that is a surface,
and a mapped contact hung on the DEM is a trace like any other -- the same V
across a valley, the same lever arm or lack of one. So `traces` and its gate
are what read it, unchanged. What this module adds is the part before them:
finding the contacts, and finding only the ones that are surfaces.

**Shared boundary, and only shared boundary.** A polygon's outline is not one
contact. Its stretch against unit B and its stretch against unit C are two
different surfaces, and a window straddling the corner would fit a plane through
both. So a contact is the boundary two polygons of two different units have in
common, grouped by the pair of units. Nothing else qualifies, and that takes
care of the edges that are not geology at all for free: the edge of the sheet
and the edge of the clip are boundary nobody shares.

**A unit that is not a body has no contacts.** The outline of a landslide, a
scree apron or an alluvial plain follows the topography by construction and
cuts across whatever it lies on, so its boundary hung on the DEM can hold a
plane as well as any -- and that plane would be the hillside, read back. Those
units are named by whoever runs this and left out whole, before anything is
paired: their polygons are dropped, so they share boundary with nothing. What
is under them is unmapped, and the contact there is not invented either.

**Computed once per map, and not per section.** The plane a contact holds does
not depend on where a section crosses it. So the whole network is read once,
and a section asks it what holds at a point (`ContactNetwork.at`), which is a
lookup and costs nothing while the trace is dragged.

**The verdict is the gate's.** Each contact is swept over the window lengths of
`traces.DEFAULT_SWEEP`, and at each point the shortest window that holds there
answers (see `ContactReading` for why not one length per trace). The gate is built once off all the
contacts together -- a floor measured per contact would make the verdicts along
a sheet incomparable.

**And its lever floor is 40 m, not the pen's 15.** The pen's floor answers
whether a turn is real; it does not answer whether the plane through it is
right, and on contacts the second is what is being drawn. Measured on the
Lauria sheet against its own 502 bedding readings, stratigraphic contacts only,
windows within 400 m of a reading: the median angle between the window's plane
and the bedding falls steadily with the lever -- 53 deg under 5 m, 45 at 10-15,
40 at 15-40, 31 at 40-80 -- while s2/s3, the gate's second stage, predicts
nothing at all (37-41 deg across every bin). Two neighbouring readings disagree
by 21-24 deg, and a reading picked at random by 47. So the lever is the
statistic, and 40 m is where it starts to be worth a line on a section. The
floor is the larger of this and whatever the layer's own roughness asks for.

**North is grid north.** The plane comes out of metres east and metres north,
and nothing here takes the convergence off. A section measures its azimuth on
the same grid, so for an apparent dip the two agree; anything that writes these
planes out beside compass readings has to convert first, as `fits` does.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import perf_counter

import numpy as np

# How far apart two outlines may run and still be one shared boundary, in
# metres. A map built topologically shares its vertices exactly and needs none;
# one digitised polygon by polygon has slivers, and on a 1:50.000 sheet a metre
# is a fiftieth of a millimetre -- under any pen, over any rounding.
SNAP = 1.0

# The shortest contact worth reading, in metres. Under the shortest window swept
# nothing can be read anyway; this only keeps the slivers a snap leaves at the
# corners -- a few metres where three polygons meet -- out of the counts.
MIN_CONTACT = 50.0

# Where along a contact a point lands, in metres off it: how near a section's
# crossing must be to a contact for the contact to be the one it crossed.
NEAR = 5.0

# The lever floor a contact's window must clear to carry a plane, in metres of
# RMS departure from straight. See the module's docstring for where it comes from.
MIN_LEVER = 40.0


# -- which units were left out, kept from one run to the next ---------------

# Under the sections tool's own settings: the exclusions are asked for there.
EXCLUDED_KEY = "contacts_excluded"


def kept_exclusions(path, layer, category_field, settings):
    """
    The units left out of this layer last time, as `(excluded, seen)`, or None.

    `seen` is every unit the layer had when the choice was made, and it is what
    lets a choice survive the layer being edited: a unit in `seen` was looked
    at and ticked or not, so the choice stands; a unit that is not in it has
    never been looked at, and gets the guess at its name like any unit of a
    layer read for the first time. Keeping only the ticked ones would have no
    way to tell "kept in" from "not there yet".

    The layer is known as `palettes` knows it -- file, layer, category field --
    for the same reason: the units are values of one column, and under another
    column the list is about values that are not there.
    """

    from .palettes import layer_key

    if settings is None or not category_field:
        return None

    try:
        kept = json.loads(settings.value(EXCLUDED_KEY, "") or "{}")
    except (TypeError, ValueError):
        return None

    entry = kept.get(layer_key(path, layer, category_field)) if isinstance(kept, dict) else None

    if not isinstance(entry, dict):
        return None

    excluded, seen = entry.get("excluded"), entry.get("seen")

    if not isinstance(excluded, list) or not isinstance(seen, list):
        return None

    return {str(v) for v in excluded}, {str(v) for v in seen}


def keep_exclusions(path, layer, category_field, excluded, seen, settings):
    """Keeps which units of this layer were left out, and which were looked at."""

    from .palettes import layer_key

    if settings is None or not category_field:
        return

    try:
        kept = json.loads(settings.value(EXCLUDED_KEY, "") or "{}")
    except (TypeError, ValueError):
        kept = {}

    if not isinstance(kept, dict):
        kept = {}

    kept[layer_key(path, layer, category_field)] = dict(
        excluded=sorted(str(v) for v in excluded),
        seen=sorted(str(v) for v in seen),
    )

    settings.setValue(EXCLUDED_KEY, json.dumps(kept))


@dataclass
class Contact:
    """One continuous stretch of boundary between two units."""

    units: tuple                # the two unit names, sorted
    path: object                # shapely LineString, in the map's CRS
    reading: object = None      # `ContactReading`, once read
    kinds: dict = field(default_factory=dict)   # metres per line type, if labelled

    @property
    def length(self):
        return float(self.path.length)

    @property
    def kind(self):
        """The line type covering most of this contact, or None if unlabelled."""

        if not self.kinds:
            return None

        return max(self.kinds, key=self.kinds.get)


# The verdicts as codes, best first, so that "better" is "larger".
NONE, LINE, LOOSE, HELD = 0, 1, 2, 3
VERDICTS = {LINE: "line", LOOSE: "loose", HELD: "held"}


@dataclass
class ContactReading:
    """
    What the topography said along one contact, at every window length at once.

    **The shortest window that holds, point by point.** `fits.fits_along` picks
    one length per trace -- where the held share peaks, or a fallback -- and
    that was calibrated on the pen's 15 m floor. At the 40 m a contact plane
    needs, the held share climbs with the length and peaks at the longest one
    swept, which `holding_length` rightly refuses as no peak; the fallback of
    250 m then holds nowhere, and contacts that hold at 600 m come back empty.

    So the lengths are not chosen between. At each point the shortest window
    that holds there is the answer -- the most local plane the evidence
    supports -- and where none holds, the shortest that is loose, and where
    none is, the point is a line. The verdicts are laid on a grid every `step`
    along the contact, so that the metres and the runs are read off one array
    and `at` cannot disagree with them.
    """

    swept: dict                 # {length: TraceSpans}
    outcome: str                # "read", or one of the `fits` refusals
    step: float = 25.0
    grid: object = None         # (K,) sample positions along the contact
    codes: object = None        # (K,) NONE / LINE / LOOSE / HELD
    lengths: object = None      # (K,) the window each verdict was read at, NaN where none

    def __post_init__(self):
        if self.grid is None:
            self.grid, self.codes, self.lengths = _combine(self.swept, self.step)

    def metres(self):
        """Metres per verdict, and `walked`: the metres that carry one."""

        return dict(
            held=float((self.codes == HELD).sum() * self.step),
            loose=float((self.codes == LOOSE).sum() * self.step),
            line=float((self.codes == LINE).sum() * self.step),
            walked=float((self.codes != NONE).sum() * self.step),
        )

    def runs(self):
        """Consecutive samples of one verdict at one length, as `(code, length, s0, s1)`."""

        out = []

        for index, code in enumerate(self.codes):
            length = self.lengths[index]
            centre = float(self.grid[index])

            if (
                out and out[-1][0] == code
                and (out[-1][1] == length or (np.isnan(out[-1][1]) and np.isnan(length)))
                and abs(out[-1][3] - (centre - self.step / 2.0)) < 1e-6
            ):
                out[-1][3] = centre + self.step / 2.0
            else:
                out.append([int(code), length, centre - self.step / 2.0,
                            centre + self.step / 2.0])

        return [tuple(run) for run in out]

    def at(self, s):
        """`(code, length, (s0, s1), window)` at `s`, or None where nothing covers it."""

        if self.grid is None or len(self.grid) == 0:
            return None

        index = int(np.clip(np.searchsorted(self.grid, s) - 0, 0, len(self.grid) - 1))

        if index > 0 and abs(self.grid[index - 1] - s) < abs(self.grid[index] - s):
            index -= 1

        if abs(self.grid[index] - s) > self.step or self.codes[index] == NONE:
            return None

        code, length = int(self.codes[index]), float(self.lengths[index])
        window = self.swept[length].at(s)

        if window is None:
            return None

        # The run: the samples either side with the same verdict and length.
        same = (self.codes == code) & (self.lengths == length)
        lo = index
        while lo > 0 and same[lo - 1]:
            lo -= 1
        hi = index
        while hi + 1 < len(same) and same[hi + 1]:
            hi += 1

        run = (float(self.grid[lo] - self.step / 2.0), float(self.grid[hi] + self.step / 2.0))

        return code, length, run, window


def _combine(swept, step):
    """
    The best verdict at each point over all lengths, the shortest length winning.

    The covering window at a point is the nearest centre within half a window,
    which is `TraceSpans._index_at`'s rule, so that the window `at` hands back
    is the one whose verdict was counted here.
    """

    usable = {length: spans for length, spans in swept.items() if len(spans)}

    if not usable:
        return np.zeros(0), np.zeros(0, dtype=int), np.zeros(0)

    total = max(spans.trace_length for spans in usable.values())
    grid = np.arange(step / 2.0, max(total, step / 2.0), step)
    codes = np.full(len(grid), NONE, dtype=int)
    lengths = np.full(len(grid), np.nan)

    for wanted in (HELD, LOOSE, LINE):
        for length in sorted(usable):
            spans = usable[length]
            centres = spans.progressive
            verdict = np.where(spans.held, HELD, np.where(spans.determined, LOOSE, LINE))

            right = np.clip(np.searchsorted(centres, grid), 0, len(centres) - 1)
            left = np.clip(right - 1, 0, len(centres) - 1)
            nearest = np.where(
                np.abs(centres[left] - grid) <= np.abs(centres[right] - grid), left, right
            )

            covers = np.abs(centres[nearest] - grid) <= length / 2.0
            hit = (codes == NONE) & covers & (verdict[nearest] == wanted)

            codes[hit] = wanted
            lengths[hit] = length

    return grid, codes, lengths


@dataclass
class ContactAttitude:
    """What a contact holds at one point: the answer a section asks for."""

    contact: Contact
    s: float                    # metres along the contact
    verdict: str                # "held", "loose" or "line"
    dip_direction: float        # grid azimuth
    dip: float
    wobble: float               # degrees the plane may tilt and stay in the scatter
    run: tuple                  # (s0, s1) the verdict holds over
    window: float = 0.0         # the window length it was read at
    lever: float = 0.0          # metres the window stands off straight: what the gate judged
    kind: str = None            # the line type mapped at this point, if lines were given


def unit_polygons(frame, column, exclude=()):
    """
    The single polygons of a layer, as `[(unit, polygon)]`, without the excluded.

    Multipolygons are taken apart, so that the pairing below is between pieces
    and a contact is never read across a gap between two islands of one unit.
    Features with no geometry or no unit are left out: neither can share a
    boundary with anything meaningfully.
    """

    excluded = set(exclude)
    out = []

    for unit, geometry in zip(frame[column], frame.geometry):
        if geometry is None or geometry.is_empty or unit is None:
            continue

        name = str(unit)

        if name in excluded:
            continue

        parts = getattr(geometry, "geoms", [geometry])

        for part in parts:
            if part.geom_type == "Polygon" and not part.is_empty:
                out.append((name, part))

    return out


def shared_boundaries(polygons, snap=SNAP, min_length=MIN_CONTACT):
    """
    Every contact between two different units, as a list of `Contact`.

    The boundary of one polygon is cut to within `snap` of the other, which
    finds a shared edge whether or not the two were digitised on the same
    vertices; then all the pieces between one pair of units are merged into
    continuous lines, so that a contact running across several polygons of the
    same two units comes out as one trace and is read as one.
    """

    import shapely
    from shapely.ops import linemerge

    if not polygons:
        return []

    units = [unit for unit, _ in polygons]
    shapes = np.array([shape for _, shape in polygons], dtype=object)

    tree = shapely.STRtree(shapes)
    left, right = tree.query(shapes, predicate="dwithin", distance=snap)

    keep = left < right
    left, right = left[keep], right[keep]

    pieces = defaultdict(list)

    for i, j in zip(left, right):
        if units[i] == units[j]:
            continue

        common = shapely.intersection(
            shapes[i].boundary, shapely.buffer(shapes[j], snap)
        )

        for line in _lines_in(common):
            pieces[tuple(sorted((units[i], units[j])))].append(line)

    out = []

    for pair, lines in pieces.items():
        merged = linemerge(lines) if len(lines) > 1 else lines[0]

        for line in _lines_in(merged):
            if line.length >= min_length:
                out.append(Contact(units=pair, path=line))

    return out


def _lines_in(geometry):
    """The LineStrings inside whatever an intersection returned."""

    if geometry is None or geometry.is_empty:
        return []

    if geometry.geom_type == "LineString":
        return [geometry]

    if geometry.geom_type in ("MultiLineString", "GeometryCollection"):
        out = []
        for part in geometry.geoms:
            out.extend(_lines_in(part))
        return out

    return []


def label_contacts(contacts, lines_frame, column, snap=SNAP * 3):
    """
    Each contact's metres per line type, off a layer that types the lines.

    A CARG sheet stores its lines beside its polygons and says of each whether
    it is a stratigraphic contact, an unconformity, a normal fault or a thrust.
    The polygon boundary does not, and which of these a plane belongs to is the
    first thing anyone reading it will ask. Labelled by overlap, so a contact
    that is half fault and half stratigraphic says so rather than taking one.
    """

    import shapely

    shapes = np.array(list(lines_frame.geometry), dtype=object)
    kinds = [str(value) for value in lines_frame[column]]
    tree = shapely.STRtree(shapes)

    for contact in contacts:
        zone = shapely.buffer(contact.path, snap)
        tally = defaultdict(float)

        for index in tree.query(zone, predicate="intersects"):
            got = shapely.intersection(shapes[index], zone).length
            if got > 0.0:
                tally[kinds[index]] += float(got)

        contact.kinds = dict(tally)


def read_contact(contact, dem, gate, lengths=None, step=25.0, sampled=10.0):
    """
    The contact hung on the DEM and swept, as a `ContactReading`.

    Every length of the sweep is kept; which one answers is decided point by
    point, in `ContactReading`.
    """

    from . import fits
    from .traces import DEFAULT_SWEEP, trace_points, window_sweep

    parts = trace_points([contact.path], dem, step=sampled)

    if not parts:
        return ContactReading(swept={}, outcome=fits.UNREACHED, step=step)

    swept = window_sweep(parts, lengths or DEFAULT_SWEEP, step=step, gate=gate)

    if not any(len(spans) for spans in swept.values()):
        return ContactReading(swept={}, outcome=fits.TOO_SHORT, step=step)

    return ContactReading(swept=swept, outcome="read", step=step)


class ContactNetwork:
    """
    Every contact of a polygon layer, read: built once, asked many times.

    `build` does the work and can take tens of seconds on a sheet; `at` is the
    question a section asks at each crossing and is a spatial lookup.
    """

    def __init__(self, contacts, gate, sigma=None, seconds=0.0, excluded=(),
                 lines=None, line_column=None):
        import shapely

        self.contacts = contacts
        self.gate = gate
        self.sigma = sigma
        self.seconds = seconds
        self.excluded = tuple(excluded)

        self._paths = np.array([c.path for c in contacts], dtype=object)
        self._tree = shapely.STRtree(self._paths) if contacts else None

        # The typed lines, kept for `kind_at`: what is mapped *at a point* of
        # a contact, which a contact's own `kind` -- its majority -- is not.
        self._lines = self._kinds = self._line_tree = None

        if lines is not None and line_column is not None and len(lines):
            kept = [
                (geometry, str(kind))
                for geometry, kind in zip(lines.geometry, lines[line_column])
                if geometry is not None and not geometry.is_empty
            ]

            if kept:
                self._lines = np.array([g for g, _ in kept], dtype=object)
                self._kinds = [k for _, k in kept]
                self._line_tree = shapely.STRtree(self._lines)

    @classmethod
    def build(cls, frame, column, dem, exclude=(), lines=None, line_column=None,
              scale=50000, snap=SNAP, min_lever=MIN_LEVER, progress=None, **sweep):
        """
        Find the contacts of `frame`, label them if `lines` is given, read each.

        `progress(done, total)` may return False to stop; what was read by then
        is kept, and the rest comes back unread.
        """

        from .fits import gate_for
        from .traces import TraceGate

        started = perf_counter()

        contacts = shared_boundaries(unit_polygons(frame, column, exclude), snap=snap)

        if lines is not None and line_column is not None:
            label_contacts(contacts, lines, line_column)

        gate, sigma = gate_for([np.asarray(c.path.coords) for c in contacts])

        # `gate_for` keeps the class default where the roughness has no scale;
        # the sheet's own scale is the better statement of the same floor.
        if sigma is None and scale:
            gate = TraceGate.for_scale(scale)

        # Then raised to what a plane worth drawing needs, never lowered: a
        # layer drawn with a shakier pen than 40 m / 3 keeps its own floor.
        if min_lever and gate.min_lever < min_lever:
            gate = replace(gate, min_lever=float(min_lever))

        for index, contact in enumerate(contacts):
            if progress is not None and progress(index, len(contacts)) is False:
                break

            contact.reading = read_contact(contact, dem, gate, **sweep)

        return cls(
            contacts, gate, sigma=sigma, seconds=perf_counter() - started,
            excluded=exclude, lines=lines, line_column=line_column,
        )

    def at(self, x, y, near=NEAR):
        """
        What the nearest contact holds at a point, or None.

        None where no contact passes within `near`, where the contact was not
        read, or where no window covers that point of it -- the ends of a
        contact, half a window in, are never classified.
        """

        import shapely

        if self._tree is None:
            return None

        point = shapely.Point(x, y)
        index = self._tree.query_nearest(point, max_distance=near)

        if len(index) == 0:
            return None

        contact = self.contacts[int(index[0])]

        return self._answer(contact, float(contact.path.project(point)), point)

    def crossings(self, start, end):
        """
        Where the segment `start`-`end` crosses a contact, as `[(s, x, y, answer)]`.

        `s` is metres from `start`, which is how a profile measures along
        itself, and `answer` is the `ContactAttitude` there or None where the
        contact holds nothing at that point. Every crossing comes back, the
        unanswered ones too: how many contacts a section crossed and how many
        of them said something is the number to report beside the drawing.

        Ordered by `s`. A contact touched along a stretch rather than crossed
        -- a profile running down a boundary -- is not a crossing and is left
        out.
        """

        import shapely

        if self._tree is None:
            return []

        line = shapely.LineString([tuple(start[:2]), tuple(end[:2])])
        out = []

        for index in self._tree.query(line, predicate="intersects"):
            contact = self.contacts[int(index)]
            met = shapely.intersection(line, contact.path)

            points = (
                [met] if met.geom_type == "Point"
                else [g for g in getattr(met, "geoms", []) if g.geom_type == "Point"]
            )

            for point in points:
                out.append((
                    float(line.project(point)),
                    float(point.x),
                    float(point.y),
                    self._answer(contact, float(contact.path.project(point)), point),
                ))

        out.sort(key=lambda item: item[0])

        return out

    def kind_at(self, x, y, near=SNAP * 3):
        """
        The line type mapped within `near` of a point, the nearest, or None.

        Asked at the crossing and not of the contact, because a contact is the
        boundary between two units wherever it runs and is mapped as several
        things along that: on the Lauria sheet a boundary between two units is
        a stratigraphic contact for a kilometre and a normal fault for the next.
        The plane a section is shown at the crossing belongs to what is mapped
        there.
        """

        import shapely

        if self._line_tree is None:
            return None

        index = self._line_tree.query_nearest(shapely.Point(x, y), max_distance=near)

        return self._kinds[int(index[0])] if len(index) else None

    def _answer(self, contact, s, point=None):
        """What `contact` holds `s` metres along itself, or None."""

        reading = contact.reading

        if reading is None:
            return None

        got = reading.at(s)

        if got is None:
            return None

        code, length, run, window = got

        if not np.isfinite(window.dip):
            return None

        return ContactAttitude(
            contact=contact,
            s=s,
            verdict=VERDICTS[code],
            dip_direction=window.dip_direction,
            dip=window.dip,
            wobble=window.wobble,
            run=run,
            window=length,
            lever=window.spread,
            kind=self.kind_at(point.x, point.y) if point is not None else None,
        )

    def describe(self):
        """The network in one line: what was read, and what held."""

        totals = self.metres().get("all")

        if not totals:
            return "no contacts between the units kept"

        walked = totals["walked"] or 1.0

        return (
            f"{totals['count']} contacts, {totals['total'] / 1000.0:.0f} km; "
            f"of the {totals['walked'] / 1000.0:.0f} km read, "
            f"{totals['held'] / 1000.0:.1f} km held "
            f"({100.0 * totals['held'] / walked:.0f}%), "
            f"{totals['loose'] / 1000.0:.1f} km loose; "
            f"lever floor {self.gate.min_lever:.0f} m; "
            f"{self.seconds:.0f} s"
        )

    def metres(self, by=None):
        """
        Metres per verdict, overall or grouped by `by(contact)`.

        `walked` is what carried a verdict and `total` is the contact length:
        quoting a share of one as a share of the other is the easy flattery.
        """

        groups = defaultdict(lambda: dict(held=0.0, loose=0.0, line=0.0,
                                          walked=0.0, total=0.0, count=0))

        for contact in self.contacts:
            key = by(contact) if by is not None else "all"
            group = groups[key]
            group["total"] += contact.length
            group["count"] += 1

            if contact.reading is None:
                continue

            for verdict, metres in contact.reading.metres().items():
                group[verdict] += metres

        return dict(groups)

    def held_planes(self):
        """
        One plane per held run, as dicts: the network as a table.

        A run is consecutive held samples read at one window length, averaged
        over that length's windows as `fits.fits_along` does -- so a stretch
        held over twelve windows is one plane and not twelve correlated ones.
        """

        out = []

        for number, contact in enumerate(self.contacts):
            reading = contact.reading

            if reading is None:
                continue

            for code, length, s0, s1 in reading.runs():
                if code != HELD:
                    continue

                spans = reading.swept[length]
                attitude = spans.mean_attitude(s0, s1)

                if attitude is None:
                    continue

                inside = (spans.progressive >= s0) & (spans.progressive <= s1)
                mid = contact.path.interpolate((s0 + s1) / 2.0)

                out.append(dict(
                    contact=number,
                    units=" | ".join(contact.units),
                    kind=contact.kind,
                    x=float(mid.x),
                    y=float(mid.y),
                    s0=float(s0),
                    s1=float(s1),
                    dip_direction=attitude[0],
                    dip=attitude[1],
                    window=float(length),
                    windows=int(inside.sum()),
                ))

        return out


# -- a reading kept on disk ------------------------------------------------

# Bumped whenever what a reading means changes -- the gate, the sweep, the way
# the lengths are combined -- so that a file written under the old rules is
# read again rather than believed. The inputs are in the key; the rules are this.
FORMAT_VERSION = 1

# The columns of one `TraceSpans` that are arrays over its window positions,
# with the dtype each is written as. Everything a span is, apart from the gate
# (one per network) and three scalars, which go in the header.
SPAN_ARRAYS = (
    ("progressive", float), ("part", int), ("counts", int),
    ("dip_directions", float), ("dips", float), ("centroids", float),
    ("singular_values", float), ("rms", float), ("determined", bool), ("held", bool),
)


def save_network(network, path, key):
    """
    Writes a read network to `path`, stamped with the `key` of what it was read from.

    **Arrays and JSON, never a pickle.** A pickle read back is code run, and a
    cache directory is a place other things write to; an `.npz` loaded with
    `allow_pickle=False` can only ever be numbers. So the geometry goes as
    coordinates with offsets, every `TraceSpans` of every contact is laid end
    to end in one array per column, and what is not an array -- the units, the
    line types, the gate, the key -- is one JSON header.

    The typed lines are not written: they are a layer the session has open,
    and `load_network` is handed them again rather than keeping a copy that
    could disagree with the file they came from.

    Written to a temporary name and moved into place, so that a run killed
    half-way leaves the old file or none, never a truncated one that a later
    run would find, fail to read, and have to explain.
    """

    import dataclasses
    import os

    coords, path_offsets = [], [0]
    grids, codes, lengths, grid_offsets = [], [], [], [0]
    columns = {name: [] for name, _ in SPAN_ARRAYS}
    span_offsets = [0]
    contacts, spans = [], []

    for number, contact in enumerate(network.contacts):
        xy = np.asarray(contact.path.coords, dtype=float)[:, :2]
        coords.append(xy)
        path_offsets.append(path_offsets[-1] + len(xy))

        reading = contact.reading
        contacts.append(dict(
            units=list(contact.units),
            kinds=contact.kinds,
            outcome=None if reading is None else reading.outcome,
            step=None if reading is None else reading.step,
        ))

        if reading is None:
            grid_offsets.append(grid_offsets[-1])
            continue

        grids.append(np.asarray(reading.grid, dtype=float))
        codes.append(np.asarray(reading.codes, dtype=int))
        lengths.append(np.asarray(reading.lengths, dtype=float))
        grid_offsets.append(grid_offsets[-1] + len(reading.grid))

        for length, span in sorted(reading.swept.items()):
            for name, _ in SPAN_ARRAYS:
                columns[name].append(np.asarray(getattr(span, name)))

            span_offsets.append(span_offsets[-1] + len(span))
            spans.append(dict(
                contact=number, length=float(length), step=float(span.step),
                trace_length=float(span.trace_length), refusals=span.refusals,
            ))

    def joined(parts, dtype, shape=()):
        parts = [part for part in parts if len(part)]
        if not parts:
            return np.zeros((0,) + shape, dtype=dtype)
        return np.concatenate(parts).astype(dtype)

    header = dict(
        version=FORMAT_VERSION,
        key=key,
        gate=dataclasses.asdict(network.gate),
        sigma=network.sigma,
        seconds=network.seconds,
        excluded=list(network.excluded),
        contacts=contacts,
        spans=spans,
    )

    arrays = dict(
        header=np.array(json.dumps(header)),
        coords=joined(coords, float, (2,)),
        path_offsets=np.asarray(path_offsets, dtype=np.int64),
        grids=joined(grids, float),
        codes=joined(codes, int),
        lengths=joined(lengths, float),
        grid_offsets=np.asarray(grid_offsets, dtype=np.int64),
        span_offsets=np.asarray(span_offsets, dtype=np.int64),
    )

    for name, dtype in SPAN_ARRAYS:
        shape = (3,) if name in ("centroids", "singular_values") else ()
        arrays[f"span_{name}"] = joined(columns[name], dtype, shape)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")

    with open(partial, "wb") as out:
        np.savez_compressed(out, **arrays)

    os.replace(partial, path)


def load_network(path, key, lines=None, line_column=None):
    """
    The network kept at `path`, or None unless it was read from exactly `key`.

    None and not an error for every way of not matching -- no file, another
    format version, other inputs, a file that does not parse -- because each of
    them means the same thing to the caller: read the contacts again.
    """

    import shapely

    from .traces import TraceGate, TraceSpans

    path = Path(path)

    if not path.is_file():
        return None

    try:
        with np.load(path, allow_pickle=False) as data:
            header = json.loads(str(data["header"]))

            if header.get("version") != FORMAT_VERSION or header.get("key") != key:
                return None

            arrays = {name: data[name] for name in data.files if name != "header"}
    except (OSError, ValueError, KeyError, TypeError):
        return None

    gate = TraceGate(**header["gate"])
    coords, path_offsets = arrays["coords"], arrays["path_offsets"]
    grid_offsets, span_offsets = arrays["grid_offsets"], arrays["span_offsets"]

    swept = [dict() for _ in header["contacts"]]

    for index, span in enumerate(header["spans"]):
        lo, hi = int(span_offsets[index]), int(span_offsets[index + 1])
        columns = {name: arrays[f"span_{name}"][lo:hi].copy() for name, _ in SPAN_ARRAYS}

        swept[span["contact"]][span["length"]] = TraceSpans(
            **columns,
            length=span["length"],
            step=span["step"],
            trace_length=span["trace_length"],
            gate=gate,
            refusals=span["refusals"],
        )

    contacts = []

    for number, entry in enumerate(header["contacts"]):
        lo, hi = int(path_offsets[number]), int(path_offsets[number + 1])
        contact = Contact(
            units=tuple(entry["units"]),
            path=shapely.LineString(coords[lo:hi]),
            kinds=entry["kinds"],
        )

        if entry["outcome"] is not None:
            g0, g1 = int(grid_offsets[number]), int(grid_offsets[number + 1])
            contact.reading = ContactReading(
                swept=swept[number],
                outcome=entry["outcome"],
                step=entry["step"],
                grid=arrays["grids"][g0:g1].copy(),
                codes=arrays["codes"][g0:g1].copy(),
                lengths=arrays["lengths"][g0:g1].copy(),
            )

        contacts.append(contact)

    return ContactNetwork(
        contacts, gate, sigma=header["sigma"], seconds=header["seconds"],
        excluded=header["excluded"], lines=lines, line_column=line_column,
    )
