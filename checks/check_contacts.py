"""
Does the contact network find the contact that is there, and the plane it is on?

A synthetic map built so that the answer is known: a hilly DEM, a plane cutting
it, the unit above the plane and the unit below it polygonised off the grid --
so the contact is the plane's outcrop trace by construction, staircase and all,
the way a raster-derived map draws it. On top of that, a disc of an excluded
unit lying across the contact, as a landslide would, and the edge of the map,
which is boundary no unit shares.

What is checked is what this module adds to `traces`: that only shared boundary
between two kept units becomes a contact, that the excluded unit leaves a gap
rather than contacts of its own, that the plane read off the contact is the
plane it was built on, and that a point on the contact is answered and a point
off it is not.

    python check_contacts.py
"""

import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO = Path(os.environ.get("GSURF_REPO", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(REPO))

FAILURES = []

CELL = 5.0
SIDE = 1000                     # cells: a 5 km square
X0, Y0 = 600000.0, 4420000.0    # top-left corner
DIP_DIRECTION, DIP = 135.0, 25.0
SLIDE = (X0 + 2500.0, Y0 - 2500.0, 400.0)   # the excluded disc: x, y, radius


def check(label, condition, detail=""):
    print(f"{'PASS' if condition else 'FAIL'}  {label}{'   ' + detail if detail else ''}")
    if not condition:
        FAILURES.append(label)


def separation(a, b):
    """Angle between two planes given as (dip direction, dip), in degrees."""

    def normal(az, dip):
        az, dip = math.radians(az), math.radians(dip)
        return np.array([math.sin(az) * math.sin(dip), math.cos(az) * math.sin(dip), math.cos(dip)])

    return math.degrees(math.acos(min(1.0, abs(float(normal(*a) @ normal(*b))))))


def build(folder):
    """The DEM on disk, and the map as a GeoDataFrame of units."""

    import geopandas as gpd
    import rasterio
    import shapely
    from rasterio.features import shapes
    from rasterio.transform import from_origin

    rows, cols = np.mgrid[0:SIDE, 0:SIDE].astype(float)
    x = X0 + (cols + 0.5) * CELL
    y = Y0 - (rows + 0.5) * CELL

    # Hills a few kilometres across, and valleys a few hundred metres apart cut
    # into them: it is the valleys that put the V's in the trace, and a trace
    # without them is straight at every window and rightly refused.
    terrain = (
        800.0
        + 250.0 * np.sin((x - X0) / 400.0) * np.cos((y - Y0) / 500.0)
        + 160.0 * np.sin((x - X0) / 90.0 + (y - Y0) / 160.0)
    )

    # Height of the plane: falling along the dip direction from the centre.
    az = math.radians(DIP_DIRECTION)
    along = (x - X0 - 2500.0) * math.sin(az) + (y - Y0 + 2500.0) * math.cos(az)
    plane = 800.0 - math.tan(math.radians(DIP)) * along

    transform = from_origin(X0, Y0, CELL, CELL)
    path = Path(folder) / "terrain.tif"

    with rasterio.open(
        path, "w", driver="GTiff", height=SIDE, width=SIDE, count=1,
        dtype="float32", crs="EPSG:25833", transform=transform, nodata=-9999.0,
    ) as dst:
        dst.write(terrain.astype(np.float32), 1)

    code = np.where(terrain >= plane, 1, 2).astype(np.int32)
    sx, sy, radius = SLIDE
    code[np.hypot(x - sx, y - sy) <= radius] = 3

    names = {1: "Upper", 2: "Lower", 3: "Landslide"}
    units, geoms = [], []

    for geometry, value in shapes(code, transform=transform):
        units.append(names[int(value)])
        geoms.append(shapely.geometry.shape(geometry))

    frame = gpd.GeoDataFrame({"unit": units}, geometry=geoms, crs="EPSG:25833")

    return path, frame


def typed_halves(contacts):
    """
    Each contact as two typed lines: a fault up to its middle, stratigraphic after.

    So that what is mapped at a point is not what is mapped over most of the
    contact half the time, and a label taken off the contact's majority would
    be wrong on one side or the other.
    """

    import geopandas as gpd
    from shapely.ops import substring

    kinds, geoms = [], []

    for contact in contacts:
        middle = contact.length / 2.0
        kinds += ["fault", "stratigraphic"]
        geoms += [substring(contact.path, 0.0, middle),
                  substring(contact.path, middle, contact.length)]

    return gpd.GeoDataFrame({"kind": kinds}, geometry=geoms, crs="EPSG:25833")


def expected_kind(contacts, x, y):
    """Which half of its contact a point is on, as `typed_halves` typed it."""

    import shapely

    point = shapely.Point(x, y)
    contact = min(contacts, key=lambda c: c.path.distance(point))

    return "fault" if contact.path.project(point) < contact.length / 2.0 else "stratigraphic"


def section_check(folder, dem_path, frame, held, contacts):
    """
    The same map opened in the sections tool, read, and crossed down the dip.

    A profile run along the dip direction meets the plane at its true dip, so
    the segment drawn there has to fall forward at tan(25 deg) in the panel's
    own metres -- which checks the apparent dip, the side it falls to, and that
    the exaggeration was taken off the length and not put into the slope.
    """

    from PyQt6 import QtWidgets

    from gsurf.session import Session
    from gsurf.tools import profiles as tool

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    units_path = Path(folder) / "units.gpkg"
    frame.to_file(units_path, layer="units", driver="GPKG")
    typed_halves(contacts).to_file(units_path, layer="lines", driver="GPKG")

    session = Session.open(
        dem_path=str(dem_path),
        vectors=[dict(path=str(units_path), role="polygons", layer="units",
                      category_field="unit"),
                 dict(path=str(units_path), role="lines", layer="lines",
                      category_field="kind")],
    )
    window = tool.ProfilesWindow(session, num_profiles=3, offset=200.0)

    try:
        source_ndx = next(
            ndx for ndx, src in enumerate(session.overlay.sources) if src.role == "polygons"
        )

        dialog = tool.ContactsDialog(
            [(source_ndx, session.overlay.sources[source_ndx])],
            lines=window.typed_line_sources(),
        )
        lines_ndx = dialog.line_choice()
        check(
            "the dialog offers the typed lines of the polygons' own file",
            lines_ndx is not None
            and session.overlay.sources[lines_ndx].layer == "lines",
            str(lines_ndx),
        )
        _, guessed = dialog.choice()
        check(
            "the dialog ticks the landslide, and only it",
            guessed == ["Landslide"],
            str(guessed),
        )

        said = window.read_contacts(source_ndx, guessed, lines_ndx=lines_ndx)
        check(
            "reading the contacts says what held",
            window.contacts is not None and "held" in said,
            said.splitlines()[0],
        )

        longest = max(window.contacts.contacts, key=lambda c: c.length)
        quarter = longest.path.interpolate(0.25, normalized=True)
        three = longest.path.interpolate(0.75, normalized=True)
        check(
            "one contact is mapped as a fault on one half and stratigraphic on the other",
            window.contacts.kind_at(quarter.x, quarter.y) == "fault"
            and window.contacts.kind_at(three.x, three.y) == "stratigraphic",
            f"{window.contacts.kind_at(quarter.x, quarter.y)} / "
            f"{window.contacts.kind_at(three.x, three.y)}",
        )

        az = math.radians(DIP_DIRECTION)
        dx, dy = 600.0 * math.sin(az), 600.0 * math.cos(az)
        window.trace = [(held["x"] - dx, held["y"] - dy), (held["x"] + dx, held["y"] + dy)]
        window.exaggeration = 3.0
        window._drop_panels()
        window.update_bundle()

        middle = window.bundle.view.axes[1]
        segments = [
            line for line in middle.lines
            if line.get_color() == "black" and len(line.get_xdata()) == 2
        ]
        slopes = [
            (line.get_ydata()[1] - line.get_ydata()[0])
            / (line.get_xdata()[1] - line.get_xdata()[0])
            for line in segments
        ]
        wanted = -math.tan(math.radians(DIP))
        near = [slope for slope in slopes if abs(slope - wanted) < 0.06]
        check(
            "down the dip, the segment falls forward at the true dip",
            bool(near),
            f"slopes {', '.join(f'{v:+.3f}' for v in slopes)} against {wanted:+.3f}",
        )

        # The cursor on the segment, three quarters of the way along it: off
        # the dot and off the ground, so only the segment can be answering.
        marks = window.contact_marks(window.geoprofiles, 1, middle)
        down = [m for m in marks if abs(
            (m[4][1] - m[4][0]) / (m[3][1] - m[3][0]) - wanted) < 0.06]
        tip = None
        if down:
            _, _, _, xs, zs = down[0]
            tip = window.describe_contact(
                window.geoprofiles, 1,
                xs[0] + 0.75 * (xs[1] - xs[0]), zs[0] + 0.75 * (zs[1] - zs[0]), middle,
            )
        check(
            "the cursor on a segment names the contact and its plane",
            tip is not None and "Lower | Upper" in tip and "towards the end" in tip
            and abs(float(tip.split("plane ")[1].split("/")[0]) - DIP_DIRECTION) < 5.0,
            (tip or "nothing").replace("\n", " / "),
        )

        if down:
            _, at, _, _, _ = down[0]
            coords = window.geoprofiles.profilers.lines[1].coords
            crossing = [c for c in window.contacts.crossings(coords[0], coords[-1])
                        if abs(c[0] - at) < 1.0][0]
            wanted_kind = expected_kind(contacts, crossing[1], crossing[2])
        check(
            "the tooltip says what the sheet maps at the crossing, not on most of the contact",
            tip is not None and f"mapped here as: {wanted_kind}" in (tip or ""),
            f"wanted {wanted_kind}: "
            + (tip or "nothing").split("mapped")[-1].replace("\n", " / "),
        )

        if down:
            _, at, ground, _, _ = down[0]
            top = middle.get_ylim()[1]
            check(
                "the cursor in the air above it is not answered",
                window.describe_contact(window.geoprofiles, 1, at, top, middle) is None,
            )

        # Every halo under every line: a segment's own halo used to come down
        # over the one drawn before it, and cut it where two were close.
        whites = [i for i, line in enumerate(middle.lines)
                  if line.get_color() == "white" and len(line.get_xdata()) == 2]
        blacks = [i for i, line in enumerate(middle.lines)
                  if line.get_color() == "black" and len(line.get_xdata()) == 2]
        check(
            "every halo goes down before any black line, one halo per segment",
            whites and len(whites) == len(blacks) and max(whites) < min(blacks),
            f"halos at {whites}, lines at {blacks}",
        )

        # The map numbers each profile at its start, as its panel is numbered --
        # or where it comes into view, the start being off the map.
        ok, where = numbers_where_expected(window)
        check(
            "the map numbers the profiles 1-3, at their starts or where they enter the view",
            ok and len(where) == 3,
            str(where),
        )

        entries = window._section_legend_entries(window.geoprofiles)
        check(
            "the legend names the contact planes",
            any(kind == "tick" and label.startswith("planes (") for kind, label, *_ in entries),
        )

        window.show_contacts_action.setChecked(False)
        gone = not any(
            line.get_color() == "black" and len(line.get_xdata()) == 2
            for ax in window.bundle.view.axes for line in ax.lines
        )
        check("switched off, they leave the panels", gone)

        remembering_check(folder, window, source_ndx)
        keeping_check(folder, window, session, source_ndx, lines_ndx)
        points_check(window)
        switches_check(window, session)
        numbers_check(window)

    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def remembering_check(folder, window, source_ndx):
    """
    The units left out, kept for the next run -- and a unit added since, guessed.

    The store is a file of its own: off-screen the window keeps nothing, which
    is what the checks rely on everywhere else, so this one is handed a store
    to exercise the keeping itself.
    """

    from PyQt6 import QtCore

    from gsurf.contacts import keep_exclusions, kept_exclusions
    from gsurf.tools import profiles as tool

    store = QtCore.QSettings(
        str(Path(folder) / "sections.ini"), QtCore.QSettings.Format.IniFormat
    )
    window.contacts_store = store
    source = window.session.overlay.sources[source_ndx]
    where = (source.path, source.layer, source.category_field)

    def asked():
        return tool.ContactsDialog([(source_ndx, source)], settings=store)

    dialog = asked()
    check(
        "with nothing kept, the dialog guesses and says so",
        dialog.choice()[1] == ["Landslide"] and "guess" in dialog.provenance.text(),
    )

    # The landslide given back, and read: the next run starts from that.
    window.read_contacts(source_ndx, [])
    check(
        "a finished read keeps what was left out, and what was looked at",
        kept_exclusions(*where, store) == (set(), {"Landslide", "Lower", "Upper"}),
        str(kept_exclusions(*where, store)),
    )

    dialog = asked()
    check(
        "the next run's dialog ticks as it was left, not as it guesses",
        dialog.choice()[1] == [] and "left them" in dialog.provenance.text(),
        f"{dialog.choice()[1]}: {dialog.provenance.text()}",
    )

    # As though the landslide had been drawn into the layer since.
    keep_exclusions(*where, [], ["Lower", "Upper"], store)
    dialog = asked()
    check(
        "a unit the layer has gained since is guessed, and named as new",
        dialog.choice()[1] == ["Landslide"] and "Landslide" in dialog.provenance.text(),
        f"{dialog.choice()[1]}: {dialog.provenance.text()}",
    )

    stopped = window.read_contacts(source_ndx, ["Lower"], progress=lambda *_: False)
    check(
        "a read that was stopped keeps nothing",
        stopped.startswith("stopped")
        and kept_exclusions(*where, store) == (set(), {"Lower", "Upper"}),
        str(kept_exclusions(*where, store)),
    )


def numbers_where_expected(window):
    """Whether every shown number is 1..n, each where `number_anchor` puts its line's."""

    from gsurf.tools.profiles import number_anchor

    lines = window.geoprofiles.profilers.lines
    axes = window.map_view.axes
    view = (*axes.get_xlim(), *axes.get_ylim())
    shown = [label for label in window.profile_numbers if label.get_visible()]
    wanted = [number_anchor(tuple(line.coords[0, :2]), tuple(line.coords[-1, :2]), view)
              for line in lines]
    wanted = [(str(n + 1), anchor[0]) for n, anchor in enumerate(wanted) if anchor]

    return (
        [label.get_text() for label in shown] == [text for text, _ in wanted]
        and all(np.allclose(label.xy, point) for label, (_, point) in zip(shown, wanted))
    ), [(label.get_text(), tuple(round(v) for v in label.xy)) for label in shown]


def keeping_check(folder, window, session, source_ndx, lines_ndx):
    """
    A reading written to the cache, loaded by the next window, and dropped once stale.

    Off-screen the window has no cache, which is what keeps the checks off a
    real run's readings; this one is handed a directory of its own.
    """

    import os

    from gsurf.tools import profiles as tool

    cache = Path(folder) / "cache"
    window.contacts_cache = cache

    said = window.read_contacts(source_ndx, ["Landslide"], lines_ndx=lines_ndx)
    kept = list(cache.glob("*.npz"))
    check(
        "a finished reading is kept in the cache, once",
        len(kept) == 1 and "kept from last time" not in said,
        f"{[p.name for p in kept]}",
    )

    again = window.read_contacts(source_ndx, ["Landslide"], lines_ndx=lines_ndx)
    check(
        "asked again for the same, it is loaded and not read",
        "kept from last time" in again,
        again.splitlines()[-1],
    )

    before = window.contacts.held_planes()
    store = window.contacts_store

    other = tool.ProfilesWindow(session, num_profiles=3, offset=200.0)

    try:
        other.contacts_store, other.contacts_cache = store, cache
        back = other.reload_contacts()
        check(
            "the next window puts the last reading back, as it was",
            back and other.contacts.held_planes() == before
            and other.contacts_source == window.contacts_source
            and other.show_contacts_action.isChecked(),
            f"{len(before)} held planes",
        )

        tip = other.contacts.at(before[0]["x"], before[0]["y"])
        check(
            "and the line types come back with it",
            tip is not None and tip.kind in ("fault", "stratigraphic"),
            str(tip.kind if tip else None),
        )

        # The polygons edited since: the key changes, and nothing is put back.
        units = Path(session.overlay.sources[source_ndx].path)
        stamp = units.stat()
        os.utime(units, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 1_000_000_000))

        third = tool.ProfilesWindow(session, num_profiles=3, offset=200.0)
        try:
            third.contacts_store, third.contacts_cache = store, cache
            check(
                "once the polygons have changed on disk, the old reading is not put back",
                not third.reload_contacts() and third.contacts is None,
            )
        finally:
            third.close()
            third.deleteLater()

        # Off-screen with no store and no cache, as the checks always are.
        check(
            "a window with no cache neither keeps nor reloads",
            tool.contacts_cache_dir() is None,
        )
    finally:
        other.close()
        other.deleteLater()


def points_check(window):
    """The map's points are the panels' segments, one for one, and switch off alone."""

    window.update_bundle()

    drawn = []
    for ndx, ax in enumerate(window.bundle.view.axes):
        for answer, _s, _z, _xs, _zs in window.contact_marks(window.geoprofiles, ndx, ax):
            drawn.append(answer.verdict)

    held, loose = window.contact_symbol_counts()
    check(
        "a strike-and-dip symbol on the map for every plane drawn in a panel",
        drawn and held == drawn.count("held") and loose == drawn.count("loose"),
        f"{held} held + {loose} loose symbols, {len(drawn)} segments",
    )

    # The symbol: the strike across the dip direction, the tick down it, the
    # dip written beyond the tick.
    (ndx, s, x, y), (dip_direction, dip, _) = (
        window._contact_points[0], window._contact_attitudes[0]
    )
    xs = np.asarray(window.contact_points_held.get_xdata(), dtype=float)[:5]
    ys = np.asarray(window.contact_points_held.get_ydata(), dtype=float)[:5]
    strike = math.degrees(math.atan2(xs[1] - xs[0], ys[1] - ys[0])) % 180.0
    tick = math.degrees(math.atan2(xs[4] - xs[3], ys[4] - ys[3])) % 360.0
    label = window.dip_labels[0]
    check(
        "the strike runs square to the dip direction, the tick points down it, the dip beside",
        abs(((strike - (dip_direction - 90.0)) % 180.0 + 90.0) % 180.0 - 90.0) < 0.5
        and abs(((tick - dip_direction) + 180.0) % 360.0 - 180.0) < 0.5
        and (xs[3], ys[3]) == (x, y)
        and label.get_visible() and label.get_text() == f"{dip:.0f}",
        f"strike {strike:.1f}, tick {tick:.1f} for {dip_direction:.1f}/{dip:.1f}; "
        f"label {label.get_text()}",
    )

    # Sized on screen: zoomed in by two, the symbol is half as many metres.
    axes = window.map_view.axes
    before = math.hypot(xs[1] - xs[0], ys[1] - ys[0])
    framing = (axes.get_xlim(), axes.get_ylim())
    (x0, x1), (y0, y1) = framing
    axes.set_xlim(x - (x1 - x0) / 4.0, x + (x1 - x0) / 4.0)
    axes.set_ylim(y - (y1 - y0) / 4.0, y + (y1 - y0) / 4.0)
    xs = np.asarray(window.contact_points_held.get_xdata(), dtype=float)[:2]
    ys = np.asarray(window.contact_points_held.get_ydata(), dtype=float)[:2]
    after = math.hypot(xs[1] - xs[0], ys[1] - ys[0])
    axes.set_xlim(*framing[0])
    axes.set_ylim(*framing[1])
    check(
        "a symbol keeps its size on screen as the map is zoomed",
        abs(after / before - 0.5) < 0.02,
        f"{before:.0f} m, then {after:.0f} m",
    )

    labels = [h.get_label() for h in window.map_view.legend_handles()]
    check("the map's legend explains the points", "contact plane, held" in labels)

    # Through the legend, as a click does it: the entry's switch is the menu's.
    handle = next(h for h in window.map_view.legend_handles()
                  if h.get_label() == "contact plane, held")
    switch, values = handle._gsurf_switch
    switch.toggle(values)
    check(
        "a click on the legend entry is the menu's switch: points off, panels untouched",
        not window.map_contacts_action.isChecked() and switch.is_hidden(values)
        and window.contact_symbol_counts() == (0, 0)
        and not any(label.get_visible() for label in window.dip_labels)
        and "contact plane, held" in [h.get_label() for h in window.map_view.legend_handles()]
        and any(len(window.contact_marks(window.geoprofiles, n, ax))
                for n, ax in enumerate(window.bundle.view.axes)),
    )

    switch.toggle(values)
    check(
        "clicked again, the entry and the menu are both back on",
        window.map_contacts_action.isChecked()
        and window.contact_symbol_counts()[0] == held,
    )

    lighting_check(window)


def lighting_check(window):
    """Pointed at in either place, a plane lights up in both, blinks, and goes out."""

    ndx, s, x, y = window._contact_points[0]
    ax = window.bundle.view.axes[ndx]
    mark = next(m for m in window.contact_marks(window.geoprofiles, ndx, ax) if abs(m[1] - s) < 0.5)
    _, _, _, xs, zs = mark

    # From the panel: the cursor on the segment, as `_on_section_hover` has it.
    class Event:
        inaxes, xdata, ydata = ax, xs[0] + 0.75 * (xs[1] - xs[0]), zs[0] + 0.75 * (zs[1] - zs[0])

    window._on_section_hover(Event, window.bundle)
    ring = (list(window.contact_ring.get_xdata()), list(window.contact_ring.get_ydata()))
    check(
        "the cursor on a segment rings its point on the map, and marks the segment",
        ring == ([x], [y]) and window._lit_segment is not None
        and window._lit_segment in ax.lines and window._blink.isActive(),
        str(ring),
    )

    for _ in range(12):
        window._blink_tick() if window._blink.isActive() else None
    check(
        "it blinks and then stays lit",
        not window._blink.isActive() and window.contact_ring.get_visible()
        and window._lit_segment.get_visible(),
    )

    window._on_section_leave(None)
    check(
        "leaving the panel puts both out",
        window._lit is None and len(window.contact_ring.get_xdata()) == 0
        and window._lit_segment is None,
    )

    # From the map: the cursor on the point.
    window._on_map_hover(x, y)
    check(
        "the cursor on a point on the map lights the segment in its panel",
        window._lit == (round(x, 1), round(y, 1)) and window._lit_segment in ax.lines,
    )

    tip = window.describe_point(ndx, s)
    check(
        "and says what it is, naming the profile",
        tip is not None and tip.startswith(f"profile {ndx + 1}\n") and "plane " in tip,
        (tip or "nothing").split("\n")[0],
    )

    far_x, far_y = x + 5000.0, y + 5000.0
    window._on_map_hover(far_x, far_y)
    check("off the point, it goes out", window._lit is None)

    # An exploded profile through the same crossing lights with the others.
    window.explode(ndx)
    exploded = window.exploded[-1]
    eax = exploded.view.axes[0]

    window._on_map_hover(x, y)
    lit_there = [a for a in window._lit_segments if a.axes is eax]
    check(
        "the point on the map lights the segment in the exploded profile too",
        len(lit_there) == 1 and window._lit_segment in ax.lines,
        f"{len(window._lit_segments)} lit, {len(lit_there)} in the exploded profile",
    )
    window._map_hover_off()

    emark = next(m for m in window.contact_marks(exploded.geoprofiles, 0, eax)
                 if abs(m[1] - s) < 0.5)
    _, _, _, exs, ezs = emark

    class Over:
        inaxes = eax
        xdata, ydata = exs[0] + 0.75 * (exs[1] - exs[0]), ezs[0] + 0.75 * (ezs[1] - ezs[0])

    exploded._on_hover(Over)
    check(
        "the cursor on the exploded profile's segment rings it on the map and marks the bundle's",
        list(window.contact_ring.get_xdata()) == [x]
        and any(a.axes is ax for a in window._lit_segments)
        and any(a.axes is eax for a in window._lit_segments),
        f"ring at {list(window.contact_ring.get_xdata())}",
    )

    exploded.close()
    check("closing the exploded profile puts everything out", window._lit is None)


def switches_check(window, session):
    """Both switches, left off, come back off with the reading; a fresh read turns them on."""

    from gsurf.tools import profiles as tool

    # Read again first: `keeping_check` touched the polygons, so the reading
    # in the cache is the old one's, and nothing would be put back at all.
    source_ndx, excluded, lines_ndx = window.contacts_source
    window.read_contacts(source_ndx, excluded, lines_ndx=lines_ndx)

    window.show_contacts_action.setChecked(False)
    window.map_contacts_action.setChecked(False)

    other = tool.ProfilesWindow(session, num_profiles=3, offset=200.0)

    try:
        other.contacts_store, other.contacts_cache = window.contacts_store, window.contacts_cache
        other.restore_contact_switches()
        back = other.reload_contacts()
        other.trace = list(window.trace)
        other.update_bundle()

        segments = sum(
            line.get_color() == "black" and len(line.get_xdata()) == 2
            for ax in other.bundle.view.axes for line in ax.lines
        )
        check(
            "left off in both, the next window puts the reading back with both off",
            back and not other.show_contacts_action.isChecked()
            and not other.map_contacts_action.isChecked()
            and segments == 0 and other.contact_symbol_counts() == (0, 0),
            f"reloaded {back}, {segments} segments",
        )
    finally:
        other.close()
        other.deleteLater()

    window.read_contacts(source_ndx, excluded, lines_ndx=lines_ndx)
    check(
        "a reading asked for turns both back on",
        window.show_contacts_action.isChecked() and window.map_contacts_action.isChecked(),
    )


def numbers_check(window):
    """Reversed, the section's numbers go with the panels to the other ends."""

    window.reverse()
    window.update_bundle()

    ok, where = numbers_where_expected(window)
    check("reversed, each number moves with its panel's line", ok and len(where) == 3, str(where))

    # Zoomed into the middle of profile 2, its start far off the map.
    line = window.geoprofiles.profilers.lines[1].coords
    mx, my = (line[0, 0] + line[-1, 0]) / 2.0, (line[0, 1] + line[-1, 1]) / 2.0
    axes = window.map_view.axes
    framing = (axes.get_xlim(), axes.get_ylim())
    axes.set_xlim(mx - 150.0, mx + 150.0)
    axes.set_ylim(my - 150.0, my + 150.0)

    ok, where = numbers_where_expected(window)
    two = [label for label in window.profile_numbers
           if label.get_visible() and label.get_text() == "2"]
    inside = two and (mx - 150.0 < two[0].xy[0] < mx + 150.0
                      and my - 150.0 < two[0].xy[1] < my + 150.0)
    check(
        "zoomed into the middle of a profile, its number is still on the map, on its line",
        ok and bool(inside),
        str(where),
    )

    window.map_view.axes.set_xlim(mx + 1e6, mx + 1e6 + 300.0)
    check(
        "a profile out of the view has no number",
        not any(label.get_visible() for label in window.profile_numbers),
    )

    axes.set_xlim(*framing[0])
    axes.set_ylim(*framing[1])

    window.num_profiles = 1
    window.update_bundle()
    shown = [label for label in window.profile_numbers if label.get_visible()]

    check(
        "a bundle that shrinks hides the numbers it no longer has",
        [label.get_text() for label in shown] == ["1"],
        str([label.get_text() for label in shown]),
    )


def main():
    import shapely

    from gsurf.contacts import ContactNetwork
    from gsurf.dem import Dem

    with tempfile.TemporaryDirectory() as folder:
        path, frame = build(folder)
        dem = Dem(path)

        try:
            network = ContactNetwork.build(frame, "unit", dem, exclude=["Landslide"])
        finally:
            dem.close()

        contacts = network.contacts
        print(f"{len(contacts)} contacts, "
              f"{sum(c.length for c in contacts) / 1000.0:.1f} km, {network.seconds:.1f} s")

        check(
            "there are contacts, and every one is between Upper and Lower",
            contacts and all(c.units == ("Lower", "Upper") for c in contacts),
            str(sorted({c.units for c in contacts})),
        )

        sx, sy, radius = SLIDE
        disc = shapely.Point(sx, sy).buffer(radius - 2.0 * CELL)
        check(
            "the excluded unit leaves a gap, not contacts of its own",
            not any(c.path.intersects(disc) for c in contacts),
        )

        frame_edge = shapely.box(X0, Y0 - SIDE * CELL, X0 + SIDE * CELL, Y0).exterior
        on_edge = sum(c.path.intersection(frame_edge.buffer(1.0)).length for c in contacts)
        check(
            "nothing along the edge of the map is a contact",
            on_edge < 0.01 * sum(c.length for c in contacts),
            f"{on_edge:.0f} m within a metre of the edge",
        )

        planes = network.held_planes()
        misses = [
            separation((DIP_DIRECTION, DIP), (p["dip_direction"], p["dip"]))
            for p in planes
        ]
        median = float(np.median(misses)) if misses else float("inf")
        check(
            "the planes held are the plane the contact was built on",
            planes and median < 3.0,
            f"{len(planes)} held, median {median:.1f} deg off {DIP_DIRECTION:.0f}/{DIP:.0f}",
        )

        # A point on a stretch that held, and one in the middle of a unit.
        held = planes[0] if planes else None
        answer = network.at(held["x"], held["y"]) if held else None
        check(
            "a point on a held stretch is answered with its plane",
            answer is not None and answer.verdict == "held"
            and separation((DIP_DIRECTION, DIP), (answer.dip_direction, answer.dip)) < 5.0,
            "" if answer is None else
            f"{answer.verdict} {answer.dip_direction:.0f}/{answer.dip:.0f} at s={answer.s:.0f}",
        )

        # A section through that point, along the dip: it crosses the contact
        # there, and says so at the right distance along itself.
        if held:
            az = math.radians(DIP_DIRECTION)
            dx, dy = 300.0 * math.sin(az), 300.0 * math.cos(az)
            start = (held["x"] - dx, held["y"] - dy)
            end = (held["x"] + dx, held["y"] + dy)
            met = network.crossings(start, end)
            here = [c for c in met if abs(c[0] - 300.0) < 2.0 * CELL]
        else:
            met, here = [], []

        check(
            "a section through it crosses the contact there, and is answered",
            here and here[0][3] is not None and here[0][3].verdict == "held",
            f"{len(met)} crossing(s): "
            + ", ".join(f"s={c[0]:.0f} {c[3].verdict if c[3] else '-'}" for c in met),
        )

        far = max(
            ((x, y) for x in np.linspace(X0 + 200, X0 + 4800, 24)
             for y in np.linspace(Y0 - 4800, Y0 - 200, 24)),
            key=lambda p: min(c.path.distance(shapely.Point(p)) for c in contacts),
        )
        check(
            "a point away from every contact is not answered",
            network.at(*far) is None,
        )

        section_check(folder, path, frame, held, contacts)

    print()

    if FAILURES:
        print(f"FAILED: {', '.join(FAILURES)}")
        return 1

    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
