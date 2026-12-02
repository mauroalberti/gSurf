"""
Sections: a trace dragged over the map, and the geology under it redrawn as it
moves.

The section is the oldest thing a structural geologist draws and the slowest
thing to iterate on, because moving it by two hundred metres has always meant
redoing it. Here it moves with the mouse, which turns the section from a result
into an instrument: you find where the fault is by watching where it goes.

**One while it moves, the bundle when it stops.** A single profile recomputes
in about forty milliseconds, a bundle of thirteen in a quarter of a second --
the difference between a line you drag and a line that lurches after you. So
the drag redraws one profile, and the parallel bundle is recomputed on release,
the same bargain `MapView.schedule_shade_refresh` already strikes with the
hillshade. Both panels are blitted: the scaffolding of a `ProfilesView` is
built once and only the data artists are redrawn.

**The trace drawn, never the trace sampled.** An intersection costs (profile
segments x trace vertices), and a section line stored densified to DEM step --
1276 vertices over 6.4 km, which is how they come out of QGIS -- costs 1275
times what the two-point trace costs and finds exactly the same crossings. The
densification is for sampling the topography and the sampler does its own. What
goes to the profiler here is the two ends and nothing between them.

**How far a measurement reaches.** A plane fitted to a trace owns that trace.
A compass reading taken at one outcrop owns a point, and how much of the fault
it speaks for is a judgement about that fault -- fifty metres where it is a
local break, the whole kilometre where the surface has been walked. That
judgement is made here, against the section, and not in whatever wrote the
layer: `TraceRecord` keeps the anchor apart from the span for exactly this, and
the reach box is the control that sets it.

**Three windows, not one window with docks.** The map, the section and the
trace records are top-level windows in their own right, so the section can be
given a screen and the size a section wants rather than the strip a dock leaves
it. They are parented to the map all the same, which is what has Qt destroy
them with the tool and what keeps closing one from taking the application down
while the launcher waits hidden underneath. Where they were left is remembered.

**What is remembered, and what a remembered number means.** A section is
arrived at rather than specified -- you drag until it crosses the thing you
are after -- and closing the window used to throw that away and come up west
to east through the middle again. So the trace, the framing, the bundle and
the reach are written on the way out, and so is whether the legend is up. They
divide, though, into habits and places: how many profiles at what spacing is a
way of working and carries to whatever opens next, while a trace is metres in a
projection and means somewhere else under another one. Places come back only
over the source they were written on. See `applicable`.

**Continuing a section is not keeping one.** That store is a single slot, and
the next line dragged overwrites it: it is how a morning resumes, not how a
result is kept. `Section > Save section as...` writes the same payload to a named
file instead -- beside the data, under a name, in whatever the work is versioned
with -- and `Open section...` puts it back, reprojecting coordinates written
under another projection and refusing, whole and with the numbers, a section of
ground this session is not open on. The format and both readers are in
`gsurf.sections`.
"""

from __future__ import annotations

import json
import os
import math
import re
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
from matplotlib.lines import Line2D
from PyQt6 import QtCore, QtGui, QtWidgets

from gsurf import sections
from gsurf.attitudes import DEFAULT_HALF_SPAN, TraceAttitudeSource, within
from gsurf.mapview import LegendControls, MapView, fit_to_screen

# The numbers a stored section may hold, and the two readers that check them.
# Imported rather than defined here because there are two doors into this tool --
# the conf file it writes on the way out, and a section file somebody names --
# and a bound enforced at one of them only is not a bound. See `gsurf.sections`.
from gsurf.sections import (
    BUNDLE_RANGE,
    EXAGGERATION_RANGE,
    OFFSET_RANGE,
    REACH_RANGE,
    STATE_KEY,
    SectionError,
    applicable,
    read_state,
    source_key,
)
from gsurf.vectors import VectorSource, single_parts
from gsurf.windows import SatelliteWindow, WindowGroup, settings_for

# The DEM is the section: without a topographic surface there is no profile to
# draw anything under, which is what puts it in the required half where the
# fold-axis tool has its attitudes. Everything else is what gets drawn on it,
# and a section of bare topography is a legitimate thing to want.
WANTS = dict(
    dem="required",
    traces="optional",
    polygons="optional",
    lines="optional",
    attitudes="optional",
)

BUNDLE_DEFAULT = 5
OFFSET_DEFAULT = 500.0
MAX_DEFAULT_LENGTH = 10000.0

PANEL_MIN_PX = 130

# How tall a panel is let grow to hold a section at the exaggeration asked for.
# A panel is as tall as its box needs -- the window's width times the section's
# height over its length, times the exaggeration -- so that raising the number
# makes the section taller rather than narrower; past this it is narrower
# instead, which is what an exaggeration of forty on a short section deserves.
PANEL_MAX_PX = 700

# And how short, for a section whose box is a strip at the exaggeration asked
# for: low enough that a bundle of flat panels is not mostly white between
# them, high enough for the tick labels and the profile number.
PANEL_FLOOR_PX = 80

# The share of the canvas width the panels' boxes get: matplotlib's own
# subplot margins, which `ProfilesView` leaves as they are.
PANEL_BOX_WIDTH = 0.775

# And the share of its height the panels' cells get, the rest being the
# margin above them and the distance axis below: matplotlib's default top and
# bottom, 0.88 and 0.11.
PANEL_GRID_SHARE = 0.77

# What a section is drawn at when nothing says otherwise. One, because it is
# the only number that is not a choice; a 60 km transect wants five or ten and
# the box beside the panels is where that is said.
EXAGGERATION_DEFAULT = 1.0

# How near the topography the cursor has to be, in pixels, for the section to
# say which body it is over. The coloured stretch is drawn on the surface, so
# the surface is what the hand points at; a few pixels either way is a hand,
# and further than that is the air or the ground under the section, about
# which the map's polygons say nothing.
HOVER_PX = 8
PANEL_WIDTH_PX = 430

# What the attitude cell of a trace that has none says. A word rather than a
# blank, because the cell is still editable and a blank would read as a value
# that failed to load.
UNREAD = "not read"

# Above this many traces the fit gets a progress dialog with a Stop on it.
# A bare CARG sheet is 24717 contacts at 5.6 ms each -- over two minutes, and
# a modal wait cursor for that long is indistinguishable from a hung tool.
# Below it the fit is a fifth of a second and a dialog would only flicker.
FIT_PROGRESS_ABOVE = 200

# What the legend beside the panels takes, and how many names it spells out in
# a group before it starts counting instead. Narrow: it holds unit names, and a
# name that does not fit is cut rather than given room the section wants.
SECTION_LEGEND_PX = 210
SECTION_LEGEND_NOTES = 6

# What the satellites come up as, the first time and nothing being remembered.
# The section is wider and taller than the dock it replaces because it no
# longer has to leave room for a map underneath it: 520 px is three panels of
# a bundle before the scroll area has anything to do. The legend is added to
# that width rather than taken out of it, so the panels keep the 900 they had.
SECTION_WINDOW_PX = (900 + SECTION_LEGEND_PX, 520)
TRACES_WINDOW_PX = (PANEL_WIDTH_PX, 620)

# What this tool's windows and answers are kept under. One name per tool: an
# arrangement of three windows has nothing to say to a tool with two, and the
# geometry keys inside are shared out by the window's own name.
SETTINGS_NAME = "sections"

# Room above and below what the DEM holds. The axis is settled when the view is
# built and must not move afterwards, so it is given the whole elevation range
# of the DEM plus a margin: a profile dragged onto the highest ground in the
# map still has air over it, and the decimated minimum still has floor under it.
Z_MARGIN = 200.0

# The bundle, drawn once the hand has stopped, is fitted to its own relief
# instead: a section over hills between 300 and 900 m on a DEM that reaches
# 2250 used the bottom third of every panel and left the rest to air. Padded
# by a tenth of the relief, at least this much, and rounded out to whole steps
# of it, so that a release a few metres from the last one finds the same
# window and keeps its panels.
SECTION_Z_PAD = 50.0

# How much of its window a bundle's relief may shrink to before the panels are
# rebuilt to a tighter one. The window is rebuilt at once when the relief no
# longer fits in it; this is the other side of that, and it is loose for the
# reason the length is -- a rebuild is new panels and a new background.
SECTION_Z_FILL = 0.6

# The backdrop roles that become section geometry; points are drawn on the map
# but there is nothing to cross a section with. The single-part shapely type
# each one converts from is `VectorSource.GEOMETRY_SUFFIX`, which says the same
# thing for the layer declaration: 'Polygon' is both what 'MultiPolygon' ends
# with and what a MultiPolygon is made of.
BACKDROP_ROLES = ("polygons", "lines")

# The units whose outline is not a surface, ticked to be left out when the
# contacts are read -- a guess at what a landslide, a scree or an alluvial plain
# is called, in the two languages the sheets here are written in. Only ticked:
# the list is shown, and a unit wrongly caught is one click to give back.
SURFICIAL_UNITS = re.compile(
    r"frana|detrit|alluvi|quaternar|olocen|colluv|eluvi|terrazz|lacustr|"
    r"palustr|\btill\b|travertin|morena|glacia|conoid|non rilevabil|antropic|"
    r"riport|spiaggi|landslide|debris|scree|alluvial|beach|quaternary|holocene|fan\b",
    re.IGNORECASE,
)

# A contact plane is drawn as a segment through the crossing, this fraction of
# the section long -- the yellow attitudes' own size (`_dock_style`), so that a
# plane read off a contact and one measured on a trace read at the same scale.
CONTACT_SEGMENT_SHARE = 1.0 / 20.0

# A plane pointed at, lit in the panel and on the map: an orange that is none
# of the units' and reads over black, blinked this many times at this rate.
LIT_COLOUR = "#ff8c00"
LIT_BLINKS = 3
LIT_BLINK_MS = 110

# The strike-and-dip symbol on the map, in pixels: half the strike line, the
# tick, and how far out along the dip direction the dip is written.
STRIKE_HALF_PX = 9.0
DIP_TICK_PX = 6.0
DIP_LABEL_PX = 15.0

# How far beyond the start of its line a profile's number sits on the map, in
# points: clear of the handle's 7-point marker, near enough to be its line's.
PROFILE_NUMBER_OFFSET_PT = 13.0

# Under the tool's settings: whether the planes were left on, in the sections
# and on the map.
CONTACTS_SHOWN_KEY = "contacts_shown"
CONTACTS_ON_MAP_KEY = "contacts_on_map"

# Under the tool's settings: which reading to put back when it next opens.
LAST_CONTACTS_KEY = "contacts_last"


class SectionCanvas(QtWidgets.QWidget):
    """
    A `ProfilesView` in a widget, redrawn by blitting.

    The view builds its own figure and hands out the artists that carry data;
    everything this adds is the canvas, the captured background and the two
    lines of restore-and-blit. The background is recaptured on every full draw,
    which is what a resize is.

    The data artists are held out of that full draw. A background captured with
    the profile in it is a background with a section printed on it: the next
    frame restores it and draws the new curve on top, and the panel shows two
    sections -- the live one, and one from wherever the trace was standing when
    the background was taken. `MapView.add_animated` strikes the same bargain
    once and for all; here the flag has to go back on after every `update`,
    because the view makes new artists each time and hands the old ones to the
    garbage collector.
    """

    def __init__(self, view, panel_px=PANEL_MIN_PX, decorate=None, parent=None):
        super().__init__(parent)

        self.view = view
        self.canvas = FigureCanvasQTAgg(view.figure)
        self.background = None

        # `(view, geoprofiles)`: what the host draws on the panels after the
        # view has drawn its own, every frame. Drawn before the artists are
        # marked, so they are blitted with the rest and cleared with them by
        # the view's next `update`.
        self.decorate = decorate

        # `ProfilesView` draws its first frame while building, so there are
        # artists to keep out of the draw before anything has been redrawn.
        self._mark_animated()

        # A panel needs a height to be a section rather than a band, and a
        # bundle of twenty-five of them needs more height than any dock has.
        # Asking for the height outright and letting the scroll area deal with
        # it is what keeps the map from being squeezed to nothing by a dock
        # whose size hint came from the figure.
        #
        # Fixed and not a minimum: the panels' boxes keep the exaggeration as
        # their aspect, so a canvas stretched to fill a taller window gave
        # them nothing but taller cells -- the same strips, further apart. The
        # cells are matplotlib's share of the figure, and what is left of the
        # window is left below the panels.
        cells = int(panel_px) * max(1, len(view.axes))
        self.canvas.setFixedHeight(int(cells / PANEL_GRID_SHARE))

        self.canvas.mpl_connect("draw_event", self._on_draw)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)
        layout.addStretch(1)

    def _mark_animated(self):
        """Takes the artists that carry data out of the normal draw."""

        for artist in self.view.data_artists():
            artist.set_animated(True)

    def _draw_data(self):
        for artist in self.view.data_artists():
            artist.axes.draw_artist(artist)

    def _on_draw(self, event):
        # Captured without the data, then the data put back on top of it: the
        # panel has to come out of a full draw with its section still on it.
        self.background = self.canvas.copy_from_bbox(self.view.figure.bbox)
        self._draw_data()

    def refresh(self):
        """The data as it now stands, blitted again: an artist added or hidden since."""

        for artist in self.view.data_artists():
            artist.set_animated(True)

        if self.background is None:
            self.canvas.draw()
            return

        self.canvas.restore_region(self.background)
        self._draw_data()
        self.canvas.blit(self.view.figure.bbox)

    def redraw(self, geoprofiles):
        """The new data onto panels that have not moved."""

        self.view.update(geoprofiles)

        if self.decorate is not None:
            self.decorate(self.view, geoprofiles)

        self._mark_animated()

        if self.background is None:
            self.canvas.draw()
            return

        self.canvas.restore_region(self.background)
        self._draw_data()

        self.canvas.blit(self.view.figure.bbox)
        self.canvas.flush_events()


class ClickableLabel(QtWidgets.QLabel):
    """A label that says when it is clicked, which a QLabel does not."""

    clicked = QtCore.pyqtSignal()

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self.clicked.emit()
            event.accept()
            return

        super().mousePressEvent(event)


class SectionLegend(QtWidgets.QScrollArea):
    """
    What the colours in the panels stand for, for the section now drawn.

    Not the map's legend moved across. That one is the *window's* -- every unit
    in it, in the project's order, each entry a click that takes what it names
    off the map -- and it answers "what is around here". A section asks the
    narrower question, "what does this line go through", so this one lists what
    the profiles actually cross and nothing else.

    Its units are switches all the same, and the same switches as the map's:
    a name clicked takes the unit out of the section and off the map, and
    the swatch asks for another colour for both. The state is the layer's
    (`VectorSource.hidden` and `colors`), so neither legend holds a copy to
    fall out of step with the other, and a unit switched off stays listed
    here, greyed, for as long as the section crosses it -- which is the way
    back to it.

    The library offers a legend of its own, and the reason gSurf leaves it off
    (`polygon_intersections_legend=False`) is what decides the shape of this
    class. A figure's legend is settled when the figure is built, and the
    bundle's figure is rebuilt only when the panel count or the section's
    length changes -- so dragged across a sheet it would go on naming the units
    of a section that is no longer on screen. This one is offered every frame
    and rebuilt only when what it would say has changed, which makes a drag
    along one unit a tuple comparison and crossing into a new one a column of
    labels.
    """

    SWATCH_PX = (20, 12)

    # A unit's entry is a switch and a colour picker: the name takes it out of
    # the section and puts it back, the swatch asks for another colour. Each
    # carries what it names -- the layer's place in the overlay and the
    # category -- and the window does the rest, because the state is the
    # layer's and the map has to hear of it too.
    toggled = QtCore.pyqtSignal(object)
    recolour = QtCore.pyqtSignal(object)
    restore = QtCore.pyqtSignal(object)

    # The look of an entry switched off, which is the map legend's.
    HIDDEN_ALPHA = 0.25
    HIDDEN_TEXT = "#9a9a9a"

    def __init__(self, parent=None):
        super().__init__(parent)

        self._entries = None

        body = QtWidgets.QWidget()

        self._rows = QtWidgets.QVBoxLayout(body)
        self._rows.setContentsMargins(8, 8, 8, 8)
        self._rows.setSpacing(2)
        self._rows.addStretch(1)

        self.setWidget(body)
        self.setWidgetResizable(True)
        self.setFixedWidth(SECTION_LEGEND_PX)
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)

        # A name too long for the column is cut where it is built, so there is
        # nothing to scroll sideways to; a bundle through a sheet's worth of
        # units does need the vertical one.
        self.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )

    def set_entries(self, entries):
        """
        Rebuilds the column, unless this is what it is already showing.

        An entry is `(kind, label, color, switch, hidden, customised)`; the
        last three may be left off, for the entries that switch nothing.
        """

        entries = tuple(
            tuple(entry) + (None, False, False)[len(entry) - 3:] for entry in entries
        )

        if entries == self._entries:
            return

        self._entries = entries

        # Unparented *and* deleted, in that order, and the first half is what
        # matters. Taking the item out of the layout leaves the widget a child
        # of the body, drawn where it was, and `deleteLater` only gets to it
        # when the event loop next runs -- which during a drag is after several
        # more frames. Without the unparenting the old column stays on screen
        # under the new one, two legends deep and both legible.
        while self._rows.count():
            item = self._rows.takeAt(0)
            widget = item.widget()

            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

        for kind, label, color, switch, hidden, customised in entries:
            self._rows.addWidget(
                self._row(kind, label, color, switch, hidden, customised)
            )

        # Last, so a short legend sits at the top of the column rather than
        # spreading itself down the height of the window.
        self._rows.addStretch(1)

    def _row(self, kind, label, color, switch=None, hidden=False, customised=False):
        if kind == "heading":
            heading = QtWidgets.QLabel(label)

            font = heading.font()
            font.setBold(True)
            heading.setFont(font)
            heading.setContentsMargins(0, 6, 0, 0)

            return heading

        row = QtWidgets.QWidget()

        line = QtWidgets.QHBoxLayout(row)
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(6)

        # Kept even when there is nothing to put in it: an entry with no colour
        # of its own -- a count, or a name in a group that shares one mark --
        # then lines up under the ones that have, indented by the space a
        # swatch would have taken.
        swatch = ClickableLabel()
        swatch.setFixedSize(*self.SWATCH_PX)

        if color is not None:
            swatch.setPixmap(self._swatch(kind, color, faded=hidden))

        # Cut with an ellipsis rather than left to run off the edge of the
        # column, which is what a plain label does: `Membro di Ganca di Campo
        # Longo` clipped mid-word reads as the name of something else. The
        # whole of it is a hover away.
        text = ClickableLabel()
        text.setToolTip(label)
        text.setText(
            text.fontMetrics().elidedText(
                label, QtCore.Qt.TextElideMode.ElideRight, self._room()
            )
        )

        if switch is not None:
            hand = QtCore.Qt.CursorShape.PointingHandCursor

            text.setCursor(hand)
            swatch.setCursor(hand)

            state = "hidden from the section and the map" if hidden else "shown"
            text.setToolTip(f"{label}\n{state} -- click to {'show' if hidden else 'hide'}")
            swatch.setToolTip(f"{label}\nclick to change its colour")

            text.clicked.connect(lambda switch=switch: self.toggled.emit(switch))
            swatch.clicked.connect(lambda switch=switch: self.recolour.emit(switch))

            # The rest on a right click, name or swatch: the way back to the
            # colour the project or the wheel gave it, which only means
            # something once one has been picked by hand.
            for widget in (text, swatch):
                widget.setContextMenuPolicy(
                    QtCore.Qt.ContextMenuPolicy.CustomContextMenu
                )
                widget.customContextMenuRequested.connect(
                    lambda point, widget=widget, switch=switch: self._menu(
                        widget, point, switch, hidden, customised
                    )
                )

            if customised:
                swatch.setToolTip(
                    f"{label}\nclick to change its colour, "
                    "right-click to restore the original one"
                )

            if hidden:
                text.setStyleSheet(f"color: {self.HIDDEN_TEXT};")

        line.addWidget(swatch)
        line.addWidget(text, stretch=1)

        return row

    def _menu(self, widget, point, switch, hidden, customised):
        menu = QtWidgets.QMenu(widget)

        menu.addAction("Show" if hidden else "Hide").triggered.connect(
            lambda: self.toggled.emit(switch)
        )
        menu.addAction("Change colour...").triggered.connect(
            lambda: self.recolour.emit(switch)
        )

        restore = menu.addAction("Restore original colour")
        restore.setEnabled(customised)
        restore.triggered.connect(lambda: self.restore.emit(switch))

        menu.exec(widget.mapToGlobal(point))

    def _room(self):
        """The width a label has, once the swatch and the margins are out."""

        margins = self._rows.contentsMargins()

        return (
            SECTION_LEGEND_PX
            - self.SWATCH_PX[0]
            - self._rows.spacing()
            - margins.left()
            - margins.right()
            # The vertical scroll bar, whether or not it is up: a legend that
            # reflowed the moment it grew past the window would be worse than
            # one that is a few pixels shy of the frame.
            - self.style().pixelMetric(
                QtWidgets.QStyle.PixelMetric.PM_ScrollBarExtent
            )
        )

    def _swatch(self, kind, color, faded=False):
        """The mark the panel draws this with, at the size of a line of text."""

        from matplotlib.colors import to_rgba

        width, height = self.SWATCH_PX

        pixmap = QtGui.QPixmap(width, height)
        pixmap.fill(QtCore.Qt.GlobalColor.transparent)

        painter = QtGui.QPainter(pixmap)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)

        # Alpha and all: an attitude tick is drawn at half opacity and a
        # swatch that showed it solid would be a swatch of another colour.
        shade = QtGui.QColor.fromRgbF(*to_rgba(color))

        if faded:
            shade.setAlphaF(shade.alphaF() * self.HIDDEN_ALPHA)

        if kind == "patch":
            painter.fillRect(0, 3, width, height - 6, shade)
        elif kind == "dot":
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(shade)
            painter.drawEllipse(QtCore.QPointF(width / 2.0, height / 2.0), 3.0, 3.0)
        else:
            pen = QtGui.QPen(shade)
            pen.setWidthF(2.5)

            painter.setPen(pen)
            painter.drawLine(
                QtCore.QPointF(2.0, height - 2.0), QtCore.QPointF(width - 2.0, 2.0)
            )

        painter.end()

        return pixmap


class TracePanel(QtWidgets.QWidget):
    """
    Every plane the traces hold, with what it is allowed to say editable.

    The three things worth arguing with are here and nowhere else: whether a
    record speaks at all, what attitude it carries, and how far along its trace
    it reaches. None of them is written back to the layer. A source file is a
    record of what was surveyed, and a section is an argument about it; the
    argument is saved as its own assertion -- `Write curation` -- so that
    re-reading the layer tomorrow gives the survey back, not yesterday's
    opinion of it.

    The `crosses` column is the reason the panel is next to the section rather
    than in a dialog: fifty-six planes on a nine-kilometre line produce three
    crossings, and which three changes as the trace moves.
    """

    COLUMNS = ("category", "attitude", "source", "anchor", "reach", "crosses")

    changed = QtCore.pyqtSignal()

    def __init__(self, source, dem=None, swath=None, parent=None):
        super().__init__(parent)

        self.source = source
        self.dem = dem
        self._filling = False

        # Asked for when the button is clicked rather than held: the section
        # moves, and a swath handed over at construction would be the ground
        # the tool opened on and not the ground being worked.
        self._swath = swath

        # The records as the layer gave them, kept so the fit can be undone.
        # A flag beside them and not an identity test against `source.traces`:
        # this is a copy, so the two are never the same object and the test read
        # "fitted" from the first moment -- which made the first click undo a
        # fit that had not happened.
        self._surveyed = list(source.traces)
        self._showing_fits = False

        # What is on the table before any fitting: the whole layer, or the part
        # of it near the section. Everything downstream works from this and not
        # from `_surveyed` -- the fit especially, which is the whole reason the
        # cut exists.
        self._scoped = list(self._surveyed)
        self._scope = None

        # The gate the records on show were admitted by, kept for the export.
        # None while the table holds the layer's own attitudes, which no gate
        # ever judged.
        self._fit_gate = None

        self.table = QtWidgets.QTableWidget(len(source.traces), len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.itemChanged.connect(self._on_item_changed)

        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)

        self.fit_button = QtWidgets.QPushButton("Fit from the traces")
        self.fit_button.setToolTip(
            "Read each attitude off the trace and the topography instead of "
            "off the layer's columns, and keep only the stretches where the "
            "trace turns enough to fix a plane. One trace can give several "
            "records or none."
        )
        self.fit_button.setEnabled(dem is not None)
        self.fit_button.clicked.connect(self.fit_from_traces)

        self.save_button = QtWidgets.QPushButton("Write curation...")
        self.save_button.setToolTip(
            "Save the edits as a gstruct fragment: one assertion per record "
            "changed, over a source layer left as it was found."
        )
        self.save_button.clicked.connect(self.write_curation)

        self.read_button = QtWidgets.QPushButton("Read curation...")
        self.read_button.setToolTip(
            "Lay a gstruct file over the records on show: what it says about a "
            "structure it names, and nothing about one it does not. A plane in "
            "it arrives as a record beside the one already there, not over it."
        )
        self.read_button.clicked.connect(self.read_curation)

        self.export_button = QtWidgets.QPushButton("Export attitudes...")
        self.export_button.setToolTip(
            "Save the attitudes on show as a point layer: one point where "
            "each was read, carrying the stretch it holds over, the window "
            "it was read with and the gate that admitted it."
        )
        self.export_button.clicked.connect(self.export_attitudes)

        self.scope_button = QtWidgets.QPushButton("Near the section only")
        self.scope_button.setToolTip(
            "Work on the contacts the section reaches instead of the whole "
            "layer: everything within the bundle's width plus one more "
            "profile's spacing. Nothing is cut -- a trace is kept whole or "
            "left out -- and the fit then runs on what is left."
        )
        self.scope_button.setEnabled(swath is not None)
        self.scope_button.clicked.connect(self.narrow_to_section)

        buttons = QtWidgets.QHBoxLayout()
        buttons.addWidget(self.scope_button)
        buttons.addWidget(self.fit_button)
        buttons.addWidget(self.read_button)
        buttons.addWidget(self.save_button)
        buttons.addWidget(self.export_button)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.table, stretch=1)
        layout.addLayout(buttons)

        self.fill()

    # -- the table --------------------------------------------------------

    def fill(self):
        """Every record as a row, with only the editable cells editable."""

        self._filling = True

        # Resized and not only rewritten. The count was fixed for as long as the
        # records were whatever the layer held; a fit turns fifty-six of them
        # into eleven, and the rows left behind pointed at records that no
        # longer existed -- `_on_item_changed` indexes `source.traces` by row,
        # so editing one of them was an IndexError waiting to be typed.
        self.table.setRowCount(len(self.source.traces))

        editable = (
            QtCore.Qt.ItemFlag.ItemIsEnabled
            | QtCore.Qt.ItemFlag.ItemIsSelectable
            | QtCore.Qt.ItemFlag.ItemIsEditable
        )
        fixed = QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsSelectable

        for row, record in enumerate(self.source.traces):
            name = QtWidgets.QTableWidgetItem(record.category)
            name.setFlags(fixed | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
            name.setCheckState(
                QtCore.Qt.CheckState.Checked if record.enabled
                else QtCore.Qt.CheckState.Unchecked
            )
            self.table.setItem(row, 0, name)

            attitude = QtWidgets.QTableWidgetItem(self._attitude_text(record))
            attitude.setFlags(editable)
            self.table.setItem(row, 1, attitude)

            source = QtWidgets.QTableWidgetItem(str(record.attrs.get("src", "")))
            source.setFlags(fixed)
            self.table.setItem(row, 2, source)

            anchor = QtWidgets.QTableWidgetItem(
                "-" if record.anchor is None else f"{record.anchor:.0f} m"
            )
            anchor.setFlags(fixed)
            self.table.setItem(row, 3, anchor)

            # Editable only where there is a point to reach out from. A record
            # with no anchor is its trace, and there is no number to set.
            reach = QtWidgets.QTableWidgetItem(self._reach_text(record))
            reach.setFlags(editable if record.anchor is not None else fixed)
            self.table.setItem(row, 4, reach)

            crosses = QtWidgets.QTableWidgetItem("")
            crosses.setFlags(fixed)
            self.table.setItem(row, 5, crosses)

        self._filling = False

    @staticmethod
    def _attitude_text(record):
        """
        The record's plane, or a word saying there is not one.

        The cell stays editable when it is empty, which is the point of saying
        `not read` rather than leaving it blank: a bare contact whose dip the
        geologist happens to know can be given one here, and the alternative to
        typing it is the fit, not nothing.
        """

        if record.plane is None:
            return UNREAD

        return f"{record.plane.dipazim:.0f}/{record.plane.dipang:.0f}"

    def _reach_text(self, record):
        if record.anchor is None:
            return "whole trace"

        s0, s1 = record.extent(self.source.half_span)

        return f"{(s1 - s0) / 2.0:.0f}"

    def _on_item_changed(self, item):
        if self._filling:
            return

        record = self.source.traces[item.row()]
        column = item.column()

        if column == 0:
            self.source.set_enabled(
                record, item.checkState() == QtCore.Qt.CheckState.Checked
            )
        elif column == 1:
            if not self._apply_attitude(record, item.text()):
                return
        elif column == 4:
            if not self._apply_reach(record, item.text()):
                return
        else:
            return

        self.changed.emit()

    def _apply_attitude(self, record, text):
        """`dip direction / dip`, or the old value back."""

        try:
            azimuth, dip = (float(part) for part in text.replace(",", "/").split("/"))
        except ValueError:
            self.refresh()
            return False

        if not 0.0 <= dip <= 90.0:
            self.refresh()
            return False

        self.source.set_plane(record, azimuth, dip)

        return True

    def _apply_reach(self, record, text):
        """Half-span in metres; empty hands the record back to the default."""

        stripped = text.strip()

        if not stripped:
            self.source.set_span(record, None, None)
            return True

        try:
            half = float(stripped)
        except ValueError:
            self.refresh()
            return False

        self.source.set_span(record, record.anchor - half, record.anchor + half)

        return True

    def refresh(self):
        """The table back in step with the records, after an edit or a reach."""

        self._filling = True

        for row, record in enumerate(self.source.traces):
            self.table.item(row, 1).setText(self._attitude_text(record))
            self.table.item(row, 4).setText(self._reach_text(record))

        self._filling = False

    def show_crossings(self, geoprofiles):
        """Which records the section actually meets, and on how many profiles."""

        per_profile = geoprofiles.lines_with_attitudes_intersections or []

        met = {}

        for profile in per_profile:
            for category, traces in profile.items():
                for trace in traces:
                    key = (category, round(trace.src_dip_dir), round(trace.src_dip_ang))
                    met[key] = met.get(key, 0) + 1

        self._filling = True

        for row, record in enumerate(self.source.traces):
            # A record with no plane is not in the section to be crossed, so
            # the cell stays empty rather than saying zero: zero would read as
            # "the line missed it", and it was never offered.
            if record.plane is None:
                self.table.item(row, 5).setText("")
                continue

            key = (
                record.category,
                round(record.plane.dipazim),
                round(record.plane.dipang),
            )
            count = met.get(key, 0)
            self.table.item(row, 5).setText(str(count) if count else "")

        self._filling = False

    # -- the ground being worked on ---------------------------------------

    @property
    def scoped(self):
        """Whether the table holds part of the layer rather than all of it."""

        return self._scope is not None

    def narrow_to_section(self):
        """
        The button: cut to the section's ground, or take the whole layer back.

        Split from `set_scope` the way `fit_from_traces` is from `apply_fit`,
        and for the same reason -- the box is modal, and a check driving the
        panel off screen would sit on it forever.
        """

        if self._scope is not None:
            report = self.set_scope(None)
        else:
            area = self._swath() if self._swath is not None else None

            if area is None:
                QtWidgets.QMessageBox.information(
                    self,
                    "No section to cut to",
                    "The section has no length yet. Drag it across the ground "
                    "you want to work on and ask again.",
                )
                return

            report = self.set_scope(area)

        QtWidgets.QMessageBox.information(
            self, "The records in hand", describe_scope(report)
        )

    def set_scope(self, area):
        """
        Only the records whose trace enters `area`, or the whole layer again.

        This is what makes a sheet workable rather than something to look at
        once. Of the 22531 contacts a CARG mosaic puts inside the DEM, 156 are
        near a 19 km section: the fit goes from over two minutes to under one,
        and rebuilding the bundle -- which happens at every release of the
        mouse, against a quarter of a second of patience -- from seventeen
        seconds to nothing worth timing.

        A fit is a claim about a set of records, so changing the set ends it.
        What was on the table would otherwise be the fit of a wider layer with
        some of its answers hidden, which is a different statement from the fit
        of this one. Asking again is cheap, and cutting first is exactly what
        makes it cheap.

        Nothing is applied when nothing is in scope, for the reason `apply_fit`
        gives about a fit that found nothing: a table emptied of every record
        is a worse answer than the one it replaced -- and here it would empty
        the section too, with the explanation living only in a box that has
        been dismissed.
        """

        kept = self._surveyed if area is None else within(self._surveyed, area)

        report = dict(
            kept=len(kept), total=len(self._surveyed),
            narrowed=area is not None, dropped_fit=False, empty=not kept,
        )

        if not kept:
            return report

        report["dropped_fit"] = self._showing_fits

        self._scope = area
        self._scoped = kept
        self._showing_fits = False
        self._fit_gate = None
        self.fit_button.setText("Fit from the traces")
        self.scope_button.setText(
            "All of the layer" if area is not None else "Near the section only"
        )

        self.source.set_traces(self._scoped)
        self.fill()
        self.changed.emit()

        return report

    # -- attitudes off the trace instead of off the columns ----------------

    @property
    def fitted(self):
        """Whether the table is showing fits rather than what was surveyed."""

        return self._showing_fits

    def fit_from_traces(self):
        """
        The button: fit, or go back, and say what happened.

        Split from `apply_fit` the way `write_curation` is split from
        `curation_text` -- the dialog is modal, and a check driving the panel
        off screen would sit on it forever.
        """

        from gsurf.traces import describe_fit

        if self._showing_fits:
            self.restore_surveyed()
            return

        report = self._run_fit()

        QtWidgets.QMessageBox.information(
            self,
            "Fitted from the traces" if self._showing_fits else "Nothing to fit",
            describe_fit(report),
        )

    def _run_fit(self):
        """
        The fit, with somewhere to watch it and a way out where it is long.

        A curated fault layer is fifty-six traces and a fifth of a second, and
        a dialog for that would be a flicker. A bare CARG sheet is twenty-four
        thousand contacts at 5.6 ms each: over two minutes, during which a wait
        cursor and a frozen window are indistinguishable from a hung tool. So
        the dialog appears on the size of the job and not on principle.
        """

        total = len(self._scoped)

        if total <= FIT_PROGRESS_ABOVE:
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
            try:
                return self.apply_fit()
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()

        dialog = QtWidgets.QProgressDialog(
            "Reading an attitude off each trace...", "Stop", 0, total, self
        )
        dialog.setWindowTitle("Fit from the traces")

        # Application-modal, not window-modal. The map and the section are
        # top-level windows of their own here, so window modality would leave
        # them draggable during the fit -- against a records list that is about
        # to be replaced wholesale, and on a thread that is not going to answer
        # between two calls to `processEvents`.
        dialog.setWindowModality(QtCore.Qt.WindowModality.ApplicationModal)
        dialog.setMinimumDuration(0)
        dialog.setValue(0)

        # Roughly two hundred updates whatever the size of the job. Repainting
        # and pumping the event loop once per trace would be twenty-two
        # thousand of each on a whole sheet, to move a bar by a twentieth of a
        # pixel. A Stop clicked between two updates is seen at the next one,
        # which at this stride is a seventh of a second away.
        stride = max(1, total // 200)

        def tick(done, count):
            if done % stride == 0:
                dialog.setValue(done)
                QtWidgets.QApplication.processEvents()

            return not dialog.wasCanceled()

        try:
            return self.apply_fit(progress=tick)
        finally:
            dialog.close()

    def apply_fit(self, progress=None):
        """
        Replace the layer's attitudes with what each trace determines by itself.

        Reversible, and the button says which way it is pointing, because this
        is a claim to be compared rather than an improvement to be applied: a
        fit is what the map plus the topography imply, and a column in the layer
        is what somebody wrote down at an outcrop. Which of the two is right is
        the question the section is being drawn to answer, so the tool has to be
        able to go back.

        What comes back is not one record per trace. A contact that holds a
        different plane over two stretches gives two, and one that never turns
        enough gives none and leaves the section -- which is why the report is
        returned to be shown rather than left to be noticed in the table.

        Nothing is applied when nothing was fitted: a table emptied of every
        record would be a worse answer than the one it replaced. Nor when the
        run was stopped, for the reason `fit_records` states -- a partial fit
        is the head of the file and not a sample of the sheet.
        """

        from gsurf.traces import fit_records

        fitted, report = fit_records(self._scoped, self.dem, progress=progress)

        if report["stopped"] or not fitted:
            return report

        self.source.set_traces(fitted)
        self._showing_fits = True
        self._fit_gate = report.get("gate")
        self.fit_button.setText("Back to the layer")
        self.fill()
        self.changed.emit()

        return report

    def restore_surveyed(self):
        """
        The records as the layer gave them, edits and all.

        Back to what is in scope and not to the whole layer: undoing a fit and
        undoing a cut are two decisions, and one button doing both would take
        away a choice that was made separately.
        """

        self.source.set_traces(self._scoped)
        self._showing_fits = False
        self._fit_gate = None
        self.fit_button.setText("Fit from the traces")
        self.fill()
        self.changed.emit()

    # -- saying it somewhere that lasts -----------------------------------

    def write_curation(self):
        """
        The edits as a gstruct fragment: refusals as `use`, reaches as `fit`.

        Both kinds of line are the format's own, which they were not before: a
        refusal used to go out on an invented `use` axis with an invented value,
        and a reach on an invented `reach` axis, and both would have been read
        back by `value_at` without complaint -- which is what made them worth
        settling rather than leaving. `use` is now in gstruct 0.2 with a
        vocabulary, and a reach is a plane over an interval, which the format
        already had a word for.
        """

        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Write curation", "curation_gsurf.gstruct", "gstruct (*.gstruct)"
        )

        if not path:
            return

        try:
            text, report = self.curation_text()
        except ImportError as err:
            QtWidgets.QMessageBox.critical(
                self, "Cannot write a curation", str(err)
            )
            return

        Path(path).write_text(text, encoding="utf8")

        said = [
            f"{report['structures']} structure(s): "
            f"{report['refusals']} refusal(s), {report['fits']} fit(s)."
        ]

        # Said in the box rather than left to be noticed by whoever opens the
        # file later. A record the layer gives no ident to cannot be named by a
        # curation at all, so a decision made about it is a decision that does
        # not leave this window.
        if report["unnamed"]:
            said.append(
                f"{report['unnamed']} decision(s) could not be written: the layer "
                f"gives those records no ident, and a curation names what it "
                f"speaks about."
            )

        if report["planeless"]:
            said.append(
                f"{report['planeless']} reach(es) set on a trace with no attitude "
                f"were not written: a fit is a plane over an interval."
            )

        QtWidgets.QMessageBox.information(
            self, "Curation written", "\n\n".join(said) + f"\n\n{path}"
        )

    def curation_text(self):
        """
        The fragment, and a report of what did and did not get into it.

        The building of it is in `gsurf.curation`, beside the reading: the two
        have to agree about every name in the file, and a writer that lived here
        would be agreeing with a reader it cannot see. Here there is only what
        the panel knows and that module does not -- which layer is open, and
        what the reach defaults to.
        """

        from gsurf.curation import curation_of

        layer = getattr(self.source, "layer", None)
        opened = getattr(self.source, "path", None)

        return curation_of(
            self.source.traces,
            self.source.half_span,
            crs=f"EPSG:{self.source_epsg()}",
            source=None if opened is None else (
                f"{Path(opened).name}:{layer}" if layer else Path(opened).name
            ),
        )

    def read_curation(self):
        """
        A curation laid over the records on show.

        The other half of `Write curation`, and the reason that file is worth
        writing: an assertion saved beside a layer that was left alone is only
        an assertion if it can be brought back. What it says lands on the
        records it names and on nothing else, and the report says how much of it
        found anything -- a file of five claims that matched no record is a file
        applied to nothing, and it has to be possible to see that.
        """

        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Read curation", "", "gstruct (*.gstruct);;All files (*)"
        )

        if not path:
            return

        try:
            applied = self.apply_curation(path)
        except Exception as err:
            QtWidgets.QMessageBox.critical(
                self, "Unreadable curation", f"{path}\n\n{str(err).splitlines()[0]}"
            )
            return

        QtWidgets.QMessageBox.information(
            self, "Curation read", f"{applied.summary()}\n\n{path}"
        )

    def apply_curation(self, path):
        """
        The file over the records, as `Applied`.

        Split from `read_curation` the way `curation_text` is from
        `write_curation`, and for the same reason.

        The records the file adds go into the scoped list as well as onto the
        table. Otherwise `Back to the layer` -- which is about undoing a fit --
        would quietly undo the curation too, and a plane somebody asserted at an
        outcrop would disappear because a button about something else was
        pressed.
        """

        from gsurf.curation import apply_to, read

        records, applied = apply_to(self.source.traces, read(path))

        if applied.added:
            self._scoped = list(self._scoped) + applied.added

        self.source.set_traces(records)
        self.fill()
        self.changed.emit()

        return applied

    def export_attitudes(self):
        """
        The attitudes on show as a point layer, fitted or read off the layer.

        Split from `attitudes_frame` the way `write_curation` is from
        `curation_text` -- the dialog is modal, and a check driving the panel
        off screen would sit on it forever.

        The emptiness test comes before the file dialog and the frame after it,
        which is the only order that behaves: asking for a filename and then
        saying there was nothing to put in it wastes the answer, while building
        twelve thousand points before asking is several seconds of a window
        that looks hung for no reason yet.
        """

        if not any(record.plane is not None for record in self.source.traces):
            QtWidgets.QMessageBox.information(
                self,
                "Nothing to export",
                "No record on show carries a plane. Fit from the traces "
                "first, or pick a layer that has its attitudes in columns.",
            )
            return

        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export attitudes", "attitudes_gsurf.gpkg",
            "GeoPackage (*.gpkg);;Shapefile (*.shp)",
        )

        if not path:
            return

        QtWidgets.QApplication.setOverrideCursor(
            QtCore.Qt.CursorShape.WaitCursor
        )
        try:
            frame = attitudes_frame(
                self.source.traces,
                getattr(self.source, "crs", None),
                gate=self._fit_gate,
                dem=self.dem,
            )
            frame.to_file(path)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

        # The count, because it is not the number of rows in the table and the
        # difference is the point: a record whose anchor falls off its own
        # trace is dropped here, and so is one that never had a plane.
        QtWidgets.QMessageBox.information(
            self,
            "Attitudes exported",
            f"{len(frame)} attitude(s) of {len(self.source.traces)} record(s) "
            f"written.\n\n{path}",
        )

    def source_epsg(self):
        crs = getattr(self.source, "crs", None)

        return crs.to_epsg() if crs is not None else 0


def attitudes_frame(records, crs, gate=None, dem=None):
    """
    The attitudes as a GeoDataFrame, one point per record that has a plane.

    This is the way a fit gets out of the tool. `curation_text` will not carry
    one and should not: that file says in its own header that every line in it
    is a human assertion, and a fit is a derivative. But a derivative is still
    a measurement, and twelve thousand of them that exist only on screen are
    not a result. So they leave as what they are -- computed points, each
    saying where it came from -- rather than as testimony.

    One point per record, and the point is `anchor_point`: the middle of the
    stretch the window held on, for a fit. The span travels beside it in metres
    along the trace *and* as `span_m`, because a point alone overstates a
    reading that holds over 50 m and understates one that holds over 900.

    `window_m` is part of the claim and not provenance trivia: the same contact
    read over 150 m and over 900 m is two different statements, and which was
    used is a property of that trace rather than a setting.

    The gate is repeated on every row when there was one, for the reason
    `field_frame` gives -- verdicts that cannot be checked against the rule
    that admitted them are a picture. `min_lever` especially: `from_traces`
    measures it off the layer, so it is not recoverable from the defaults.
    Columns are within the ten characters a shapefile allows.

    Elevation comes from the DEM and not from the line's own third value: a
    trace digitised in 3D carries whatever the digitiser's surface had, while
    the DEM is the surface the plane was actually fitted against. Left empty
    where there is no DEM or the point falls off it, rather than filled with a
    zero that would plot.

    **`dipdir` is a true azimuth in every row, whoever produced it**, and that
    costs a column to say. The two kinds of record here do not arrive in the
    same frame: one was read off a layer where somebody wrote down a compass
    bearing, the other was fitted through coordinates in metres east and metres
    north and is therefore measured from grid north. Writing both into one
    column and distinguishing them by `fitted` would be a column that means two
    things -- and the thing anybody does with this layer first is symbolise it
    by rotation, which asks the column and not the flag.

    So the fit is turned, and `dipdir_grd` and `converg` travel beside it, which
    is exactly the scheme `field_frame` already uses for axes: the grid bearing
    is derived *from* the convergence that is written, so `dipdir - converg` is
    the column and not nearly the column. `converg` is filled on a field row
    too, where it converts nothing -- it is a property of the ground, not of the
    producer, and a reader wanting the grid bearing of a compass reading has it.
    """

    import geopandas as gpd
    from shapely.geometry import Point

    from gsurf.convergence import MeridianConvergence

    convergence = MeridianConvergence(crs)

    rows, points = [], []

    for record in records:
        if record.plane is None:
            continue

        point = record.anchor_point()

        if point is None:
            continue

        x, y = point[0], point[1]
        s0, s1 = record.span if record.span is not None else (None, None)
        elevation = dem.elevation_at(x, y) if dem is not None else None

        fitted = bool(record.attrs.get("fitted", False))
        here = convergence.at(x, y) if convergence.available else None

        dipdir = float(record.plane.dipazim)

        if fitted and here is not None:
            dipdir = (dipdir + here) % 360.0

        row = {
            "category": record.category,
            "dipdir": round(dipdir, 2),
            "dipdir_grd": (
                None if here is None else round((dipdir - here) % 360.0, 2)
            ),
            "converg": None if here is None else round(here, 3),
            "dip": round(float(record.plane.dipang), 2),
            "elev_m": elevation,
            "fitted": fitted,
            "src": record.attrs.get("src"),
            "verdict": record.attrs.get("span_verdict"),
            "window_m": record.attrs.get("window"),
            "anchor_s": record.anchor,
            "span_s0": s0,
            "span_s1": s1,
            "span_m": None if s0 is None else round(s1 - s0, 2),
            "trace_m": round(float(record.length), 2),
            "in_sect": bool(record.enabled),
        }

        if gate is not None:
            row.update(
                max_coll=gate.max_collinearity,
                min_lever=gate.min_lever,
                min_prec=gate.min_precision,
                min_pts=gate.min_points,
            )

        rows.append(row)
        points.append(Point(x, y))

    return gpd.GeoDataFrame(rows, geometry=points, crs=crs)


def section_swath(trace, count, offset):
    """
    The ground the bundle covers, with one more profile's width either side.

    The bundle is `count` parallel lines `offset` apart with the trace in the
    middle, so it reaches `(count - 1) / 2 * offset` to each side; one spacing
    more than that is the margin, and it is a fact about the section rather
    than another number to set. It is also the right size by construction:
    room to drag the trace, or to widen the bundle by one profile, without
    having to cut again.

    Round-ended, so the margin is the same in every direction and the whole
    thing is one sentence -- everything within `d` of the section's line. A
    flat cap would stop dead at the two handles, which are precisely the
    points that get pulled outwards.
    """

    from shapely.geometry import LineString

    distance = (count + 1) / 2.0 * offset

    if distance <= 0.0:
        return None

    return LineString(trace).buffer(distance)


def describe_scope(report):
    """What the cut left in hand, in the words the panel puts on screen."""

    if report["empty"]:
        return (
            "No trace of this layer comes near the section, so nothing was "
            "changed. Drag the section over the ground you mean to work on, "
            "or widen the bundle, and ask again."
        )

    if report["narrowed"]:
        said = [
            f"{report['kept']} record(s) of {report['total']} are near enough "
            f"to the section. The rest are untouched in the layer and come "
            f'back with "All of the layer".'
        ]
        again = "and on this many records it is the quick one."
    else:
        said = [f"The whole layer is back on the table: {report['total']} record(s)."]
        again = "and over a whole layer that is the long one."

    # Said in both directions, because a fit is dropped going either way and
    # the difference is only whether the next one will be quick. Leaving it to
    # be noticed in the button's own wording would be the tool doing something
    # unasked and then not mentioning it.
    if report["dropped_fit"]:
        said.append(
            f"The fit did not come across: it was a claim about the set of "
            f"records it ran on, and this is a different set. It can be asked "
            f"for again, {again}"
        )

    return "\n\n".join(said)


def remembered():
    """
    This tool's settings: where its windows were left, and what it was set to.

    Two things are kept under the one name, which is why this is not only the
    window group's business -- the arrangement, and the state `save_state`
    writes. Nothing off-screen, for the reason `settings_for` gives.
    """

    return settings_for(SETTINGS_NAME)


@contextmanager
def _silent(box):
    """
    A spin box set without its signal going out.

    For restoring several numbers at once. Each of these boxes recomputes the
    bundle when it changes, so four numbers taken from a file would be four
    bundles computed for one file -- of which only the last is the section
    anybody asked to see. Restored as a group, then computed once.

    Blocked and put back rather than disconnected: `blockSignals(False)` is
    wrong if the box arrived already blocked, which is exactly the mistake a
    `try/finally` written by hand makes here.
    """

    was = box.blockSignals(True)
    try:
        yield box
    finally:
        box.blockSignals(was)


class OddSpinBox(QtWidgets.QSpinBox):
    """
    A spin box that will not hold an even number.

    The bundle is central: the trace you drag is the middle profile and the
    rest are laid off it in pairs, which is what `reverse` relies on and what
    makes the line on the map the section rather than its edge. A count with
    no middle is not a bundle this tool can draw, and `Profilers` will not
    pick a side on anyone's behalf -- it raises.

    A step of two keeps the arrows on odd numbers, but a box can be typed
    into, and the keyboard reached past the step to the one thing underneath
    that cannot cope. What made it worth a class rather than a guard further
    down is where the raise lands: `_on_count_changed` is a Qt slot, and an
    exception out of a slot under PyQt6 is not an error message but qFatal --
    the process aborts, with the section and everything unsaved in it.

    So the refusal is the box's own, and it is a refusal rather than a
    correction made behind the typing. An even number is `Intermediate`: it
    may stand in the line edit, because 4 is on the way to 41, but it is not
    handed on as a value -- nothing recomputes, and the count the map was
    drawn from still holds. What settles it is `fixup`, when the edit ends,
    and it goes up: four profiles asked for, five given, because five is the
    nearest bundle with a middle and the alternative is to quietly draw one
    fewer than was typed.

    Both ends of `BUNDLE_RANGE` are odd, which is what makes going up safe --
    clamping to a bound can then never land back on an even number.
    """

    def validate(self, text, pos):
        verdict = QtGui.QValidator.State
        state, text, pos = super().validate(text, pos)

        # Read back through the box's own conversion rather than `int`, so
        # that what is being tested for evenness is the number the box would
        # arrive at from this text and not a second opinion about it.
        if state == verdict.Acceptable and self.valueFromText(text) % 2 == 0:
            return verdict.Intermediate, text, pos

        return state, text, pos

    def fixup(self, text):
        fixed = super().fixup(text)
        value = self.valueFromText(fixed)

        if value % 2 == 0:
            return self.textFromValue(min(value + 1, self.maximum()))

        return fixed

    def setValue(self, value):
        # The other door into the value, and it does not pass the validator:
        # Qt only clamps `setValue` to the range. A caller handing over an
        # even number would set one and emit `valueChanged` carrying it, which
        # is the same abort reached without anybody typing -- so the rounding
        # is repeated here rather than the promise being made only about the
        # keyboard.
        value = int(value)

        super().setValue(value + 1 if value % 2 == 0 else value)


def exaggeration_box(value):
    """The vertical exaggeration as a box: the section window has one, and so
    has every profile exploded out of it."""

    box = QtWidgets.QDoubleSpinBox()
    box.setRange(*EXAGGERATION_RANGE)
    box.setDecimals(1)
    box.setSingleStep(0.5)
    box.setPrefix("× ")
    box.setValue(value)

    # Typed numbers are taken when the typing ends and not per keystroke: a
    # change of exaggeration rebuilds the panels, and "10" typed would be a
    # section at 1 first.
    box.setKeyboardTracking(False)

    box.setToolTip(
        "Vertical exaggeration: how many times taller than wide a metre of "
        "the section is drawn. The panels are rebuilt at the new value."
    )

    return box


def panel_height_px(width_px, s_span, z_span, exaggeration):
    """
    How tall a panel has to be for its box to fill the width it is given.

    The box keeps the exaggeration as its aspect, so at a given width its
    height is decided: the section's height over its length, times the
    exaggeration, times the width. Asked for outright, it is the panels that
    grow when the number goes up -- and the scroll area that deals with it --
    rather than the boxes that shrink sideways into the middle of a panel of a
    fixed height, which is what a 60 km section at five came out as: a strip
    a third of the window wide.
    """

    if s_span <= 0.0:
        return PANEL_MIN_PX

    box = PANEL_BOX_WIDTH * width_px * exaggeration * z_span / s_span

    # Room for the tick labels and the profile number, which sit inside the
    # panel but outside the box.
    return int(min(PANEL_MAX_PX, max(PANEL_FLOOR_PX, box + 24)))


def show_unit_tip(text, widget):
    """
    The name of the body under the cursor, in a tooltip, or none.

    A Qt tooltip and not an annotation on the figure: the panels are blitted,
    and an artist that came and went with the cursor would have to be drawn
    into every frame and kept out of every background. A tooltip is drawn by
    Qt over the canvas and costs the figure nothing. Shown again only when
    what it says changes, so it does not flicker as the hand moves along one
    unit.
    """

    if not text:
        hide_unit_tip()
        return

    if QtWidgets.QToolTip.isVisible() and QtWidgets.QToolTip.text() == text:
        return

    QtWidgets.QToolTip.showText(QtGui.QCursor.pos(), text, widget)


def hide_unit_tip():
    if QtWidgets.QToolTip.isVisible():
        QtWidgets.QToolTip.hideText()


class ExplodedProfile(QtWidgets.QWidget):
    """
    One profile of the bundle in a window of its own.

    A bundle of nine on a 741-pixel screen gives each section a strip, and a
    strip is where the stack is read rather than where a profile is: what a
    contact does under the surface wants the whole height and a zoom. So a
    profile can be taken out -- double-click its panel, or pick it from the
    Explode button -- into a window with the matplotlib toolbar (zoom, pan,
    save the figure) and an exaggeration of its own.

    It is a snapshot. The section goes on being dragged in the window it came
    from, and a window that followed would be the bundle again, one panel of
    it at a time; held still, several can stay open side by side to be
    compared, which is the other thing it is for. The title says which
    profile it was and which way the bundle ran.

    It closes for good, unlike the section and the traces: there is nothing
    in it that was expensive, and nothing a menu would bring back.
    """

    def __init__(self, title, make_view, exaggeration, describe=None, light=None,
                 unlight=None, parent=None):
        super().__init__(parent)

        # (axes, s, z) -> the body under the cursor, or None: the section
        # window's lookup, bound to the one profile this window shows.
        self.describe = describe

        # (window, axes, s, z): the cursor moved over the panel, for the host
        # to light the plane under it in every window; and () when it leaves,
        # or when the panel is rebuilt and takes the highlight with it.
        self.light = light
        self.unlight = unlight
        self.geoprofiles = None

        self.setWindowFlag(QtCore.Qt.WindowType.Window, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setWindowTitle(title)

        self.make_view = make_view
        self.view = None
        self.canvas = None
        self.toolbar = None

        self.exaggeration_box = exaggeration_box(exaggeration)
        self.exaggeration_box.valueChanged.connect(self.show_at)

        bar = QtWidgets.QHBoxLayout()
        bar.setContentsMargins(6, 4, 6, 0)
        bar.addWidget(QtWidgets.QLabel("vertical exaggeration"))
        bar.addWidget(self.exaggeration_box)
        bar.addStretch(1)

        self.layout_ = QtWidgets.QVBoxLayout(self)
        self.layout_.setContentsMargins(0, 0, 0, 0)
        self.layout_.addLayout(bar)

        self.show_at(exaggeration)

        available = self.screen().availableGeometry()
        self.resize(min(1100, available.width()), min(480, available.height()))

    def show_at(self, exaggeration):
        """The profile rebuilt at an exaggeration: the aspect is the panel's."""

        import matplotlib.pyplot as plt

        if self.unlight is not None:
            self.unlight()

        view = self.make_view(float(exaggeration))
        canvas = FigureCanvasQTAgg(view.figure)
        toolbar = NavigationToolbar2QT(canvas, self)

        for old in (self.toolbar, self.canvas):
            if old is not None:
                self.layout_.removeWidget(old)
                old.deleteLater()

        if self.view is not None:
            plt.close(self.view.figure)

        self.view, self.canvas, self.toolbar = view, canvas, toolbar

        canvas.mpl_connect("motion_notify_event", self._on_hover)
        canvas.mpl_connect("figure_leave_event", self._on_leave)

        self.layout_.addWidget(toolbar)
        self.layout_.addWidget(canvas, stretch=1)

    def restyle(self):
        """Rebuilt in the palette as it now stands: a unit switched or recoloured."""

        self.show_at(self.exaggeration_box.value())

    def _on_hover(self, event):
        if event.inaxes is not None and self.light is not None:
            self.light(self, event.inaxes, event.xdata, event.ydata)
        elif self.unlight is not None:
            self.unlight()

        if self.describe is None or event.inaxes is None:
            hide_unit_tip()
            return

        show_unit_tip(
            self.describe(event.inaxes, event.xdata, event.ydata), self.canvas
        )

    def _on_leave(self, _event):
        hide_unit_tip()

        if self.unlight is not None:
            self.unlight()

    def closeEvent(self, event):
        import matplotlib.pyplot as plt

        if self.unlight is not None:
            self.unlight()

        if self.view is not None:
            plt.close(self.view.figure)

        super().closeEvent(event)


class ProfilesWindow(QtWidgets.QMainWindow):
    """The map with a section trace on it; the section and the records beside it."""

    HANDLE_RADIUS_PX = 12

    def __init__(
        self,
        session,
        traces=None,
        num_profiles=BUNDLE_DEFAULT,
        offset=OFFSET_DEFAULT,
        legend="beside",
        state=None,
    ):
        super().__init__()

        self.session = session
        self.traces = traces
        self.num_profiles = int(num_profiles)
        self.offset = float(offset)

        self.dragging = None          # "start", "end" or None
        self.window = None            # the DEM crop the sampling reads
        self.geoprofiles = None
        self.single = None
        self._single_geoprofiles = None   # what the drag's panel last drew
        self.bundle = None
        self._bundle_reach = None
        self._bundle_z = None         # the elevation window the bundle was built on

        self.exaggeration = EXAGGERATION_DEFAULT
        self.exploded = []            # the profiles taken out, while open

        # The contacts read off a polygon layer, once asked for: the planes
        # they hold are looked up at every crossing and drawn on the panels.
        # None until `read_contacts`; built once per layer, never per frame.
        self.contacts = None
        self.contacts_source = None   # (source index, units left out, line source index)
        self.contacts_shown = True    # the planes on the section's panels
        self.contacts_on_map = True   # and the points where they are, on the map

        # Where the units left out are kept between runs; None off-screen, so
        # that the checks neither read a real run's choice nor leave one. The
        # readings themselves go in the cache, by the same rule.
        self.contacts_store = settings_for(SETTINGS_NAME)
        self.contacts_cache = contacts_cache_dir()
        self.restore_contact_switches()

        # On, because a section whose colours are not explained anywhere is
        # what the legend was added for; off is for the run where the section
        # window is a figure being got ready rather than something being read.
        self.legend_beside_section = True

        left, bottom, right, top = session.bounds
        cx, cy = session.center()

        # West to east through the middle, which is where a first look goes.
        # Capped, because the session can be a whole mosaic: a third of the
        # short side of this one is a 24 km section, and the first frame would
        # sample five thousand points to draw something nobody asked for. Ten
        # kilometres is a section; past that it is a transect, and one drag
        # makes it.
        span = min(min(right - left, top - bottom) / 6.0, MAX_DEFAULT_LENGTH / 2.0)

        self.trace = [(cx - span, cy), (cx + span, cy)]

        # Where the last run left off, over the defaults and before anything is
        # built from them: the spin boxes take their values from these
        # attributes, and the first bundle is computed once, on the trace that
        # is being continued rather than on the one nobody asked for.
        if state is None:
            state = read_state(remembered())

        state = applicable(session, state)
        self._apply_state(state)

        self.polygons, self.lines, self.overlay_dropped = self._overlay_geometry()

        self.setWindowTitle(f"gSurf - sections - {session.label}")
        self._build_ui(legend)
        self._draw_base_map()

        # After the base map, which is what settles the axis limits in the
        # first place: set before it, the hillshade's own extent would overrule
        # them.
        if "extent" in state:
            self.map_view.restore_framing(state["extent"])

        # Before the first bundle, so that it is drawn with them.
        reloaded = self.reload_contacts()

        drawn = self.update_bundle()

        hint = "drag an end to move the section; the bundle follows on release"

        if reloaded:
            hint += "; contact planes put back from the last reading"

        if self.overlay_dropped:
            detail = ", ".join(
                f"{count} {reason}" for reason, count in self.overlay_dropped.items()
            )
            hint += f" (backdrop: {detail}, left out)"

        # Not over a bundle that failed: the hint used to be written straight
        # after it, and the one message saying why there was no section went
        # with it before anybody could read it.
        if drawn:
            self.statusBar().showMessage(hint)

    # -- construction -----------------------------------------------------

    def _build_ui(self, legend):
        self.map_view = MapView(self.session, legend=legend)
        self.map_view.legend_handles_provider = self._legend_handles

        self.map_view.pressed.connect(self._on_map_pressed)
        self.map_view.dragged.connect(self._on_map_dragged)
        self.map_view.released.connect(self._on_map_released)
        self.map_view.hovered.connect(self._on_map_hover)
        self.map_view.hover_off.connect(self._map_hover_off)

        central = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.map_view, stretch=1)
        layout.addWidget(LegendControls(self.map_view, placement=legend))

        self.setCentralWidget(central)

        # The stack stays what it was and so does its scroll area: a bundle of
        # twenty-five panels is taller than any window, screen or not, and the
        # section asks for its height outright in `SectionCanvas`.
        self.stack = QtWidgets.QStackedWidget()

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.stack)

        self.section_legend = SectionLegend()
        self.section_legend.setVisible(self.legend_beside_section)
        self.section_legend.toggled.connect(self._on_unit_toggled)
        self.section_legend.recolour.connect(self._on_unit_recolour)
        self.section_legend.restore.connect(self._on_unit_restore)

        # Either legend may switch or recolour a unit; the map's says so with
        # this, and the section's goes through the map to say it the same way.
        self.map_view.categories_changed.connect(self._restyle_section)

        # Outside the scroll area, not in it: the panels scroll and the legend
        # is the same for all of them, being the bundle's and not one profile's.
        framed = QtWidgets.QWidget()

        beside = QtWidgets.QHBoxLayout()
        beside.setContentsMargins(0, 0, 0, 0)
        beside.setSpacing(0)
        beside.addWidget(scroll, stretch=1)
        beside.addWidget(self.section_legend)

        self.section_scroll = scroll

        stacked = QtWidgets.QVBoxLayout(framed)
        stacked.setContentsMargins(0, 0, 0, 0)
        stacked.setSpacing(0)
        stacked.addWidget(self._build_section_bar())
        stacked.addLayout(beside, stretch=1)

        self.section_window = SatelliteWindow(
            "gSurf - section", framed, SECTION_WINDOW_PX, parent=self
        )

        self.panel = None
        self.traces_window = None

        if self.traces is not None:
            self.panel = TracePanel(
                self.traces, dem=self.session.dem, swath=self._section_swath
            )
            self.panel.changed.connect(self.update_bundle)

            self.traces_window = SatelliteWindow(
                "gSurf - traces", self.panel, TRACES_WINDOW_PX, parent=self
            )

        # Keyed, because geometry is saved and restored under these names and a
        # tool opened without traces has two windows rather than three.
        satellites = {"section": self.section_window}

        if self.traces_window is not None:
            satellites["traces"] = self.traces_window

        # `group` and not `windows`, which is a letter away from `self.window` --
        # the DEM crop the sampling reads, and nothing to do with any of this.
        self.group = WindowGroup(self, SETTINGS_NAME, satellites)
        self.window_group = self.group.windows

        self._build_controls()
        self._build_menu()

    def _build_section_bar(self):
        """
        What is about looking at the section, on the section's own window.

        The count, the spacing and the reach are on the map's bar because they
        change which ground is cut. The exaggeration changes nothing but the
        picture, and it is set while looking at the picture -- which, the
        windows being apart, is on another part of the screen from the map.
        """

        bar = QtWidgets.QWidget()

        row = QtWidgets.QHBoxLayout(bar)
        row.setContentsMargins(6, 3, 6, 3)

        self.exaggeration_box = exaggeration_box(self.exaggeration)
        self.exaggeration_box.valueChanged.connect(self._on_exaggeration_changed)

        self.explode_button = QtWidgets.QToolButton()
        self.explode_button.setText("Explode")
        self.explode_button.setPopupMode(
            QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup
        )
        self.explode_button.setToolTip(
            "Open one profile of the bundle in a window of its own, with a zoom "
            "and an exaggeration of its own. Double-clicking a panel does the same."
        )

        self.explode_menu = QtWidgets.QMenu(self.explode_button)
        self.explode_menu.aboutToShow.connect(self._fill_explode_menu)
        self.explode_button.setMenu(self.explode_menu)

        # Why there is no bundle, when there is not: the status bar that says
        # it is on the map's window, and it is this one that is being looked at.
        self.section_note = QtWidgets.QLabel()
        self.section_note.setStyleSheet("color: #b00020;")
        self.section_note.setWordWrap(True)

        row.addWidget(QtWidgets.QLabel("vertical exaggeration"))
        row.addWidget(self.exaggeration_box)
        row.addSpacing(12)
        row.addWidget(self.explode_button)
        row.addSpacing(12)
        row.addWidget(self.section_note, stretch=1)

        return bar

    def _build_controls(self):
        bar = self.addToolBar("section")
        bar.setMovable(False)

        # Said outright because the bar holds one action and it has no icon. A
        # QToolButton does fall back to its text when the icon is null, but
        # that is a fallback and not a promise, and an empty 20-pixel button
        # would be a hard thing to guess at.
        bar.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextOnly)

        self.count_spin = OddSpinBox()
        self.count_spin.setRange(*BUNDLE_RANGE)
        self.count_spin.setSingleStep(2)
        self.count_spin.setValue(self.num_profiles)

        # Read back rather than assumed. `num_profiles` arrives as an argument
        # and nothing on that path has been through the box, so an even one
        # would be rounded up in the box and left as it came here -- and this
        # is the attribute the section is computed from. Taken before the
        # signal is connected, so it is this line that has to do it: a
        # `setValue` above would have nothing to tell.
        self.num_profiles = self.count_spin.value()

        self.count_spin.setToolTip(
            "How many parallel profiles the bundle holds, the trace being the "
            "middle one -- so the count is odd, and an even one typed in is "
            "rounded up. Recomputed on release, not while dragging."
        )
        self.count_spin.valueChanged.connect(self._on_count_changed)

        self.offset_spin = QtWidgets.QDoubleSpinBox()
        self.offset_spin.setRange(*OFFSET_RANGE)
        self.offset_spin.setSingleStep(100.0)
        self.offset_spin.setDecimals(0)
        self.offset_spin.setSuffix(" m")
        self.offset_spin.setValue(self.offset)
        self.offset_spin.setToolTip("Spacing between the parallel profiles.")
        self.offset_spin.valueChanged.connect(self._on_offset_changed)

        # Next to the trace's own numbers rather than in a menu: turning a
        # section round is something you do while looking at it, often twice in
        # a row to see which way reads better.
        self.reverse_action = QtGui.QAction("&Reverse", self)
        self.reverse_action.setShortcut("Ctrl+R")
        self.reverse_action.setToolTip(
            "Turn the section round (Ctrl+R). The profile is mirrored and the "
            "panels of the bundle arrive in the opposite order; the lines on "
            "the map do not move."
        )
        self.reverse_action.triggered.connect(self.reverse)
        self.addAction(self.reverse_action)

        bar.addWidget(QtWidgets.QLabel("  profiles "))
        bar.addWidget(self.count_spin)
        bar.addWidget(QtWidgets.QLabel("  spacing "))
        bar.addWidget(self.offset_spin)

        if self.traces is not None:
            self.reach_spin = QtWidgets.QDoubleSpinBox()
            self.reach_spin.setRange(*REACH_RANGE)
            self.reach_spin.setSingleStep(50.0)
            self.reach_spin.setDecimals(0)
            self.reach_spin.setSuffix(" m")
            self.reach_spin.setSpecialValueText("whole trace")
            self.reach_spin.setValue(self.traces.half_span or 0.0)
            self.reach_spin.setToolTip(
                "How far a measurement taken at one point reaches along the "
                "trace it was taken on. Traces that carry no anchor are not "
                "affected: the trace is their evidence and they keep all of it."
            )
            self.reach_spin.valueChanged.connect(self._on_reach_changed)

            bar.addWidget(QtWidgets.QLabel("  reach "))
            bar.addWidget(self.reach_spin)

        bar.addSeparator()
        bar.addAction(self.reverse_action)

    # -- the window group --------------------------------------------------

    def _build_menu(self):
        """The section as a file, and the way back to a window that was closed."""

        self._build_section_menu()

        menu = self.menuBar().addMenu("&Windows")

        self.window_actions = self.group.actions_into(
            menu, {"section": "&Section", "traces": "&Traces"}
        )

        menu.addSeparator()

        # Here rather than on the section's own frame, which has no bar of its
        # own to put it on, and next to the windows because that is what it is:
        # a piece of the section window being shown or not.
        self.legend_action = QtGui.QAction("Section &legend", self)
        self.legend_action.setCheckable(True)
        self.legend_action.setChecked(self.legend_beside_section)
        self.legend_action.setToolTip(
            "The units, lines and attitudes the section crosses, named beside "
            "the panels."
        )
        self.legend_action.toggled.connect(self._show_section_legend)
        menu.addAction(self.legend_action)

        menu.addSeparator()

        front = QtGui.QAction("Bring all to &front", self)
        front.triggered.connect(self.group.raise_all)
        menu.addAction(front)

    def _build_section_menu(self):
        """
        Keeping a section, as against continuing one.

        The tool already carries the last section from one run to the next, and
        that is not this: it is one slot, overwritten by the next line dragged.
        A section arrived at over an afternoon is a result, and a result wants a
        name and a directory. `Ctrl+S` and `Ctrl+O` because that is what a hand
        does to keep something, and there is nothing else in this tool they
        could mean.
        """

        menu = self.menuBar().addMenu("&Section")

        self.save_section_action = QtGui.QAction("&Save section as...", self)
        self.save_section_action.setShortcut("Ctrl+S")
        self.save_section_action.setToolTip(
            "Write the trace, the bundle and the reach to a file, so this "
            "section can be come back to by name rather than dragged again."
        )
        self.save_section_action.triggered.connect(self._ask_to_save_section)
        menu.addAction(self.save_section_action)

        self.open_section_action = QtGui.QAction("&Open section...", self)
        self.open_section_action.setShortcut("Ctrl+O")
        self.open_section_action.setToolTip(
            "Put a saved section back on the map. Coordinates written under "
            "another projection are reprojected onto this one."
        )
        self.open_section_action.triggered.connect(self._ask_to_open_section)
        menu.addAction(self.open_section_action)

        menu.addSeparator()

        # In the section's menu because what it adds is drawn on the section;
        # the reading itself is of the whole map, once, and then looked up.
        self.read_contacts_action = QtGui.QAction("Read &contacts off the polygons...", self)
        self.read_contacts_action.setToolTip(
            "Find where two units of a polygon layer meet, read the plane each "
            "stretch of contact holds on the DEM, and draw it where a profile "
            "crosses it. Read once for the whole layer, which takes seconds."
        )
        self.read_contacts_action.triggered.connect(self._ask_to_read_contacts)
        self.read_contacts_action.setEnabled(
            any(source.role == "polygons" for source in self.session.overlay.sources)
        )
        menu.addAction(self.read_contacts_action)

        self.show_contacts_action = QtGui.QAction("Show contact planes in the &sections", self)
        self.show_contacts_action.setCheckable(True)
        self.show_contacts_action.setChecked(self.contacts_shown)
        self.show_contacts_action.setEnabled(False)
        self.show_contacts_action.setToolTip(
            "The planes read off the contacts, drawn where the profiles cross "
            "them: solid where the stretch holds a plane, dashed where it is loose."
        )
        self.show_contacts_action.toggled.connect(self._show_contacts)
        menu.addAction(self.show_contacts_action)

        # On the map apart from on the section, because the two are for
        # different moments: the points are for finding on the map the plane
        # being looked at in a panel, and over a dense sheet they are a
        # scatter one wants off while reading the units.
        self.map_contacts_action = QtGui.QAction("Show contact planes on the &map", self)
        self.map_contacts_action.setCheckable(True)
        self.map_contacts_action.setChecked(self.contacts_on_map)
        self.map_contacts_action.setEnabled(False)
        self.map_contacts_action.setToolTip(
            "A strike-and-dip symbol on the map where each profile crosses a "
            "contact that holds a plane, with the dip beside it: black where it "
            "holds, grey where it is loose -- the same crossings the section "
            "draws a segment at."
        )
        self.map_contacts_action.toggled.connect(self._show_contacts_on_map)
        menu.addAction(self.map_contacts_action)

    # -- the section as a file ---------------------------------------------

    def _ask_to_save_section(self):
        """
        The dialog, and nothing else -- `save_section` is what does it.

        Split for the reason `write_curation` and `curation_text` are split: the
        dialog is modal, and a check driving this window off screen would sit on
        it until it was killed.
        """

        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save section as",
            str(self.session.suggested_name(sections.SUFFIX, tag="section")),
            f"gSurf section (*{sections.SUFFIX});;All files (*)",
        )

        if not path:
            return

        written = self.save_section(path)

        self.statusBar().showMessage(f"section written to {written}")

    def save_section(self, path):
        """
        The section as it stands, to a named file.

        The same payload that goes into the conf on the way out, plus the
        projection its metres are in -- which the conf can leave out and a file
        cannot, since a file is opened somewhere else by definition.
        """

        return sections.write(path, self.current_state(), crs=self.session.crs)

    def _ask_to_open_section(self):
        """The dialog for the other direction, and the report that follows it."""

        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open section",
            str(self.session.suggested_name(sections.SUFFIX).parent),
            f"gSurf section (*{sections.SUFFIX});;All files (*)",
        )

        if not path:
            return

        try:
            opened = self.open_section(path)
        except SectionError as err:
            # Refused whole rather than half-applied, and said in a box. The
            # usual cause is the right section over the wrong DEM, which is a
            # thing to fix in the launcher and not a thing to work around by
            # moving somebody's trace onto ground it says nothing about.
            QtWidgets.QMessageBox.warning(
                self, "This section was not opened", f"{Path(path).name}\n\n{err}"
            )
            return

        QtWidgets.QMessageBox.information(
            self, "Section opened", f"{opened.summary()}\n\n{path}"
        )

    def open_section(self, path):
        """
        A saved section onto this map, as `Opened`, or `SectionError`.

        The reading and the fitting are in `gsurf.sections`, beside the writing;
        what is here is the applying, which is the half that has widgets in it.
        """

        opened = sections.open_onto(sections.read(path), self.session)

        # What the file asks for that this window has nowhere to put. A reach is
        # a judgement about measurements taken on traces, and a section can be
        # opened with no traces at all -- a section of bare topography being a
        # legitimate thing to want. `sections` cannot know that, having only the
        # session; and taking the number in without applying it would be the
        # quiet half-success everything else here is arranged to avoid.
        if "reach" in opened.state and self.traces is None:
            opened.notes.append(
                "The reach in the file was not applied: this section is open "
                "with no traces layer, so there is no measurement for it to "
                "reach along."
            )

        self.take_on(opened.state)

        return opened

    def take_on(self, state):
        """
        Sets the whole window to a state, live, and recomputes once.

        `_apply_state` cannot do this: it runs before the controls exist and
        writes attributes, which is right at construction and would leave the
        spin boxes lying at any other time. So the boxes are set here -- with
        their signals blocked, because each of them recomputes a bundle and
        four restored numbers would be four bundles for one file, the last of
        them the only one anybody sees.

        The count is read back out of the box rather than taken from the state
        for the reason `_build_controls` reads it back: `OddSpinBox` is what
        decides what an even number becomes, and the attribute the section is
        computed from has to be the one the box is showing.
        """

        if "trace" in state:
            self.trace = [tuple(float(v) for v in end) for end in state["trace"]]
            self._redraw_trace()

        if "profiles" in state:
            with _silent(self.count_spin):
                self.count_spin.setValue(int(state["profiles"]))

            self.num_profiles = self.count_spin.value()

            # The panel count changed, so the bundle's own canvas is the wrong
            # shape: the same note `_on_count_changed` leaves.
            self._bundle_reach = None

        if "offset" in state:
            with _silent(self.offset_spin):
                self.offset_spin.setValue(float(state["offset"]))

            self.offset = self.offset_spin.value()

        if "reach" in state and self.traces is not None:
            self.traces.set_half_span(state["reach"])

            with _silent(self.reach_spin):
                self.reach_spin.setValue(state["reach"] or 0.0)

            if self.panel is not None:
                self.panel.refresh()

        if "exaggeration" in state:
            with _silent(self.exaggeration_box):
                self.exaggeration_box.setValue(float(state["exaggeration"]))

            if self.exaggeration_box.value() != self.exaggeration:
                self.exaggeration = self.exaggeration_box.value()
                self._drop_panels()

        # Through the action and not the attribute: the menu's tick is the
        # authority on whether the legend is up, and setting the flag behind it
        # would leave a box that disagrees with the window.
        if "legend" in state:
            self.legend_action.setChecked(bool(state["legend"]))

        # Before the bundle and after the trace, the order `__init__` uses: this
        # is a full canvas draw, and the animated artists are drawn into the
        # background it leaves for the blitting to work over.
        if "extent" in state:
            self.map_view.restore_framing(state["extent"])

        self.update_bundle()

    def _show_section_legend(self, shown):
        self.legend_beside_section = bool(shown)
        self.section_legend.setVisible(self.legend_beside_section)

        # What it would have said while it was hidden was never worked out, so
        # it is caught up here rather than at the next release of the trace.
        if self.legend_beside_section and self.geoprofiles is not None:
            self._refresh_section_legend(self.geoprofiles)

    def showEvent(self, event):
        """
        The satellites come up with the map -- the first time, and only then.

        That this hangs off `showEvent` rather than off `build` is what lets a
        `ProfilesWindow` constructed directly -- which is how
        `checks/check_sections.py` builds one -- get its whole group by calling
        `show()`, with nothing to remember to do. The once is the group's, and
        the reason for it is there.
        """

        super().showEvent(event)

        self.group.show_satellites()

    def restore_geometry(self):
        """Puts the group back where it was left, and says whether the map was."""

        return self.group.restore_geometry()

    def save_geometry(self):
        self.group.save_geometry()

    # -- the section, from one run to the next -----------------------------

    def _apply_state(self, state):
        """
        Takes on whatever of a remembered state has survived `applicable`.

        Called before the controls exist, so it writes the attributes and not
        the widgets: `_build_controls` reads these to set the spin boxes, and
        doing it the other way round would fire their signals and recompute a
        bundle per restored number.
        """

        if "profiles" in state:
            self.num_profiles = int(state["profiles"])

        if "offset" in state:
            self.offset = float(state["offset"])

        if "exaggeration" in state:
            self.exaggeration = float(state["exaggeration"])

        if "trace" in state:
            self.trace = list(state["trace"])

        if "reach" in state and self.traces is not None:
            self.traces.set_half_span(state["reach"])

        if "legend" in state:
            self.legend_beside_section = bool(state["legend"])

    def current_state(self):
        """The section as it stands, in the shape `read_state` hands back."""

        return {
            "source": source_key(self.session),
            "epsg": self.session.epsg,
            "trace": [[float(x), float(y)] for x, y in self.trace],
            "extent": self.map_view.framing,
            "profiles": int(self.num_profiles),
            "offset": float(self.offset),
            "reach": self.traces.half_span if self.traces is not None else None,
            "exaggeration": float(self.exaggeration),
            "legend": bool(self.legend_beside_section),
        }

    def save_state(self):
        settings = remembered()

        if settings is None:
            return

        settings.setValue(STATE_KEY, json.dumps(self.current_state()))

    def closeEvent(self, event):
        # Saved on the way out rather than as each window moves: the arrangement
        # worth keeping is the one the work ended on, and a window dragged
        # across a screen would otherwise write settings on every frame of it.
        # The same argument covers the trace, which moves a great deal more.
        self.save_geometry()
        self.save_state()

        super().closeEvent(event)

    def _draw_base_map(self):
        self.map_view.draw_base_map()

        axes = self.map_view.axes
        (x0, y0), (x1, y1) = self.trace

        self.trace_line = self.map_view.add_animated(
            axes.add_line(
                Line2D([x0, x1], [y0, y1], color="crimson", linewidth=1.6, zorder=6)
            )
        )
        self.handles = self.map_view.add_animated(
            axes.add_line(
                Line2D(
                    [x0, x1],
                    [y0, y1],
                    linestyle="None",
                    marker="o",
                    markersize=7,
                    markerfacecolor="white",
                    markeredgecolor="crimson",
                    zorder=7,
                )
            )
        )
        self.bundle_lines = self.map_view.add_animated(
            axes.add_line(
                Line2D([], [], color="crimson", linewidth=0.7, alpha=0.5, zorder=5)
            )
        )

        # The number each profile carries in the corner of its panel, put at
        # the start of its line here. Made as the bundle needs them and hidden
        # when it shrinks, never removed: they are registered with the blitting
        # and a removed artist would be drawn from a list that still held it.
        self.profile_numbers = []
        self._number_lines = []

        # Before the draw that follows a zoom or a pan, so the numbers are
        # already where they belong when that draw blits them.
        axes.callbacks.connect("xlim_changed", self._on_map_limits)
        axes.callbacks.connect("ylim_changed", self._on_map_limits)

        # Where the bundle crosses a contact that holds a plane: the section's
        # segments, found on the map, as strike-and-dip symbols with the dip
        # written beside them. One path per verdict, broken by NaN, black for
        # held and grey for loose -- a symbol this small has no room for dashes.
        # The halo is what keeps a black tick legible on a dark unit.
        self.contact_points_held = self.map_view.add_animated(
            axes.add_line(Line2D([], [], **strike_dip_style(held=True)))
        )
        self.contact_points_loose = self.map_view.add_animated(
            axes.add_line(Line2D([], [], **strike_dip_style(held=False)))
        )
        self.dip_labels = []          # pooled, as the profile numbers are
        self._contact_attitudes = []  # (dip direction, dip, verdict) per point

        # The ring that lights a point up when its segment is pointed at in a
        # panel, or the point itself on the map. See `light_contact`.
        self.contact_ring = self.map_view.add_animated(
            axes.add_line(Line2D([], [], linestyle="None", marker="o", markersize=15,
                                 markerfacecolor="none", markeredgecolor=LIT_COLOUR,
                                 markeredgewidth=2.6, zorder=10))
        )
        self._contact_points = []     # (profile index, s, x, y) of every drawn plane
        self._lit = None              # (x, y) of the crossing lit, or None
        self._lit_segments = []       # its highlights in the panels, while lit
        self._lit_refreshers = []     # how to redraw the panels they are on
        self._blinks_left = 0
        self._blink = QtCore.QTimer(self)
        self._blink.setInterval(LIT_BLINK_MS)
        self._blink.timeout.connect(self._blink_tick)

        # The reach drawn where it is decided. A trace is on the map as a thin
        # backdrop line if it was opened as one, but the part of it a plane is
        # held to speak for is not in any layer -- it is the number in the
        # panel, and without this it would be a number with nothing under it.
        self.reach_lines = self.map_view.add_animated(
            axes.add_line(
                Line2D([], [], color="#1f77b4", linewidth=2.2, alpha=0.85, zorder=4)
            )
        )

        # Which end the section starts at, drawn over the handle that grabs it.
        # Without it the trace is a line with two identical ends and reversing
        # it changes nothing anyone can see on the map -- the section panel
        # mirrors, and the map stays exactly as it was.
        self.start_marker = self.map_view.add_animated(
            axes.add_line(
                Line2D(
                    [x0],
                    [y0],
                    linestyle="None",
                    marker="o",
                    markersize=4,
                    markerfacecolor="crimson",
                    markeredgecolor="crimson",
                    zorder=8,
                )
            )
        )

        self._draw_reach()

        self.map_view.refresh_legend()

        # Home is the whole area, not whichever framing the bar first saw --
        # which matters more here than in the other tools, since a run that
        # comes up on a remembered zoom would otherwise have no way back out.
        self.map_view.anchor_home()

    def _legend_handles(self):
        # The section itself is not switchable: it is what the hand is
        # steering, and one dragged invisible is worse than one in the way. The
        # bundle is, because at twenty-five profiles it is a hatch over the map
        # and the middle line is the one being aimed.
        handles = [
            Line2D([], [], color="crimson", linewidth=1.6, label="section"),
            self.map_view.switchable(
                Line2D([], [], color="crimson", linewidth=0.7, alpha=0.5, label="bundle"),
                self.bundle_lines,
            ),
        ]

        if self.traces is not None:
            handles.append(
                self.map_view.switchable(
                    Line2D([], [], color="#1f77b4", linewidth=2.2, label="reach"),
                    self.reach_lines,
                )
            )

        # Switched from here as from the menu, and through the menu: the
        # entry's switch *is* `Section > Show contact planes on the map`, so the
        # two cannot disagree, and what a click leaves is kept between runs as
        # the menu's state is. Listed whenever there is a reading, greyed when
        # off, so that the click that put them away can bring them back.
        if self.contacts is not None:
            switch = (ActionSwitch(self.map_contacts_action), ("contact planes",))

            for held, label in ((True, "contact plane, held"), (False, "contact plane, loose")):
                handle = Line2D([], [], label=label, linestyle="None",
                                marker=_strike_dip_marker(), markersize=11,
                                markeredgewidth=1.6, color=strike_dip_colour(held),
                                markerfacecolor="none")
                handle._gsurf_switch = switch
                handles.append(handle)

        return handles

    # -- interaction ------------------------------------------------------

    def _near(self, x, y, point):
        px, py = self.map_view.display_xy(*point)
        ex, ey = self.map_view.display_xy(x, y)

        return np.hypot(ex - px, ey - py) <= self.HANDLE_RADIUS_PX

    def _on_map_pressed(self, x, y):
        """An end grabbed, or a new trace started where the press landed."""

        for name, ndx in (("start", 0), ("end", 1)):
            if self._near(x, y, self.trace[ndx]):
                self.dragging = name
                return

        # Not on a handle: this is a new section, rubber-banded from here.
        self.trace = [(float(x), float(y)), (float(x), float(y))]
        self.dragging = "end"
        self._redraw_trace()

    def _on_map_dragged(self, x, y):
        if self.dragging is None:
            return

        ndx = 0 if self.dragging == "start" else 1
        self.trace[ndx] = (float(x), float(y))

        self._redraw_trace()
        self.update_single()

    def _on_map_released(self):
        if self.dragging is None:
            return

        self.dragging = None
        self.update_bundle()

    def _redraw_trace(self):
        (x0, y0), (x1, y1) = self.trace

        self.trace_line.set_data([x0, x1], [y0, y1])
        self.handles.set_data([x0, x1], [y0, y1])
        self.start_marker.set_data([x0], [y0])

    def reverse(self):
        """
        Turns the section round: the end it starts from becomes the end it ends on.

        Not cosmetic, and not a move either -- nothing on the ground changes.
        A profile is read from its own start, so the section comes out mirrored:
        the fault that was on the left of the panel is on the right of it. And
        the bundle is laid out from the trace's direction, `Profilers` putting
        half of it to the left of the line and half to the right, so the same
        set of lines comes back indexed the other way and the panels arrive in
        the opposite order down the window. Which is the point of the button: a
        section read against the way the ground is usually drawn reads as a
        structure dipping the wrong way, and the fix is not to redraw it.

        The two ends only swap, so the length cannot change: the fitted axis
        still fits, and this costs one bundle and no rebuild of the panels.
        """

        self.trace = [self.trace[1], self.trace[0]]

        self._redraw_trace()
        self.update_bundle()

    def _on_count_changed(self, value):
        self.num_profiles = int(value)
        self._bundle_reach = None       # the panel count changed: rebuild
        self.update_bundle()

    def _on_exaggeration_changed(self, value):
        self.exaggeration = float(value)
        self._drop_panels()
        self.update_bundle()

    def _drop_panels(self):
        """
        Both canvases thrown away, to be built again on the next frame.

        The exaggeration is the panels' aspect and the height they ask for,
        both settled when a `ProfilesView` is built and left alone by every
        `update` after it -- which is what keeps the blitting background good,
        and why a new number is new panels rather than a redraw.
        """

        import matplotlib.pyplot as plt

        for canvas in (self.single, self.bundle):
            if canvas is None:
                continue

            self.stack.removeWidget(canvas)
            canvas.deleteLater()

            # `ProfilesView` makes its figure through pyplot, which holds on
            # to every one of them until told otherwise.
            plt.close(canvas.view.figure)

        self.single = None
        self.bundle = None
        self._bundle_reach = None

    def _on_offset_changed(self, value):
        self.offset = float(value)
        self.update_bundle()

    def _on_reach_changed(self, value):
        self.traces.set_half_span(None if value <= 0.0 else float(value))

        # The default moved, so every record that was living on it moved too:
        # the panel shows numbers that are now stale until it is told.
        if self.panel is not None:
            self.panel.refresh()

        self.update_bundle()

    # -- the section ------------------------------------------------------

    def _length(self, trace=None):
        (x0, y0), (x1, y1) = self.trace if trace is None else trace

        return float(np.hypot(x1 - x0, y1 - y0))

    def _profilers(self, count, trace=None):
        """The bundle, from the two ends and nothing between them."""

        from geogst.core.geology.profiles.profilers import Profilers
        from geogst.core.geometries.shapes.lines import Ln

        return Profilers.make_parallel_from_line(
            src_trace=Ln(np.asarray(self.trace if trace is None else trace, dtype=float)),
            src_crs=self.session.crs.to_wkt(),
            num_profiles=count,
            offset=self.offset,
        )

    def _section_swath(self):
        """
        The ground the bundle covers right now, or None while there is none.

        Handed to the panel as this method and not as its result, because the
        cut is asked for long after the window was built and against a section
        that has been dragged since.
        """

        if self._length() < 1.0:
            return None

        return section_swath(self.trace, self.num_profiles, self.offset)

    def _grid(self, profilers):
        """
        The DEM crop the sampling reads, reread only when the bundle leaves it.

        Sampling takes its elevations from a grid held in memory, and the
        profiles move; rereading per frame would put a disk read inside the
        loop for a window that almost always still fits.
        """

        from geogst.core.geometries.grids.rasters import Grid
        from geogst.core.geometries.projections.geotransform import GeoTransform

        xs, ys = [], []

        for line in profilers.lines:
            coords = line.coords
            xs.extend([coords[:, 0].min(), coords[:, 0].max()])
            ys.extend([coords[:, 1].min(), coords[:, 1].max()])

        box = (min(xs), min(ys), max(xs), max(ys))

        if self.window is None or not self.window.contains(box):
            margin = max(self.offset, 0.1 * self._length(), 200.0)
            self.window = self.session.dem.window_over(box, margin=margin)

            if self.window is None:
                return None

            self._grid_cache = Grid(
                self.window.data,
                GeoTransform.from_gdal_geotransform(self.window.geotransform),
                self.session.crs.to_wkt(),
            )

        return self._grid_cache

    def _overlay_geometry(self):
        """
        The backdrop layers in the shapes the profiler takes, converted once.

        A section of bare topography with three dip ticks on it is not a
        geological section: the units the line crosses are what the ticks mean
        something against. The backdrop is already reprojected and clipped by
        the session, and it does not move while the trace does, so converting
        it here rather than per frame is the whole of the trick.

        What a layer of one role holds of another is counted and left behind,
        rather than converted into something it is not: a 4 m dangle put in
        with the lines would be drawn across the section as a mapped contact.
        A feature with no geometry at all is counted too -- 5 of the 236
        carbonate units carry none, and the Calabrian CASMEZ sheet 299 -- since
        a row that draws nothing is a thing to know about the layer, not an
        absence to pass over.
        """

        from collections import defaultdict
        from itertools import repeat

        from geogst.core.geometries.shapes.lines import Ln
        from geogst.core.geometries.shapes.polygons import Polygon

        polygons, lines = defaultdict(list), defaultdict(list)
        dropped = defaultdict(int)

        for source in self.session.overlay.sources:
            if source.role not in BACKDROP_ROLES:
                continue

            wanted = VectorSource.GEOMETRY_SUFFIX[source.role]

            # A layer categorised by nothing has no such column: `_categorize`
            # adds it only when there is a field to categorise by. That is not
            # an edge: no field is guessed for a line backdrop, so a fault
            # layer taken as it comes has none, and this used to end the tool
            # here with a KeyError the launcher could only repeat verbatim.
            # Uncategorised, the layer is one category named after itself --
            # which is what its single legend entry has always said.
            if "_gsurf_category" in source.frame.columns:
                categories = source.frame["_gsurf_category"]
            else:
                categories = repeat(source.layer or source.path.stem)

            for category, geometry in zip(categories, source.frame.geometry):
                if geometry is None or geometry.is_empty:
                    dropped["with no geometry"] += 1
                    continue

                parts, skipped = single_parts(geometry, wanted)

                if skipped:
                    dropped[f"not a {wanted.lower()}"] += skipped

                name = str(category)

                for part in parts:
                    if source.role == "lines":
                        lines[name].append(Ln(np.asarray(part.coords)[:, :2]))
                    else:
                        polygons[name].append(
                            Polygon(
                                outer=Ln(np.asarray(part.exterior.coords)[:, :2]),
                                inner=[
                                    Ln(np.asarray(hole.coords)[:, :2])
                                    for hole in part.interiors
                                ],
                            )
                        )

        return dict(polygons), dict(lines), dict(dropped)

    def _compute(self, count, trace=None):
        """
        A GeoProfiles with the topography and whatever was opened on it.

        Along the section's own trace, or along `trace` when one is given --
        which is how a profile is exploded: the one line of the bundle, cut
        again on its own.
        """

        from geogst.core.geology.profiles.geoprofiles import GeoProfiles

        if self._length(trace) < 1.0:
            return None, "the section has no length yet"

        profilers = self._profilers(count, trace)
        grid = self._grid(profilers)

        if grid is None:
            return None, "the section is off the DEM"

        wkt = self.session.crs.to_wkt()
        geoprofiles = GeoProfiles(profilers=list(profilers), crs=wkt)

        err = geoprofiles.sample_grid(grid)
        if err:
            return None, str(err)

        if self.traces is not None and self.traces.records:
            err = geoprofiles.intersect_lines_with_attitudes(lines=self.traces.records)
            if err:
                return None, str(err)

        if self.polygons:
            err = geoprofiles.intersect_polygons(polygons=self.polygons, polygons_crs=wkt)
            if err:
                return None, str(err)

        if self.lines:
            err = geoprofiles.intersect_lines(lines=self.lines, lines_crs=wkt)
            if err:
                return None, str(err)

        return geoprofiles, None

    def _reach(self):
        """The longest section this map can hold: its diagonal."""

        left, bottom, right, top = self.session.bounds

        return float(np.hypot(right - left, top - bottom))

    def _dem_z_window(self):
        """Everything the DEM holds, with room above and below."""

        low, high = self.session.dem.z_range

        return float(low) - Z_MARGIN, float(high) + Z_MARGIN

    @staticmethod
    def section_z_window(geoprofiles):
        """
        The elevation window a drawn section is fitted to, or None.

        Over every profile of the bundle at once, so that the panels share one
        window and a unit that sits higher in one profile than the next reads
        as higher. None when there is no elevation at all to fit -- a section
        entirely over the DEM's nodata -- and the DEM's window is used instead.
        """

        try:
            low, high = float(geoprofiles.z_min()), float(geoprofiles.z_max())
        except (TypeError, ValueError):
            return None

        if not (np.isfinite(low) and np.isfinite(high)):
            return None

        pad = max(SECTION_Z_PAD, 0.1 * (high - low))

        low = np.floor((low - pad) / SECTION_Z_PAD) * SECTION_Z_PAD
        high = np.ceil((high + pad) / SECTION_Z_PAD) * SECTION_Z_PAD

        return float(low), float(high)

    def _axis_params(self, s_max, exaggeration=None, z_window=None):
        """
        The window the panels keep, said outright rather than autoscaled.

        Both axes, because the first section drawn is rarely the longest and
        `ProfilesView` settles its window on the first frame. Elevation is the
        DEM's whole range unless a window is given: that is what the panel a
        drag draws in needs, since the hand may take the line anywhere on the
        map, while the bundle and an exploded profile -- drawn once the hand
        has stopped -- are given their own relief. Distance is whatever the
        caller can promise.
        """

        from geogst.plots.parameters import AxisPlotParams

        low, high = self._dem_z_window() if z_window is None else z_window

        return AxisPlotParams(
            z_min=low,
            z_max=high,
            s_min=0.0,
            s_max=s_max,
            vertical_exaggeration=(
                self.exaggeration if exaggeration is None else exaggeration
            ),
        )

    def _polygon_colors(self, with_hidden=False):
        """
        The colour of each unit, so that the section is drawn in the map's.

        Handed over, the library uses them; withheld, it spreads a hue ramp of
        its own over whatever it was given -- and the map above was meanwhile
        colouring the same units from a different wheel entirely. Two palettes,
        neither wrong on its own, disagreeing about the one thing a section and
        the map over it have in common. This is the whole of the fix, and it
        applies whether or not the colours came from a QGIS project.

        Every unit in the window, not the ones the current trace happens to
        cross: the library paints an unknown category red, and a palette that
        changed as the trace moved would repaint the section under the hand
        moving it. All of them, however many there are -- a sheet's worth is
        scores, and what that costs is a dict of tuples.

        Which is why the legend goes with it. The library reads a palette this
        wide as a legend that wide, and settles it at build: the section panel
        would carry the names of units the trace has since been dragged away
        from. The map above is doing the dragging and has the same colours in
        its own legend, cut and switchable; the one beside the section is
        built per frame from what is crossed (see `SectionLegend`).

        A category switched off -- in this legend or the map's, the state being
        the layer's -- is handed over as `"none"`, which draws it in no colour
        at all and leaves the topography under it to be read. Asked for
        `with_hidden`, it is the colour the unit would have, which is what its
        entry in the legend shows, greyed.
        """

        colors = {}

        for source in self.session.overlay.sources:
            if source.role != "polygons":
                continue

            for value, colour in source.colors.items():
                if not with_hidden and value in source.hidden:
                    colour = "none"

                colors[str(value)] = colour

        return colors

    def _view_for(
        self, geoprofiles, s_max, exaggeration=None, first_profile_ndx=0, z_window=None
    ):
        from geogst.plots.profiles import ProfilesView

        view = ProfilesView(
            geoprofiles,
            axis_params=self._axis_params(s_max, exaggeration, z_window),
            first_profile_ndx=first_profile_ndx,
            height=1.6,
            line_attitudes_intersections=_dock_style(),
            line_intersections=_crossing_style(),
            polygon_intersections=self._polygon_colors(),
            polygon_intersections_legend=False,
        )

        # The view draws its first frame while building, and an exploded
        # profile is never redrawn after that: its contact planes go on here.
        self.draw_contacts(view, geoprofiles)

        return view

    def _canvas_for(self, geoprofiles, s_max, z_window=None):
        """A section canvas, its panels as tall as the exaggeration asks."""

        low, high = self._dem_z_window() if z_window is None else z_window

        # The viewport and not the window: what the panels get is what is left
        # once the legend and the scroll bar have taken theirs. Before the
        # window is up it is a hundred pixels of nothing, and the width it
        # will come up at is the better guess.
        width = self.section_scroll.viewport().width()

        if not self.section_window.isVisible() or width < 200:
            width = SECTION_WINDOW_PX[0] - SECTION_LEGEND_PX

        panel_px = panel_height_px(
            width,
            s_max,
            high - low,
            self.exaggeration,
        )

        canvas = SectionCanvas(
            self._view_for(geoprofiles, s_max, z_window=z_window),
            panel_px=panel_px,
            decorate=self.draw_contacts,
        )
        canvas.canvas.mpl_connect("button_press_event", self._on_section_pressed)
        canvas.canvas.mpl_connect(
            "motion_notify_event", lambda event, c=canvas: self._on_section_hover(event, c)
        )
        canvas.canvas.mpl_connect("figure_leave_event", self._on_section_leave)

        return canvas

    # -- the units: switched, recoloured, named under the cursor ------------

    def _on_unit_toggled(self, switch):
        source_ndx, value = switch
        self.session.overlay.sources[source_ndx].toggle((value,))
        self.map_view.categories_edited()

    def _on_unit_recolour(self, switch):
        """Another colour for a unit, the way the map's legend gives one."""

        source_ndx, value = switch
        source = self.session.overlay.sources[source_ndx]

        self.map_view.recolour_category(source, value, parent=self.section_window)

    def _on_unit_restore(self, switch):
        source_ndx, value = switch
        self.map_view.restore_category(self.session.overlay.sources[source_ndx], value)

    def _restyle_section(self, *_):
        """
        The panels redrawn in the palette as it now stands.

        Redrawn, not rebuilt: the palette is drawn with the data, so the
        panels, their background and their size all stay, and a unit switched
        off costs what a frame of a drag costs. The panel not on show takes
        the palette too and draws in it next time it is used; the exploded
        profiles are rebuilt, there being one panel in each.
        """

        palette = self._polygon_colors()

        for canvas in (self.single, self.bundle):
            if canvas is not None:
                canvas.view.restyle_polygons(palette)

        current = self.stack.currentWidget()
        shown = None

        if current is self.bundle and self.geoprofiles is not None:
            shown = self.geoprofiles
        elif current is self.single and self._single_geoprofiles is not None:
            shown = self._single_geoprofiles

        if shown is not None:
            current.redraw(shown)
            self._refresh_section_legend(shown)

        for window in list(self.exploded):
            window.restyle()

    def _unit_names(self):
        """Each unit's name as the legends spell it, and its layer's."""

        names = {}

        for source in self.session.overlay.sources:
            if source.role != "polygons":
                continue

            heading = source.layer or source.path.stem

            for value in source.category_order or [heading]:
                names[str(value)] = (source._legend_label(value, width=60), heading)

        return names

    def describe_unit(self, geoprofile, s, z, ax, which):
        """
        The body the section is drawn in at `s`, if the cursor is on it.

        Looked up in the intersections and not asked of the artists. A sheet
        crossed by a bundle is a few thousand coloured stretches, each its own
        Line2D, and asking each whether it contains the cursor on every move
        of the mouse is the slow way to an answer the numbers already hold: a
        unit is a run of distances along the profile, and the cursor is one
        distance. A switched-off unit is not answered for -- it is not drawn.
        """

        topography = geoprofile.topo_profile

        if topography is None or s is None or z is None:
            return None

        along, heights = topography.s_arr(), topography.z_arr()

        if not len(along) or not along[0] <= s <= along[-1]:
            return None

        ground = float(np.interp(s, along, heights))

        if not np.isfinite(ground):
            return None

        _, cursor_px = ax.transData.transform((s, z))
        _, ground_px = ax.transData.transform((s, ground))

        if abs(cursor_px - ground_px) > HOVER_PX:
            return None

        palette = self._polygon_colors()

        for part in geoprofile.polygons_intersections or ():
            for element in part:
                if palette.get(str(element.id)) == "none":
                    continue

                for stretch in element.arrays:
                    if len(stretch) < 2:
                        continue

                    start, end = min(stretch[0], stretch[1]), max(stretch[0], stretch[1])

                    if start <= s <= end:
                        name, layer = self._unit_names().get(
                            str(element.id), (str(element.id), "")
                        )

                        return (
                            f"{name}\n{layer}\n"
                            f"{start / 1000.0:.2f} - {end / 1000.0:.2f} km along "
                            f"{which}, ground at {ground:.0f} m"
                        )

        return None

    def _on_section_leave(self, _event):
        hide_unit_tip()

        if self._lit is not None:
            self.clear_lit()

    def _on_section_hover(self, event, canvas):
        if event.inaxes is None or canvas is not self.stack.currentWidget():
            hide_unit_tip()
            return

        axes = canvas.view.axes

        if event.inaxes not in axes:
            hide_unit_tip()
            return

        ndx = axes.index(event.inaxes)

        if canvas is self.bundle:
            geoprofiles = self.geoprofiles
            count = len(axes)
            if count == 1:
                which = "the trace"
            else:
                which = f"profile {ndx + 1} of {count}" + (
                    " (the trace)" if ndx == count // 2 else ""
                )
        else:
            geoprofiles = self._single_geoprofiles
            which = "the trace"

        if geoprofiles is None or ndx >= geoprofiles.num_profiles():
            hide_unit_tip()
            return

        mark = self.find_contact_mark(
            geoprofiles, ndx, event.xdata, event.ydata, event.inaxes
        )

        # Its place on the map lit up with it -- from the bundle only, whose
        # profile numbers are the map's.
        if mark is not None and canvas is self.bundle:
            self.light_contact(ndx, mark[1])
        elif self._lit is not None:
            self.clear_lit()

        text = (
            contact_tip(*mark) if mark is not None
            else self.describe_unit(
                geoprofiles[ndx], event.xdata, event.ydata, event.inaxes, which
            )
        )
        show_unit_tip(text, canvas.canvas)

    # -- one profile on its own --------------------------------------------

    def _on_section_pressed(self, event):
        """A double-click on a panel of the bundle explodes that profile."""

        if not event.dblclick or self.bundle is None:
            return

        if self.stack.currentWidget() is not self.bundle:
            return

        axes = self.bundle.view.axes

        if event.inaxes in axes:
            self.explode(axes.index(event.inaxes))

    def _fill_explode_menu(self):
        self.explode_menu.clear()

        count = 0 if self.geoprofiles is None else self.geoprofiles.num_profiles()

        if count == 0:
            action = self.explode_menu.addAction("no bundle drawn")
            action.setEnabled(False)
            return

        for ndx in range(count):
            text = f"Profile {ndx + 1}"

            if count > 1 and ndx == count // 2:
                text += "  (the trace)"

            action = self.explode_menu.addAction(text)
            action.triggered.connect(lambda _=False, ndx=ndx: self.explode(ndx))

    def explode(self, ndx):
        """
        Profile `ndx` of the bundle as it stands, in a window of its own.

        Cut again along its own line rather than lifted out of the bundle:
        a `ProfilesView` draws a GeoProfiles, the bundle's is nine profiles,
        and the one line costs a twentieth of a second to sample anew.

        A Qt slot, so nothing may leave it as an exception -- under PyQt6
        that is an abort and not a message. What goes wrong is said instead.
        """

        if self.geoprofiles is None:
            return

        lines = self.geoprofiles.profilers.lines

        if not 0 <= ndx < len(lines):
            return

        coords = lines[ndx].coords
        trace = [tuple(coords[0, :2]), tuple(coords[-1, :2])]

        try:
            geoprofiles, problem = self._compute(1, trace)
        except Exception as error:      # noqa: BLE001 -- a slot; see above
            geoprofiles, problem = None, str(error)

        if geoprofiles is None:
            QtWidgets.QMessageBox.warning(
                self.section_window, "Profile not exploded", problem
            )
            return

        s_max = self._length(trace) * 1.02
        z_window = self.section_z_window(geoprofiles)

        def make_view(exaggeration):
            return self._view_for(
                geoprofiles,
                s_max,
                exaggeration=exaggeration,
                first_profile_ndx=ndx,
                z_window=z_window,
            )

        count = len(lines)
        (x0, y0), (x1, y1) = trace

        title = (
            f"gSurf - profile {ndx + 1} of {count} - "
            f"{self._length(trace) / 1000.0:.2f} km from "
            f"{x0:.0f}, {y0:.0f} to {x1:.0f}, {y1:.0f}"
        )

        def describe(ax, s, z):
            return self.describe_contact(geoprofiles, 0, s, z, ax) or self.describe_unit(
                geoprofiles[0], s, z, ax, f"profile {ndx + 1} of {count}"
            )

        window = ExplodedProfile(
            title, make_view, self.exaggeration, describe=describe,
            light=self._on_exploded_hover,
            unlight=lambda: self.clear_lit() if self._lit is not None else None,
            parent=self,
        )

        # What `light_at` asks it: the one line it was cut along, and whether
        # that crosses a contact at a given point.
        window.geoprofiles = geoprofiles

        self.exploded.append(window)
        window.destroyed.connect(
            lambda _=None, window=window: self.exploded.remove(window)
            if window in self.exploded else None
        )

        window.show()

    # -- the planes the contacts hold ---------------------------------------

    def _ask_to_read_contacts(self):
        """The menu entry: which layer, which units are not bodies, then read."""

        sources = [
            (ndx, source) for ndx, source in enumerate(self.session.overlay.sources)
            if source.role == "polygons"
        ]

        if not sources:
            return

        previous = self.contacts_source
        dialog = ContactsDialog(
            sources, previous=previous, settings=self.contacts_store,
            lines=self.typed_line_sources(), parent=self,
        )

        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return

        source_ndx, excluded = dialog.choice()
        lines_ndx = dialog.line_choice()
        source = self.session.overlay.sources[source_ndx]

        progress = QtWidgets.QProgressDialog(
            "Reading the plane each contact holds...", "Stop", 0, 100, self
        )
        progress.setWindowTitle("Contacts")
        progress.setWindowModality(QtCore.Qt.WindowModality.ApplicationModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)

        def tick(done, total):
            if total and done % max(1, total // 200) == 0:
                progress.setMaximum(total)
                progress.setValue(done)
                QtWidgets.QApplication.processEvents()

            return not progress.wasCanceled()

        # A slot: under PyQt6 an exception leaving it is an abort, not a message.
        try:
            message = self.read_contacts(
                source_ndx, excluded, progress=tick, lines_ndx=lines_ndx
            )
        except Exception as error:      # noqa: BLE001 -- a slot; see above
            message = f"the contacts could not be read: {error}"
        finally:
            progress.close()

        title = source.layer or source.path.stem
        QtWidgets.QMessageBox.information(self, f"Contacts of {title}", message)

    def typed_line_sources(self):
        """The line layers that say what each line is: `[(index, source)]`."""

        return [
            (ndx, source) for ndx, source in enumerate(self.session.overlay.sources)
            if source.role == "lines" and source.frame is not None
            and "_gsurf_category" in source.frame.columns
        ]

    def read_contacts(self, source_ndx, excluded=(), progress=None, lines_ndx=None):
        """
        Read the contacts of one polygon layer and draw their planes. Says what came of it.

        Split from the dialog so that a check can call it. A run that was
        stopped is thrown away whole, for the reason `apply_fit` gives: what
        was read by then is the head of the layer, not a sample of it, and a
        section drawn off it would show planes on some contacts and silence on
        others for no reason a reader could see.

        **Read once, then kept.** A finished reading is written to the cache
        (`contacts_cache_dir`) under the key of what it was read from, and the
        same layer, units, lines and DEM asked for again are loaded from there
        instead of read again -- the answer would be the same, and on a sheet
        it is ten seconds against a few hundred milliseconds. Any of them
        changed on disk changes the key, and the reading is done afresh.
        """

        from gsurf.contacts import ContactNetwork, keep_exclusions, load_network, save_network

        source = self.session.overlay.sources[source_ndx]
        frame = source.frame

        if "_gsurf_category" not in frame.columns:
            return (
                "this layer is not categorised, so it is one unit and has no "
                "contacts: open it with the column that names its units"
            )

        # The line layer that types the contacts, when one is named: each
        # plane is then said to be on a fault or on a stratigraphic contact,
        # as the sheet maps the line at that point.
        lines = line_column = None

        if lines_ndx is not None:
            lines = self.session.overlay.sources[lines_ndx].frame
            line_column = "_gsurf_category"

        key, kept_at = self._contacts_key(source_ndx, excluded, lines_ndx)
        network = load_network(kept_at, key, lines, line_column) if kept_at else None
        saved_note = ""

        if network is not None:
            saved_note = (
                f"\n\nLoaded from the reading kept from last time "
                f"(it took {network.seconds:.0f} s then); the layer, the units "
                f"left out, the lines and the DEM are all as they were."
            )
        else:
            stopped = []

            def relay(done, total):
                if progress is None or progress(done, total) is not False:
                    return True

                stopped.append(True)
                return False

            network = ContactNetwork.build(
                frame, "_gsurf_category", self.session.dem,
                exclude=sorted(excluded), lines=lines, line_column=line_column,
                progress=relay,
            )

            if stopped:
                return "stopped: nothing was kept, and the section is as it was"

            if kept_at is not None:
                try:
                    save_network(network, kept_at, key)
                except OSError as error:
                    saved_note = f"\n\nNot kept for next time: {error}"

        self._take_contacts(network, source_ndx, excluded, lines_ndx)

        # Kept on a read that finished, not on the dialog's OK: a choice that
        # was stopped half-way has not been seen to give anything yet.
        keep_exclusions(
            source.path, source.layer, source.category_field,
            excluded, {str(v) for v in frame["_gsurf_category"].dropna()},
            self.contacts_store,
        )
        self._remember_last_contacts(source_ndx, excluded, lines_ndx)

        return (
            f"{network.describe()}.\n\n"
            f"{len(excluded)} unit(s) left out as not being bodies. A plane is "
            f"drawn solid where the stretch of contact holds one, dashed where "
            f"it is loose, and not at all where the contact runs too straight "
            f"over the ground to fix one." + saved_note
        )

    def _take_contacts(self, network, source_ndx, excluded, lines_ndx, fresh=True):
        """
        A network made the one the section draws.

        `fresh` is a reading somebody has just asked for, and it is switched
        on wherever it was off: asking for the planes and getting a section
        without them would read as the reading having failed. Put back on
        opening, it comes up as it was left -- off, if that is how it was left.
        """

        self.contacts = network
        self.contacts_source = (source_ndx, tuple(sorted(excluded)), lines_ndx)

        for action in (self.show_contacts_action, self.map_contacts_action):
            action.setEnabled(True)

        # Blocked, so that setting both does not redraw twice; the redraw below
        # does it once, and the switches are written once with it.
        with _silent_signals(self.show_contacts_action, self.map_contacts_action):
            if fresh:
                self.contacts_shown = self.contacts_on_map = True

            self.show_contacts_action.setChecked(self.contacts_shown)
            self.map_contacts_action.setChecked(self.contacts_on_map)

        self._keep_contact_switches()
        self.map_view.refresh_legend()
        self._redraw_contacts()

    def restore_contact_switches(self):
        """Whether the planes were left on, in the sections and on the map."""

        if self.contacts_store is None:
            return

        self.contacts_shown = bool(
            self.contacts_store.value(CONTACTS_SHOWN_KEY, True, type=bool)
        )
        self.contacts_on_map = bool(
            self.contacts_store.value(CONTACTS_ON_MAP_KEY, True, type=bool)
        )

    def _keep_contact_switches(self):
        if self.contacts_store is None:
            return

        self.contacts_store.setValue(CONTACTS_SHOWN_KEY, self.contacts_shown)
        self.contacts_store.setValue(CONTACTS_ON_MAP_KEY, self.contacts_on_map)

    def _contacts_key(self, source_ndx, excluded, lines_ndx):
        """
        What a reading depends on, and the file it is kept in: `(key, path or None)`.

        Every input, by its file and when that file last changed: the polygons,
        the typed lines, the DEM. The units left out, the projection and the
        area the session clipped the layers to. And the rules -- the lever
        floor, the snap, the window lengths -- so that a reading made under
        other ones is not mistaken for this one; `FORMAT_VERSION` covers what
        these numbers do not.

        Passed through JSON once, so that it compares equal to the copy the
        file holds: a tuple here would be a list there.
        """

        import hashlib

        from gsurf.contacts import MIN_LEVER, SNAP
        from gsurf.traces import DEFAULT_SWEEP

        def layer(ndx):
            if ndx is None:
                return None

            source = self.session.overlay.sources[ndx]

            return [*file_stamp(source.path), source.layer or "", source.category_field or ""]

        key = json.loads(json.dumps(dict(
            polygons=layer(source_ndx),
            excluded=sorted(str(v) for v in excluded),
            lines=layer(lines_ndx),
            dem=file_stamp(self.session.dem.path),
            crs=self.session.crs.to_wkt(),
            bounds=list(self.session.bounds),
            min_lever=MIN_LEVER,
            snap=SNAP,
            sweep=list(DEFAULT_SWEEP),
        )))

        if self.contacts_cache is None:
            return key, None

        name = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()

        return key, Path(self.contacts_cache) / f"{name}.npz"

    def _remember_last_contacts(self, source_ndx, excluded, lines_ndx):
        """Which reading to put back when the tool next opens."""

        if self.contacts_store is None:
            return

        def layer(ndx):
            if ndx is None:
                return None

            source = self.session.overlay.sources[ndx]

            return [str(Path(source.path).resolve()), source.layer or "",
                    source.category_field or ""]

        self.contacts_store.setValue(LAST_CONTACTS_KEY, json.dumps(dict(
            polygons=layer(source_ndx),
            excluded=sorted(str(v) for v in excluded),
            lines=layer(lines_ndx),
        )))

    def reload_contacts(self):
        """
        The last reading put back, if this session has its layers. True if it was.

        Only from the cache, never by reading: opening the tool must not start
        ten seconds of work nobody asked for this time. Silent when the layers
        are not open, or anything they were read from has changed -- the menu
        entry is still there, and says what it will do.
        """

        if self.contacts_store is None or self.contacts_cache is None:
            return False

        try:
            last = json.loads(self.contacts_store.value(LAST_CONTACTS_KEY, "") or "{}")
        except (TypeError, ValueError):
            return False

        def find(wanted, role):
            if not wanted:
                return None

            for ndx, source in enumerate(self.session.overlay.sources):
                here = [str(Path(source.path).resolve()), source.layer or "",
                        source.category_field or ""]

                if source.role == role and here == wanted:
                    return ndx

            return -1

        source_ndx = find(last.get("polygons"), "polygons")
        lines_ndx = find(last.get("lines"), "lines")

        if source_ndx in (None, -1) or lines_ndx == -1:
            return False

        from gsurf.contacts import load_network

        excluded = last.get("excluded") or []
        key, kept_at = self._contacts_key(source_ndx, excluded, lines_ndx)

        lines = line_column = None

        if lines_ndx is not None:
            lines = self.session.overlay.sources[lines_ndx].frame
            line_column = "_gsurf_category"

        try:
            network = load_network(kept_at, key, lines, line_column)
        except Exception:       # noqa: BLE001 -- a convenience; never stop the tool opening
            network = None

        if network is None:
            return False

        self._take_contacts(network, source_ndx, excluded, lines_ndx, fresh=False)

        return True

    def _show_contacts(self, shown):
        self.contacts_shown = bool(shown)
        self._keep_contact_switches()
        self._redraw_contacts()

    def _show_contacts_on_map(self, shown):
        self.contacts_on_map = bool(shown)
        self._keep_contact_switches()
        self.map_view.refresh_legend()
        self._redraw_contacts()

    def _redraw_contacts(self):
        """The panel on show redrawn, the exploded profiles rebuilt, the map's points moved."""

        if self.geoprofiles is not None:
            self._draw_contact_points(self.geoprofiles)
            self.map_view.blit()

        current = self.stack.currentWidget()

        if current is self.bundle and self.geoprofiles is not None:
            current.redraw(self.geoprofiles)
            self._refresh_section_legend(self.geoprofiles)
        elif current is self.single and self._single_geoprofiles is not None:
            current.redraw(self._single_geoprofiles)
            self._refresh_section_legend(self._single_geoprofiles)

        for window in list(self.exploded):
            window.restyle()

    def contact_crossings(self, geoprofiles):
        """
        Per profile, where it crosses a contact: `[[(s, answer), ...], ...]`.

        Every crossing, answered or not -- the drawing keeps the answered
        ones, and the legend says how many of how many.
        """

        if self.contacts is None or geoprofiles is None:
            return []

        out = []

        for line in geoprofiles.profilers.lines:
            coords = line.coords
            out.append([
                (s, answer)
                for s, _x, _y, answer in self.contacts.crossings(coords[0], coords[-1])
            ])

        return out

    def contact_marks(self, geoprofiles, ndx, ax):
        """
        The contact planes of profile `ndx` as drawn on `ax`: `[(answer, s, z, xs, zs)]`.

        One place for the geometry, which two things need and must agree on:
        the drawing, and the hover that says what a segment is. A segment the
        tooltip measured differently from the one on screen would answer for
        empty air beside it.

        Only the crossings that are drawn -- held or loose. The segment runs at
        the apparent dip the plane has in this profile, off the profile's own
        two ends, in the grid north the plane was read in.
        """

        if self.contacts is None or not self.contacts_shown:
            return []

        geoprofile = geoprofiles[ndx]
        topography = geoprofile.topo_profile

        if topography is None:
            return []

        coords = geoprofiles.profilers.lines[ndx].coords
        azimuth = section_azimuth(coords[0], coords[-1])
        aspect = ax.get_aspect()
        exaggeration = float(aspect) if isinstance(aspect, (int, float)) else 1.0
        reach = geoprofile.length_2d() * CONTACT_SEGMENT_SHARE / 2.0

        out = []

        for s, _x, _y, answer in self.contacts.crossings(coords[0], coords[-1]):
            if answer is None or answer.verdict == "line":
                continue

            z = float(topography.z_linear_interpol(s))
            xs, zs = contact_segment(
                s, z, answer.dip_direction, answer.dip, azimuth, reach, exaggeration
            )
            out.append((answer, s, z, xs, zs))

        return out

    def draw_contacts(self, view, geoprofiles):
        """
        The contact planes onto the panels of `view`, as the view's own data.

        Solid where the contact holds, dashed where it is loose. Black on a
        white halo, because it lies over units of every colour and has to read
        on all of them.

        **All the halos of a panel, then all the lines, then all the dots.**
        Each segment carried its own halo as a path effect, and a path effect
        is drawn with its line: so the next segment's halo went down *over* the
        last one's black, and where two crossings were close a held plane came
        out cut into pieces -- dashed, which is the symbol for loose. Three
        passes put every white under every black. Order and not `zorder`,
        because `SectionCanvas` blits the artists in the order the axes hold
        them and does not sort them.

        The halo is solid under a dashed line too, so the dashes are black on
        white rather than black on whatever unit is underneath.
        """

        if self.contacts is None or not self.contacts_shown:
            return

        for ndx, ax in enumerate(view.axes):
            marks = self.contact_marks(geoprofiles, ndx, ax)

            for _answer, _s, _z, xs, zs in marks:
                ax.plot(
                    xs, zs, color="white", alpha=0.85, linewidth=3.4,
                    solid_capstyle="round",
                )

            for answer, _s, _z, xs, zs in marks:
                ax.plot(
                    xs, zs,
                    color="black",
                    linewidth=1.6,
                    linestyle="-" if answer.verdict == "held" else "--",
                    solid_capstyle="round",
                )

            # Edged rather than haloed: a halo on the dot would be a white disc
            # over the middle of its own segment.
            for _answer, s, z, _xs, _zs in marks:
                ax.plot(
                    [s], [z], marker="o", markersize=4.0, color="black",
                    markeredgecolor="white", markeredgewidth=0.8, linestyle="None",
                )

    def describe_contact(self, geoprofiles, ndx, s, z, ax):
        """
        The contact plane under the cursor, said in full, or None.

        Measured in pixels from the segment as drawn, as `describe_unit`
        measures from the ground: the hand points at what it sees, and a
        segment at an exaggeration of five is not where its metres would put
        it at one. The nearest segment within `HOVER_PX` answers.

        Asked before the unit, because a segment lies over the ground and the
        two would otherwise compete for the same pixels -- and the plane is
        the more particular thing to have pointed at.
        """

        mark = self.find_contact_mark(geoprofiles, ndx, s, z, ax)

        if mark is None:
            return None

        answer, at, ground, xs, zs = mark

        return contact_tip(answer, at, ground, xs, zs)

    def find_contact_mark(self, geoprofiles, ndx, s, z, ax):
        """The drawn segment under the cursor at `(s, z)` on `ax`, or None."""

        if s is None or z is None or geoprofiles is None:
            return None

        cursor = np.asarray(ax.transData.transform((s, z)))
        best = None

        for mark in self.contact_marks(geoprofiles, ndx, ax):
            _, _, _, xs, zs = mark
            a = np.asarray(ax.transData.transform((xs[0], zs[0])))
            b = np.asarray(ax.transData.transform((xs[1], zs[1])))
            distance = point_to_segment_px(cursor, a, b)

            if distance <= HOVER_PX and (best is None or distance < best[0]):
                best = (distance, mark)

        return None if best is None else best[1]

    # -- a plane lit in both places at once -------------------------------

    def light_contact(self, ndx, s):
        """Light the plane at `s` on profile `ndx` of the bundle, wherever else it is drawn too."""

        point = next(
            ((x, y) for n, at, x, y in self._contact_points
             if n == ndx and abs(at - s) < 0.5),
            None,
        )

        if point is not None:
            self.light_at(*point)

    def light_at(self, x, y):
        """
        Light up the plane crossed at `(x, y)`: its mark on the map, its segment in every panel.

        Lit by where it is and not by which profile it was pointed at on,
        because the same crossing is drawn in several places that number their
        profiles differently: the bundle, and every exploded profile that runs
        through it -- a snapshot, cut along one of the bundle's lines as it
        was, and still showing it after the bundle has moved on. Each is asked
        whether it crosses a contact here, and each that does lights it.

        Blinked three times on the way in: a ring appearing somewhere on a map
        the eye is not on is easy to miss, and a blink is what pulls the eye
        across from the other window. Then it stays lit until the cursor moves off.
        """

        key = (round(float(x), 1), round(float(y), 1))

        if key == self._lit:
            return

        self.clear_lit(redraw=False)
        self._lit = key
        self.contact_ring.set_data([x], [y])

        def near(px, py):
            return abs(px - x) < 0.5 and abs(py - y) < 0.5

        def mark_at(geoprofiles, ndx, ax, at):
            return next(
                (m for m in self.contact_marks(geoprofiles, ndx, ax) if abs(m[1] - at) < 0.5),
                None,
            )

        # The bundle, while it is on show: blitted, so the highlight is
        # animated and drawn by `SectionCanvas.refresh`.
        if self.bundle is not None and self.stack.currentWidget() is self.bundle:
            for ndx, at, px, py in self._contact_points:
                if near(px, py) and ndx < len(self.bundle.view.axes):
                    ax = self.bundle.view.axes[ndx]
                    mark = mark_at(self.geoprofiles, ndx, ax, at)

                    if mark is not None:
                        self._add_lit(ax, mark, self.bundle.refresh, animated=True)

        # Every exploded profile: drawn the ordinary way, with its own toolbar.
        for window in list(self.exploded):
            if window.view is None or getattr(window, "geoprofiles", None) is None:
                continue

            ax = window.view.axes[0]
            coords = window.geoprofiles.profilers.lines[0].coords

            for at, px, py, answer in self.contacts.crossings(coords[0], coords[-1]):
                if answer is not None and near(px, py):
                    mark = mark_at(window.geoprofiles, 0, ax, at)

                    if mark is not None:
                        self._add_lit(ax, mark, window.canvas.draw_idle, animated=False)

        self._blinks_left = 2 * LIT_BLINKS
        self._blink.start()
        self._show_lit()

    def _add_lit(self, ax, mark, refresh, animated):
        _, _, _, xs, zs = mark
        (artist,) = ax.plot(
            xs, zs, color=LIT_COLOUR, linewidth=5.0, alpha=0.65,
            solid_capstyle="round", animated=animated,
        )
        self._lit_segments.append(artist)

        if refresh not in self._lit_refreshers:
            self._lit_refreshers.append(refresh)

    @property
    def _lit_segment(self):
        """The bundle's highlight, if it has one; the first, else."""

        return self._lit_segments[0] if self._lit_segments else None

    def clear_lit(self, redraw=True):
        """Nothing lit, anywhere."""

        self._blink.stop()
        self._lit = None
        self.contact_ring.set_data([], [])

        for artist in self._lit_segments:
            # Gone already if its panel has been redrawn since: the view's
            # `update` takes every artist off its axes.
            if artist.axes is not None:
                artist.remove()

        self._lit_segments = []

        if redraw:
            self._show_lit()

        self._lit_refreshers = []

    def _blink_tick(self):
        self._blinks_left -= 1
        shown = self._blinks_left % 2 == 0 or self._blinks_left <= 0

        self.contact_ring.set_visible(shown)

        for artist in self._lit_segments:
            artist.set_visible(shown)

        if self._blinks_left <= 0:
            self._blink.stop()

        self._show_lit()

    def _show_lit(self):
        self.map_view.blit()

        for refresh in list(self._lit_refreshers):
            # An exploded window closed while lit has taken its canvas with it.
            try:
                refresh()
            except RuntimeError:
                self._lit_refreshers.remove(refresh)

    def _on_exploded_hover(self, window, ax, s, z):
        """The cursor over an exploded profile: a segment under it lights its plane everywhere."""

        mark = self.find_contact_mark(window.geoprofiles, 0, s, z, ax)

        if mark is None:
            if self._lit is not None:
                self.clear_lit()
            return

        coords = window.geoprofiles.profilers.lines[0].coords

        for at, x, y, _answer in self.contacts.crossings(coords[0], coords[-1]):
            if abs(at - mark[1]) < 0.5:
                self.light_at(x, y)
                return

    def _on_map_hover(self, x, y):
        """
        A drawn plane's point under the cursor: light it, and say what it is.

        Within `HOVER_PX` on screen, the nearest; only while the points are on
        the map, and never while a handle is being dragged.
        """

        if (
            x is None or self.dragging or self.contacts is None
            or not self.contacts_on_map or not self._contact_points
        ):
            self._map_hover_off()
            return

        cursor = np.asarray(self.map_view.display_xy(x, y))
        best = None

        for ndx, s, px, py in self._contact_points:
            distance = float(np.hypot(*(np.asarray(self.map_view.display_xy(px, py)) - cursor)))

            if distance <= HOVER_PX and (best is None or distance < best[0]):
                best = (distance, ndx, s)

        if best is None:
            self._map_hover_off()
            return

        _, ndx, s = best
        self.light_contact(ndx, s)

        text = self.describe_point(ndx, s)
        show_unit_tip(text, self.map_view.canvas)

    def _map_hover_off(self):
        if self._lit is not None:
            self.clear_lit()
            hide_unit_tip()

    def describe_point(self, ndx, s):
        """The tooltip of the plane at `s` on profile `ndx`, as the panel would say it."""

        if self.bundle is None or self.geoprofiles is None or ndx >= len(self.bundle.view.axes):
            return None

        ax = self.bundle.view.axes[ndx]

        for answer, at, ground, xs, zs in self.contact_marks(self.geoprofiles, ndx, ax):
            if abs(at - s) < 0.5:
                return f"profile {ndx + 1}\n" + contact_tip(answer, at, ground, xs, zs)

        return None

    # -- what the panels are showing, said beside them --------------------

    def _refresh_section_legend(self, geoprofiles):
        """
        The legend brought up to what has just been drawn, if it is on show.

        Hidden it is not computed either: the walk over the intersections is
        cheap but it is per frame, and a frame during a drag has 26 ms to
        spend. `_show_section_legend` is what catches it up on the way back.

        What it costs when it is up, on the Monte Alpi backdrop and a bundle of
        five: 0.14 ms to work out what to say, 0.001 ms to find that it is
        already saying it, and 1.8 ms on the frame where it actually changes --
        which is the frame the section crossed into a new unit on.
        """

        if not self.legend_beside_section:
            return

        self.section_legend.set_entries(self._section_legend_entries(geoprofiles))

    def _section_legend_entries(self, geoprofiles):
        """
        What to say beside the panels about the section that was just drawn.

        Read off the intersections and not off the layers, because the layers
        are the window and the window is a sheet: a bundle over Monte Alpi
        crosses twelve of the thirty carbonate units, and a legend naming all
        thirty would be the map's legend, which is already open next to it.

        The colour each unit gets is the one the panel draws it in, which is
        not always the one the map used. The library paints a category its
        palette does not name in a default red, and an uncategorised polygon
        layer hands over no palette at all -- so `red` here is not a guess, it
        is what is on the screen. That the map has the same unit in green is a
        disagreement to see rather than to hide.

        The lines go the other way round. They are crossed by category and the
        categories are worth reading -- thirty-one crossings of `n/a` and nine
        of `?transcurrent` is the fault picture of a section -- but the panel
        draws every one of them in the same colour, so the colour is claimed
        once and the categories are listed under it as names, heaviest first.
        See `_crossing_style`.
        """

        from matplotlib.colors import to_rgba

        entries = []
        palette = self._polygon_colors(with_hidden=True)
        crossed = _crossings(geoprofiles.polygons_intersections)

        for source_ndx, source in enumerate(self.session.overlay.sources):
            if source.role != "polygons":
                continue

            # A layer categorised by nothing is one category named after
            # itself, which is the name `_overlay_geometry` gave its geometry
            # and so the one the intersections come back under.
            heading = source.layer or source.path.stem
            order = source.category_order or [heading]

            listed = [value for value in order if crossed.get(str(value))]

            if not listed:
                continue

            entries.append(("heading", heading, None))

            # Every unit crossed, and not the map's first dozen: this column
            # scrolls, and a unit cut off here would be the one unit in the
            # section with no name and no switch.
            for value in listed:
                colour = palette.get(str(value), "red")

                # `_legend_label` on purpose, private as it is: a unit spelled
                # one way beside the map and another beside the section would
                # read as two units.
                # A layer categorised by nothing has no category to switch
                # or recolour: its one colour is the flat style's.
                switch = (source_ndx, value) if value in source.colors else None

                entries.append(
                    (
                        "patch",
                        source._legend_label(value),
                        _as_color(colour),
                        switch,
                        value in source.hidden,
                        source.is_customised(value),
                    )
                )

        met = sorted(
            ((name, count) for name, count in
             _crossings(geoprofiles.lines_intersections).items() if count),
            key=lambda pair: (-pair[1], pair[0]),
        )

        if met:
            style = _crossing_style()

            entries.append(("heading", self._role_heading("lines"), None))
            entries.append(
                (
                    "dot",
                    f"crossings ({sum(count for _, count in met)})",
                    _as_color(to_rgba(style.color, style.alpha)),
                )
            )

            for name, count in met[:SECTION_LEGEND_NOTES]:
                # An empty category is a row with no value in the field it was
                # categorised by, and it is usually the commonest one there is.
                entries.append(("note", f"{name or '(unnamed)'} ({count})", None))

            if len(met) > SECTION_LEGEND_NOTES:
                entries.append(
                    ("note", f"+{len(met) - SECTION_LEGEND_NOTES} more", None)
                )

        if self.contacts is not None and self.contacts_shown:
            met = [
                answer for profile in self.contact_crossings(geoprofiles)
                for _s, answer in profile
            ]
            drawn = [a for a in met if a is not None and a.verdict != "line"]

            if met:
                source_ndx = self.contacts_source[0]
                source = self.session.overlay.sources[source_ndx]

                entries.append(
                    ("heading", f"contacts of {source.layer or source.path.stem}", None)
                )
                entries.append(
                    ("tick", f"planes ({len(drawn)} of {len(met)} crossed)",
                     _as_color((0.0, 0.0, 0.0, 1.0)))
                )

                held = sum(1 for a in drawn if a.verdict == "held")

                if held != len(drawn):
                    entries.append(
                        ("note", f"{held} held, {len(drawn) - held} loose (dashed)", None)
                    )

        crossings = _attitude_crossings(geoprofiles)

        if crossings:
            style = _dock_style()

            entries.append(
                ("heading", self.traces.layer or self.traces.path.stem, None)
            )
            entries.append(
                (
                    "tick",
                    f"attitudes ({crossings})",
                    _as_color(to_rgba(style.color, style.alpha)),
                )
            )

        return entries

    def _role_heading(self, role):
        """
        What to call a group whose crossings arrive merged.

        `_overlay_geometry` keys its geometry by category and not by layer, so
        two fault layers crossing one section come back as one set of
        categories with no way to say which file each came from. Both names,
        then, rather than one of them chosen silently.
        """

        names = [
            source.layer or source.path.stem
            for source in self.session.overlay.sources
            if source.role == role
        ]

        return ", ".join(names) if names else role

    def update_single(self):
        """One profile, while the trace is moving."""

        start = perf_counter()

        # The bundle a lit plane belonged to is being dragged away.
        if self._lit is not None:
            self.clear_lit(redraw=False)

        geoprofiles, problem = self._compute(1)

        if geoprofiles is None:
            self.statusBar().showMessage(problem)
            return

        computed = perf_counter()

        if self.single is None:
            # The whole diagonal, once: while the hand is moving, a panel that
            # rescaled under the line would make every frame a different
            # picture and throw away the blitting background with it.
            self.single = self._canvas_for(geoprofiles, self._reach())
            self.stack.addWidget(self.single)

        self.stack.setCurrentWidget(self.single)
        self.single.redraw(geoprofiles)
        self._single_geoprofiles = geoprofiles
        self.map_view.blit()

        # Of the one profile on screen, not of the bundle it will become: the
        # legend names what is being looked at, and during a drag that is this.
        self._refresh_section_legend(geoprofiles)

        self._report(geoprofiles, 1, computed - start, perf_counter() - computed)

    def update_bundle(self):
        """
        The parallel bundle, once the hand has stopped. False if it failed.

        Failing, it used to leave the one profile of the drag on screen and say
        why in a status bar the next message overwrote -- which read as a
        bundle of three that drew one, now and then and for no reason. It
        says so now, on the section's own window, and what is on screen is
        called what it is.
        """

        start = perf_counter()

        # What was lit belongs to the bundle being replaced.
        if getattr(self, "_lit", None) is not None:
            self.clear_lit(redraw=False)

        geoprofiles, problem = self._compute(self.num_profiles)

        if geoprofiles is None:
            if self.single is not None and self.stack.currentWidget() is self.single:
                problem = (
                    f"bundle of {self.num_profiles} not drawn, only the trace's "
                    f"own profile is shown: {problem}"
                )
            else:
                problem = f"section not drawn: {problem}"

            self.section_note.setText(problem)
            self.statusBar().showMessage(problem)
            return False

        self.section_note.clear()

        computed = perf_counter()

        self._draw_bundle_outline(geoprofiles)
        self._draw_contact_points(geoprofiles)
        self._draw_reach()

        # The hand has stopped, so this one can be fitted to the section that
        # was actually drawn instead of to everywhere it might have gone: a
        # seven-kilometre section on a seventeen-kilometre axis is readable but
        # it is not the figure anybody wants to keep. Rebuilt only when the
        # length has moved enough to matter, since a rebuild is the panels.
        # The elevation the same way: rebuilt when the relief has left the
        # window, or shrunk to a small part of it.
        length = self._length()
        fitted = self.bundle is not None and self._bundle_reach is not None and (
            0.55 * self._bundle_reach <= length <= self._bundle_reach
        )

        z_needed = self.section_z_window(geoprofiles)

        if fitted and self._bundle_z != z_needed:
            if self._bundle_z is None or z_needed is None:
                fitted = False
            else:
                low, high = self._bundle_z
                fitted = (
                    low <= z_needed[0]
                    and z_needed[1] <= high
                    and z_needed[1] - z_needed[0] >= SECTION_Z_FILL * (high - low)
                )

        if not fitted:
            if self.bundle is not None:
                import matplotlib.pyplot as plt

                self.stack.removeWidget(self.bundle)
                self.bundle.deleteLater()
                plt.close(self.bundle.view.figure)

            self._bundle_reach = length * 1.02
            self._bundle_z = z_needed
            self.bundle = self._canvas_for(geoprofiles, self._bundle_reach, z_needed)
            self.stack.addWidget(self.bundle)

        self.stack.setCurrentWidget(self.bundle)
        self.bundle.redraw(geoprofiles)
        self.map_view.blit()

        self.geoprofiles = geoprofiles

        self._refresh_section_legend(geoprofiles)

        if self.panel is not None:
            self.panel.show_crossings(geoprofiles)

        self._report(geoprofiles, self.num_profiles, computed - start, perf_counter() - computed)

        return True

    def _draw_reach(self):
        """
        The stretch of each trace its plane is held to speak for.

        One path with NaN between the pieces, because there is one artist and
        a couple of hundred vertices: this is the same trick the bundle
        outline uses, and it is what keeps the map to one Line2D per thing
        rather than one per record.
        """

        if self.traces is None:
            return

        pieces = [
            line.coords[:, :2]
            for records in self.traces.records.values()
            for _, lines in records
            for line in lines
        ]

        if not pieces:
            self.reach_lines.set_data([], [])
            return

        gap = np.full((1, 2), np.nan)
        path = np.vstack([row for piece in pieces for row in (piece, gap)])

        self.reach_lines.set_data(path[:, 0], path[:, 1])

    def _draw_bundle_outline(self, geoprofiles):
        """The other profiles on the map, as one path broken by NaN, and their numbers."""

        lines = geoprofiles.profilers.lines

        self._draw_profile_numbers(lines)

        if len(lines) < 2:
            self.bundle_lines.set_data([], [])
            return

        path = np.full((len(lines) * 3, 2), np.nan)

        for ndx, line in enumerate(lines):
            coords = line.coords
            path[ndx * 3] = coords[0, :2]
            path[ndx * 3 + 1] = coords[-1, :2]

        self.bundle_lines.set_data(path[:, 0], path[:, 1])

    def _draw_contact_points(self, geoprofiles):
        """
        A point at every crossing the section draws a plane at, on every profile.

        The same crossings `contact_marks` draws -- held and loose, never line --
        off the same lookup, so a point on the map is a segment in a panel and
        the other way round.
        """

        self._contact_points = []
        self._contact_attitudes = []

        if self.contacts is not None and geoprofiles is not None:
            for ndx, line in enumerate(geoprofiles.profilers.lines):
                coords = line.coords

                for s, x, y, answer in self.contacts.crossings(coords[0], coords[-1]):
                    if answer is None or answer.verdict == "line":
                        continue

                    # Kept whether shown or not: a segment pointed at in a
                    # panel lights its place on the map even with the symbols off.
                    self._contact_points.append((ndx, s, x, y))
                    self._contact_attitudes.append(
                        (answer.dip_direction, answer.dip, answer.verdict)
                    )

        self.draw_contact_symbols()

    def _on_map_limits(self, *_):
        """The map zoomed or panned: what is sized or placed by the screen, again."""

        self.place_profile_numbers()
        self.draw_contact_symbols()

    def draw_contact_symbols(self):
        """
        A strike-and-dip symbol at every point, the dip beside it, sized in pixels.

        In pixels and not metres, so that a symbol reads the same at every
        zoom -- which means remade on every change of the map's limits. The
        strike line through the crossing, the tick from its middle towards the
        dip direction, and the dip in whole degrees past the end of the tick.
        Grid north, as the planes were read and as the map is drawn: on a grid
        map the symbol points where the plane dips.
        """

        # The limits can change while the base map is still being built.
        if not hasattr(self, "dip_labels"):
            return

        held, loose, labels = [], [], []

        if self.contacts is not None and self.contacts_on_map and self._contact_points:
            axes = self.map_view.axes
            width = max(axes.get_window_extent().width, 1.0)
            metres = (axes.get_xlim()[1] - axes.get_xlim()[0]) / width

            for (_n, _s, x, y), (dip_direction, dip, verdict) in zip(
                self._contact_points, self._contact_attitudes
            ):
                path, label_at = strike_dip_path(x, y, dip_direction, metres)
                (held if verdict == "held" else loose).extend(path)
                labels.append((label_at, f"{dip:.0f}", verdict))

        for artist, path in ((self.contact_points_held, held),
                             (self.contact_points_loose, loose)):
            if path:
                xs, ys = zip(*path)
                artist.set_data(xs, ys)
            else:
                artist.set_data([], [])

        axes = self.map_view.axes

        while len(self.dip_labels) < len(labels):
            self.dip_labels.append(self.map_view.add_animated(
                axes.text(0.0, 0.0, "", fontsize=7, ha="center", va="center",
                          zorder=8, clip_on=True,
                          path_effects=[_white_halo(2.2)])
            ))

        for index, text in enumerate(self.dip_labels):
            if index >= len(labels):
                text.set_visible(False)
                continue

            (lx, ly), value, verdict = labels[index]
            text.set_position((lx, ly))
            text.set_text(value)
            text.set_color(strike_dip_colour(verdict == "held"))
            text.set_visible(True)

    def contact_symbol_counts(self):
        """How many symbols are on the map, held and loose."""

        return tuple(
            int(np.isnan(np.asarray(artist.get_xdata(), dtype=float)).sum() // 2)
            for artist in (self.contact_points_held, self.contact_points_loose)
        )

    def _draw_profile_numbers(self, lines):
        """
        Each profile's number at the start of its line, as its panel is numbered.

        Panel `n` is `lines[n - 1]`, in the order the bundle hands them over --
        which reversing the section turns round, and the numbers go with it.
        At the start because that is where the panel's distances begin, and
        just beyond it, backed off along the line, so that the number does not
        sit on the handle that grabs the trace or on the dot that marks which
        end it starts from.
        """

        axes = self.map_view.axes

        while len(self.profile_numbers) < len(lines):
            self.profile_numbers.append(self.map_view.add_animated(
                axes.annotate(
                    "", xy=(0.0, 0.0), xytext=(0.0, 0.0), textcoords="offset points",
                    ha="center", va="center", fontsize=8, color="crimson",
                    fontweight="bold", zorder=9, annotation_clip=True,
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                              edgecolor="none", alpha=0.8),
                )
            ))

        for ndx, label in enumerate(self.profile_numbers):
            if ndx >= len(lines):
                label.set_visible(False)
                continue

            label.set_text(str(ndx + 1))

        self._number_lines = [
            (tuple(line.coords[0, :2]), tuple(line.coords[-1, :2])) for line in lines
        ]
        self.place_profile_numbers()

    def place_profile_numbers(self, *_):
        """
        Each number where it can be seen: at its profile's start, or where it enters the view.

        Called again on every change of the map's limits, which is what keeps
        a number on screen while zooming into the middle of a section -- the
        start is then far off, and a number left there labels nothing. Inside
        the view it is backed off along the line beyond the start, as before;
        brought in from outside it sits on the line where the line comes in.
        """

        lines = getattr(self, "_number_lines", [])
        axes = self.map_view.axes
        view = (*axes.get_xlim(), *axes.get_ylim())

        for ndx, label in enumerate(self.profile_numbers):
            if ndx >= len(lines):
                label.set_visible(False)
                continue

            (x0, y0), (x1, y1) = lines[ndx]
            anchor = number_anchor((x0, y0), (x1, y1), view)

            if anchor is None:
                label.set_visible(False)
                continue

            point, at_start = anchor
            length = math.hypot(x1 - x0, y1 - y0) or 1.0

            # The map keeps an equal aspect, so a direction in metres is the
            # same direction on screen and the offset can be given in points.
            back = PROFILE_NUMBER_OFFSET_PT / length if at_start else 0.0

            label.xy = point
            label.xyann = (-(x1 - x0) * back, -(y1 - y0) * back)
            label.set_visible(True)

    def _report(self, geoprofiles, count, compute_s, draw_s):
        crossings = 0
        attitudes = geoprofiles.lines_with_attitudes_intersections

        if attitudes:
            crossings = sum(
                len(traces) for profile in attitudes for traces in profile.values()
            )

        total = compute_s + draw_s

        self.statusBar().showMessage(
            f"{count} profile{'s' if count != 1 else ''}, "
            f"{self._length() / 1000.0:.2f} km   "
            f"{crossings} attitude crossings   "
            f"compute {compute_s * 1000:6.1f} ms   draw {draw_s * 1000:5.1f} ms   "
            f"total {total * 1000:6.1f} ms   {1.0 / total if total else 0.0:4.1f} fps"
        )


def _crossings(intersections):
    """
    How many pieces each category contributes, whatever the nesting.

    Walked rather than indexed: how deep the lists go is the library's
    business, and the leaves are what carry an id.

    Counted and not collected, which is the whole reason this exists. A
    category can be in there with nothing in it -- the profiler hands back an
    entry per category it was given, crossed or not, and on Monte Alpi that is
    thirty entries for the twelve units a bundle actually goes through. The
    library's own `polygon_intersections_categories` reads the ids and not the
    lengths, so it cannot be used as the list of what is on the panel.
    """

    counts = {}

    def walk(node):
        if node is None:
            return

        if isinstance(node, (list, tuple)):
            for child in node:
                walk(child)

            return

        name, pieces = getattr(node, "id", None), getattr(node, "arrays", None)

        if name is None or pieces is None:
            return

        counts[str(name)] = counts.get(str(name), 0) + len(list(pieces))

    walk(intersections)

    return counts


def _as_color(value):
    """
    A colour in a shape that can be compared for equality.

    The legend decides whether to rebuild by comparing what it is about to
    show with what it is showing, and a palette read from a QGIS project comes
    back as lists: two equal colours in two lists are equal, but a list cannot
    sit in the tuple the comparison is made on without the whole thing becoming
    unhashable further down the line. Names pass through as they are.
    """

    return tuple(value) if isinstance(value, (list, tuple)) else value


def _attitude_crossings(geoprofiles):
    """How many times the traces' planes meet the profiles."""

    per_profile = geoprofiles.lines_with_attitudes_intersections or []

    return sum(len(traces) for profile in per_profile for traces in profile.values())


def _crossing_style():
    """
    Where a mapped line meets the section, in one colour for all of them.

    The library's default, said out loud rather than left to be inherited: the
    legend beside the panels has to name the colour the panel actually draws,
    and the two now read it from the same place.

    One colour for every line layer and every category in them is the
    library's shape and not a choice made here -- `plot_line_intersections`
    gathers the lot into a single `plot` call. Which is why the legend claims
    the colour once and lists the categories under it as names: a swatch each
    would be a key to a code that does not exist.
    """

    from geogst.plots.parameters import PointPlotParams

    return PointPlotParams()


def _dock_style():
    """
    Fault attitudes at a size a dock can show, in a colour the section shows through.

    The library's defaults were chosen for a figure the width of a page: a
    linewidth of 10 draws a dip tick as a band rather than a line.

    Black at 0.9 had the tick as the most solid thing in the panel, which is
    the wrong way round. A tick is a measurement laid *over* a section, and the
    section -- the topography, and the units the profile is crossing in the
    colours the project gives them -- is what it is being read against; an
    opaque black one covers the very thing that makes it mean something. Yellow
    at half opacity puts that back underneath, and the extra half point of
    width is what keeps the tick from thinning away as the opacity comes off.

    The marker went up with it, from 4 to 6, for the same reason and one more.
    The library shares one colour and one alpha between the marker and the
    segment on purpose, the two being one datum, so the dot lost half its
    weight along with the tick -- and the dot is the part that says *where*,
    the tick only saying at what angle. Size is the only way to give that back
    here; a black edge, which is what `fold_axes` puts round its own yellow, is
    not on offer for the same shared-style reason.

    What remains is that yellow is the faintest hue there is against white, so
    off the profile line a tick reads as a pale mark rather than a firm one;
    and that a unit whose own colour is near yellow will take a tick crossing
    it and give very little back.

    `segment_scale_factor` is a **divisor** -- `create_segment_for_plot` takes
    `profile_length / factor` -- so the number goes up to make the tick
    shorter, not down. The default of 3 puts a tick a third of the section long
    across it; 20 makes it a twentieth, which on a seven-kilometre section is
    360 m: long enough to read an angle off, short enough to sit at the place
    it is reporting.
    """

    from geogst.plots.parameters import LineAttitudePlotParams

    return LineAttitudePlotParams(
        color="yellow",
        width=2.0,
        alpha=0.5,
        markersize=6,
        segment_scale_factor=20.0,
    )


class ActionSwitch:
    """
    A checkable menu action, seen by the map's legend as one of its switches.

    `MapView` switches an entry through `is_hidden` and `toggle`, which is all
    a layer or `ToolLayers` offers; this offers the same two by asking the
    action. Toggling the action runs its slot, which does the switching and
    keeps the state -- so a click in the legend and a click in the menu are
    one click.
    """

    def __init__(self, action):
        self.action = action

    def is_hidden(self, values):
        return not self.action.isChecked()

    def toggle(self, values):
        self.action.toggle()

        return self.action.isChecked()


def number_anchor(start, end, view, inset=0.03):
    """
    Where a profile's number goes in the view `(xmin, xmax, ymin, ymax)`, or None.

    `(point, at_start)`: the profile's start while it is in view, else the
    point where the line enters the view, kept `inset` of the view in from its
    edge so the label is not cut by it. None where the line misses the view,
    whose number would otherwise be pinned to a profile nobody can see.

    Liang-Barsky on the inset box: the parameters at which the segment crosses
    each pair of edges, the latest entry and the earliest exit.
    """

    xmin, xmax, ymin, ymax = view
    dx_in, dy_in = (xmax - xmin) * inset, (ymax - ymin) * inset
    xmin, xmax, ymin, ymax = xmin + dx_in, xmax - dx_in, ymin + dy_in, ymax - dy_in

    (x0, y0), (x1, y1) = start, end

    if xmin <= x0 <= xmax and ymin <= y0 <= ymax:
        return (float(x0), float(y0)), True

    t_in, t_out = 0.0, 1.0

    for delta, low, high, origin in ((x1 - x0, xmin, xmax, x0), (y1 - y0, ymin, ymax, y0)):
        if delta == 0.0:
            if not low <= origin <= high:
                return None
            continue

        a, b = (low - origin) / delta, (high - origin) / delta
        t_in, t_out = max(t_in, min(a, b)), min(t_out, max(a, b))

    if t_in > t_out:
        return None

    return (float(x0 + t_in * (x1 - x0)), float(y0 + t_in * (y1 - y0))), False


def strike_dip_colour(held):
    return "black" if held else "#7a7a7a"


def _white_halo(width):
    import matplotlib.patheffects as effects

    return effects.withStroke(linewidth=width, foreground="white", alpha=0.85)


def strike_dip_style(held):
    """How the strike-and-dip symbols of one verdict are drawn on the map."""

    return dict(
        color=strike_dip_colour(held), linewidth=1.6 if held else 1.3,
        solid_capstyle="butt", zorder=8, path_effects=[_white_halo(3.4)],
    )


def strike_dip_path(x, y, dip_direction, metres_per_px):
    """
    One strike-and-dip symbol at `(x, y)`, as path points ending in NaN, and where its label goes.

    The strike line `STRIKE_HALF_PX` either side of the point, the tick
    `DIP_TICK_PX` from it towards the dip direction, the label `DIP_LABEL_PX`
    out along the same direction -- all in pixels, turned into metres by
    `metres_per_px`, the map keeping an equal aspect.
    """

    dip_az = math.radians(dip_direction)
    strike_az = dip_az - math.pi / 2.0

    sx, sy = math.sin(strike_az), math.cos(strike_az)
    dx, dy = math.sin(dip_az), math.cos(dip_az)

    half = STRIKE_HALF_PX * metres_per_px
    tick = DIP_TICK_PX * metres_per_px
    out = DIP_LABEL_PX * metres_per_px
    gap = (float("nan"), float("nan"))

    return (
        [(x - sx * half, y - sy * half), (x + sx * half, y + sy * half), gap,
         (x, y), (x + dx * tick, y + dy * tick), gap],
        (x + dx * out, y + dy * out),
    )


def _strike_dip_marker():
    """The symbol as a marker, for the legend: strike across, tick down."""

    from matplotlib.path import Path as MplPath

    return MplPath(
        [(-1.0, 0.0), (1.0, 0.0), (0.0, 0.0), (0.0, -0.6)],
        [MplPath.MOVETO, MplPath.LINETO, MplPath.MOVETO, MplPath.LINETO],
    )


def contact_point_style(held):
    """How a crossing that holds a plane is marked on the map: filled, or hollow if loose."""

    return dict(
        linestyle="None", marker="o", markersize=5.5 if held else 5.0,
        markerfacecolor="black" if held else "white",
        markeredgecolor="white" if held else "black",
        markeredgewidth=0.9 if held else 1.2, zorder=8,
    )


@contextmanager
def _silent_signals(*objects):
    """Signals of `objects` blocked for the duration, put back as they were."""

    was = [obj.blockSignals(True) for obj in objects]

    try:
        yield
    finally:
        for obj, state in zip(objects, was):
            obj.blockSignals(state)


def file_stamp(path):
    """A file as a key: where it is, when it last changed, how big it is."""

    path = Path(path)

    try:
        stat = path.stat()
    except OSError:
        return [str(path), None, None]

    return [str(path.resolve()), stat.st_mtime_ns, stat.st_size]


def contacts_cache_dir():
    """
    Where contact readings are kept, or None where nothing should be written.

    The user's cache and not the settings: a reading is megabytes of arrays,
    and losing it costs ten seconds and nothing else. None off-screen, as
    `windows.settings_for` is, so the checks never find a real run's reading.
    """

    if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        return None

    base = QtCore.QStandardPaths.writableLocation(
        QtCore.QStandardPaths.StandardLocation.GenericCacheLocation
    )

    return Path(base) / "gSurf" / "contacts" if base else None


def section_azimuth(start, end):
    """The grid azimuth a profile runs at, from its first point to its last."""

    return float(np.degrees(np.arctan2(end[0] - start[0], end[1] - start[1])) % 360.0)


def contact_segment(s, z, dip_direction, dip, azimuth, reach, exaggeration=1.0):
    """
    A plane's trace on a section, as `([s0, s1], [z0, z1])` through `(s, z)`.

    At the apparent dip, `tan(a) = tan(dip) * |cos(dip_direction - azimuth)|`,
    falling the way the dip direction leans along the section. `reach` is
    half the segment's length as it will *appear*: under an exaggeration the
    slope steepens and so would the length, so the run along the section is
    shortened to keep the segment the same size whatever it dips at.
    """

    lean = math.cos(math.radians(dip_direction - azimuth))
    apparent = math.atan(math.tan(math.radians(min(dip, 89.999))) * abs(lean))

    shown = exaggeration * math.tan(apparent)
    run = reach / math.sqrt(1.0 + shown * shown)
    drop = run * math.tan(apparent)

    # Falling with s when the dip direction leans forward along the section.
    sign = -1.0 if lean >= 0.0 else 1.0

    return [s - run, s + run], [z - sign * drop, z + sign * drop]


def point_to_segment_px(point, a, b):
    """Distance from `point` to the segment `a`-`b`, all three in pixels."""

    along = b - a
    span = float(along @ along)

    if span <= 0.0:
        return float(np.hypot(*(point - a)))

    t = min(1.0, max(0.0, float((point - a) @ along) / span))

    return float(np.hypot(*(point - (a + t * along))))


def contact_tip(answer, s, ground, xs, zs):
    """
    What a contact plane is, for the tooltip over its segment.

    The plane as read and the plane as drawn, both: the section shows an
    apparent dip, and the true one is what anybody comparing it with a compass
    reading will want. Then what the plane is worth -- the verdict, the lever
    the gate judged it on, how far it may tilt -- and where it came from: the
    window it was read over and the stretch of contact it holds for, which is
    how much of the contact this one segment speaks for.
    """

    contact = answer.contact
    a, b = contact.units

    falls = "the end" if zs[1] < zs[0] else "the start"
    apparent = math.degrees(math.atan2(abs(zs[1] - zs[0]), abs(xs[1] - xs[0]))) \
        if xs[1] != xs[0] else 90.0

    verdict = (
        "held" if answer.verdict == "held"
        else "loose: the trace turns, but the plane may tilt about it"
    )

    s0, s1 = answer.run
    lines = [
        f"contact {a} | {b}",
        f"plane {answer.dip_direction:03.0f}/{answer.dip:.0f} (grid north)",
        f"in this profile {apparent:.0f} deg towards {falls}",
        f"{verdict}; lever {answer.lever:.0f} m, may tilt {answer.wobble:.0f} deg",
        f"read over {answer.window:.0f} m of contact; holds for "
        f"{(s1 - s0) / 1000.0:.2f} km of its {contact.length / 1000.0:.2f}",
    ]

    # What the sheet maps at this point, and the contact's majority beside it
    # only where the two differ: a plane on a fault stretch of a mostly
    # stratigraphic boundary is a plane on a fault.
    if answer.kind:
        lines.append(f"mapped here as: {answer.kind}")

        if contact.kind and contact.kind != answer.kind:
            share = contact.kinds[contact.kind] / max(sum(contact.kinds.values()), 1e-9)
            lines.append(f"  (the contact is mostly {contact.kind}, {100 * share:.0f}%)")
    elif contact.kind:
        lines.append(f"mapped as: {contact.kind} (most of the contact)")

    lines.append(f"{s / 1000.0:.2f} km along, ground at {ground:.0f} m")

    return "\n".join(lines)


class ContactsDialog(QtWidgets.QDialog):
    """
    Which polygon layer to read, and which of its units have no contacts.

    The units that are not bodies -- a landslide, a scree, an alluvial plain --
    follow the topography by construction, and a plane read off their outline
    would be the hillside read back. They are ticked here by a guess at their
    names (`SURFICIAL_UNITS`) and the guess is shown, not applied: the list is
    every unit of the layer, and the person who knows the map unticks or ticks.
    """

    def __init__(self, sources, previous=None, settings=None, lines=(), parent=None):
        super().__init__(parent)

        self.setWindowTitle("Read contacts off the polygons")
        self.sources = sources
        self.previous = previous
        self.settings = settings
        self.lines = list(lines)

        # Which line layer says what each contact is mapped as. A CARG sheet
        # keeps its typed lines beside its polygons in one file, so the layer
        # from the polygons' own file is offered first; failing that, none --
        # labelling the contacts of one map with another map's faults would be
        # matching lines that were never drawn as the same thing.
        self.lines_box = QtWidgets.QComboBox()
        self.lines_box.addItem("(none)", None)

        for ndx, source in self.lines:
            self.lines_box.addItem(source.layer or source.path.stem, ndx)

        self.layer_box = QtWidgets.QComboBox()

        for ndx, source in sources:
            self.layer_box.addItem(source.layer or source.path.stem, ndx)

        self.units = QtWidgets.QListWidget()
        self.units.setMinimumHeight(280)

        explanation = QtWidgets.QLabel(
            "Ticked units are left out: their outline follows the topography "
            "and holds no plane of its own, so they have no contacts. What lies "
            "under them stays unmapped rather than invented."
        )
        explanation.setWordWrap(True)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).setText("Read")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QtWidgets.QVBoxLayout(self)

        if len(sources) > 1:
            layout.addWidget(QtWidgets.QLabel("polygon layer"))
            layout.addWidget(self.layer_box)

        # Where the ticks came from: a choice made before is not a guess, and
        # the person deciding whether to look through the list should know
        # which of the two they are looking at.
        self.provenance = QtWidgets.QLabel()
        self.provenance.setWordWrap(True)
        self.provenance.setStyleSheet("color: #555;")

        layout.addWidget(explanation)
        layout.addWidget(self.provenance)
        layout.addWidget(self.units, stretch=1)

        if self.lines:
            layout.addWidget(QtWidgets.QLabel("line types from"))
            layout.addWidget(self.lines_box)
        layout.addWidget(buttons)

        self.layer_box.currentIndexChanged.connect(self._fill)

        if previous is not None:
            at = self.layer_box.findData(previous[0])
            if at >= 0:
                self.layer_box.setCurrentIndex(at)

        self._fill()

    def _fill(self, *_):
        source_ndx = self.layer_box.currentData()
        source = dict(self.sources)[source_ndx]

        from gsurf.contacts import kept_exclusions

        if "_gsurf_category" in source.frame.columns:
            names = sorted({str(v) for v in source.frame["_gsurf_category"].dropna()})
        else:
            names = []

        # This run's choice first, then the last run's, then the guess. A
        # choice covers the units it was made over; one the layer has gained
        # since is guessed, and said to be.
        if self.previous is not None and self.previous[0] == source_ndx:
            excluded, seen = set(self.previous[1]), set(names)
            said = "Ticked as you read them last."
        else:
            kept = kept_exclusions(
                source.path, source.layer, source.category_field, self.settings
            )
            excluded, seen = kept if kept is not None else (set(), set())
            said = "Ticked as you left them last time." if kept else (
                "Ticked by a guess at their names: check them."
            )

        new = [name for name in names if name not in seen]

        if seen and new:
            said += (
                f" {len(new)} unit(s) not there then, ticked by a guess at "
                f"their names: {', '.join(new[:4])}{'...' if len(new) > 4 else ''}"
            )

        self.provenance.setText(said)
        self._pick_lines(source_ndx, source)
        self.units.clear()

        for name in names:
            item = QtWidgets.QListWidgetItem(name)
            item.setFlags(item.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)

            ticked = (
                name in excluded if name in seen
                else bool(SURFICIAL_UNITS.search(name))
            )
            item.setCheckState(
                QtCore.Qt.CheckState.Checked if ticked else QtCore.Qt.CheckState.Unchecked
            )
            self.units.addItem(item)

    def _pick_lines(self, source_ndx, source):
        """This run's line layer if there was one, else the polygons' own file's."""

        wanted = None

        if self.previous is not None and self.previous[0] == source_ndx and len(self.previous) > 2:
            wanted = self.previous[2]
        else:
            for ndx, lines in self.lines:
                if Path(lines.path).resolve() == Path(source.path).resolve():
                    wanted = ndx
                    break

        at = self.lines_box.findData(wanted)
        self.lines_box.setCurrentIndex(at if at >= 0 else 0)

    def line_choice(self):
        """The index of the line source that types the contacts, or None."""

        return self.lines_box.currentData()

    def choice(self):
        """`(source index, the names of the units left out)`."""

        excluded = [
            self.units.item(row).text()
            for row in range(self.units.count())
            if self.units.item(row).checkState() == QtCore.Qt.CheckState.Checked
        ]

        return self.layer_box.currentData(), excluded


def read_traces(session, spec, parent=None):
    """The trace layer as a source, or None once the refusal has been shown."""

    traces = TraceAttitudeSource(
        spec["path"],
        session.crs,
        layer=spec.get("layer"),
        category_field=spec.get("category_field"),
        dip_dir_field=spec.get("dip_dir_field"),
        dip_field=spec.get("dip_field"),
        is_rhr_strike=spec.get("is_rhr_strike", False),
        bounds=session.bounds,
        half_span=DEFAULT_HALF_SPAN,
    )
    print(f"traces: {traces.summary()}")

    if traces.problem:
        QtWidgets.QMessageBox.critical(
            parent, "Unusable traces", f"{spec['path']}\n\n{traces.problem}"
        )
        return None

    return traces


def build(session, chosen, legend="beside"):
    """The window, on a session somebody else has already opened."""

    traces = None

    if chosen.get("traces"):
        traces = read_traces(session, chosen["traces"])

        if traces is None:
            return None

    window = ProfilesWindow(session, traces=traces, legend=legend)

    # The satellites follow from the map's own `showEvent`, so whichever of
    # these two shows it brings the group up with it.
    if window.restore_geometry():
        window.show()
    else:
        fit_to_screen(window, 1400, 950)

    return window
