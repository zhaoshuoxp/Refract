"""Graph object model (PLAN §3.3), independent of Prism's file format and of
the drawing backend. Lengths are in points (1/72 inch).

A Graph holds axes and series; refract.render.build makes one from a data
table, refract.render.layout places it, and refract.render.qt draws it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..model.dates import Clock

RGBA = tuple[int, int, int, int]
BLACK: RGBA = (0, 0, 0, 255)


@dataclass
class TextStyle:
    """Overrides of the default text style; None keeps Prism's default."""

    size: float | None = None
    bold: bool | None = None
    italic: bool = False
    color: RGBA = BLACK
    family: str | None = None  # None: the graph's font
    underline: bool = False
    align: str | None = None  # "left", "center", "right": lines in a text box, a title along its axis; None: as placed
    spacing: float = 1.0  # line to line, on single spacing (the legend: entry to entry)


@dataclass
class Axis:
    title: str = ""
    min: float | None = None  # None: automatic (refract.render.autoscale)
    max: float | None = None
    tick: float | None = None
    cached: bool = False  # these are Prism's own automatic choice, as kept in its file
    log: bool = False
    # a probability axis, evenly spaced in standard deviations of a normal distribution: what its whole is
    # in the data's units (100: percentages, 1: fractions); 0: none
    probability: float = 0.0
    minor: int = 0  # minor intervals per major tick (0: none)
    # minor ticks Prism chooses itself (refract.render.autoscale.auto_minor): no
    # minor setting, on a graph Refract made (a Prism graph's own choice is in `minor`)
    minor_auto: bool = True
    title_style: TextStyle = field(default_factory=TextStyle)
    label_style: TextStyle = field(default_factory=TextStyle)  # tick / category labels
    label_angle: float | None = None  # labels along the bottom; None: Prism's automatic choice
    auto_angle: float | None = None  # what that choice was when Prism drew the graph (None: made here, or edited since)
    # a broken axis: its segments (lo, hi, tick, length in points) from the bottom up; None: one
    segments: list[tuple[float, float, float, float]] | None = None
    # title as placed in Prism, points from the plot's top-left corner: X title
    # (centre x, line-box top), Y title (line-box left, centre y); None: default
    title_pos: tuple[float, float] | None = None
    # the title's line takes space even when empty (Prism's placeholder titles do;
    # deleted or hidden ones do not)
    title_space: bool = True
    title_angle: float | None = None  # Y titles: 0 reads left to right; None: along the axis
    # the numbers' look (read from Prism files: refract.render.axis_marks)
    base: int = 10  # of a log axis: a major tick per power of it
    # where the other axis crosses this one (XY graphs); None: at 0 when a linear axis runs through it, as Prism's
    # own choice, else at its start (E-axis-marks)
    cross: float | None = None
    gap: float = 0.0  # points between the axis and the plot
    ticks: bool = True  # its ticks are drawn
    numbers: bool = True  # its numbers (or category names) are written
    reverse: bool = False  # runs from its maximum to its minimum
    prefix: str = ""
    suffix: str = ""
    decimals: int | None = None  # None: as many as the tick needs
    # "scientific", "power" (10 to the value), "antilog" (that number), "time" (h:mm), "date"
    notation: str | None = None
    clock: Clock | None = None  # X values that are dates or elapsed times: how a number becomes one again
    clock_format: int | None = None  # dates: which of Prism's formats (0 to 12); times: the parts written (1 to 4)
    origin: float = 0.0  # the regular ticks are counted from here: dates from the earliest one (set when drawn)
    labels: list[tuple[float, str]] = field(default_factory=list)  # own texts at values
    bare: list[float] = field(default_factory=list)  # values of `labels` without a tick of their own
    only_labels: bool = False  # ticks at `labels` only
    bare_zero: bool = False  # zero written "0" whatever the other numbers' decimals (Prism's MV graphs)


@dataclass
class Series:
    """One data set as plotted.

    kind "bar": one bar per position (height ys[i]); "points": one symbol per
    (xs[i], ys[i]); "scatter": every value of points[i] at position xs[i]
    (column scatter plots), with ys[i] the centre line (mean or median);
    "steps": a polyline through (xs[i], ys[i]) (survival staircases), with
    censor marks at `marks`.
    err_lo / err_hi: error-bar ends (absolute values), None for none."""

    title: str
    kind: str  # bar | points | scatter | steps | line (a connecting line only)
    xs: list[float]
    ys: list[float | None]
    err_lo: list[float | None] = field(default_factory=list)
    err_hi: list[float | None] = field(default_factory=list)
    points: list[list[float]] = field(default_factory=list)
    color: RGBA = BLACK  # line / symbol / border colour
    fill: RGBA = BLACK
    symbol: str = "circle"  # circle, square, triangle, diamond, ...
    symbol_size: float = 6.32  # pt (circle diameter)
    line_width: float = 1.0
    connect: bool = False  # join points with a line
    line_color: tuple[int, int, int, int] | None = None  # the connecting line; None: color
    symbol_border: tuple[int, int, int, int] | None = None  # outline; None: none
    symbol_border_width: float = 0.72  # pt
    slice_fills: list[tuple[int, int, int, int]] | None = None  # pie: per slice (row)
    slice_border: tuple[int, int, int, int] | None = None  # pie: the lines between slices; None: none
    slice_border_width: float = 0.72  # pt
    hole: float = 0.0  # pie: inner radius / outer radius (donut)
    stacked_bar: bool = False  # pie: drawn as one bar of the parts, top down (Prism's stacked bar, E-types)
    dots: bool = False  # pie: drawn as 100 dots, one per percent (Prism's percentage dot plot)
    plot: int | None = None  # read from a Prism graph: its place among the graph's stored plots
    uid: str | None = None  # and the data set it shows
    width: float = 0.0  # bars: width in X data units (category pitch = 1)
    spread_step: float = 0.0  # individual points: horizontal step between slots, in points
    lined: bool = False  # individual points: on one line even where they overlap (Prism's "no nudging")
    marks: list[tuple[float, float]] = field(default_factory=list)  # steps: censored subjects (x, y)
    error_color: RGBA | None = None  # None: color
    point_color: RGBA | None = None  # individual points / symbols; None: color
    legend_color: RGBA | None = None  # legend text; None: the graph's legend style
    legend_style: TextStyle | None = None  # this entry's text; None: the graph's legend style
    border_width: float | None = None  # bars: None = Prism's default (2.16 pt); 0 = no border
    base: list[float | None] | None = None  # stacked bars: each bar's bottom (ys are the tops)
    # kinds "box", "violin", "floating": per position {"lo", "q1", "med", "q3", "hi", "mean",
    # "centre" (the line drawn: "median" | "mean" | None), "kde": [(y, density)]} (refract.render.graph_types)
    box: list[dict | None] | None = None
    fill_area: bool = False  # points / line: the area under the line filled (fill colour)
    sizes: list[float] | None = None  # points: each symbol's own size (bubble plots)
    step_width: float | None = None  # steps: the line's width (None: the style's)
    dash: bool = False  # steps / lines drawn dotted (survival confidence bands)
    legend_curve: tuple | None = None  # legend: the line of the curve fitted to it, (colour, width), through the symbol
    right: bool = False  # drawn on the right Y axis's scale
    part_of: int | None = None  # a further line of the data set whose first one is series[part_of]: it shares its look
    colored_as: int | None = None  # a confidence limit: takes the colours given to series[colored_as]
    in_legend: bool = True  # False: drawn, but not listed (three-way graphs list each pairing once)
    # bars and boxes: one of Prism's hatches over the fill (refract.render.formatting.PATTERNS)
    pattern: str | None = None
    pattern_color: RGBA | None = None  # None: black
    bar_styles: dict | None = None  # bar index -> its own fill, pattern, pattern_color, border, border_width
    error_width: float | None = None  # error bars' line (pt); None: Prism's default
    # symbols with a look of their own: (position in xs, value in points or 0) -> {"color", "symbol"}
    point_styles: dict | None = None
    band: dict | None = None  # a fitted curve's confidence band: {"fill": RGBA | None, "dash": bool}
    closed: bool = False  # line: a closed outline, filled (fill)
    spokes: str | None = None  # points: a line from the axes' zero to each point: "line" | "arrow" (loadings)
    labels: list[str] | None = None  # points: a text beside each symbol
    label_size: float = 8.0
    arrow: bool = False  # the connecting line ends in an arrow head (Prism's vector plots)


@dataclass
class Graph:
    title: str = ""
    family: str = "xy"  # xy, column, grouped, survival, pie
    series: list[Series] = field(default_factory=list)
    x_axis: Axis = field(default_factory=Axis)
    y_axis: Axis = field(default_factory=Axis)
    categories: list[str] = field(default_factory=list)  # column / grouped X labels
    places: list[float] = field(default_factory=list)  # where each category is, in slots (empty: 0, 1, 2...): blocks set apart
    legend: bool = True
    font: str = "Arial"
    title_style: TextStyle = field(default_factory=TextStyle)
    # (centre x, line-box top) from the plot's top-left; None: default (either part)
    title_pos: tuple[float | None, float | None] | None = None
    # use title_pos's height only within this distance of the default rule's
    # (Prism files often hold stale title heights); None: always
    title_snap: float | None = None
    legend_style: TextStyle = field(default_factory=TextStyle)
    # legend entries as placed in Prism: (dx, dy) in points of each entry's box
    # from the plot's top-right corner (refract.render.from_prism); None: default place
    legend_pos: list[tuple[float, float]] | None = None
    legend_turned: bool = False  # entries read bottom up, the symbol below its text; legend_pos: the symbols' centres
    # free objects placed in Prism (points, relative to the plot's top-left corner):
    # {"kind": "bracket", "points": [(x, y), ...], "width", "color"} or
    # {"kind": "text", "cx", "top", "text", "style"} or
    # {"kind": "picture", "box" (x0, y0, x1, y1), "data" (an image file's bytes), "border" (width, colour) | None}
    annotations: list[dict] = field(default_factory=list)
    # legend entries' own texts and swatch colours (pies: one entry per slice,
    # text as Prism stored it, e.g. "46%  Democratic"; a None swatch: text only)
    legend_texts: list[str] | None = None
    legend_fills: list[tuple[int, int, int, int] | None] | None = None
    legend_rows: list[int] | None = None  # the slice (row) of each entry; None: the ones drawn, in order
    # significance brackets in data units: {"x1", "x2", "y" (the bar), "top" (above
    # its label, for the axis range), "label"} (refract.render.build.add_significance)
    significance: list[dict] = field(default_factory=list)
    # grouped graphs: the table row each plotted row is, in order (rows without values are left
    # out, so a row's comparison is drawn where that row is); None: every row, in place
    row_index: list[int] | None = None
    x_length: float | None = None  # axis lengths in points; None: Prism's defaults (refract.render.style)
    y_length: float | None = None
    # an estimation plot (t tests): two groups and their difference on a second,
    # right-hand axis whose zero is the first group's mean (build.estimation_graph):
    # {"paired", "a", "b" (values), "pairs" [(a, b)], "diffs", "lo", "mean", "hi",
    #  "mean_a", "mean_b", "right_title", "color", "symbol_size", "line_width"}
    estimation: dict | None = None
    # a second Y axis on the right, with a scale of its own for the data sets marked `right`.
    # left_axis False: only the right one is drawn (y_axis has its range, every data set is on it)
    right_axis: Axis | None = None
    left_axis: bool = True
    # text objects moved on the canvas: id ("title", "x.title", "y.title",
    # "legend.<i>", "sig.<j>") -> (dx, dy) points (refract.render.formatting "texts")
    offsets: dict[str, tuple[float, float]] = field(default_factory=dict)
    sig_style: TextStyle | None = None  # significance labels; None: the legend style
    sig_turned: bool = False  # on a graph on its side: they read upwards, as they do not fit beside their brackets
    background: RGBA | None = None  # the graph's background; None: white
    plot_fill: RGBA | None = None  # inside the axes; None: none
    axis_color: RGBA | None = None  # axis lines and ticks; None: black
    axis_width: float | None = None  # their line (pt); None: Prism's default
    frame: bool = False  # the axes' box closed on top and on the right
    # grid lines at the ticks: {"axis": "x" | "y", "minor", "width", "style": "solid" | "dash" | "dot", "color"}
    grid: list[dict] = field(default_factory=list)
    bar_gap: float | None = None  # column graphs: the gap between columns in bar widths; None: Prism's 0.5
    # lines across the plot at a value: {"axis", "at", "width", "style", "color"}; "text", "text_style": written
    # where the line leaves the plot (above it, or on its right)
    lines: list[dict] = field(default_factory=list)
    zones: list[dict] = field(default_factory=list)  # shaded between two values: {"axis", "lo", "hi", "color"}
    dividers: list[float] = field(default_factory=list)  # vertical lines between groups (data units) and a top frame
    # a heat map: {"values": [[row][col]], "rows": [...], "cols": [...], "cmap": name, "lo", "hi"}
    heatmap: dict | None = None
    # a survival graph's "Number at risk" table: {"groups": [[(time, event)]], "size", "title_size"}
    # (refract.render.risk_table)
    risk: dict | None = None
    cluster: dict | None = None  # a clustering's dendrogram or heat map (refract.render.cluster_graphs)
    horizontal: bool = False  # column / grouped graphs: categories down the left, values along the bottom
    # a waffle chart (parts of whole): {"parts": [(title, value, fill)], "rows": 10, "cols": 10}
    waffle: dict | None = None
    panel_labels: list[tuple[float, str]] = field(default_factory=list)  # (centre x in data units, label) above the plot
    legend_reverse: bool = False  # the legend lists the data sets last first (Prism's stacked bars)
    y_autoscale: str | None = None  # the Y autoscale rule when not the family's (refract.render.autoscale)
    # graphs with categories, as stored in a Prism file: (the X axis's length, where the first category is), in the
    # distance between categories; None: Prism's default spacing
    x_slots: tuple[float, float] | None = None
    x_as_columns: bool = False  # categories spaced as a column graph's (one bar each: stacked bars)
    x_columns_length: float | None = None  # then the X length (pt) when not set: Prism's default for the type
    legend_on_columns: bool = False  # a column-family graph that has a legend (Prism's nested graphs)
    # a colour bar beside the plot: {"cmap", "lo", "hi", "title", "alpha"} (Prism's MV graphs coloured by a number)
    color_bar: dict | None = None
    # the symbol sizes' legend beside it: {"title", "entries": [(text, diameter pt)]} (Prism's MV graphs sized
    # by a number)
    size_legend: dict | None = None
    # the categories' legend of a graph coloured by a text variable, drawn as Prism's MV graphs draw it (titled,
    # first, the sizes after it): {"title", "entries": [(text, RGBA, diameter pt)]}
    category_legend: dict | None = None
    # confidence ellipses: a second column of the categories' legend, [(text, fill, border)]
    ellipse_legend: list[tuple] | None = None
    # objects drawn on the graph (refract.render.formatting "shapes"): {"kind": "line" | "arrow" | "rect" |
    # "ellipse", "x1", "y1", "x2", "y2" (points from the plot's top-left), "color", "width", "fill", "dash"}
    shapes: list[dict] = field(default_factory=list)

    def extent(self, right: bool = False) -> tuple[float, float, float, float] | None:
        """(xmin, xmax, ymin, ymax) of everything plotted: bars, symbols,
        individual points and error-bar ends (what Prism autoscales on). The
        Y values are those on the left axis, or those on the right one."""
        xs, ys = [], []
        for s in self.series:
            if s.right != right:
                if not right:
                    xs += s.xs
                continue
            for i, x in enumerate(s.xs):
                vals = [s.ys[i]] if i < len(s.ys) else []
                vals += [v for e in (s.err_lo, s.err_hi) if i < len(e) for v in [e[i]]]
                vals += list(s.points[i]) if i < len(s.points) else []
                b = s.box[i] if s.kind == "violin" and s.box and i < len(s.box) else None
                vals += [b["kde"][0][0], b["kde"][-1][0]] if b and b.get("kde") else []  # the violin's tails
                vals = [v for v in vals if v is not None]
                if vals:
                    xs.append(x)
                    ys.extend(vals)
        ys += [b["top"] for b in self.significance] if not right else []
        if not ys or not xs:
            return None
        return min(xs), max(xs), min(ys), max(ys)
