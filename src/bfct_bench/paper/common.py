"""The layout shared by the paper figures: size, markers, the legend below the panels and saving."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ..plot import write_figure

# Width of the whole figure (a two-column page) and height of the panels, in inches.
FIGURE_WIDTH = 7.0
# Width of a figure in one column of that page, in inches; the legend of a figure
# at most half the page wide is drawn compact (``finish``) to fit it.
COLUMN_WIDTH = 3.3
PANEL_HEIGHT = 1.9
# Marker size of every method (theirs is 5): the narrow panels crowd the markers.
MARKER_SIZE = 3.5
# Rows of the shared legend: the methods fill them column by column, and the
# extra entries (recall classes, target) take the last column.
LEGEND_ROWS = 2
# Gap between the panels (with their tick labels) and the box of a legend on their right
# (``finish(right=True)``), in inches;
# the box has its own padding inside.
RIGHT_LEGEND_GAP = 0.03
# Gap in inches between the lowest tick labels and the shared x label, when the empty height
# around panels with a fixed aspect is taken out (close_vertical_slack).
XLABEL_GAP = 0.04
# Blank margins in inches above and below the content of every figure that ``finish`` saves, in
# place of savefig's pad_inches (0.1 by default): a paper's page has little height to spare. The
# left and right sides keep pad_inches, so the figure's width does not change.
TOP_PAD = 0.02
BOTTOM_PAD = 0.02
# Space between a panel's title and its plot area, in points (matplotlib's axes.titlepad, 6 by
# default). Pass it as set_title's pad: set_title reads axes.titlepad when it is called, so an
# rc_context around the creation of the axes does not reach the titles.
TITLE_PAD = 2.0
# Space between the legend below the panels and what it hangs from (the shared x label, or the
# lowest tick labels without one), in font sizes (matplotlib's borderaxespad, 0.5 by default).
# The legend has no padding inside its box (borderpad 0; 0.4 by default), since it has no frame,
# so this is the whole gap.
LEGEND_GAP = 0.4
# Font sizes of the panel titles and shared axis labels, and of the ticks and legend.
LABEL_SIZE = 9
SMALL_SIZE = 7


def at_target_label(target: float) -> str:
    """The y label of a QPS axis whose every drawn point reaches the recall target: ``QPS@Recall≥<target>``."""

    return f"QPS@Recall$\\geq${target:g}"


def only_at_target(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``points`` with every point below the recall target ``hidden``, as a figure labelled with
    ``at_target_label`` draws them: no marker, and no line to it.

    The rows are copied, so that the points CSV keeps the recall class of each point.
    """

    return [p if p["point"] == "filled" else {**p, "point": "hidden"} for p in points]


def check_at_target(panels: list[tuple[str, list[dict[str, Any]]]], target: float,
                    line_name: Callable[[dict[str, Any]], str]) -> None:
    """Check what ``only_at_target`` leaves of each panel (its title and points), before anything is written.

    Raises if no point of a panel reaches the target: its log QPS axis would have nothing to show. Warns
    of the lines (``line_name`` of a point) that reach it nowhere in a panel: they are missing there
    although the shared legend lists them, which looks as if they had not been measured.
    """

    missing = []
    for title, points in panels:
        reached = {line_name(p) for p in points if p["point"] == "filled"}
        if not reached:
            raise ValueError(f"panel {title!r}: no point reaches the recall target {target:g}")
        lines = [name for name in dict.fromkeys(line_name(p) for p in points) if name not in reached]
        if lines:
            missing.append((title, lines))
    for title, lines in missing:
        warnings.warn(f"panel {title!r}: no point of {', '.join(lines)} reaches the recall target {target:g}, "
                      "left out of the QPS figure", stacklevel=3)


def legend_handles(methods: list[Any], extra: list[Any], rows: int = LEGEND_ROWS) -> list[Any]:
    """``methods``, then ``extra``, each padded with blank entries to whole columns of ``rows``.

    matplotlib splits the entries into columns with ``np.array_split``, which
    gives the first columns one more entry when the count is not a multiple of
    the column count. Padding both parts makes the count a multiple of
    ``rows``, so that every column holds exactly ``rows`` entries and
    ``extra`` starts a column of its own.
    """

    from matplotlib.lines import Line2D

    def blanks(n: int) -> list[Any]:
        return [Line2D([], [], linestyle="none", label="") for _ in range(-n % rows)]

    return methods + blanks(len(methods)) + extra + blanks(len(extra))


def check_aspect(aspect: float | None) -> None:
    """Raise unless ``aspect`` is None or a finite positive number."""

    if aspect is not None and not (math.isfinite(aspect) and aspect > 0):
        raise ValueError(f"--aspect must be finite and positive, got {aspect}")


def panel_row(count: int, width_ratios: list[float] | None = None,
              width: float = FIGURE_WIDTH, aspect: float | None = None,
              height: float = PANEL_HEIGHT) -> tuple[Any, list[Any]]:
    """A figure with one row of ``count`` panels, each with its own ticks; return it and its axes.

    ``width_ratios`` sets the relative widths of the panels (equal when None);
    ``width`` is the width of the whole figure in inches, ``height`` its height before
    ``finish`` crops it (the panels without ``aspect`` take what the rest leaves). ``aspect``, if given, is the height over
    the width that the plot areas will get (``Axes.set_box_aspect``): the figure then starts taller
    than ``height`` by the height of a plot area as wide as its share of the figure, so that
    the width, not the height, sets the plot areas' size; ``finish``'s ``fit_height`` takes the
    height left over out.
    """

    import matplotlib

    check_aspect(aspect)
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if aspect is not None:
        height += aspect * width / count
    fig, axes = plt.subplots(1, count, figsize=(width, height), layout="constrained", squeeze=False,
                             width_ratios=width_ratios)
    return fig, list(axes[0])


def finish(fig: Any, handles: list[Any], xlabel: str | None, ylabel: str | None, stem: Path,
           rows: int = LEGEND_ROWS, compact: bool = False, below: list[Any] | None = None,
           right: bool = False, fit_height: bool = False, on_layout: Callable[[], None] | None = None,
           legend_pad: float | None = None) -> Path:
    """Add the shared axis labels and the legend below the panels; write ``<stem>.pdf`` and ``.png``.

    ``handles`` are in the order of ``legend_handles``, in ``rows`` rows. No x
    label is drawn when ``xlabel`` is None (panels whose x ticks name the
    methods), no y label when ``ylabel`` is None (panels whose titles name
    the quantity). ``compact`` narrows the legend's handles and the space
    between its columns, for a one-column figure; the handles stay long enough
    to show a dotted line. ``below``, if given, are entries drawn in one row
    of their own under the legend (the recall classes of a one-column figure,
    which would otherwise take a column of their own). ``right`` draws the
    legend in one column right of the panels instead, inside the figure's
    width (the panels narrow to make room), ``RIGHT_LEGEND_GAP`` from the
    panels, which move right to close the gap that the layout leaves (widening
    the room of the y label); ``rows``, ``compact`` and ``below`` are then unused. ``fit_height`` takes
    out the height that panels with a fixed aspect leave unused above and below them, and moves
    the shared x label (or, without one, the legend below) up to the tick labels
    (``close_vertical_slack``); the layout is then frozen. Panels without a fixed aspect keep
    their size. Whatever ``fit_height``, the blank margins above and below the content are
    ``TOP_PAD`` and ``BOTTOM_PAD``. ``on_layout``, if given, is called once the panels have their final
    positions, before saving (to set ticks that depend on the panels' sizes). ``legend_pad``, if
    given, is the space between the legend below and what it hangs from, in font sizes
    (matplotlib's ``borderaxespad``), in place of ``LEGEND_GAP``; it is unused with ``right``.
    Returns the PDF path.
    """

    xtext = None if xlabel is None else fig.supxlabel(xlabel, fontsize=LABEL_SIZE)
    if ylabel is not None:
        fig.supylabel(ylabel, fontsize=LABEL_SIZE)
    if right:
        # "outside" makes the constrained layout keep room for the legend within the
        # figure, so that the figure keeps its width.
        style = {"ncol": 1, "fontsize": SMALL_SIZE, "frameon": False, "handlelength": 2.0}
        legend = fig.legend(handles=handles, loc="outside right center", **style)
        # Once laid out, the layout is frozen and the panels moved right, toward the
        # legend: the constrained layout leaves a wide gap before the legend, while the y
        # label sits close to the tick labels. The gap left is RIGHT_LEGEND_GAP.
        fig.canvas.draw()
        fig.set_layout_engine("none")
        if fit_height:
            # With the legend in place, since it narrows the panels and so their boxes; before
            # the shift below, which keeps the panels' drawn boxes and so the empty height.
            close_vertical_slack(fig, xtext)
        to_figure = fig.transFigure.inverted()
        # The panels' right edge with what they draw outside their boxes: the last x tick
        # label is centred on the box's edge and reaches past it (100% more than 50%).
        renderer = fig.canvas.get_renderer()
        panels_right = max(ax.get_tightbbox(renderer).transformed(to_figure).x1 for ax in fig.axes)
        gap = legend.get_window_extent().transformed(to_figure).x0 - panels_right
        shift = max(0.0, gap - RIGHT_LEGEND_GAP / fig.get_figwidth())
        for ax in fig.axes:
            box = ax.get_position()
            ax.set_position([box.x0 + shift, box.y0, box.width, box.height])
        legend.remove()
        fig.legend(handles=handles, loc="center left", bbox_to_anchor=(panels_right + shift + RIGHT_LEGEND_GAP
                                                                       / fig.get_figwidth(), 0.5),
                   borderaxespad=0.0, **style)
        if xtext is not None:
            # The shared x label is centred on the whole figure, legend included: move it
            # to the middle of the panels.
            boxes = [ax.get_position() for ax in fig.axes]
            xtext.set_x((min(b.x0 for b in boxes) + max(b.x1 for b in boxes)) / 2.0)
        if on_layout is not None:
            on_layout()
        return save(fig, stem, TOP_PAD, BOTTOM_PAD)
    # The legend hangs from the figure's lower edge, or from the x label's once the empty height
    # around the panels is taken out.
    top = close_vertical_slack(fig, xtext) if fit_height else 0.0
    if on_layout is not None:
        if not fit_height:
            # Laid out once, so that the panels have the positions they are saved with.
            fig.canvas.draw()
        on_layout()
    # No padding inside the frameless box, so that its rows start right at its edges.
    style = {"fontsize": SMALL_SIZE, "frameon": False, "borderpad": 0.0,
             "handlelength": 2.0 if compact else 2.4, "columnspacing": 0.6 if compact else 1.2}
    # Hung under the shared x label; the tight bounding box of savefig takes it in.
    legend = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, top),
                        ncol=math.ceil(len(handles) / rows),
                        borderaxespad=LEGEND_GAP if legend_pad is None else legend_pad, **style)
    if below:
        # The second legend hangs from the first one's lower edge, known only once the
        # figure is laid out and drawn, as far below it as the first one's rows are apart.
        fig.canvas.draw()
        bottom = legend.get_window_extent().transformed(fig.transFigure.inverted()).y0
        fig.legend(handles=below, loc="upper center", bbox_to_anchor=(0.5, bottom), ncol=len(below),
                   borderaxespad=legend.labelspacing, **style)
    return save(fig, stem, TOP_PAD, BOTTOM_PAD)


def close_vertical_slack(fig: Any, xtext: Any = None) -> float:
    """Take out the height that plot areas with a fixed aspect leave unused; return the x label's lower edge.

    A plot area with a fixed aspect (``Axes.set_box_aspect``) takes less height than the
    constrained layout gives it when the width binds, and sits in the middle of that height; the
    rest stays empty above and below it, and the shared x label ``xtext``, at the layout's lower
    edge, then sits apart from the tick labels. Lowering the figure's height does not take that
    room out, since the layout gives the panels less than the height taken. So the layout is
    frozen as drawn instead, each panel kept at its drawn box, and ``xtext`` moved up to
    ``XLABEL_GAP`` below the lowest tick labels; the empty height above the panels and below the
    figure's content is then at the figure's edges, where the tight bounding box of ``save`` crops
    it. Returns the lower edge of ``xtext`` (of the panels' tick labels without one) as a figure
    fraction, from which content below the x label hangs.
    """

    fig.canvas.draw()
    fig.set_layout_engine("none")
    for ax in fig.axes:
        ax.set_position(ax.get_position(original=False))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_figure = fig.transFigure.inverted()
    # The lowest edge of the panels' decorations (their tick labels), as a figure fraction.
    bottom = min(ax.get_tightbbox(renderer).transformed(to_figure).y0 for ax in fig.axes)
    if xtext is None:
        return bottom
    xtext.set_verticalalignment("top")
    xtext.set_y(bottom - XLABEL_GAP / fig.get_figheight())
    return xtext.get_window_extent(renderer).transformed(to_figure).y0


@contextmanager
def _vertical_pads(fig: Any, top_pad: float | None, bottom_pad: float | None) -> Iterator[None]:
    """Within it, the tight bounding box of ``fig`` saved by savefig has ``top_pad`` and
    ``bottom_pad`` inches of blank margin above and below the content, and ``savefig.pad_inches``
    on the other sides (and on a side whose pad is None).

    savefig pads the box that ``Figure.get_tightbbox`` returns by ``pad_inches`` on every side.
    The method is wrapped here, on this figure only, to return the box with its lower edge raised
    by ``pad_inches - bottom_pad`` and its upper edge lowered by ``pad_inches - top_pad``; the box
    is still measured by savefig, with the renderer of each output format, whose text extents
    differ (the PDF's from the PNG's at 200 dpi).
    """

    if top_pad is None and bottom_pad is None:
        yield
        return
    import matplotlib
    from matplotlib.transforms import Bbox

    pad = matplotlib.rcParams["savefig.pad_inches"]
    raise_by = 0.0 if bottom_pad is None else pad - bottom_pad
    lower_by = 0.0 if top_pad is None else pad - top_pad
    measure = fig.get_tightbbox

    def tightbbox(*args: Any, **kwargs: Any) -> Any:
        box = measure(*args, **kwargs)
        return Bbox.from_extents(box.x0, box.y0 + raise_by, box.x1, box.y1 - lower_by)

    fig.get_tightbbox = tightbbox
    try:
        yield
    finally:
        del fig.get_tightbbox


def save(fig: Any, stem: Path, top_pad: float | None = None, bottom_pad: float | None = None) -> Path:
    """Write ``<stem>.pdf`` and ``.png`` (tight bounding box) and close ``fig``; return the PDF path.

    ``top_pad`` and ``bottom_pad``, if given, are the blank margins in inches above and below the
    content, in place of savefig's ``pad_inches``, which the other sides keep.
    """

    with _vertical_pads(fig, top_pad, bottom_pad):
        return write_figure(fig, stem)
