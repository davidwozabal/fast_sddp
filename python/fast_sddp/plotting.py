"""Matplotlib helpers: convergence plots, fan charts, spaghetti plots and box plots.

:meth:`DynamicOptimizer.plot_convergence <fast_sddp.DynamicOptimizer.plot_convergence>` draws
the bound and the policy estimate of the training. The plot methods of
:class:`~fast_sddp.Simulation` (``plot_stage_objective``, ``plot_decision``, ``plot_dual``,
``plot_shadow_price``, ``plot_state``) and :meth:`TimeSeriesSample.plot
<fast_sddp.TimeSeriesSample.plot>` draw a matrix of shape ``(paths, stages)`` against the stage
index and accept these keyword-only arguments:

* ``kind``: ``"fanchart"`` (default; nested quantile bands), ``"spaghetti"`` (one line per
  path) or ``"boxplot"`` (one box per stage);
* ``cumsum``: plot cumulative sums over the stages (default ``False``);
* ``ax``: matplotlib Axes to draw on; ``figsize``: size of a new figure;
* ``showmeans``: add the mean per stage as a line (default ``True``); ``means_color``
  (default: orange) and ``means_linestyle`` (``"solid"``) style it;
* ``color``: colour name of :func:`get_color` or any matplotlib colour (default: blue for fan
  charts and box plots, the colour map `cmap` for spaghetti lines);
* ``alpha``: opacity; ``cmap``: colour map of spaghetti lines when no ``color`` is given
  (``"Blues"``); ``num_quantiles``: number of quantile levels of a fan chart (19);
* further keyword arguments are passed to the matplotlib function that draws the plot.

``NaN`` entries (quantities that do not exist at a stage) are ignored. Dates on the index (see
:meth:`Simulation.set_date_range <fast_sddp.Simulation.set_date_range>`) appear as dates on the
x axis. The plots label empty axis labels (the stage index's name and the plotted quantity) and
give the axes a light style (:func:`style_axes`: no top and right spines, a horizontal hairline
grid behind the data, grey axes and tick labels); matplotlib's settings (fonts, sizes) are used
otherwise. matplotlib is imported only when a plot is drawn.

The default colours are the first two of a palette checked for colour-vision deficiencies
(:data:`BLUE` and :data:`ORANGE`). The functions :func:`fanchart`, :func:`spaghetti` and
:func:`boxplot` can also be used directly with any array of shape ``(paths, stages)`` and a
matplotlib Axes, for example to combine several simulations in one figure.

Examples
--------
::

    sim = opt.policy.simulate(1000)
    ax = sim.plot_decision("storage", kind="fanchart", color="green")
    sim.plot_stage_objective(kind="spaghetti", cumsum=True)

    # two policies in one figure, on the same axes
    ax = sim_a.plot_stage_objective(cumsum=True, color="blue", showmeans=False)
    sim_b.plot_stage_objective(cumsum=True, color="orange", showmeans=False,
                               ax=ax)

    # training progress and the inventory of the policy side by side
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    opt.plot_convergence(ax=ax1)
    sim.plot_decision("I", ax=ax2)
"""
import math
import warnings
from statistics import NormalDist as _StandardNormal

import numpy as np

__all__ = ["BLUE", "ORANGE", "get_color_names", "get_color", "style_axes", "spaghetti", "fanchart", "boxplot"]

#: First colour of the default palette (bound, bands, boxes).
BLUE = "#2a78d6"
#: Second colour of the default palette (policy estimate, mean lines).
ORANGE = "#eb6834"

# Text and chrome: primary and secondary ink, gridlines, axes.
_INK = "#0b0b0b"
_INK_SECONDARY = "#52514e"
_GRID = "#e1e0d9"
_AXIS = "#c3c2b7"

_TABLEAU20 = {
    "blue": (31, 119, 180), "lightblue": (174, 199, 232), "orange": (255, 127, 14),
    "lightorange": (255, 187, 120), "green": (44, 160, 44), "lightgreen": (152, 223, 138),
    "red": (214, 39, 40), "lightred": (255, 152, 150), "purple": (148, 103, 189),
    "lightpurple": (197, 176, 213), "brown": (140, 86, 75), "lightbrown": (196, 156, 148),
    "pink": (227, 119, 194), "lightpink": (247, 182, 210), "grey": (127, 127, 127),
    "lightgrey": (199, 199, 199), "olive": (188, 189, 34), "lightolive": (219, 219, 141),
    "cyan": (23, 190, 207), "lightcyan": (158, 218, 229), "black": (0, 0, 0), "white": (255, 255, 255),
}


def get_color_names():
    """Names of the built-in colours (the Tableau-20 palette, plus black and white).

    Returns
    -------
    list of str
        ``"blue"``, ``"lightblue"``, ``"orange"``, ... (22 names).

    Examples
    --------
    >>> from fast_sddp.plotting import get_color_names
    >>> get_color_names()[:4]
    ['blue', 'lightblue', 'orange', 'lightorange']
    """
    return list(_TABLEAU20)


def get_color(name):
    """Tableau-20 colour by name; anything else is passed to matplotlib unchanged.

    Parameters
    ----------
    name : str or object
        A name of :func:`get_color_names` or any matplotlib colour specification.

    Returns
    -------
    tuple or object
        An RGB tuple with components in ``[0, 1]`` for a built-in name, otherwise `name`.

    Examples
    --------
    >>> from fast_sddp.plotting import get_color
    >>> get_color("black"), get_color("#ff0000")
    ((0.0, 0.0, 0.0), '#ff0000')
    """
    if isinstance(name, str) and name in _TABLEAU20:
        return tuple(c / 255.0 for c in _TABLEAU20[name])
    return name


def style_axes(ax, *, grid="y"):
    """Light style of the package's plots: data first, recessive axes.

    Hides the top and right spines, draws the others and the ticks in light grey, the tick and
    axis labels in dark grey, and a solid hairline grid behind the data (only on the axes named
    by `grid`, whatever matplotlib's settings ``axes.grid`` and ``grid.alpha`` say). Useful to
    give panels drawn by hand the look of the package's plots.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to style.
    grid : {"y", "x", "both"} or None, default "y"
        Gridlines (``None``: none).

    Returns
    -------
    matplotlib.axes.Axes
        `ax`.

    Examples
    --------
    Not executed here (needs matplotlib)::

        import matplotlib.pyplot as plt
        from fast_sddp.plotting import style_axes
        fig, ax = plt.subplots()
        ax.plot(opt.forward_objective)
        style_axes(ax)
    """
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(which="both", color=_AXIS, labelcolor=_INK_SECONDARY, width=0.8)
    ax.xaxis.label.set_color(_INK_SECONDARY)
    ax.yaxis.label.set_color(_INK_SECONDARY)
    # Explicit on and off, so that the look does not depend on rcParams (axes.grid, grid.alpha).
    ax.grid(False, axis="both")
    if grid is not None:
        ax.grid(True, axis=grid, color=_GRID, linewidth=0.6, linestyle="-", alpha=1.0)
    ax.set_axisbelow(True)
    return ax


def _halo(ax, width):
    """Path effect: a ring in the axes' background colour around a line drawn over bands."""
    from matplotlib import patheffects
    return [patheffects.Stroke(linewidth=width + 2.0, foreground=ax.get_facecolor()), patheffects.Normal()]


def spaghetti(x, ys, ax, *, alpha=0.2, cmap="Blues", color=None, **kwargs):
    """One line per path (rows of ys).

    Parameters
    ----------
    x : array_like
        Stage positions (length ``T``).
    ys : array_like
        Series of shape ``(n, T)``.
    ax : matplotlib.axes.Axes
        Axes to draw on.
    alpha : float, default 0.2
        Line opacity.
    cmap : str, default "Blues"
        Colour map used when `color` is ``None``.
    color : str, optional
        One colour for all lines.
    **kwargs
        Further arguments of :class:`matplotlib.collections.LineCollection`.

    Returns
    -------
    matplotlib.axes.Axes
        `ax`, with the lines added as one ``LineCollection`` (fast for thousands of paths)
        and the view rescaled.

    See Also
    --------
    fanchart, boxplot

    Examples
    --------
    Not executed here::

        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        spaghetti(range(T), sim.decisions["I"][:100], ax, color="green", alpha=0.3)
    """
    from matplotlib.collections import LineCollection
    import matplotlib.pyplot as plt
    segs = [np.column_stack([x, y]) for y in ys]
    if not {"linewidths", "linewidth", "lw"} & set(kwargs):
        kwargs["linewidths"] = 0.8
    if color is not None:
        lc = LineCollection(segs, colors=[get_color(color)], alpha=alpha, **kwargs)
    else:
        cm = plt.get_cmap(cmap)
        cols = cm(np.linspace(0.4, 0.9, max(len(segs), 1)))
        lc = LineCollection(segs, colors=cols, alpha=alpha, **kwargs)
    ax.add_collection(lc)
    ax.autoscale()
    return ax


def fanchart(x, ys, ax, *, alpha=None, color=BLUE, num_quantiles=19, **kwargs):
    """Nested symmetric quantile bands of the paths.

    Parameters
    ----------
    x : array_like
        Stage positions.
    ys : array_like
        Series of shape ``(n, T)``.
    ax : matplotlib.axes.Axes
        Axes to draw on.
    alpha : float, optional
        Opacity of each band (default: ``min(0.9, 1.5 / bands)``); the bands overlap, so the
        colour deepens towards the median.
    color : str, default BLUE
        Band colour.
    num_quantiles : int, default 19
        Number of quantile levels; ``num_quantiles // 2`` bands between the levels ``q`` and
        ``100 - q`` are drawn (19: the bands 5-95 %, 10-90 %, ..., 45-55 %).
    **kwargs
        Further arguments of :meth:`matplotlib.axes.Axes.fill_between`.

    Returns
    -------
    matplotlib.axes.Axes
        `ax`, with the bands added (quantiles per stage, ``NaN`` entries ignored).

    See Also
    --------
    spaghetti, boxplot

    Examples
    --------
    Not executed here::

        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        fanchart(range(T), sim.stage_objective, ax, color="orange", num_quantiles=9)
    """
    n = max(1, num_quantiles // 2)
    qs = np.linspace(0.0, 50.0, n + 2)[1:-1]
    a = alpha if alpha is not None else min(0.9, 1.5 / n)
    for q in qs:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lo = np.nanpercentile(ys, q, axis=0)
            hi = np.nanpercentile(ys, 100.0 - q, axis=0)
        ax.fill_between(x, lo, hi, color=get_color(color), alpha=a, linewidth=0, **kwargs)
    return ax


def boxplot(x, ys, ax, *, color=BLUE, **kwargs):
    """One box per stage (NaN entries are left out).

    Parameters
    ----------
    x : array_like
        Stage labels (used as tick labels).
    ys : array_like
        Series of shape ``(n, T)``.
    ax : matplotlib.axes.Axes
        Axes to draw on.
    color : str, default BLUE
        Colour of the boxes (a light fill with an outline), whiskers and outliers.
    **kwargs
        Further arguments of :meth:`matplotlib.axes.Axes.boxplot`.

    Returns
    -------
    matplotlib.axes.Axes
        `ax`, with one box per stage at positions ``0 .. T-1`` labelled with `x` (dates without
        their time of day, first days of months as year and month; labels are rotated when
        there are more than 12 stages or they are long).

    See Also
    --------
    fanchart, spaghetti

    Examples
    --------
    Not executed here::

        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        boxplot(sim.index, sim.shadow_prices["I"], ax)
    """
    from matplotlib.colors import to_rgba
    c = get_color(color)
    data = [col[~np.isnan(col)] for col in np.asarray(ys, dtype=float).T]
    style = dict(patch_artist=True, widths=0.6,
                 boxprops=dict(facecolor=to_rgba(c, 0.25), edgecolor=c, linewidth=1.0),
                 whiskerprops=dict(color=c, linewidth=1.0), capprops=dict(color=c, linewidth=1.0),
                 medianprops=dict(color=_INK, linewidth=1.5),
                 flierprops=dict(marker="o", markersize=3, markerfacecolor=to_rgba(c, 0.35), markeredgewidth=0))
    style.update(kwargs)
    ax.boxplot(data, positions=np.arange(len(data)), **style)
    ax.set_xticks(np.arange(len(data)))
    x = list(x)
    if x and all(hasattr(v, "strftime") for v in x):
        monthly = all(getattr(v, "day", 0) == 1 for v in x)  # first days of months: year and month
        labels = [v.strftime("%Y-%m" if monthly else "%Y-%m-%d") for v in x]
    else:
        labels = [str(v) for v in x]
    wide = len(data) > 12 or sum(len(v) for v in labels) > 5 * max(len(data), 1)
    ax.set_xticklabels(labels, rotation=90 if wide else 0)
    return ax


def _plot(x, y, *, kind="fanchart", cumsum=False, ax=None, figsize=None, showmeans=True, alpha=None, cmap="Blues",
          color=None, num_quantiles=19, means_color=None, means_linestyle="solid", ylabel=None, **kwargs):
    """Plots a (paths x stages) matrix against the stage index x; returns the Axes.

    The keyword arguments are described in the module docstring and in
    :meth:`Simulation.plot_stage_objective <fast_sddp.Simulation.plot_stage_objective>`;
    `ylabel` labels the y axis of axes without a label.
    """
    import matplotlib.pyplot as plt
    if kind not in ("fanchart", "spaghetti", "boxplot"):
        raise ValueError("kind must be fanchart, spaghetti or boxplot")
    y = np.asarray(y, dtype=float)
    if cumsum:
        y = np.nancumsum(y, axis=1)
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    labels = x if x is not None else range(y.shape[1])
    xs = np.asarray(list(labels))
    dates = np.issubdtype(xs.dtype, np.datetime64) or xs.dtype == object
    if kind == "boxplot":
        xs = np.arange(y.shape[1])
    elif dates:
        import matplotlib.dates as mdates
        xs = mdates.date2num(xs)
    style_axes(ax)
    if kind == "spaghetti":
        spaghetti(xs, y, ax, alpha=0.2 if alpha is None else alpha, cmap=cmap, color=color, **kwargs)
    elif kind == "fanchart":
        fanchart(xs, y, ax, alpha=alpha, color=BLUE if color is None else color, num_quantiles=num_quantiles,
                 **kwargs)
    else:
        boxplot(labels, y, ax, color=BLUE if color is None else color, **kwargs)
    if dates and kind != "boxplot":
        locator = mdates.AutoDateLocator()
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    if showmeans:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # stages where the quantity does not exist
            means = np.nanmean(y, axis=0)
        ax.plot(xs, means, color=ORANGE if means_color is None else get_color(means_color),
                linestyle=means_linestyle, linewidth=2.0, path_effects=_halo(ax, 2.0))
    if kind != "boxplot" and len(xs) > 1:
        ax.set_xlim(xs[0], xs[-1])
    if not ax.get_xlabel() and getattr(x, "name", None) and not dates:
        ax.set_xlabel(str(x.name))
    if not ax.get_ylabel() and ylabel:
        ax.set_ylabel(ylabel)
    return ax


def _legend_above(ax, handles, labels, layouts=None):
    """Legend above the axes: one row, or the fewest rows (filled row by row) that fit the width of
    the axes (after the figure's layout engine, constrained or tight, has placed them). layouts:
    instead, the candidates (ncol, handles, labels) in the order to try, filled column by column
    as matplotlib does; the first that fits is taken, else the last."""
    options = dict(loc="lower left", bbox_to_anchor=(0.0, 1.02), borderaxespad=0.0, frameon=False,
                   fontsize="small", handlelength=1.8, columnspacing=1.5, labelcolor=_INK)
    try:
        renderer = ax.figure.canvas.get_renderer()
        engine = ax.figure.get_layout_engine()
        if engine is not None:
            engine.execute(ax.figure)
        width = ax.get_window_extent(renderer).width
    except Exception:   # a canvas without a renderer: one entry per row
        renderer = None
    if layouts is None:
        layouts = []
        for ncol in range(len(handles), 0, -1):
            rows = -(-len(handles) // ncol)
            order = [i * ncol + j for j in range(ncol) for i in range(rows) if i * ncol + j < len(handles)]
            layouts.append((ncol, [handles[i] for i in order], [labels[i] for i in order]))
    for ncol, hs, ls in layouts:
        legend = ax.legend(hs, ls, ncol=ncol, **options)
        if renderer is not None and legend.get_window_extent(renderer).width <= width:
            break
    return legend


def _column_layouts(groups):
    """Legend layouts for _legend_above that keep related entries in one column: groups is a list
    of columns, each a list of (handle, label). The candidates: all entries in one row, one column
    per group, then the first and the last groups in one column and the others in a second one,
    then a single column. Shorter columns are padded with empty entries."""
    from matplotlib.lines import Line2D
    blank = (Line2D([], [], linestyle="none"), "")

    def columns(cols):
        rows = max(len(c) for c in cols)
        entries = [e for c in cols for e in c + [blank] * (rows - len(c))]
        return len(cols), [e[0] for e in entries], [e[1] for e in entries]
    flat = [e for g in groups for e in g]
    layouts = [(len(flat), [e[0] for e in flat], [e[1] for e in flat]), columns(groups)]
    if len(groups) > 2:
        layouts.append(columns([groups[0] + [e for g in groups[2:] for e in g], groups[1]]))
    layouts.append((1, [e[0] for e in flat], [e[1] for e in flat]))
    return layouts


def _plot_convergence(summary, *, window_size, maximize, risk_adjusted, confidence, x="iteration", ax=None,
                      figsize=None, ylim="auto", show_fresh=True, legend=True, bound_color=None, policy_color=None,
                      tolerance=None, half_widths=None):
    """Convergence plot of a training summary (see DynamicOptimizer.plot_convergence). confidence: the
    level of the one-sided bounds at the ends of the band (that of the screen) and, without half_widths,
    of the bars. half_widths: the half-widths of the tests at their own levels, one per row of a test in
    the order of the rows (DynamicOptimizer.convergence_tests), or None. A summary of an earlier version
    without the test columns (before 2026-11-15) is drawn as it was then: the row of a test reports the
    test, so the line of the window skips it. tolerance: the gap tolerance of
    the convergence check, drawn as a band of width tolerance * |bound| on the policy's side of the bound,
    or None."""
    import matplotlib.pyplot as plt
    if len(summary) == 0:
        raise ValueError("plot_convergence: no iterations yet; call solve() or iterate() first")
    bound_color = BLUE if bound_color is None else get_color(bound_color)
    policy_color = ORANGE if policy_color is None else get_color(policy_color)
    # The ends of the band and of the bars are one-sided normal bounds: the band at the level of the
    # screen, the bar of a test at the level of the test (its half-width q_j s / sqrt(n)), so that the end
    # that is worse for the policy is the bound that the check compared with the tolerance band.
    z = _StandardNormal().inv_cdf(confidence)

    k = summary.index.to_numpy()
    xs = k if x == "iteration" else summary["seconds"].to_numpy()
    bound = summary["optimistic_bound"].to_numpy()
    value = summary["policy_value"].to_numpy()
    error = summary["std_error"].to_numpy()
    # The tests of the convergence check are the rows whose column fresh_test (the trigger of the test)
    # is not NONE. Every row reports the window of the last window_size forward objectives, and the row
    # of a test also the sample of its test paths in the test columns. In a summary of an earlier
    # version without the test columns, the row of a test reports the test instead of the window, and
    # without the column fresh_test the rows of the tests are those with another sample size than
    # min(k, window_size).
    if "fresh_test" in summary:
        fresh = (summary["fresh_test"].astype(str) != "NONE").to_numpy()
    else:
        fresh = summary["sample_size"].to_numpy() != np.minimum(k, window_size)
    if "test_value" in summary:
        window = np.ones(len(k), dtype=bool)
        test_value = summary["test_value"].to_numpy(dtype=float)
        test_error = summary["test_std_error"].to_numpy(dtype=float)
    else:
        window = ~fresh
        test_value, test_error = value, error
    if not show_fresh:
        fresh = np.zeros_like(fresh)
    # The band starts with the first full window: the intervals of the first few forward paths are
    # very wide and say little (all rows while no window is full yet).
    band = window & (k >= (window_size if k[-1] >= window_size else 1))
    lower, upper = value - z * error, value + z * error
    tol_edge = None
    if tolerance and not risk_adjusted:
        tol_edge = bound - tolerance * np.abs(bound) if maximize else bound + tolerance * np.abs(bound)

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    style_axes(ax)
    # Drawn with labels (the z-order puts the bands at the back), so that lines added later with a
    # label join these entries in a new ax.legend().
    bound_line, = ax.plot(xs, bound, color=bound_color, linewidth=2.0, zorder=3,
                          label=("Upper bound" if maximize else "Lower bound")
                          + (" (risk-adjusted)" if risk_adjusted else ""))
    # The policy estimate bounds the optimum from the other side (with a risk measure it is the mean
    # objective, not a bound of the risk-adjusted one).
    line, = ax.plot(xs[window], value[window], color=policy_color, linewidth=1.2, zorder=2,
                    label="Policy value" if risk_adjusted else "Lower bound" if maximize else "Upper bound")
    marks = tol_area = None
    if fresh.any():
        # The estimates of the tests: a dot with its interval drawn over it in a darker shade, with caps, so
        # that an interval shorter than the dot stays visible. They are clipped at the top and the bottom
        # of the axes but not at the sides, so that the dot at the last iteration is complete at the right
        # edge of the axes, whatever their width.
        from matplotlib.colors import to_rgb
        from matplotlib.transforms import Bbox, TransformedBbox
        dark = tuple(0.55 * c for c in to_rgb(policy_color))
        bars = z * test_error[fresh]
        if half_widths is not None:
            # The tests' own half-widths, one per row of a test (an infinite one, at the level 1, draws no
            # bar). While a background run adds rows, the newest tests may be missing: they keep z times
            # their standard error.
            h = np.asarray(half_widths, dtype=float)
            m = min(len(h), len(bars))
            bars[:m] = np.where(np.isfinite(h[:m]), h[:m], np.nan)
        marks = ax.errorbar(xs[fresh], test_value[fresh], yerr=bars, fmt="o", markersize=5.5,
                            color=policy_color, markeredgecolor=ax.get_facecolor(), markeredgewidth=1.0,
                            ecolor=dark, elinewidth=1.3, capsize=3.0, capthick=1.3, zorder=4,
                            label="Convergence check")
        data_line, caps, bars = marks.lines
        clip = TransformedBbox(Bbox([[-0.1, 0.0], [1.1, 1.0]]), ax.transAxes)
        for artist in (data_line,) + tuple(caps) + tuple(bars):
            artist.set_clip_box(clip)
        for artist in tuple(caps) + tuple(bars):
            artist.set_zorder(4.5)                   # over the dot
    level = round(100.0 * confidence, 6)            # the level gamma of the one-sided bounds, in percent
    band_area = ax.fill_between(xs[band], lower[band], upper[band], color=policy_color, alpha=0.15, linewidth=0,
                                zorder=1, label="Confidence band ($\\gamma$ = %g %%)" % level)
    if tol_edge is not None:            # from the first full window on, over the rows of the checks too
        rows = k >= (window_size if k[-1] >= window_size else 1)
        tol_area = ax.fill_between(xs[rows], tol_edge[rows], bound[rows], color=bound_color, alpha=0.12, linewidth=0,
                                   zorder=0.5, label="Tolerance (%g %%)" % round(100.0 * tolerance, 6))
    # legend columns: the bound and its tolerance, the estimate and its band, the checks
    groups = [[(h, h.get_label()) for h in g if h is not None]
              for g in ((bound_line, tol_area), (line, band_area), (marks,))]
    groups = [g for g in groups if g]
    handles = [e[0] for g in groups for e in g]
    labels = [e[1] for g in groups for e in g]

    if isinstance(ylim, str):
        # The frame: the bound, the window estimates and the estimates of the tests (shown ones only) of
        # the rows from k0 on, so that both curves
        # approach each other in view. k0 = ceil(K / 10) + w is the first row whose window of the last w
        # forward passes lies after the first tenth of the iterations, but at most ceil(K / 2), so that
        # the frame covers at least the second half of the run, and at least w, the first full window
        # (ceil(K / 2) while no window is full). The first bounds, and the estimates whose windows still
        # hold the first forward passes, are far off and would flatten the rest. The bands and the
        # intervals do not set the range: a band widened by one outlying forward pass in the window
        # would zoom out, and a narrow one zoom in on the noise of the estimate.
        K = int(k[-1])
        if K >= window_size:
            k0 = max(window_size, min(math.ceil(K / 10) + window_size, math.ceil(K / 2)))
        else:
            k0 = math.ceil(K / 2)
        late = k >= k0
        v = np.concatenate([bound[late], value[late & window], test_value[late & fresh]])
        v = v[np.isfinite(v)]
        if v.size:
            lo, hi = float(v.min()), float(v.max())
            pad = 0.06 * ((hi - lo) or max(abs(hi), 1.0))
            ax.set_ylim(lo - pad, hi + pad)
    elif ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xlim(0.0, 1.015 * float(xs[-1]))   # room for a marker at the last iteration
    if not ax.get_xlabel():
        ax.set_xlabel("iteration" if x == "iteration" else "training time (seconds)")
    if not ax.get_ylabel():
        ax.set_ylabel("objective")
    if legend is True:
        _legend_above(ax, handles, labels, layouts=_column_layouts(groups))
    elif legend:
        ax.legend(handles, labels, loc=legend, frameon=False, fontsize="small", labelcolor=_INK)
    return ax
