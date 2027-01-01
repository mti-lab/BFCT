"""Figures for a paper, drawn from the outputs of finished experiments.

These scripts run outside the pipeline: ``report`` never calls them. Each one
reads the results or figure data of experiments and draws them again in a paper's layout
(no figure title, shared axis labels, one legend below the panels).

- ``panels``: the QPS figures of several static experiments side by side;
- ``costs``: the build time, index size and memory of several static
  experiments as grouped bars;
- ``drift``: the drift figures of one dynamic experiment;
- ``drift_selectivity``: one selectivity of several dynamic experiments;
- ``update_time``: the update times of several dynamic experiments side by side;
- ``ablation``: the points of an ablation study (``studies/``).

``reproduce/plot_figures.sh`` and ``reproduce/plot_ablation_figures.sh`` hold
the commands that draw the figures of the paper.

They draw with the pipeline's plotting code (``bfct_bench.plot``,
``plot_drift``, ``plot_costs``), so a method looks the same and the same points
are drawn as in the experiment's own figures. The dependency goes one way:
the pipeline does not import this package. Code shared by the paper scripts
only is in ``common``.
"""
