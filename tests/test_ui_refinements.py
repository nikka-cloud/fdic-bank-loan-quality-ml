import pandas as pd
import pytest
from ui_refinements import RANGE_MODES, display_limits, visible_plot_rows, performance_bar

TARGET = 'target_next_nclnlsr'

@pytest.fixture
def panel():
    return pd.DataFrame({'NCLNLSR': [0., 2., 6.5, 18., 61.7], TARGET: [0., 3., 7., 12., 40.]})

def test_adaptive_high_filter_is_not_empty(panel):
    v = panel[panel.NCLNLSR >= 6.5]
    h, s = display_limits(v, panel, TARGET, RANGE_MODES[0])
    hist, scatter = visible_plot_rows(v, TARGET, h, s)
    assert len(hist) == len(scatter) == len(v)
    assert s >= 61.7

def test_focused_is_explicit_zoom(panel):
    v = panel[panel.NCLNLSR >= 6.5]
    h, s = display_limits(v, panel, TARGET, RANGE_MODES[1])
    hist, scatter = visible_plot_rows(v, TARGET, h, s)
    assert len(hist) == 1 and scatter.empty
    assert len(v) == 3

def test_full_uses_unfiltered_source(panel):
    v = panel.iloc[:2]
    assert display_limits(v, panel, TARGET, RANGE_MODES[2])[1] > display_limits(v, panel, TARGET, RANGE_MODES[0])[1]

def test_zero_only_has_nonzero_axes(panel):
    assert display_limits(panel.iloc[:1], panel, TARGET, RANGE_MODES[0]) == (1., 1.)

def test_metric_order_and_original_data_unchanged():
    m = pd.DataFrame({'method': ['Persistence','Ridge','Random Forest','Histogram Gradient Boosting'], 'MAE':[.25,.27,.28,.29], 'R2':[.74,.75,.73,.72]})
    original = m.copy(deep=True)
    colors = {k:'#007F7B' for k in m.method}
    assert list(performance_bar(m,'MAE',colors).layout.yaxis.categoryarray)[0] == 'Persistence'
    assert list(performance_bar(m,'R2',colors).layout.yaxis.categoryarray)[0] == 'Ridge'
    pd.testing.assert_frame_equal(m, original)
