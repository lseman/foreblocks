import pytest
import torch

from darts.architecture.darts.finalization import select_architecture
from darts.architecture.darts.time_series_darts import TimeSeriesDARTS
from darts.visualization import extract_selected_cell_specs


@pytest.fixture
def model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(33)
        return TimeSeriesDARTS(
            input_dim=3,
            hidden_dim=16,
            latent_dim=16,
            forecast_horizon=6,
            seq_length=12,
            num_cells=1,
            num_nodes=4,
            arch_mode="encoder_decoder",
        )


def test_cell_diagram_matches_export_and_restores_modes(model):
    model.train()
    model.cells[0].edges[0].eval()
    modes = [m.training for m in model.modules()]
    expected = select_architecture(model).cells[0].edges
    actual = extract_selected_cell_specs(model)[0]["selected_edges"]
    assert len(actual) == len(expected) > 0
    for row, edge in zip(actual, expected, strict=True):
        assert row == {key: getattr(edge, key) for key in row}
    assert modes == [m.training for m in model.modules()]


def test_named_and_differentiable_views_agree(model):
    probabilities = model.get_all_alphas()
    weights = model.get_operation_weights()
    for key in (
        "encoder_self_attention",
        "decoder_self_attention",
        "decoder_cross_attention",
    ):
        p = probabilities[key]
        torch.testing.assert_close(p, p.new_tensor(list(weights[key].values())))
        assert p.requires_grad
        p[0].backward()
    assert any(
        param.grad is not None and param.grad.abs().sum() > 0
        for name, param in model.named_parameters()
        if "attn_alphas" in name
    )


def test_diagrams_render_without_global_style_changes(model):
    plt = pytest.importorskip("matplotlib.pyplot")
    with plt.rc_context({"figure.dpi": 87}):
        from darts.visualization import (
            draw_selected_darts_cell_topology,
            draw_selected_transformer_architecture,
        )

        for draw in (
            draw_selected_darts_cell_topology,
            draw_selected_transformer_architecture,
        ):
            fig, _ = draw(model)
            try:
                fig.canvas.draw()
                assert plt.rcParams["figure.dpi"] == 87
            finally:
                plt.close(fig)


def test_operation_analysis_uses_actual_candidates(capsys):
    plt = pytest.importorskip("matplotlib.pyplot")
    from darts.evaluation import StreamlinedDARTSAnalyzer

    rows = [
        dict(
            candidate_id=i,
            score=i,
            success=True,
            selected_ops=[op],
            metrics={"metrics": {"my_metric": i}},
        )
        for i, op in enumerate(["CustomOp", "Identity", "CustomOp"])
    ]
    analyzer = StreamlinedDARTSAnalyzer(
        {"candidates": [*rows, {"success": False}], "top_candidates": rows[:1]}
    )
    ops = analyzer.patterns["operation_analysis"]
    assert ops["overall"] == {"CustomOp": 2, "Identity": 1}
    assert ops["top_candidates"]["CustomOp"] == 1
    assert capsys.readouterr().out == ""
    fig = analyzer.plot_metric_architecture_correlations()
    plt.close(fig)


def test_report_with_tied_scores_preserves_unrelated_figures(tmp_path, monkeypatch):
    plt = pytest.importorskip("matplotlib.pyplot")
    from darts.evaluation.analyzer import analyze_darts_search

    rows = [
        dict(candidate_id=i, score=1.0, success=True, selected_ops=["TimeConv"])
        for i in range(3)
    ]
    previous = plt.figure()
    save = plt.Figure.savefig

    def small_save(fig, path, **kwargs):
        save(fig, path, dpi=30)

    monkeypatch.setattr(plt.Figure, "savefig", small_save)
    try:
        analyzer = analyze_darts_search({"candidates": rows}, plot_dir=str(tmp_path))
        assert len(list(tmp_path.glob("*.png"))) == 6
        assert (tmp_path / "insights_report.txt").is_file()
        assert "arch_config" not in analyzer.analysis_df
        assert plt.fignum_exists(previous.number)
    finally:
        plt.close(previous)
