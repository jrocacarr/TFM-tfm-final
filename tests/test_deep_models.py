import pytest

torch = pytest.importorskip("torch")

from epipred.deep_models import (
    GRURegressor,
    LSTMRegressor,
    MLPRegressor,
    TransformerRegressor,
    build_deep_model,
)


def test_lstm_forward_shape():
    model = LSTMRegressor(n_features=5, hidden=16, layers=1)
    assert model(torch.randn(4, 8, 5)).shape == (4,)


def test_gru_forward_shape():
    model = GRURegressor(n_features=5, hidden=16, layers=1)
    assert model(torch.randn(4, 8, 5)).shape == (4,)


def test_mlp_forward_shape_and_window_validation():
    model = MLPRegressor(n_features=5, sequence_length=8, hidden=16)
    assert model(torch.randn(4, 8, 5)).shape == (4,)
    with pytest.raises(ValueError, match="espera 8"):
        model(torch.randn(4, 7, 5))


def test_transformer_forward_and_attention_shape():
    model = TransformerRegressor(n_features=5, d_model=16, heads=4, layers=2, max_length=12)
    x = torch.randn(3, 8, 5)
    prediction = model(x)
    prediction_with_attention, attention = model(x, return_attention=True)
    assert prediction.shape == (3,)
    assert prediction_with_attention.shape == (3,)
    assert attention.shape == (3, 8, 8)


@pytest.mark.parametrize("architecture", ["mlp", "gru", "lstm", "transformer"])
def test_model_factory_supports_all_architectures(architecture):
    model = build_deep_model(
        architecture,
        n_features=5,
        config={"hidden": 16, "layers": 1, "d_model": 16, "heads": 4},
        sequence_length=8,
    )
    assert model(torch.randn(2, 8, 5)).shape == (2,)


def test_sequence_builder_never_crosses_countries_or_missing_weeks():
    import numpy as np
    import pandas as pd
    from epipred.deep_training import _make_sequences

    dates = pd.to_datetime([
        "2020-01-06", "2020-01-13", "2020-01-27", "2020-02-03",
        "2020-01-06", "2020-01-13", "2020-01-27", "2020-02-03",
    ])
    frame = pd.DataFrame({
        "iso3": ["ESP"] * 4 + ["FRA"] * 4,
        "week_start": dates,
        "target": np.arange(8, dtype=float),
    })
    transformed = np.arange(8, dtype=float).reshape(-1, 1)
    sequences, targets, metadata = _make_sequences(frame, transformed, ["x"], 2, "target")
    assert sequences.shape == (4, 2, 1)
    assert targets.tolist() == [1.0, 3.0, 5.0, 7.0]
    assert metadata["iso3"].tolist() == ["ESP", "ESP", "FRA", "FRA"]
    assert sequences[:, :, 0].tolist() == [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0]]


def test_sequence_history_can_include_missing_target_rows():
    import numpy as np
    import pandas as pd
    from epipred.deep_training import _make_sequences

    frame = pd.DataFrame({
        "iso3": ["ESP"] * 3,
        "week_start": pd.to_datetime(["2020-01-06", "2020-01-13", "2020-01-20"]),
        "target": [1.0, np.nan, 3.0],
    })
    transformed = np.array([[10.0], [20.0], [30.0]])
    sequences, targets, metadata = _make_sequences(frame, transformed, ["x"], 3, "target")
    assert sequences.shape == (1, 3, 1)
    assert sequences[0, :, 0].tolist() == [10.0, 20.0, 30.0]
    assert targets.tolist() == [3.0]
    assert metadata["iso3"].tolist() == ["ESP"]


def test_sequence_builder_rejects_duplicate_country_weeks():
    import numpy as np
    import pandas as pd
    from epipred.deep_training import _make_sequences

    frame = pd.DataFrame({
        "iso3": ["ESP", "ESP"],
        "week_start": pd.to_datetime(["2020-01-06", "2020-01-06"]),
        "target": [1.0, 2.0],
    })
    with pytest.raises(ValueError, match="més d'una fila"):
        _make_sequences(frame, np.ones((2, 1)), ["x"], 1, "target")
