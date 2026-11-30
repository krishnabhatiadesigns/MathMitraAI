import io

from ml.training.train_mathwriting_symbol_model import parse_inkml, rasterize_symbol


def test_inkml_trace_parsing_and_symbol_rasterization() -> None:
    inkml = b"""
    <ink xmlns="http://www.w3.org/2003/InkML">
      <trace id="3">10 20 0,12 22 1,14 24 2</trace>
    </ink>
    """
    traces = parse_inkml(io.BytesIO(inkml))
    raster = rasterize_symbol(traces, [3])

    assert len(traces[3]) == 3
    assert raster is not None
    assert raster.shape == (28 * 28,)
    assert raster.any()
    assert rasterize_symbol(traces, [99]) is None
