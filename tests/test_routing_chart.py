import xml.etree.ElementTree as ET

import pytest

from climb.figures import routing


def test_routing_panel_reuses_measurements_and_rejects_mixed_streams(tmp_path):
    names = ("b01-token-73m-500m", "d01-attnres-73m-500m")
    runs = [
        dict(
            name=name,
            data_hash="x",
            seed=1337,
            complete=i == 0,
            val=[
                dict(tokens=65536000, seconds=447 * (i + 1), mean=3.56 - 0.15 * i),
                dict(tokens=131072000, seconds=884 * (i + 1), mean=3.05 - 0.08 * i),
            ],
        )
        for i, name in enumerate(names)
    ]
    data = {"experiments": runs}
    routing(data, tmp_path)
    chart = tmp_path / "routing.svg"
    doc = ET.parse(chart)
    assert "In progress" in chart.read_text()
    circles = doc.findall(".//{*}circle")[2:]
    assert len(circles) == 8
    for first, second in zip(circles[:4], circles[4:], strict=True):
        assert (first.get("cy"), first.get("fill")) == (second.get("cy"), second.get("fill"))
    runs[1]["complete"] = True
    routing(data, tmp_path)
    assert "In progress" not in chart.read_text()
    runs[1]["data_hash"] = "y"
    with pytest.raises(ValueError, match="matched inputs"):
        routing(data, tmp_path)


def test_map_counts_partial_blocks_and_embedding(tmp_path):
    from climb.figures import routing_map

    stats = {}
    total = 6
    for layer in range(20):
        for mode in ("a", "m"):
            n = layer // 4 + 1 + int(layer % 4 != 0 or mode == "m")
            stats[f"layers.{layer}.attn_res_{mode}"] = {"mean": [1 / n] * n}
            total += n
    stats["final_attn_res"] = {"mean": [1 / 6] * 6}
    routing_map({"routing_weights": stats}, tmp_path)
    chart = ET.parse(tmp_path / "routing_weights.svg")
    assert len(chart.findall(".//{*}rect")) == total + 1
    stats["layers.8.attn_res_a"]["mean"] = [1.0]
    with pytest.raises(ValueError, match="inconsistent routing"):
        routing_map({"routing_weights": stats}, tmp_path)
