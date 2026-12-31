import ast
from zipfile import ZipFile

import pytest
from tokenizers import Tokenizer, models

from climb.architecture import architecture
from climb.fetch import digest
from climb.portable import write_weights
from climb.runtime import experiment_config, write_json
from climb.standalone import archive, assets, extract


def test_extract_copies_only_the_named_items_including_decorators():
    text = "import os\n@decorate\ndef keep(): return 1\n\nDROP=2\nKEEP=3"
    result = extract(text, ["keep", "KEEP"])
    assert "import" not in result and "DROP" not in result and "@decorate" in result and "KEEP=3" in result
    with pytest.raises(ValueError):
        extract(text, ["missing"])


def test_standalone_has_no_training_dependencies_or_evaluation_calls():
    blobs = assets()
    for name, data in blobs.items():
        if not name.endswith(".py"):
            continue
        for node in ast.walk(ast.parse(data)):
            if isinstance(node, ast.ImportFrom):
                if node.module.startswith("climb."):
                    assert node.module.replace(".", "/") + ".py" in blobs
            if isinstance(node, ast.Import):
                assert not {a.name for a in node.names}.intersection({"wandb", "requests", "pyarrow"})
    source = blobs["climb/portable.py"]
    assert b"load_bundle" in source and b"def export" not in source
    assert b"test-" not in blobs["climb/math_eval.py"]


def test_kit_is_deterministic_and_ignores_unrelated_files(tmp_path):
    cfg = experiment_config(n_layers=1, d_model=32, d_ff=48, n_heads=4, n_kv_heads=2, vocab_size=32)
    folder = tmp_path / "tiny-unit"
    folder.mkdir()
    meta = write_weights(architecture(cfg), folder)
    tok = folder / "tokenizer.json"
    Tokenizer(models.WordLevel({"x": 0, "[UNK]": 1}, unk_token="[UNK]")).save(str(tok))
    meta.update(tokenizer_sha256=digest(tok), name=folder.name)
    write_json(folder / "bundle.json", meta)
    (folder / "unrelated.txt").write_text("do not include")
    path = tmp_path / "model.zip"
    assert archive(folder, path) == archive(folder, tmp_path / "copy.zip")
    with ZipFile(path) as z:
        assert all(name.startswith("tiny-unit/") for name in z.namelist())
        assert "tiny-unit/weights/model.safetensors" in z.namelist()
        assert all("unrelated" not in name for name in z.namelist())
        assert b"weights/tokenizer.json" in z.read("tiny-unit/SHA256SUMS")
    with pytest.raises(FileExistsError):
        archive(folder, path)
    tok.write_text("{}")
    with pytest.raises(ValueError, match="tokenizer"):
        archive(folder, tmp_path / "bad.zip")


@pytest.mark.parametrize("stage", ["pretrain", "science", "math", "rloo", "blend"])
def test_standalone_examples_follow_training_stage(stage):
    from climb.standalone import guide

    text = guide(
        {
            "name": "experiment",
            "parameters": 72945683,
            "model": {"max_seq_len": 2048},
            "checkpoint": {"stage": stage, "step": 1234},
        }
    )
    assert ("--math" in text) == (stage in ("math", "rloo", "blend"))
    assert ("without task training" in text) == (stage == "pretrain")
    assert "1,234" in text or stage == "blend"
    assert "--choices" in text and "--support" in text and "--tokens 32" in text
