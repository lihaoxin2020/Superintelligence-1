import json

import numpy as np
import pytest

from climb import paired
from climb.expand import CAPS
from climb.fetch import digest
from climb.long_mix import SCHEDULE, requirements
from climb.mix import EOS, pack


def test_phase_totals_and_bounds():
    assert [sum(row.values()) for row in SCHEDULE] == [100, 100]
    for size in [125_000_000, 500_000_000, 2_500_000_000, 2_500_000_037]:
        by_key = requirements(size)
        assert set(by_key) == set(CAPS)
        assert sum(by_key.values()) == size
        assert all(0 < count <= CAPS[key] * 1_000_000 for key, count in by_key.items())
    assert requirements(2_500_000_000)["fineweb_edu"] == 812_500_000


def test_separate_pools(tmp_path):
    src = tmp_path / "extended"
    for i, name in enumerate(("a", "b")):
        path = src / "pools" / name
        path.mkdir(parents=True)
        ids = np.tile([100 + i, 3, 4, 7, EOS], 60).astype("<u2")
        ids.tofile(path / "ids.u16")
        (np.arange(61, dtype="<u8") * 5).tofile(path / "offsets.u64")
        (np.arange(60, dtype="<u8") + 60 * i).tofile(path / "hash.u64")
        meta = dict(sha256=digest(path / "ids.u16"), documents=60, tokens=300)
        (path / "manifest.json").write_text(json.dumps(meta))
    schedule = [dict(a=1, b=1), dict(a=1, b=3)]
    info = pack("extended", 400, 17, tmp_path, schedule=schedule, source_dir=src)
    assert [p["realized"] for p in info["phases"]] == [dict(a=140, b=140), dict(a=30, b=90)]
    assert digest(tmp_path / "extended-400-17" / "train.u16") == info["sha256"]
    for bad in ["quota", "baseline", "curated", "curated-clean"]:
        with pytest.raises(ValueError, match="distinct name"):
            pack(bad, 400, 17, tmp_path, schedule=schedule, source_dir=src)
    with pytest.raises(ValueError, match="strictly positive"):
        pack("extended", 100, 17, tmp_path, schedule=[dict(a=0), dict(b=2)], source_dir=src)


def test_sensitivity_checks_audit_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(paired, "ROOT", tmp_path)
    corpus = tmp_path / "corpus" / "extra"
    audit = tmp_path / "audit" / "extra"
    corpus.mkdir(parents=True)
    audit.mkdir(parents=True)
    (corpus / "manifest.json").write_text('{"sha256":"current"}')
    record = audit / "summary.json"
    record.write_text('{"sha256":"old"}')
    with pytest.raises(ValueError, match="mismatched audit"):
        paired.audit_folder("extra")
    with pytest.raises(ValueError, match="invalid corpus"):
        paired.audit_folder("../extra")
    record.write_text('{"sha256":"current"}')
    assert paired.audit_folder("extra") == audit


def test_matched_phase_quotas_and_data_pool_identity():
    from climb.mix import quotas
    from climb.reproduce import check_scale

    def meta(total):
        first = 7 * total // 10
        return dict(
            recipe="extended",
            seed=1337,
            total_tokens=total,
            pools={key: key for key in requirements(total)},
            phases=[
                dict(tokens=n, realized=quotas(w, n))
                for w, n in zip(SCHEDULE, (first, total - first), strict=True)
            ],
        )

    short, long = meta(500_000_000), meta(2_500_000_000)
    check_scale(short, long)
    short["pools"]["wiki"] = "changed"
    with pytest.raises(ValueError, match="data pools"):
        check_scale(short, long)
    short["pools"]["wiki"] = "wiki"
    # Preserve both phases' totals and each source's total. Only the timing differs.
    for phase, delta in zip(short["phases"], (1, -1), strict=True):
        phase["realized"]["wiki"] += delta
        phase["realized"]["cosmo2"] -= delta
    with pytest.raises(ValueError, match="source quotas"):
        check_scale(short, long)
    short["phases"][0]["tokens"] -= 1
    with pytest.raises(ValueError, match="phase totals"):
        check_scale(short, long)
