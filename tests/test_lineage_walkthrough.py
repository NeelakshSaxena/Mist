"""The README's AI lineage walkthrough still gives the answers it shows (CPU, a few seconds)."""
from scripts import lineage_walkthrough as W


def test_walkthrough_answers(capsys):
    res = W.main(write=False)
    assert res["A"].proven and res["A"].route == "stamp" and len(res["A"].chain) == 2
    assert not res["C"].found
    assert res["D"]["verdict"] == "verified"
    # B (no stamp) sits just over the pHash cut-off in the README; only check it never claims proof
    assert not res["B"].proven
