import numpy as np

from ssvep1 import beta, data


def test_beta_reorder_matches_frequency():
    freqs, _ = data.stimulus_table()
    for i in (1, 16):
        shifted, y = beta.load_subject(i, 0.5, [0.14])
        raw = shifted[0.14]
        _, info = beta.read(i)
        sorted_x = np.empty_like(raw)
        sorted_x[np.arange(4).repeat(40) * 40 + y] = raw
        for b in (0, 3):
            for c in (0, 17, 39):
                cond = np.flatnonzero(np.isclose(info.freqs, freqs[c]))[0]
                np.testing.assert_array_equal(sorted_x[b * 40 + c], raw[b * 40 + cond])


def test_beta_folds_partition_subjects():
    folds = data.folds("BETA")
    tested = np.concatenate([te for _, _, te in folds])
    assert sorted(tested) == list(range(70))
    for _, tr, te in folds:
        assert not set(tr) & set(te) and len(tr) + len(te) == 70
