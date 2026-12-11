"""A small fake ``artifacts/`` folder for the analyses that read the main experiment."""

import numpy as np
import pandas as pd


def fake_artifacts(root, datasets=("a", "b", "c", "d", "e", "f"), seeds=(0, 1), n=60):
    """Seed folders with measures and references, and the correlation tables of the experiment.

    Measures: ``kDN_dtw`` and ``LSC_dtw`` (classical), ``mTLSC`` (proposed, the best by construction).
    """
    rng = np.random.default_rng(0)
    rho = {"probability": {}, "error": {}}
    for name in datasets:
        for seed in seeds:
            folder = root / f"seed={seed}" / name
            folder.mkdir(parents=True)
            hardness = rng.uniform(size=n)
            references = pd.DataFrame(
                {"probability": hardness, "error": np.round(hardness * 4) / 4}
            )
            measures = pd.DataFrame(
                {
                    "kDN_dtw": hardness + rng.normal(0, 0.6, n),
                    "LSC_dtw": hardness + rng.normal(0, 0.5, n),
                    "mTLSC": hardness + rng.normal(0, 0.2, n),
                }
            )
            references.to_csv(folder / "references.csv", index=False)
            measures.to_csv(folder / "measures.csv", index=False)
            for file in ("oof_probabilities.npz",):
                (folder / file).write_bytes(b"")
    for kind in rho:
        rows = {}
        for name in datasets:
            ref = pd.read_csv(root / "seed=0" / name / "references.csv")[kind]
            ms = pd.read_csv(root / "seed=0" / name / "measures.csv")
            rows[name] = ms.corrwith(ref, method="spearman")
        pd.DataFrame(rows).T.to_csv(root / f"correlation_{kind}.csv")
    return list(datasets)
