"""Fit the diffusion surrogate used by km_common.py (DIFF_MODEL) from Widom-insertion TST data.

Input: a table with columns n, temperature, D (m^2/s), the cell-axis average of the TST diffusion
coefficients (D_avg = mean of D_A, D_B, D_C). Default: data/diffusion/diffusion_widom_fixed_cell_20261215.pkl
(complete NU-1000 cell; the earlier surrogate, diffusion_extrap_model_defective_cell.pkl, was fit the same way on
the defective cell, which lacked 12 Zr, 8 O and 4 H).
Model: DiffusionLinearExtrapPlaceHolder (D/sqrt(T) linear in scaled T per n; n > 10 from C8 and C10 by mass scaling).

    python scripts/fit_diffusion_surrogate.py [data.pkl] [out.pkl]
"""
import sys
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from kinetic_model.constants.diffusion import DiffusionLinearExtrapPlaceHolder

src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'data/diffusion/diffusion_widom_fixed_cell_20261215.pkl'
out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / 'data/processed/diffusion_extrap_model.pkl'
d = pd.read_pickle(src)
model = DiffusionLinearExtrapPlaceHolder().fit(d, D_col='D')
joblib.dump(model, out)
print(f'{out.name}: fit on {src.name}, {len(d)} points, n = {sorted(d.n.unique())}')
