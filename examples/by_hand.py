"""Collapse and SIGReg, by hand. Run it with: python examples/by_hand.py

First we see why a constant embedding gives zero prediction loss.
Then we score three clouds of embeddings with SIGReg: collapsed, stretched, and isotropic.
"""

from poc.experiments.by_hand import by_hand

d = by_hand()
c = d["collapse"]
print("Three target embeddings, predictor always outputs their mean", c["mean_target"])
print("  target              squared error to mean")
for r in c["rows"]:
    print(f"  {r['target']!s:20s} {r['squared_error_to_mean']:.4f}")
print(f"  prediction MSE = {c['mse_predict_mean']:.4f}")
print(f"\nCollapsed encoder: every target is {c['constant']}")
print(f"  prediction MSE = {c['mse_collapsed']:.4f}")

print(f"\nSIGReg on {d['n']} points in {d['dim']} dimensions, {d['slices']} random slices")
for cloud in d["clouds"]:
    print(
        f"  {cloud['cloud']:12s} SIGReg = {cloud['sigreg']:9.4f}   "
        f"std min/mean/max = {cloud['std_min']:.4f} / {cloud['std_mean']:.4f} / "
        f"{cloud['std_max']:.4f}"
    )
    print("    t     empirical CF (real)   Gaussian CF")
    for r in cloud["cf_table"]:
        print(f"    {r['t']:<5g} {r['ecf_real']:19.4f}   {r['gaussian_cf']:.4f}")
