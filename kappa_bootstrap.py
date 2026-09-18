import pandas as pd
import numpy as np
from sklearn.metrics import cohen_kappa_score

np.random.seed(42)
N_BOOT = 10000

df = pd.read_csv("manual_review.csv")
human = df["human_label"].values
proxy = df["proxy_label"].values
n = len(df)

observed_kappa = cohen_kappa_score(human, proxy)
print(f"Observed kappa (full 60 pairs): {observed_kappa:.4f}")

boot_kappas = []
for _ in range(N_BOOT):
    idx = np.random.choice(n, size=n, replace=True)
    h_sample = human[idx]
    p_sample = proxy[idx]
    # cohen_kappa_score can be undefined if a resample has only one class
    if len(set(h_sample)) < 2 and len(set(p_sample)) < 2:
        continue
    try:
        k = cohen_kappa_score(h_sample, p_sample)
        if not np.isnan(k):
            boot_kappas.append(k)
    except Exception:
        continue

boot_kappas = np.array(boot_kappas)
ci_low, ci_high = np.percentile(boot_kappas, [2.5, 97.5])

print(f"Valid bootstrap replicates: {len(boot_kappas)} / {N_BOOT}")
print(f"95% CI: [{ci_low:.4f}, {ci_high:.4f}]")
print(f"Bootstrap mean kappa: {boot_kappas.mean():.4f}")
print(f"Bootstrap std: {boot_kappas.std():.4f}")

# also report simple agreement % for context
agreement = (human == proxy).mean()
print(f"\nRaw agreement: {agreement:.4f} ({agreement*100:.1f}%)")

# confusion breakdown
tp = ((human==1)&(proxy==1)).sum()
tn = ((human==0)&(proxy==0)).sum()
fp = ((human==0)&(proxy==1)).sum()
fn = ((human==1)&(proxy==0)).sum()
print(f"\nConfusion: TP={tp} TN={tn} FP={fp} FN={fn}")