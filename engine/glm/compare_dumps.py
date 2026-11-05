"""Compare FAIE-GLM's per-layer residual streams (_g2_Lxx.npy) with FAIE-GLM v0's (_fg_Lxx.npy), first position.

  python -I compare_dumps.py
"""
import numpy as np

V0 = r"E:\ABU\FAIE2\serve\packs\glm\_fg_L%02d.npy"
G2 = r"E:\ABU\FAIE2\engine\glm\_g2_L%02d.npy"
worst = 0.0
for il in range(45):
    a = np.load(V0 % il).astype(np.float64)[0]
    b = np.load(G2 % il).astype(np.float64)[0]
    rel = np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-30)
    worst = max(worst, rel)
    print(f"L{il:02d}  rel L2 {rel:.3e}  max abs {np.abs(a - b).max():.3e}  |v0| {np.linalg.norm(a):.3e}")
print(f"worst rel L2 {worst:.3e}")
