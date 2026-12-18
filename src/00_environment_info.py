"""Writes exact software versions and hardware details (Reviewer 3, Comment 8 / Section 3.8 of the paper)."""
import platform, sys, os, importlib
from common import RESULTS, SEED

pkgs = ["numpy", "pandas", "scipy", "sklearn", "xgboost", "catboost", "optuna", "shap", "lime",
        "statsmodels", "matplotlib", "seaborn", "joblib"]
lines = [f"Python: {sys.version.split()[0]}", f"Platform: {platform.platform()}",
         f"Processor: {platform.processor() or 'n/a'}", f"CPU cores: {os.cpu_count()}"]
try:
    mem = [l for l in open('/proc/meminfo') if l.startswith('MemTotal')][0].split()[1]
    lines.append(f"RAM: {int(mem) / 1024 / 1024:.1f} GB")
except Exception:
    pass
try:
    import subprocess
    gpu = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=5).stdout.strip()
    lines.append(f"GPU: {gpu or 'none used'}")
except Exception:
    lines.append("GPU: none used")
for p in pkgs:
    try:
        lines.append(f"{p}: {importlib.import_module(p).__version__}")
    except Exception:
        lines.append(f"{p}: not installed")
lines.append(f"Random seed used everywhere: {SEED}")
text = "\n".join(lines)
(RESULTS / "environment.txt").write_text(text + "\n")
print(text)
