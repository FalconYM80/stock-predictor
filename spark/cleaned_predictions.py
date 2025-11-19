import shutil, glob, os

src = r"C:/Users/msmc3/Downloads/stock-predictor/predictions_raw"
dst = r"C:/Users/msmc3/Downloads/stock-predictor/predictions"

os.makedirs(dst, exist_ok=True)

for f in glob.glob(os.path.join(src, "part-*.csv")):
    try:
        shutil.copy(f, dst)
    except Exception:
        pass
