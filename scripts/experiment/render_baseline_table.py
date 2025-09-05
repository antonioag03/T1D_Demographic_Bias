import os
import pandas as pd
import matplotlib.pyplot as plt

# ---------- Config ----------
INPUT_PATH = "../../RELIEF-T1D/results/T1DiabetesGranada/metrics_general.xlsx"
OUTPUT_PATH = "./T1DiabetesGranada_baseline_results.png"
TITLE = "T1DiabetesGranada - Baseline Model Results"

# ---------- Helpers ----------
def load_table(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext in [".xlsx", ".xls"]:
        return pd.read_excel(path, index_col=0)  # use first column (Range) as row labels
    elif ext in [".csv", ".tsv"]:
        sep = "," if ext == ".csv" else "\t"
        return pd.read_csv(path, sep=sep, index_col=0)
    else:
        raise ValueError(f"Unsupported file extension: {ext}")

def render_table_image(df: pd.DataFrame, title: str, out_path: str):
    df = df.copy()

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.axis("off")

    # Draw table
    table = ax.table(
        cellText=df.values,
        rowLabels=df.index,
        colLabels=df.columns,
        cellLoc="center",
        loc="center"
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.4)

    # --- Place title just above the table (not the axes) ---
    fig.canvas.draw()  # needed to compute the table's bounding box
    bbox = table.get_window_extent(fig.canvas.get_renderer())
    bbox_fig = bbox.transformed(fig.transFigure.inverted())
    x_center = (bbox_fig.x0 + bbox_fig.x1) / 2
    y_top = bbox_fig.y1
    fig.text(x_center, min(y_top + 0.1, 0.985), title,
             ha="center", va="bottom", fontsize=16)  # no bold

    # Save
    out_dir = os.path.dirname(out_path)
    if out_dir and out_dir not in (".",):
        os.makedirs(out_dir, exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

# ---------- Run ----------
if __name__ == "__main__":
    df = load_table(INPUT_PATH)
    render_table_image(df, TITLE, OUTPUT_PATH)

