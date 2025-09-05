import os
import pandas as pd
import matplotlib.pyplot as plt

# --- Configuración ---
BASE_RESULTS = '/home/antonioag/RELIEF-T1D/results'
DATASETS     = ['DiaTrend', 'REPLACE-BG', 'T1DiabetesGranada']
GENDERS      = ['male', 'female']
AGES         = ['young', 'young_adult', 'adult', 'elder']

def load_diff(dataset, train_group, test_group):
    """
    Intenta primero cargar en carpeta train-test; si no existe,
    carga en carpeta test (caso train==test).
    """
    # 1) ruta cruzada
    cross_folder = f"{train_group}-{test_group}"
    cross_path   = os.path.join(BASE_RESULTS, dataset, cross_folder, 'metrics_diff.xlsx')
    if os.path.exists(cross_path):
        return pd.read_excel(cross_path, index_col=0)

    # 2) si no existe, intentamos la carpeta de solo test_group
    simple_path = os.path.join(BASE_RESULTS, dataset, test_group, 'metrics_diff.xlsx')
    if os.path.exists(simple_path):
        return pd.read_excel(simple_path, index_col=0)

    return None
def plot_pivot(dataset, row_labels, col_labels, title, out_path):
    n_rows, n_cols = len(row_labels), len(col_labels)
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(6 * n_cols, 3.5 * n_rows),
        squeeze=False,
        gridspec_kw={
            'left':   0.3,
            'right':  0.95,
            'bottom': 0.15,
            'top':    0.7,
            'wspace': 1,
            'hspace': 5
        }
    )

    # Título general, arriba con y=0.97
    fig.suptitle(f"{dataset} — {title}", fontsize=16, y=0.96)

    # “Test group” justo debajo del suptitle, en y=0.90
    fig.text(0.5, 0.90, 'Test group', ha='center', va='center', fontsize=14)

    # Cabeceras de columnas
    for j, tg in enumerate(col_labels):
        # sube un poco el pad para separarlo del “Test group”
        axes[0][j].set_title(tg, fontsize=12, pad=70)

    # Dibujado de tablas igual que antes
    for i, tr in enumerate(row_labels):
        for j, tg in enumerate(col_labels):
            ax = axes[i][j]
            ax.axis('off')
            df = load_diff(dataset, train_group=tr, test_group=tg)

            if df is None:
                continue

            colors = []
            for _, row in df.iterrows():
                row_colors = []
                for col, val in zip(df.columns, row):
                    if col == 'A + B':
                        row_colors.append('lightgreen' if val>0 else 'lightcoral' if val<0 else 'lightgrey')
                    else:
                        row_colors.append('white')
                colors.append(row_colors)

            tbl = ax.table(
                cellText=df.values,
                rowLabels=df.index,
                colLabels=df.columns,
                cellColours=colors,
                loc='center'
            )
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(10)
            tbl.scale(1.4, 1.8)

            col_idx = df.columns.get_loc('A + B')   # posición de la columna
            nrows = len(df)
            for i_row in range(nrows):
                v = df.iat[i_row, col_idx]
                if isinstance(v, (int, float)) and abs(v) > 1.0:
                    cell = tbl[(i_row+1, col_idx)]
                    cell.get_text().set_fontweight('bold')


    
    # Etiqueta “Train group” y etiquetas de fila
    fig.text(0.02, 0.5, 'Train group', va='center', ha='center', rotation='vertical', fontsize=14)
    for i, tr in enumerate(row_labels):
        pos = axes[i][0].get_position()
        y = pos.y0 + pos.height/2
        fig.text(0.15, y, tr, va='center', ha='right', fontsize=12)

    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


# --- Generación ---
for ds in DATASETS:
    # Género 2×2
    out_g = os.path.join(BASE_RESULTS, ds, 'plots', f"{ds}_gender_comparison.png")
    plot_pivot(ds, GENDERS, GENDERS, "Gender Comparison", out_g)

    # Edad 4×4
    out_a = os.path.join(BASE_RESULTS, ds, 'plots', f"{ds}_age_comparison.png")
    plot_pivot(ds, AGES, AGES, "Age Comparison", out_a)
