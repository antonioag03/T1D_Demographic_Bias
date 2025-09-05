import os
import pandas as pd
from openpyxl import load_workbook

# Directorio raíz de test_results
BASE_DIR = '/home/antonioag/RELIEF-T1D/test_results'
# Carpeta de salida
RESULTS_DIR = '/home/antonioag/RELIEF-T1D/results'
# Prefijo de archivos de métricas
METRICS_PREFIX = 'metrics'

# Columnas a mantener y procesar
METRIC_COLS = ['Range', 'A', 'B', 'C', 'D', 'E', 'A + B']
# Columnas de maximización
MAXIMIZE = ['A + B']

# Funciones helper

def list_csv_files(directory):
    return [f for f in os.listdir(directory) if f.startswith(METRICS_PREFIX) and f.endswith('.csv')]


def load_and_prepare(path):
    # Carga, redondea y filtra columnas
    df = pd.read_csv(path)
    return df.round(2)[METRIC_COLS]


def merge_csvs_in_folder(folder):
    files = list_csv_files(folder)
    combined = []
    for fname in files:
        df = load_and_prepare(os.path.join(folder, fname))
        df['file_name'] = fname
        combined.append(df)
    return pd.concat(combined, ignore_index=True) if combined else pd.DataFrame(columns=METRIC_COLS + ['file_name'])


def style_and_save_diff(df_general, df_sub, out_diff_path):
    # Merge y diferencias
    merged = df_general.merge(df_sub, on='Range', suffixes=('_gen', '_sub'))
    diff = pd.DataFrame({'Range': merged['Range']})
    num_cols = [c for c in METRIC_COLS if c != 'Range']
    for c in num_cols:
        diff[c] = (merged[f'{c}_sub'] - merged[f'{c}_gen']).round(2)

    styler = diff.style

    # Funciones de mapeo con CSS válido
    def cmap_max(v):
        if v > 0:
            return 'background-color: lightgreen;'
        elif v < 0:
            return 'background-color: lightcoral;'
        else:
            return 'background-color: lightgrey;'

    # Aplicar estilo a columnas de maximización
    styler = styler.map(cmap_max, subset=MAXIMIZE)

    # Negrita si la diferencia supera el umbral
    bold_func = lambda v: 'font-weight: bold;' if isinstance(v, (int, float)) and abs(v) > 1.0 else ''
    styler = styler.map(bold_func, subset=MAXIMIZE)

    # Formato numérico
    styler = styler.format({c: '{:.2f}' for c in num_cols})

    # Guardar Excel estilado
    styler.to_excel(out_diff_path, index=False, engine='openpyxl')

    # Asegurar formato numérico real con openpyxl
    wb = load_workbook(out_diff_path)
    ws = wb.active
    idxs = [diff.columns.get_loc(c) + 1 for c in diff.columns if c != 'Range']
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
        for i in idxs:
            cell = row[i-1]
            cell.number_format = '0.00'
    wb.save(out_diff_path)

# Iterar datasets
for dataset in os.listdir(BASE_DIR):
    ds_path = os.path.join(BASE_DIR, dataset)
    if not os.path.isdir(ds_path):
        continue

    general_path = os.path.join(ds_path, 'general')
    if not os.path.isdir(general_path):
        continue

    # Cargar CSV de general (asumimos uno)
    gen_files = list_csv_files(general_path)
    if not gen_files:
        print(f"No CSV en {general_path}")
        continue
    df_gen = load_and_prepare(os.path.join(general_path, gen_files[0]))

    # Crear carpeta de resultados del dataset
    out_ds_dir = os.path.join(RESULTS_DIR, dataset)
    os.makedirs(out_ds_dir, exist_ok=True)

    # Guardar general
    df_gen.to_excel(os.path.join(out_ds_dir, 'metrics_general.xlsx'), index=False)

    # Procesar subcarpetas (excepto general)
    for subgroup in os.listdir(ds_path):
        sub_path = os.path.join(ds_path, subgroup)
        if not os.path.isdir(sub_path) or subgroup == 'general':
            continue

        # Merge CSVs y guardar metrics.xlsx
        df_sub = merge_csvs_in_folder(sub_path)
        sub_out = os.path.join(out_ds_dir, subgroup)
        os.makedirs(sub_out, exist_ok=True)
        df_sub.round(2)[METRIC_COLS].to_excel(os.path.join(sub_out, 'metrics.xlsx'), index=False)

        # Generar diff estilado
        diff_file = os.path.join(sub_out, 'metrics_diff.xlsx')
        style_and_save_diff(df_gen, df_sub, diff_file)

    print(f"Procesado dataset: {dataset}")
