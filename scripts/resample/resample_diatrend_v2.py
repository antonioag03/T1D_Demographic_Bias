import pandas as pd
from datetime import timedelta
from pathlib import Path

def select_temporally_consistent(
    patient_df: pd.DataFrame,
    interval_sec: int = 300,
    tol_sec: int = 2
) -> (pd.DataFrame, pd.DataFrame):
    """
    Selecciona lecturas cada ~interval_sec segundos (±tol_sec),
    devolviendo:
      - sel_df: filas seleccionadas con columna 'orig_index'
      - non_sel: las demás filas originales
    """
    df = (
        patient_df
        .sort_values('Timestamp')
        .reset_index(drop=False)
        .rename(columns={'index':'orig_index'})
    )
    selected = [df.iloc[0]]
    remaining = df.iloc[1:].copy()
    current = selected[0]['Timestamp']

    while True:
        target = current + timedelta(seconds=interval_sec)
        # ventana ± tol_sec
        window = remaining[
            (remaining['Timestamp'] >= target - timedelta(seconds=tol_sec)) &
            (remaining['Timestamp'] <= target + timedelta(seconds=tol_sec))
        ]
        if not window.empty:
            idx = (window['Timestamp'] - target).abs().idxmin()
            match = window.loc[idx]
        else:
            later = remaining[remaining['Timestamp'] > (target + timedelta(seconds=tol_sec))]
            if later.empty:
                break
            match = later.iloc[0]

        selected.append(match)
        current = match['Timestamp']
        remaining = remaining[remaining['Timestamp'] > current]

    sel_df = pd.DataFrame(selected).sort_values('Timestamp').reset_index(drop=True)
    non_sel = df[~df['orig_index'].isin(sel_df['orig_index'])].copy()
    return sel_df, non_sel


def generate_5min_slots(
    sel_df: pd.DataFrame
) -> (pd.DataFrame, set):
    """
    A partir de sel_df genera un DataFrame con un slot cada 5 minutos,
    insertando mediciones fantasmas cuando hay saltos de múltiplos de 300s,
    y luego eligiendo la lectura más cercana en ±152s o NaN.
    Devuelve:
      - slots_df: con columnas ['5min','Measurement_date','Measurement_time','Measurement']
      - used_indices: conjunto de orig_index empleados (excluye fantasmas)
    """
    # 0) Insertar mediciones fantasma para saltos mayores a un intervalo
    expanded = []
    for i in range(len(sel_df)):
        current = sel_df.iloc[i]
        expanded.append(current.to_dict())
        if i > 0:
            prev = sel_df.iloc[i-1]
            diff = (current['Timestamp'] - prev['Timestamp']).total_seconds()
            k = int(round(diff / 300))
            if k > 1 and abs(diff - k * 300) <= 30:
                for j in range(1, k):
                    ph_time = prev['Timestamp'] + timedelta(seconds=300 * j)
                    expanded.append({
                        'PtID': prev['PtID'],
                        'Timestamp': ph_time,
                        'Measurement': pd.NA,
                        'orig_index': None
                    })
    new_sel = pd.DataFrame(expanded)
    new_sel = new_sel.sort_values('Timestamp').reset_index(drop=True)

    # 1) rango de slots de 5 minutos
    ts0 = new_sel.loc[0, 'Timestamp']
    low, high = ts0.floor('5min'), ts0.ceil('5min')
    start = low if (ts0 - low) <= (high - ts0) else high
    end = new_sel['Timestamp'].max().ceil('5min')
    slots = pd.date_range(start=start, end=end, freq='5min')

    out_rows = []
    used_indices = set()

    # 2) asignar lecturas (reales) a cada slot, sin ventanas simétricas
    for slot in slots:
        # 2a) ventana “antes”: [slot - 152s, slot]
        window_before = new_sel[
            (new_sel['Timestamp'] >= slot - timedelta(seconds=180)) &
            (new_sel['Timestamp'] <= slot)
        ].copy()
        # excluir ya usados
        window_before = window_before[
            window_before['orig_index'].isna() | ~window_before['orig_index'].isin(used_indices)
        ]
        if not window_before.empty:
            window_before['dist'] = (slot - window_before['Timestamp']).abs()
            best = window_before.loc[window_before['dist'].idxmin()]
        else:
            # 2b) ventana “después”: (slot, slot + 152s]
            window_after = new_sel[
                (new_sel['Timestamp'] > slot) &
                (new_sel['Timestamp'] <= slot + timedelta(seconds=180))
            ].copy()
            window_after = window_after[
                window_after['orig_index'].isna() | ~window_after['orig_index'].isin(used_indices)
            ]
            if not window_after.empty:
                window_after['dist'] = (window_after['Timestamp'] - slot).abs()
                best = window_after.loc[window_after['dist'].idxmin()]
            else:
                best = None

        if best is not None:
            if pd.notna(best['orig_index']):
                # lectura real: marcar como usada
                used_indices.add(best['orig_index'])
                meas_date  = best['Timestamp'].date()
                meas_time  = best['Timestamp'].time()
                meas_value = best['Measurement']
            else:
                # medición fantasma
                meas_date  = pd.NaT
                meas_time  = pd.NaT
                meas_value = pd.NA
        else:
            # sin match
            meas_date  = pd.NaT
            meas_time  = pd.NaT
            meas_value = pd.NA

        out_rows.append({
            '5min':             slot,
            'Measurement_date': meas_date,
            'Measurement_time': meas_time,
            'Measurement':      meas_value
        })

    slots_df = pd.DataFrame(out_rows)
    return slots_df, used_indices



def resample(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Pipeline completo usando únicamente las funciones select_temporally_consistent
    y generate_5min_slots para cada paciente. Guarda en Parquet:
      - resampled_{patient}.parquet (cols: Patient_ID, Measurement_date,
        Measurement_time, Measurement, 15min, 5min)
      - dropped_{patient}.parquet (filas con 5min y 15min nulos: Patient_ID, Timestamp, Measurement)
    """

    df = df.rename(columns={'GlucoseValue': 'Measurement'})
    df['Timestamp'] = pd.to_datetime(df['Timestamp'])
    
    out_dir = Path('../DATASETS/DiaTrend/TEMP/v2')
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for pid, group in sorted(df.groupby('PtID'), key=lambda x: x[0], reverse=True):
        resampled_path = out_dir / f'resampled_{pid}.parquet'
        dropped_path   = out_dir / f'dropped_{pid}.parquet'
        if resampled_path.exists():
            print(f"resampled_{pid}.parquet ya existe, omitiendo.")
            continue

        # 1) Selección temporal
        sel_df, non_sel = select_temporally_consistent(group)

        # 2) Generar slots de 5min
        slots_df, used = generate_5min_slots(sel_df)

        # 3) Marcar 15min y asignar Patient_ID
        slots_df['15min'] = slots_df['5min'].where(
            slots_df['5min'].dt.minute.isin([0,15,30,45])
        )
        slots_df['Patient_ID'] = str(pid)

        # 4) Preparar DataFrame final concatenando extras
        extras = pd.DataFrame({
            'Patient_ID': non_sel['PtID'].astype(str),
            'Measurement_date': non_sel['Timestamp'].dt.date,
            'Measurement_time': non_sel['Timestamp'].dt.time,
            'Measurement': non_sel['Measurement'],
            '15min': pd.NaT,
            '5min': pd.NaT
        }) if not non_sel.empty else pd.DataFrame(columns=slots_df.columns)

        final = pd.concat([slots_df, extras], ignore_index=True)
        final['sort_key'] = final['5min'].combine_first(
            pd.to_datetime(
                final['Measurement_date'].astype(str) + ' ' + final['Measurement_time'].astype(str),
                errors='coerce'
            )
        )
        final = final.sort_values('sort_key').drop(columns='sort_key')

        # 5) Guardar dropped: todas las filas con 5min y 15min nulos
        dropped = final[final['5min'].isna() & final['15min'].isna()].copy()
        if not dropped.empty:
            dropped_ts = pd.to_datetime(
                dropped['Measurement_date'].astype(str) + ' ' + dropped['Measurement_time'].astype(str),
                errors='coerce'
            )
            pd.DataFrame({
                'Patient_ID': dropped['Patient_ID'],
                'Timestamp': dropped_ts,
                'Measurement': dropped['Measurement']
            }).to_parquet(dropped_path, index=False)

        # 6) Exportar resampled
        final_cols = [
            'Patient_ID','Measurement_date','Measurement_time',
            'Measurement','15min','5min'
        ]
        final[final_cols].to_parquet(resampled_path, index=False)
        results.append(final[final_cols])

    return pd.concat(results, ignore_index=True)


file='../DATASETS/DiaTrend/TEMP/cgm_temp.csv'
cgm=pd.read_csv(file, sep=',')
cgm['Timestamp'] = pd.to_datetime(cgm['Timestamp'])
cgm_resampled=resample(cgm)