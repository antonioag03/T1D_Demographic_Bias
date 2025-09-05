import pandas as pd
from datetime import timedelta
from pathlib import Path


def select_temporally_consistent(
    patient_df: pd.DataFrame,
    interval_sec: int = 900,    # 15 minutos = 900 segundos
    tol_sec: int = 120          # ±2 minutos = 120 segundos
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



def generate_15min_slots(
    sel_df: pd.DataFrame,
    slot_freq: str = '15min',
    tol_min: int = 8     # ±8 minutos de tolerancia en asignación
) -> (pd.DataFrame, set):
    """
    A partir de sel_df genera un DataFrame con un slot cada 15 minutos,
    insertando mediciones fantasma en huecos múltiples de interval_sec,
    y luego asignando la lectura más cercana usando búsqueda direccional:
      - primero en [slot - tol_min, slot]
      - si no hay, en (slot, slot + tol_min]
    Devuelve:
      - slots_df: con columnas ['15min','Measurement_date','Measurement_time','Measurement']
      - used_indices: conjunto de orig_index empleados
    """
    # 0) Insertar mediciones fantasma para huecos de múltiplos de 15 min
    expanded = []
    for i in range(len(sel_df)):
        cur = sel_df.iloc[i]
        expanded.append(cur.to_dict())
        if i > 0:
            prev = sel_df.iloc[i-1]
            diff_sec = (cur['Timestamp'] - prev['Timestamp']).total_seconds()
            k = int(round(diff_sec / 900))
            if k > 1 and abs(diff_sec - k*900) <= 120:
                for j in range(1, k):
                    ph_ts = prev['Timestamp'] + timedelta(seconds=900*j)
                    expanded.append({
                        'Patient_ID': prev['Patient_ID'],
                        'Timestamp': ph_ts,
                        'Measurement': pd.NA,
                        'orig_index': None
                    })
    new_sel = pd.DataFrame(expanded).sort_values('Timestamp').reset_index(drop=True)

    # 1) Crear slots de 15 min
    ts0 = new_sel.loc[0, 'Timestamp']
    low, high = ts0.floor(slot_freq), ts0.ceil(slot_freq)
    start = low if (ts0-low) <= (high-ts0) else high
    end = new_sel['Timestamp'].max().ceil(slot_freq)
    slots = pd.date_range(start=start, end=end, freq=slot_freq)

    out_rows, used_indices = [], set()
    tol = timedelta(minutes=tol_min)

    # 2) Asignar lecturas reales a cada slot de 15 min con búsqueda direccional
    for sl in slots:
        # Antes: [sl - tol, sl]
        before = new_sel[
            (new_sel['Timestamp'] >= sl - tol) &
            (new_sel['Timestamp'] <= sl)
        ].copy()
        if not before.empty:
            before['dist'] = (sl - before['Timestamp']).abs()
            best = before.loc[before['dist'].idxmin()]
        else:
            # Después: (sl, sl + tol]
            after = new_sel[
                (new_sel['Timestamp'] > sl) &
                (new_sel['Timestamp'] <= sl + tol)
            ].copy()
            if not after.empty:
                after['dist'] = (after['Timestamp'] - sl).abs()
                best = after.loc[after['dist'].idxmin()]
            else:
                best = None

        if best is not None and pd.notna(best['orig_index']):
            used_indices.add(best['orig_index'])
            meas_date = best['Timestamp'].date()
            meas_time = best['Timestamp'].time()
            meas_val = best['Measurement']
        else:
            meas_date = pd.NaT
            meas_time = pd.NaT
            meas_val = pd.NA

        out_rows.append({
            '15min': sl,
            'Measurement_date': meas_date,
            'Measurement_time': meas_time,
            'Measurement': meas_val
        })

    slots_df = pd.DataFrame(out_rows)
    return slots_df, used_indices


def resample_15(
    df: pd.DataFrame,
    interval_sec: int = 900,
    tol_sec: int = 120,
    output_dir: str = '../DATASETS/T1DiabetesGranada/TEMP/v2'
) -> pd.DataFrame:
    """
    Pipeline para datos cada 15 min:
      1) Selección temporal con 15min ±2min
      2) Generación de slots de 15min con búsqueda direccional ±8min
      3) Guardar resampled y dropped por paciente
    """
    df = df.rename(columns={'GlucoseValue':'Measurement'})
    df['Timestamp'] = pd.to_datetime(df['Timestamp'])

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []

    for pid, grp in df.groupby('Patient_ID'):
        rpath = out_dir / f'resampled_{pid}.parquet'
        dpath = out_dir / f'dropped_{pid}.parquet'
        if rpath.exists(): continue

        sel_df, non_sel = select_temporally_consistent(grp, interval_sec, tol_sec)
        slots15, used = generate_15min_slots(sel_df)
        slots15['Patient_ID'] = str(pid)

        # Extras no seleccionadas
        extras = pd.DataFrame({
            'Patient_ID': non_sel['Patient_ID'].astype(str),
            'Measurement_date': non_sel['Timestamp'].dt.date,
            'Measurement_time': non_sel['Timestamp'].dt.time,
            'Measurement': non_sel['Measurement'],
            '15min': pd.NaT
        }) if not non_sel.empty else pd.DataFrame(columns=slots15.columns)

        final = pd.concat([slots15, extras], ignore_index=True)
        final['sort_key'] = pd.to_datetime(
            final['Measurement_date'].astype(str) + ' ' +
            final['Measurement_time'].astype(str), errors='coerce'
        )
        final = final.sort_values('sort_key').drop(columns='sort_key')

        # Dropped: filas sin slot
        dropped = final[final['15min'].isna()].copy()
        if not dropped.empty:
            pd.DataFrame({
                'Patient_ID': dropped['Patient_ID'],
                'Timestamp': pd.to_datetime(
                    dropped['Measurement_date'].astype(str) + ' ' +
                    dropped['Measurement_time'].astype(str), errors='coerce'
                ),
                'Measurement': dropped['Measurement']
            }).to_parquet(dpath, index=False)

        # Guardar resampled
        cols = ['Patient_ID','Measurement_date','Measurement_time','Measurement','15min']
        final[cols].to_parquet(rpath, index=False)
        results.append(final[cols])

    return pd.concat(results, ignore_index=True)


# Ejecución
df = pd.read_csv('../DATASETS/T1DiabetesGranada/Glucose_measurements.csv', sep=',')
df['Timestamp'] = pd.to_datetime(
    df['Measurement_date'] + ' ' + df['Measurement_time']
)
cgm_resampled = resample_15(df)
