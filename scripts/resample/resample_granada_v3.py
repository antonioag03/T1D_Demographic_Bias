import pandas as pd
from datetime import timedelta
import os

dataset_path = '../DATASETS/T1DiabetesGranada/Glucose_measurements.csv'

df = pd.read_csv(dataset_path, sep=',')

df['Measurement_date'] = pd.to_datetime(df['Measurement_date'], format='%Y-%m-%d')
df['Measurement_time'] = pd.to_datetime(df['Measurement_time'], format='%H:%M:%S').dt.time

df['Timestamp'] = pd.to_datetime(
    df['Measurement_date'].dt.strftime('%Y-%m-%d') + ' ' + df['Measurement_time'].astype(str),
    format='%Y-%m-%d %H:%M:%S'
)

df = df.drop(['Measurement_date', 'Measurement_time'], axis=1)

def resample_15min(df):
    df = df.rename(columns={'GlucoseValue': 'Measurement'})
    df['Timestamp'] = pd.to_datetime(df['Timestamp'])

    all_out = []

    for patient in df['Patient_ID'].unique():
        temp_file = f'../DATASETS/T1DiabetesGranada/TEMP/v3/Glucose_measurements_{patient}.csv'
        if os.path.exists(temp_file):
            print(f"Archivo de {patient} ya existe, se omite.")
            continue

        print(f"Procesando paciente {patient}")
        pat = df[df['Patient_ID'] == patient].sort_values('Timestamp').reset_index()
        pat.rename(columns={'index': 'orig_index'}, inplace=True)
        if pat.empty:
            continue

        # 1) Selección cada 15min ±2min
        sel = []
        cur = pat.loc[0, 'Timestamp']
        sel.append(pat.loc[0])
        remaining = pat.copy()

        while True:
            target = cur + timedelta(minutes=15)
            window_start = target - timedelta(minutes=2)
            window_end   = target + timedelta(minutes=2)

            window = remaining[(remaining['Timestamp'] >= window_start) & (remaining['Timestamp'] <= window_end)]
            if not window.empty:
                idx_closest = (window['Timestamp'] - target).abs().idxmin()
                match = window.loc[idx_closest]
            else:
                after = remaining[remaining['Timestamp'] > window_end]
                if after.empty:
                    break
                match = after.iloc[0]

            sel.append(match)
            cur = match['Timestamp']
            remaining = remaining[remaining['Timestamp'] > cur]

        sel_df = pd.DataFrame(sel)

        # 2) Redondeo al grid de 15min
        sel_df['15min'] = sel_df['Timestamp'].dt.round('15min')

        dropped = []
        
        # 3) Resolución de colisiones en 15min
        while True:
            dupes = sel_df[sel_df.duplicated(subset=['Patient_ID','15min'], keep=False)]
            if dupes.empty:
                break
            for ts in dupes['15min'].unique():
                grp = sel_df[(sel_df['Patient_ID'] == patient) & (sel_df['15min'] == ts)].sort_values('Timestamp')
                prior_slot = ts - timedelta(minutes=15)
                next_slot  = ts + timedelta(minutes=15)
                if not ((sel_df['Patient_ID'] == patient) & (sel_df['15min'] == prior_slot)).any():
                    sel_df.loc[grp.index[0], '15min'] = prior_slot
                else:
                    orig_idx = grp.index[-1]
                    orig_ts = sel_df.loc[orig_idx, 'Timestamp']

                    if ((next_slot - orig_ts).total_seconds()) <= 15 * 60 and not ((sel_df['Patient_ID']==patient)&(sel_df['15min']==next_slot)).any():
                        sel_df.loc[orig_idx, '15min'] = next_slot
                    else:
                        sel_df.loc[orig_idx, '15min'] = pd.NaT
                        row = sel_df.loc[orig_idx]
                        dropped.append({
                            'Patient_ID':       patient,
                            'Measurement_date': row['Timestamp'].date(),
                            'Measurement_time': row['Timestamp'].time(),
                            'Measurement':      row['Measurement'],
                        })

                        sel_df = sel_df.drop(index=orig_idx)

        if dropped:
            dropped_df = pd.DataFrame(dropped)
            dropped_df.to_csv(
                f'../DATASETS/T1DiabetesGranada/TEMP/v3/dropped_selected_{patient}.csv',
                index=False
            )
            
        # 4) Rellenar huecos en 15min
        full15 = pd.date_range(start=sel_df['15min'].min(), end=sel_df['15min'].max(), freq='15min')
        full15_df = pd.DataFrame({'Patient_ID': patient, '15min': full15})
        merged15 = pd.merge(
            full15_df,
            sel_df[['Patient_ID','15min','Measurement','Timestamp']],
            on=['Patient_ID','15min'], how='left'
        )

        # 5) Crear columna 5min copiando 15min
        merged15['5min'] = merged15['15min']

        # 6) Rellenar huecos en 5min
        full5 = pd.date_range(start=merged15['5min'].min(), end=merged15['5min'].max(), freq='5min')
        full5_df = pd.DataFrame({'Patient_ID': patient, '5min': full5})
        merged5 = pd.merge(
            full5_df,
            merged15[['Patient_ID','5min','15min','Measurement','Timestamp']],
            on=['Patient_ID','5min'], how='left'
        )

        # 7) Separar fecha y hora, y seleccionar columnas finales
        merged5['Measurement_date'] = merged5['Timestamp'].dt.date
        merged5['Measurement_time'] = merged5['Timestamp'].dt.time
        out = merged5[[
            'Patient_ID',
            'Measurement_date',
            'Measurement_time',
            'Measurement',
            '15min',
            '5min',
            'Timestamp'
        ]]

        # 8) Reintegrar lecturas no seleccionadas
        sel_idx = set(sel_df['orig_index'])
        non_sel = pat[~pat['orig_index'].isin(sel_idx)].copy()
        if not non_sel.empty:
            non_sel_df = pd.DataFrame({
                'Patient_ID': non_sel['Patient_ID'],
                'Measurement_date': non_sel['Timestamp'].dt.date,
                'Measurement_time': non_sel['Timestamp'].dt.time,
                'Measurement': non_sel['Measurement'],
                '15min': pd.NaT,
                '5min': pd.NaT,
                'Timestamp': non_sel['Timestamp']
            })
            out = pd.concat([out, non_sel_df], ignore_index=True)

        out['time_for_sort'] = out['15min'].combine_first(out['5min']).combine_first(out['Timestamp'])
        out = out.sort_values('time_for_sort', ascending=True, ignore_index=True) 
        out = out.drop(columns=['Timestamp', 'time_for_sort'])  
        
        # Guardar y acumular
        out.to_csv(temp_file, index=False)
        all_out.append(out)

    return pd.concat(all_out, ignore_index=True)

# Ejecución
df_resampled = resample_15min(df)
print("Procesamiento completado.")
