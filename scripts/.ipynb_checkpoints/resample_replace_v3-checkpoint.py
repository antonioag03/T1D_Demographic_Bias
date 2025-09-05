import pandas as pd
from datetime import timedelta
import os

file='../DATASETS/REPLACE-BG/TEMP/cgm_temp.csv'

cgm=pd.read_csv(file, sep=',')

cgm['Timestamp'] = pd.to_datetime(cgm['DateTime']).dt.round('1s')
cgm = cgm[['PtID', 'Timestamp', 'GlucoseValue']]


def resample(df):
    """
    Full pipeline for CGM glucose readings:
    1. Logical alignment of readings (+300 s ±2 s, fallback >+302 s).
    2. Round each selected Timestamp to the nearest 5 min → column “5min” (datetime).
    3. On sel_df: resolve any collisions in “5min” by shifting:
         • If prior slot free → move earlier reading back 5 min.
         • Else → move later reading forward 5 min.
    4. Insert missing 5 min slots (with null Measurement & null Timestamp).
    5. From those 5 min slots, keep only the quarter-hour ones (:00,15,30,45) in “15min”.
    6. Split original Timestamp into Measurement_date + Measurement_time.
    7. Append all other original readings (those not “selected”) with null in 5 min/15 min.
    """
    df = df.rename(columns={'GlucoseValue': 'Measurement'})
    df['Timestamp'] = pd.to_datetime(df['Timestamp'])

    all_out = []

    it=1
    
    for patient in df['PtID'].unique():

        filename = f'../DATASETS/REPLACE-BG/TEMP/v3/Glucose_measurements_{patient}.csv'
        # 0) si ya existe, saltamos
        if os.path.exists(filename):
            print(f"Ya existe el CSV de {patient}, salto al siguiente.")
            it += 1
            continue

        print("Processing patient", patient, ", Iteration", it)
        # 1) select temporally consistent readings
        pat = df[df['PtID'] == patient].sort_values('Timestamp').reset_index()    # index viejo va a la columna "index"
        pat.rename(columns={'index':'orig_index'}, inplace=True)

        if pat.empty:
            continue

        sel = []
        cur = pat.loc[0, 'Timestamp']
        sel.append(pat.loc[0])
        remaining = pat.copy()
        while True:
            target = cur + timedelta(seconds=300)
            match = None
            for sec in (0, 1, -1, 2, -2):
                cand = target + timedelta(seconds=sec)
                sub = remaining[remaining['Timestamp'] == cand]
                if not sub.empty:
                    match = sub.iloc[0]
                    break
            if match is None:
                sub = remaining[remaining['Timestamp'] > target + timedelta(seconds=2)]
                if sub.empty:
                    break
                match = sub.iloc[0]
            sel.append(match)
            cur = match['Timestamp']
            remaining = remaining[remaining['Timestamp'] > cur]

        sel_df = pd.DataFrame(sel)

        # 2) round selected → “5min”
        sel_df['5min'] = sel_df['Timestamp'].dt.round('5min')

        dropped = []
        
        # 3) resolve collisions on sel_df BEFORE filling gaps
        while True:
            dupes = sel_df[sel_df.duplicated(subset=['PtID','5min'], keep=False)]
            if dupes.empty:
                break
            for ts in dupes['5min'].unique():
                grp = sel_df[(sel_df['PtID']==patient)&(sel_df['5min']==ts)].sort_values('Timestamp')
                if len(grp)<2:
                    continue
                prior_slot, next_slot = ts - timedelta(minutes=5), ts + timedelta(minutes=5)
                if not ((sel_df['PtID']==patient)&(sel_df['5min']==prior_slot)).any():
                    sel_df.loc[grp.index[0],'5min'] = prior_slot
                else:
                    orig_idx = grp.index[-1]
                    orig_ts = sel_df.loc[orig_idx, 'Timestamp']

                    if ((next_slot - orig_ts).total_seconds()) <= 5 * 60 and not ((sel_df['PtID']==patient)&(sel_df['5min']==next_slot)).any():
                        sel_df.loc[orig_idx, '5min'] = next_slot
                    else:
                        sel_df.loc[orig_idx, '5min'] = pd.NaT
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
                f'../DATASETS/REPLACE-BG/TEMP/v3/dropped_selected_{patient}.csv',
                index=False
            )

        # 4) fill missing 5 min slots
        full = pd.date_range(start=sel_df['5min'].min(),
                             end=sel_df['5min'].max(),
                             freq='5min')
        full_df = pd.DataFrame({
            'PtID': patient,
            '5min': full,
            'Measurement': pd.NA,
            'Timestamp': pd.NaT
        })
        merged = pd.merge(
            full_df,
            sel_df[['PtID','5min','Measurement','Timestamp']],
            on=['PtID','5min'], how='left',
            suffixes=('','_sel')
        )
        merged['Measurement'] = merged['Measurement_sel'].combine_first(merged['Measurement'])
        merged['Timestamp']   = merged['Timestamp_sel'].combine_first(merged['Timestamp'])
        merged.drop(columns=['Measurement_sel','Timestamp_sel'], inplace=True)

        # 5) create “15min” for quarter-hour slots only
        merged['15min'] = merged['5min'].where(
            merged['5min'].dt.minute.isin([0,15,30,45])
        )

        # 6) split original Timestamp into date & time
        merged['Measurement_date'] = merged['Timestamp'].dt.date
        merged['Measurement_time'] = merged['Timestamp'].dt.time

        # assemble selected + placeholders
        out = merged.rename(columns={'PtID':'Patient_ID'})[
            ['Patient_ID',
             'Measurement_date',
             'Measurement_time',
             'Measurement',
             '15min',
             '5min',
             'Timestamp']
        ]

        # 7) append all other original readings not in sel_df
        sel_idx = set(sel_df['orig_index'])
        non_sel = pat[~pat['orig_index'].isin(sel_idx)].copy()
        
        if not non_sel.empty:
            non_sel_df = pd.DataFrame({
                'Patient_ID':      non_sel['PtID'],
                'Measurement_date': non_sel['Timestamp'].dt.date,
                'Measurement_time': non_sel['Timestamp'].dt.time,
                'Measurement':      non_sel['Measurement'],
                '15min':            pd.NaT,
                '5min':             pd.NaT,
                'Timestamp':        non_sel['Timestamp']
            })
            out = pd.concat([out, non_sel_df], ignore_index=True)

        out['time_for_sort'] = out['5min'].combine_first(out['Timestamp'])
        out = out.sort_values('time_for_sort', ascending=True, ignore_index=True)
        out = out.drop(columns=['Timestamp', 'time_for_sort'])
        
        out.to_csv(filename, index=False)
        all_out.append(out)
        it+=1

    return pd.concat(all_out, ignore_index=True)

cgm_resampled=resample(cgm)