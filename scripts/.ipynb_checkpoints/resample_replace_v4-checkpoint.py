import os
from pathlib import Path
from datetime import timedelta

import pandas as pd

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
# ---------------------------------------------------------------------
# 1) Lecturas 300 ± 2 s
# ---------------------------------------------------------------------
def select_readings(
    patient_df: pd.DataFrame,
    interval_sec: int = 300,
    tol_sec: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devuelve (seleccionadas, no_seleccionadas)."""
    # Ordenar y preparar índices
    df = (
        patient_df.sort_values("Timestamp")
        .reset_index(drop=False)
        .rename(columns={"index": "orig_idx"})
    )

    selected = []
    remaining = df.copy()

    # Función auxiliar para desempate (temporal y por valor de glucosa)
    def choose_match(candidates: pd.DataFrame, tgt_time: pd.Timestamp,
                     last_val: float, ref_val: float | None = None) -> pd.Series:
        candidates = candidates.copy()
        # Distancia temporal
        candidates["time_diff"] = (candidates["Timestamp"] - tgt_time).abs()
        min_time = candidates["time_diff"].min()
        tied = candidates[candidates["time_diff"] == min_time]
        if len(tied) == 1:
            return tied.iloc[0]
        # Desempate por glucosa
        if ref_val is None:
            tied["gluc_diff"] = (tied["Measurement"] - last_val).abs()
        else:
            target_val = (last_val + ref_val) / 2
            tied["gluc_diff"] = (tied["Measurement"] - target_val).abs()
        return tied.loc[tied["gluc_diff"].idxmin()]

    # Bucle principal: iterar por posibles cabezas de serie
    while not remaining.empty:
        head = remaining.iloc[0]
        head_time = head["Timestamp"]
        head_val = head["Measurement"]

        def find_successor(start_time, sec, tol, last_val, next_ref=None):
            tgt = start_time + timedelta(seconds=sec)
            w_start, w_end = tgt - timedelta(seconds=tol), tgt + timedelta(seconds=tol)
            window = remaining[
                (remaining["Timestamp"] >= w_start) &
                (remaining["Timestamp"] <= w_end)
            ]
            if not window.empty:
                return choose_match(window, tgt, last_val, next_ref)
            return None

        # ————————— Validación de cabeza —————————
        # 1) Intento automático: sucesor a 5min o 10min
        succ = find_successor(head_time, interval_sec, tol_sec, head_val)
        if succ is None:
            succ = find_successor(head_time, interval_sec*2, tol_sec*2, head_val)

        # 2) Si no hay sucesor automático, chequeo manual
        if succ is None:
            # posición de la cabeza en el df original
            pos = df.index[df["orig_idx"] == head["orig_idx"]][0]

            # residual de la cabeza en el ciclo de interval_sec
            resid_head = (head_time.value // 1_000_000_000) % interval_sec

            prev_ok = next_ok = True
            # Chequeo previo
            if pos > 0:
                prev_ts = df.loc[pos-1, "Timestamp"]
                delta_prev = (head_time - prev_ts).total_seconds()
                resid_prev = (prev_ts.value // 1_000_000_000) % interval_sec
                # debe estar a más de interval_sec Y compartir residual con ±tol_sec
                if delta_prev <= interval_sec - (tol_sec*2) or min(abs(resid_prev - resid_head), interval_sec - abs(resid_prev - resid_head)) > tol_sec*2:
                    prev_ok = False

            # Chequeo siguiente
            if pos < len(df)-1:
                next_ts = df.loc[pos+1, "Timestamp"]
                delta_next = (next_ts - head_time).total_seconds()
                resid_next = (next_ts.value // 1_000_000_000) % interval_sec
                if delta_next <= interval_sec - (tol_sec*2) or min(abs(resid_next - resid_head), interval_sec - abs(resid_next - resid_head)) > tol_sec*2:
                    next_ok = False

            # Si falla manual, descartamos cabeza
            if not (prev_ok and next_ok):
                remaining = remaining[remaining["Timestamp"] > head_time]
                continue

        # 3) Cabeza válida: la añadimos y arrancamos la serie
        selected.append(head)
        current_time = head_time
        current_val  = head_val
        remaining    = remaining[remaining["Timestamp"] > current_time]

        # Extender la serie
        while True:
            # Intento estándar 5min
            nxt = find_successor(current_time, interval_sec, tol_sec, current_val)
            if nxt is not None:
                selected.append(nxt)
                current_time = nxt["Timestamp"]
                current_val = nxt["Measurement"]
                remaining = remaining[remaining["Timestamp"] > current_time]
                continue
            # Intento extendido 10min
            nxt10 = find_successor(current_time, interval_sec*2, tol_sec*2, current_val)
            if nxt10 is None:
                break
            # Punto medio ±15s
            mid_tgt = current_time + timedelta(seconds=interval_sec)
            wmid_start = mid_tgt - timedelta(seconds=15)
            wmid_end = mid_tgt + timedelta(seconds=15)
            mid_window = remaining[
                (remaining["Timestamp"] >= wmid_start) &
                (remaining["Timestamp"] <= wmid_end)
            ]
            if not mid_window.empty:
                mid = choose_match(mid_window, mid_tgt, current_val, nxt10["Measurement"])
                low, high = sorted([current_val, nxt10["Measurement"]])
                low -= 15
                high += 15
                if low <= mid["Measurement"] <= high:
                    selected.append(mid)
                    remaining = remaining[remaining["Timestamp"] > current_time]
            # Añadir lectura 10min
            selected.append(nxt10)
            current_time = nxt10["Timestamp"]
            current_val = nxt10["Measurement"]
            remaining = remaining[remaining["Timestamp"] > current_time]
        # fin serie
    # Construir DataFrames de salida
    sel_df = pd.DataFrame(selected).sort_values("Timestamp").reset_index(drop=True)
    sel_df["Timestamp_orig"] = sel_df["Timestamp"]
    non_sel = df[~df["orig_idx"].isin(sel_df["orig_idx"])]
    return sel_df, non_sel


# ---------------------------------------------------------------------
# 2) Bloques con offset
# ---------------------------------------------------------------------
def offset(ts: pd.Timestamp) -> pd.Timedelta:
    """Diferencia entre el slot de 5 min más cercano y la marca original."""
    return ts.round("5min") - ts


def belongs(ts: pd.Timestamp, offset: pd.Timedelta) -> bool:
    """
    Devuelve True si la medición `ts` aún cabe en el bloque cuyo `offset`
    ya está fijado:
      • offset > 0  → chequeamos distancia al slot superior
      • offset < 0  → chequeamos distancia al slot inferior
    """
    residual = (ts.value // 1_000_000_000) % 300   # seg entre 0–299

    if offset.total_seconds() > 0:         # redondeo hacia atrás
        dist = 300 - residual              # segundos al slot superior
    else:                                  # redondeo hacia delante
        dist = residual                    # segundos al slot inferior

    return dist <= 152


def detect_blocks_and_discards(sel_df: pd.DataFrame,
                               interval_sec: int = 300,
                               tol_sec: int = 2,
                              ) -> tuple[list[dict], list[int]]:
    """
    Agrupa sel_df en bloques coherentes según offset, descarta lecturas que al
    alinearse a 5 min coincidan con la anterior, y detecta colisiones entre
    la última lectura de un bloque y la cabeza del siguiente.
    Devuelve:
      - blocks: lista de {"indices": [...], "offset": Timedelta}
      - discards: lista de índices descartados
    """
    blocks, discards = [], []

    # 1) Inicializar el primer bloque con la lectura en posición 0
    current_idx = [0]
    current_offset = offset(sel_df.loc[0, "Timestamp"])

    # 2) Recorrer el resto de lecturas
    for i in range(1, len(sel_df)):
        ts = sel_df.loc[i, "Timestamp"]
        last_idx = current_idx[-1] if current_idx else None
        last_ts = sel_df.loc[last_idx, "Timestamp"] if current_idx else ts
        
        # --- PERTENECE AL BLOQUE ACTUAL? ---
        if belongs(ts, current_offset) and (ts - last_ts <= pd.Timedelta(seconds=2*(interval_sec + tol_sec))):
            # Sólo al extender bloque comprobamos duplicado de slot
            if last_idx is not None:
                last_ts = sel_df.loc[last_idx, "Timestamp"]
                slot_prev = (
                    last_ts.ceil("5min") if current_offset.total_seconds() > 0
                    else last_ts.floor("5min")
                )
                slot_new = (
                    ts.ceil("5min") if current_offset.total_seconds() > 0
                    else ts.floor("5min")
                )
                if slot_prev == slot_new:
                    discards.append(i)
                    continue
            # Si no es duplicado de slot, lo añadimos al bloque
            current_idx.append(i)
            continue
    
        # --- CIERRE DEL BLOQUE ANTERIOR ---
        if current_idx:
            blocks.append({"indices": current_idx, "offset": current_offset})
    
        # --- COLISIÓN ENTRE BLOQUES (cola previo vs cabeza nuevo) ---
        if last_idx is not None:
            last_ts = sel_df.loc[last_idx, "Timestamp"]
            slot_prev = (
                last_ts.ceil("5min") if current_offset.total_seconds() > 0
                else last_ts.floor("5min")
            )
            slot_head = ts.round("5min")   # tu lógica de round
            if slot_prev == slot_head:
                discards.append(i)
                current_idx = []
                current_offset = offset(ts)
                continue
    
        # --- INICIO DE NUEVO BLOQUE ---
        current_idx = [i]
        current_offset = offset(ts)


    # 3) Añadir el último bloque si quedó algo en él
    if current_idx:
        blocks.append({"indices": current_idx, "offset": current_offset})

    return blocks, discards


# ---------------------------------------------------------------------
# 3) Alineación
# ---------------------------------------------------------------------
def align_blocks(
    sel_df: pd.DataFrame, blocks: list[dict[str, object]]
) -> pd.DataFrame:
    """Alinea a 5min."""
    aligned_rows = []

    for blk_id, blk in enumerate(blocks, start=1):
        idxs = blk["indices"]
        offset = blk["offset"]
        block = sel_df.loc[idxs].copy()
        
        if offset.total_seconds() > 0:
            block["5min"] = block["Timestamp"].dt.ceil("5min")
        else:
            block["5min"] = block["Timestamp"].dt.floor("5min")

        block["block_id"] = blk_id
        block["offset_sec"] = offset.total_seconds()
        aligned_rows.append(block)

    out = pd.concat(aligned_rows, ignore_index=True) if aligned_rows else pd.DataFrame()
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------
# 4) Relleno y ensamblado
# ---------------------------------------------------------------------
def fill_and_merge(aligned: pd.DataFrame,
                   incoherent: pd.DataFrame,
                   patient_id: str | int) -> pd.DataFrame:
    """Construye el dataframe final con inventados y reincorpora incoherentes."""
    # Rango completo
    full_range = pd.date_range(
        start=aligned["5min"].min(),
        end=aligned["5min"].max(),
        freq="5min"
    )
    full_df = pd.DataFrame({"Patient_ID": str(patient_id), "5min": full_range})

    merged = full_df.merge(
        aligned[["5min", "Measurement", "Timestamp_orig"]],
        on="5min",
        how="left",
    )

    merged["15min"] = merged["5min"].where(
        merged["5min"].dt.minute.isin([0, 15, 30, 45])
    )
    merged["Measurement_date"] = merged["Timestamp_orig"].dt.date
    merged["Measurement_time"] = merged["Timestamp_orig"].dt.time

    result = merged[
        ["Patient_ID", "Measurement_date", "Measurement_time",
         "Measurement", "15min", "5min"]
    ].copy()

    mask = result["15min"].notna() & result["Measurement"].isna()
    for idx in result[mask].index:
        target_15 = result.at[idx, "15min"]

        # buscamos en result la fila real a 5min antes
        prev_slot = target_15 - timedelta(minutes=5)
        prev_rows = result[
            (result["5min"] == prev_slot) &
            (result["Measurement"].notna())
        ]
        
        if not prev_rows.empty:
            src = prev_rows.iloc[0]
        else:
            # si no, buscamos a 5min después
            next_slot = target_15 + timedelta(minutes=5)
            next_rows = result[
                (result["5min"] == next_slot) &
                (result["Measurement"].notna())
            ]
            if not next_rows.empty:
                src = next_rows.iloc[0]
            else:
                continue  # no hay vecino válido; dejamos el hueco

        # construimos la fila rellenada
        result.at[idx, "Measurement"]       = src["Measurement"]
        result.at[idx, "Measurement_date"]  = src["Measurement_date"]
        result.at[idx, "Measurement_time"]  = src["Measurement_time"]
        # mantenemos el 15min original y borramos 5min
        result.at[idx, "5min"]              = pd.NaT

        empty_row=pd.DataFrame([{
            "Patient_ID":  patient_id,
            "Measurement_date": pd.NaT,
            "Measurement_time": pd.NaT,
            "Measurement": pd.NA,
            "15min":      pd.NA,
            "5min":       target15,
        }])
        
        result = pd.concat([result, empty_row], ignore_index=True)
        
    # incoherentes
    if not incoherent.empty:
        extras = pd.DataFrame({
            "Patient_ID": str(patient_id),
            "Measurement_date": incoherent["Timestamp"].dt.date,
            "Measurement_time": incoherent["Timestamp"].dt.time,
            "Measurement": incoherent["Measurement"],
            "15min": pd.NaT,
            "5min": pd.NaT,
        })
        result = pd.concat([result, extras], ignore_index=True)

    # ORDER FIX -------------------------------------------------------------
    result["sort_key"] = (
        pd.to_datetime(
            result["Measurement_date"].astype(str) + " " +
            result["Measurement_time"].astype(str),
            errors="coerce"
        )
        .fillna(result["5min"])
    )
    
    # Ordena y limpia
    return (
        result
        .sort_values("sort_key")
        .drop(columns="sort_key")
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------
# 5) Pipeline por paciente
# ---------------------------------------------------------------------
def resample(
    df: pd.DataFrame,
    output_dir: str | Path = "../DATASETS/REPLACE-BG/TEMP/v4",
) -> pd.DataFrame:
    df = df.rename(columns={"GlucoseValue": "Measurement"})
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []

    for pid, p_df in df.groupby("PtID"):
        # 1) lecturas regulares
        sel, non_sel = select_readings(p_df)
        
        # 2) bloques + descartes de colisión
        blocks, discards = detect_blocks_and_discards(sel)
        disc_df = sel.loc[discards]

        non_sel = pd.concat([non_sel, disc_df], ignore_index=True)

        # 3) alineación
        aligned = align_blocks(sel, blocks)

        # 4) ensamblado
        final_df = fill_and_merge(aligned, non_sel, patient_id=pid)

        # 5) guardado
        final_df.to_parquet(output_dir / f"resampled_{pid}.parquet", index=False)
        dropped = (
            non_sel[["Timestamp", "Measurement"]]      
                    .assign(Patient_ID=str(pid))      
                    [["Patient_ID", "Timestamp", "Measurement"]]  
        )
        dropped.to_parquet(output_dir / f"dropped_{pid}.parquet", index=False)

        results.append(final_df)

    return pd.concat(results, ignore_index=True)


cgm = pd.read_csv("../DATASETS/REPLACE-BG/TEMP/cgm_temp_formatted.csv")
resampled = resample(cgm)
