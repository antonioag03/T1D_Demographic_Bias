from pathlib import Path
from datetime import timedelta

import pandas as pd


# ---------------------------------------------------------------------
# 1) Lecturas 900 ± 120 s
# ---------------------------------------------------------------------
def select_readings(
    patient_df: pd.DataFrame,
    interval_sec: int = 900,
    tol_sec: int = 120,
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
        # 1) Intento automático: sucesor a 15min o 30min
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
            # Intento estándar 15min
            nxt = find_successor(current_time, interval_sec, tol_sec, current_val)
            if nxt is not None:
                selected.append(nxt)
                current_time = nxt["Timestamp"]
                current_val = nxt["Measurement"]
                remaining = remaining[remaining["Timestamp"] > current_time]
                continue
            # Intento extendido 30min
            nxt30 = find_successor(current_time, interval_sec*2, tol_sec*2, current_val)
            if nxt30 is None:
                break
            # Punto medio ±4min
            mid_tgt = current_time + timedelta(seconds=interval_sec)
            wmid_start = mid_tgt - timedelta(seconds=60*4)
            wmid_end = mid_tgt + timedelta(seconds=60*4)
            mid_window = remaining[
                (remaining["Timestamp"] >= wmid_start) &
                (remaining["Timestamp"] <= wmid_end)
            ]
            if not mid_window.empty:
                mid = choose_match(mid_window, mid_tgt, current_val, nxt30["Measurement"])
                low, high = sorted([current_val, nxt30["Measurement"]])
                low -= 45
                high += 45
                if low <= mid["Measurement"] <= high:
                    selected.append(mid)
                    remaining = remaining[remaining["Timestamp"] > current_time]
            # Añadir lectura 30min
            selected.append(nxt30)
            current_time = nxt30["Timestamp"]
            current_val = nxt30["Measurement"]
            remaining = remaining[remaining["Timestamp"] > current_time]
        # fin serie
    # Construir DataFrames de salida
    sel_df = pd.DataFrame(selected).sort_values("Timestamp").reset_index(drop=True)
    sel_df["Timestamp_orig"] = sel_df["Timestamp"]
    non_sel = df[~df["orig_idx"].isin(sel_df["orig_idx"])]
    return sel_df, non_sel



# ---------------------------------------------------------------------
# 2) Bloques con offset (900 s)  –  umbral 480 s
# ---------------------------------------------------------------------

def offset(ts: pd.Timestamp) -> pd.Timedelta:
    """Diferencia entre el slot de 15 min más cercano y la marca original."""
    return ts.round("15min") - ts


def belongs(ts: pd.Timestamp, off: pd.Timedelta) -> bool:
    """
    True si `ts` sigue dentro del bloque con offset `off`:
      • off > 0  → redondeamos hacia atrás → distancia al slot superior
      • off < 0  → redondeamos hacia delante → distancia al slot inferior
    """
    residual = (ts.value // 1_000_000_000) % 900   # 0-899 s

    dist = 900 - residual if off.total_seconds() > 0 else residual
    return dist <= 480


def detect_blocks_and_discards(sel_df: pd.DataFrame,
                               interval_sec: int = 900,
                               tol_sec: int = 120,
                              ) -> tuple[list[dict], list[int]]:
    """
    Agrupa sel_df en bloques coherentes según offset, descarta lecturas que al
    alinearse a 15 min coincidan con la anterior, y detecta colisiones entre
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
                    last_ts.ceil("15min") if current_offset.total_seconds() > 0
                    else last_ts.floor("15min")
                )
                slot_new = (
                    ts.ceil("15min") if current_offset.total_seconds() > 0
                    else ts.floor("15min")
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
                last_ts.ceil("15min") if current_offset.total_seconds() > 0
                else last_ts.floor("15min")
            )
            slot_head = ts.round("15min")   # tu lógica de round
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
# 3) Alineación a 15 min
# ---------------------------------------------------------------------
def align_blocks(
    sel_df: pd.DataFrame, blocks: list[dict[str, object]]
) -> pd.DataFrame:
    """Alinea a 15min."""
    aligned_rows = []

    for blk_id, blk in enumerate(blocks, start=1):
        idxs = blk["indices"]
        offset = blk["offset"]
        block = sel_df.loc[idxs].copy()
        
        if offset.total_seconds() > 0:
            block["15min"] = block["Timestamp"].dt.ceil("15min")
        else:
            block["15min"] = block["Timestamp"].dt.floor("15min")

        block["block_id"] = blk_id
        block["offset_sec"] = offset.total_seconds()
        aligned_rows.append(block)

    out = pd.concat(aligned_rows, ignore_index=True) if aligned_rows else pd.DataFrame()
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------
# 4) Relleno 15 → 5 min y ensamblado final
# ---------------------------------------------------------------------
def fill_and_merge(aligned: pd.DataFrame,
                   incoherent: pd.DataFrame,
                   pid: str | int) -> pd.DataFrame:
    # ---- malla 15 min ---------------------------------------------------
    full15 = pd.date_range(aligned["15min"].min(),
                           aligned["15min"].max(),
                           freq="15min")
    df15 = pd.DataFrame({"Patient_ID": str(pid), "15min": full15})

    merged15 = df15.merge(
        aligned[["15min", "Measurement", "Timestamp_orig"]],
        on="15min", how="left"
    )

    # ---- extender a 5 min ----------------------------------------------
    merged15["5min"] = pd.NaT

    # ---- separar fecha / hora sólo donde hay timestamp -----------------
    merged15["Measurement_date"] = merged15["Timestamp_orig"].dt.date
    merged15["Measurement_time"] = merged15["Timestamp_orig"].dt.time

    result = merged15[
        ["Patient_ID", "Measurement_date", "Measurement_time",
         "Measurement", "15min", "5min"]
    ].copy()

    # ---- añadir incoherentes -------------------------------------------
    if not incoherent.empty:
        extra = pd.DataFrame({
            "Patient_ID": str(pid),
            "Measurement_date": incoherent["Timestamp"].dt.date,
            "Measurement_time": incoherent["Timestamp"].dt.time,
            "Measurement": incoherent["Measurement"],
            "15min": pd.NaT,
            "5min": pd.NaT,
        })
        result = pd.concat([result, extra], ignore_index=True)

    # ---- orden cronológico ---------------------------------------------
    result["sort_key"] = (
        pd.to_datetime(
            result["Measurement_date"].astype(str) + " " +
            result["Measurement_time"].astype(str),
            errors="coerce"
        )
        .fillna(result["15min"])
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
def resample_15min(
    df: pd.DataFrame,
    output_dir: str | Path = "../DATASETS/T1DiabetesGranada/TEMP/v4",
) -> pd.DataFrame:
    df = df.rename(columns={"GlucoseValue": "Measurement"})
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []

    for pid, p_df in df.groupby("Patient_ID"):
        # 1) selección regular
        sel, non_sel = select_readings(p_df)

        # 2) bloques + descartes
        blocks, discards = detect_blocks_and_discards(sel)
        disc_df = sel.loc[discards]
        non_sel = pd.concat([non_sel, disc_df], ignore_index=True)

        # 3) alineación
        aligned = align_blocks(sel, blocks)

        # 4) ensamblado final
        final_df = fill_and_merge(aligned, non_sel, pid)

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


cgm = pd.read_csv('../DATASETS/T1DiabetesGranada/Glucose_measurements.csv', sep=',')
cgm['Measurement_date'] = pd.to_datetime(cgm['Measurement_date'], format='%Y-%m-%d')
cgm['Measurement_time'] = pd.to_datetime(cgm['Measurement_time'], format='%H:%M:%S').dt.time
cgm['Timestamp'] = pd.to_datetime(
    cgm['Measurement_date'].dt.strftime('%Y-%m-%d') + ' ' + cgm['Measurement_time'].astype(str),
    format='%Y-%m-%d %H:%M:%S'
)
cgm.drop(['Measurement_date','Measurement_time'], axis=1, inplace=True)


cgm_resampled = resample_15min(cgm)
