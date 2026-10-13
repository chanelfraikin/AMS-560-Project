"""
Build fleet-optimizer / simulator inputs from NYC TLC yellow taxi data.

Usage:
  python -I src/build_inputs.py 2026-03 [2026-04 ...]

Reads  data/yellow_tripdata_<month>.parquet, data/taxi_zone_lookup.csv,
       data/taxi_zones.zip
Writes data/processed/
  zones.csv              Manhattan zones used (zone_id, name, index, centroid x/y in ft)
  cost_matrix.npy        c_ij  travel minutes zone i -> zone j  (Z x Z)
  fare.npy               p_j   mean fare ($) for pickups in zone j (Z,)
  demand_<month>.npz     pickups  per (15-min slot, zone)  + slot timestamps
  dropoffs_<month>.npz   dropoffs per (15-min slot, zone)  (proxy for available taxis)
"""
import sys, io, zipfile, math
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapefile  # pyshp

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "processed"
OUT.mkdir(exist_ok=True)

SLOT_MIN = 15
MIN_TRIPS_FOR_MEDIAN = 20   # pairs with fewer trips use the distance fallback
MIN_DURATION_MIN, MAX_DURATION_MIN = 1.0, 120.0


def load_zones():
    lut = pd.read_csv(DATA / "taxi_zone_lookup.csv")
    man = lut[lut["Borough"] == "Manhattan"].copy()
    man = man[~man["Zone"].isin(["Governor's Island/Ellis Island/Liberty Island"])]
    zone_ids = sorted(man["LocationID"].astype(int).tolist())
    names = dict(zip(man["LocationID"].astype(int), man["Zone"]))

    # centroids from the shapefile (NY State Plane, feet)
    z = zipfile.ZipFile(DATA / "taxi_zones.zip")
    def rd(ext):
        return io.BytesIO(z.read(f"taxi_zones/taxi_zones.{ext}"))
    sf = shapefile.Reader(shp=rd("shp"), shx=rd("shx"), dbf=rd("dbf"))
    fields = [f[0] for f in sf.fields[1:]]
    cent = {}
    for sr in sf.shapeRecords():
        rec = dict(zip(fields, sr.record))
        lid = int(rec["LocationID"])
        if lid not in names:
            continue
        pts = sr.shape.points
        parts = list(sr.shape.parts) + [len(pts)]
        # centroid of the largest ring (shoelace)
        best = None
        for a, b in zip(parts[:-1], parts[1:]):
            ring = pts[a:b]
            A = cx = cy = 0.0
            for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1]):
                cross = x0 * y1 - x1 * y0
                A += cross; cx += (x0 + x1) * cross; cy += (y0 + y1) * cross
            A *= 0.5
            if A == 0:
                continue
            c = (cx / (6 * A), cy / (6 * A))
            if best is None or abs(A) > best[0]:
                best = (abs(A), c)
        if best:
            cent[lid] = best[1]
    rows = [(zid, names[zid], i, cent[zid][0], cent[zid][1]) for i, zid in enumerate(zone_ids) if zid in cent]
    zones = pd.DataFrame(rows, columns=["zone_id", "zone_name", "index", "cx_ft", "cy_ft"])
    zones["index"] = range(len(zones))
    return zones


def load_trips(month, zone_ids):
    cols = ["tpep_pickup_datetime", "tpep_dropoff_datetime", "PULocationID", "DOLocationID",
            "trip_distance", "fare_amount"]
    df = pq.read_table(DATA / f"yellow_tripdata_{month}.parquet", columns=cols).to_pandas()
    start = pd.Timestamp(month + "-01")
    end = start + pd.offsets.MonthBegin(1)
    df = df[(df.tpep_pickup_datetime >= start) & (df.tpep_pickup_datetime < end)]
    df["dur_min"] = (df.tpep_dropoff_datetime - df.tpep_pickup_datetime).dt.total_seconds() / 60.0
    df = df[(df.dur_min >= MIN_DURATION_MIN) & (df.dur_min <= MAX_DURATION_MIN)
            & (df.fare_amount > 0) & (df.trip_distance > 0)]
    zs = set(zone_ids)
    df = df[df.PULocationID.isin(zs) & df.DOLocationID.isin(zs)]
    return df


def slot_counts(times, loc, zone_index, month):
    start = pd.Timestamp(month + "-01")
    end = start + pd.offsets.MonthBegin(1)
    n_slots = int((end - start) / pd.Timedelta(minutes=SLOT_MIN))
    slot = ((times - start) / pd.Timedelta(minutes=SLOT_MIN)).astype(int)
    ok = (slot >= 0) & (slot < n_slots)
    zi = loc[ok].map(zone_index).to_numpy()
    counts = np.zeros((n_slots, len(zone_index)), dtype=np.int32)
    np.add.at(counts, (slot[ok].to_numpy(), zi), 1)
    slots = pd.date_range(start, periods=n_slots, freq=f"{SLOT_MIN}min")
    return counts, slots


def build_cost_matrix(df, zones):
    Z = len(zones)
    zone_index = dict(zip(zones.zone_id, zones.index))
    g = df.groupby(["PULocationID", "DOLocationID"])["dur_min"].agg(["median", "size"])
    # speed estimate from the data for the fallback
    speed_mph = float((df.trip_distance / (df.dur_min / 60.0)).median())
    cx, cy = zones.cx_ft.to_numpy(), zones.cy_ft.to_numpy()
    dist_mi = np.hypot(cx[:, None] - cx[None, :], cy[:, None] - cy[None, :]) / 5280.0
    dist_mi *= 1.3  # street-network detour factor over straight line
    C = dist_mi / speed_mph * 60.0
    intra = df[df.PULocationID == df.DOLocationID]["dur_min"].median()
    np.fill_diagonal(C, float(intra) if not np.isnan(intra) else 3.0)
    filled = 0
    for (pu, do), row in g.iterrows():
        if row["size"] >= MIN_TRIPS_FOR_MEDIAN:
            C[zone_index[pu], zone_index[do]] = row["median"]
            filled += 1
    return C, filled, speed_mph


def main(months):
    zones = load_zones()
    zone_ids = zones.zone_id.tolist()
    zone_index = dict(zip(zones.zone_id, zones.index))
    zones.to_csv(OUT / "zones.csv", index=False)
    print(f"zones: {len(zones)} Manhattan zones")

    cost_done = False
    for month in months:
        df = load_trips(month, zone_ids)
        print(f"{month}: {len(df):,} clean Manhattan->Manhattan trips")
        pk, slots = slot_counts(df.tpep_pickup_datetime, df.PULocationID, zone_index, month)
        dp, _ = slot_counts(df.tpep_dropoff_datetime, df.DOLocationID, zone_index, month)
        np.savez_compressed(OUT / f"demand_{month}.npz", counts=pk, slots=slots.values.astype("datetime64[s]"))
        np.savez_compressed(OUT / f"dropoffs_{month}.npz", counts=dp, slots=slots.values.astype("datetime64[s]"))
        print(f"  pickups per 15-min slot: mean {pk.sum(1).mean():.0f}, max {pk.sum(1).max()}  "
              f"(per zone mean {pk.mean():.2f})")
        if not cost_done:
            C, filled, speed = build_cost_matrix(df, zones)
            fare = df.groupby("PULocationID")["fare_amount"].mean().reindex(zone_ids).fillna(df.fare_amount.mean()).to_numpy()
            np.save(OUT / "cost_matrix.npy", C)
            np.save(OUT / "fare.npy", fare)
            Z = len(zones)
            print(f"  cost matrix from {month}: {filled}/{Z*Z} pairs from data medians, rest from "
                  f"centroid distance at {speed:.1f} mph; c_ij range {C.min():.1f}-{C.max():.1f} min")
            print(f"  fare p_j: mean ${fare.mean():.2f}, range ${fare.min():.2f}-${fare.max():.2f}")
            cost_done = True
    print("written to", OUT)


if __name__ == "__main__":
    main(sys.argv[1:] or ["2026-03"])
