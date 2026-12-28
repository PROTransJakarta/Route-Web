"""
DKI Jakarta Public Transportation Coverage Analysis (RW Level)
Runs exact 8-step workflow in EPSG:32748 directly from GitHub raw datasets.
"""

from datetime import datetime, timezone
import io
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from shapely import force_2d, make_valid
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon

# ---------------------------------------------------------------------------
# Configuration (hardcoded GitHub raw sources — no manual user input)
# ---------------------------------------------------------------------------
STOPS_TXT_URL = (
    "https://raw.githubusercontent.com/PROTransJakarta/Route-Web/"
    "refs/heads/main/data/stops.txt"
)
EXTRA_STATIONS_URL = (
    "https://raw.githubusercontent.com/PROTransJakarta/Route-Web/"
    "refs/heads/main/data/stops_stasiun.geojson"
)
RW_DKI_URL = (
    "https://raw.githubusercontent.com/PROTransJakarta/Route-Web/"
    "refs/heads/main/data/RW_DKI_2025.geojson"
)

TARGET_CRS = "EPSG:32748"
WGS84_CRS = "EPSG:4326"
BUFFER_METERS = 500.0
WEB_SIMPLIFY_TOLERANCE_M = 5.0

OUT_DIR = Path("outputs")
INTER_DIR = OUT_DIR / "intermediates"
FINAL_DIR = OUT_DIR / "final"
WEB_DIR = OUT_DIR / "web"

for d in (INTER_DIR, FINAL_DIR, WEB_DIR):
    d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def fetch_bytes(url: str) -> bytes:
    resp = requests.get(url, timeout=90)
    resp.raise_for_status()
    return resp.content


def to_2d(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    gdf = gdf.copy()
    gdf["geometry"] = gpd.GeoSeries(
        force_2d(gdf.geometry.to_numpy()),
        index=gdf.index,
        crs=gdf.crs,
    )
    return gdf


def keep_polygonal(geom):
    """Repair geometry and keep only Polygon / MultiPolygon components."""
    if geom is None or geom.is_empty:
        return None
    geom = make_valid(geom)
    if isinstance(geom, (Polygon, MultiPolygon)):
        return geom if not geom.is_empty else None
    if isinstance(geom, GeometryCollection):
        parts = []
        for g in geom.geoms:
            if isinstance(g, Polygon) and not g.is_empty:
                parts.append(g)
            elif isinstance(g, MultiPolygon) and not g.is_empty:
                parts.extend([p for p in g.geoms if not p.is_empty])
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else MultiPolygon(parts)
    return None


def first_non_empty(row: pd.Series, cols: list[str], default: str = "") -> str:
    for c in cols:
        if c in row.index and pd.notna(row[c]):
            val = str(row[c]).strip()
            if val and val.lower() != "none":
                return val
    return default


def infer_station_mode(row: pd.Series) -> str:
    """Classify mode from agency_id / layer / path / Keterangan / Name."""
    agency = str(row.get("agency_id", "")).strip() if pd.notna(row.get("agency_id")) else ""
    fields = [
        agency,
        row.get("layer"),
        row.get("Keterangan"),
        row.get("path"),
        row.get("Name"),
        row.get("Nama Stasiun"),
    ]
    blob = " | ".join(str(x) for x in fields if pd.notna(x) and str(x).strip()).upper()

    if "LRT JABODEBEK" in blob or "LINTAS CAWANG" in blob or "LRTJ" in blob:
        return "LRT Jabodebek"
    if "LRT JAKARTA" in blob or "LRT_JKT" in blob:
        return "LRT Jakarta"
    if "MRT" in blob:
        return "MRT Jakarta"
    if any(k in blob for k in ("KRL", "COMMUTER", "KCI", "CIKARANG", "LIN ")):
        return "KRL Commuter Line"
    if "WHOOSH" in blob or "KCIC" in blob:
        return "WHOOSH (KCIC)"
    if "BANDARA" in blob or "RAILINK" in blob:
        return "KA Bandara"
    if agency.upper() in ("TJ", "TRANSJAKARTA") or "TRANSJAKARTA" in blob:
        return "Transjakarta"
    if agency:
        return agency
    layer = row.get("layer")
    if pd.notna(layer) and str(layer).strip():
        return str(layer).strip()
    return "Stasiun / Hub Lainnya"


def round_coords(obj, ndigits: int = 6):
    if isinstance(obj, float):
        return round(obj, ndigits)
    if isinstance(obj, list):
        return [round_coords(x, ndigits) for x in obj]
    return obj


def write_light_geojson(gdf_32748: gpd.GeoDataFrame, path: Path, simplify_m: float = 0.0, float_ndigits: int = 2) -> None:
    out = gdf_32748.copy()
    if simplify_m > 0:
        out["geometry"] = out.geometry.simplify(tolerance=simplify_m, preserve_topology=True)
    out = out.to_crs(WGS84_CRS)
    for col in out.select_dtypes(include=[np.floating]).columns:
        out[col] = out[col].round(float_ndigits)
    data = json.loads(out.to_json(drop_id=True))
    for feat in data["features"]:
        if feat.get("geometry") and "coordinates" in feat["geometry"]:
            feat["geometry"]["coordinates"] = round_coords(feat["geometry"]["coordinates"], 6)
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


# ---------------------------------------------------------------------------
# INPUT 1: Titik Perhentian Campuran
# ---------------------------------------------------------------------------
def load_input_stops() -> gpd.GeoDataFrame:
    print("[INPUT 1] Fetching Transjakarta stops.txt...")
    stops_raw = fetch_bytes(STOPS_TXT_URL).decode("utf-8-sig")
    stops_df = pd.read_csv(
        io.StringIO(stops_raw),
        dtype={"stop_id": str, "stop_name": str, "location_type": str, "parent_station": str},
        low_memory=False,
    )
    stops_df["stop_lat"] = pd.to_numeric(stops_df["stop_lat"], errors="coerce")
    stops_df["stop_lon"] = pd.to_numeric(stops_df["stop_lon"], errors="coerce")
    valid_mask = (
        stops_df["stop_lat"].between(-90, 90)
        & stops_df["stop_lon"].between(-180, 180)
    )
    dropped_gtfs = int((~valid_mask).sum())
    if dropped_gtfs:
        print(f"  -> Dropped {dropped_gtfs} GTFS rows with missing/invalid coordinates")
    stops_df = stops_df.loc[valid_mask].copy()

    tj_gdf = gpd.GeoDataFrame(
        {
            "stop_id": stops_df["stop_id"].fillna("").str.strip(),
            "stop_name": stops_df["stop_name"].fillna("").str.strip(),
            "mode": "Transjakarta",
            "source": "transjakarta_gtfs",
        },
        geometry=gpd.points_from_xy(stops_df["stop_lon"], stops_df["stop_lat"]),
        crs=WGS84_CRS,
    ).to_crs(TARGET_CRS)

    print("[INPUT 1] Fetching stops_stasiun.geojson...")
    ext_gdf = gpd.read_file(io.BytesIO(fetch_bytes(EXTRA_STATIONS_URL)))
    if ext_gdf.crs is None:
        raise ValueError("stops_stasiun.geojson is missing CRS metadata.")
    if ext_gdf.crs.to_epsg() != 32748:
        ext_gdf = ext_gdf.to_crs(TARGET_CRS)
    ext_gdf = to_2d(ext_gdf)
    ext_gdf = ext_gdf.loc[ext_gdf.geometry.notna() & ~ext_gdf.geometry.is_empty].copy()

    # Log agency_id breakdown for QC
    if "agency_id" in ext_gdf.columns:
        print("  -> stops_stasiun agency_id counts:", ext_gdf["agency_id"].value_counts(dropna=False).to_dict())

    ext_std = gpd.GeoDataFrame(
        {
            "stop_id": [
                first_non_empty(row, ["stop_id", "id_new"], default=f"EXT_{i:04d}")
                for i, (_, row) in enumerate(ext_gdf.iterrows())
            ],
            "stop_name": [
                first_non_empty(row, ["Name", "Nama Stasiun", "stop_name", "stops.stop_name.1"], default=f"Station_{i:04d}")
                for i, (_, row) in enumerate(ext_gdf.iterrows())
            ],
            "mode": ext_gdf.apply(infer_station_mode, axis=1).values,
            "source": "stops_stasiun",
        },
        geometry=ext_gdf.geometry.values,
        crs=TARGET_CRS,
    )

    unified = gpd.GeoDataFrame(
        pd.concat([tj_gdf, ext_std], ignore_index=True),
        geometry="geometry",
        crs=TARGET_CRS,
    )
    unified = to_2d(unified)

    print(f"  -> Unified stops total: {len(unified)}")
    print("  -> By source:", unified["source"].value_counts().to_dict())
    print("  -> By mode:", unified["mode"].value_counts().to_dict())

    unified.to_file(INTER_DIR / "00_input1_titik_perhentian_campuran.gpkg", driver="GPKG")
    return unified


# ---------------------------------------------------------------------------
# INPUT 2: RW DKI
# ---------------------------------------------------------------------------
def load_input_rw() -> gpd.GeoDataFrame:
    print("[INPUT 2] Fetching RW_DKI_2025.geojson...")
    rw = gpd.read_file(io.BytesIO(fetch_bytes(RW_DKI_URL)))
    if rw.crs is None:
        raise ValueError("RW_DKI_2025.geojson is missing CRS metadata.")
    if rw.crs.to_epsg() != 32748:
        rw = rw.to_crs(TARGET_CRS)
    rw = to_2d(rw)

    required_cols = {"ID_DKCTRP", "Jumlah Penduduk 2025"}
    missing = required_cols - set(rw.columns)
    if missing:
        raise ValueError(f"RW dataset missing required columns: {missing}")

    rw_std = gpd.GeoDataFrame(
        {
            "rw_id": rw["ID_DKCTRP"].astype(str).str.strip(),
            "population": pd.to_numeric(rw["Jumlah Penduduk 2025"], errors="coerce").fillna(0.0),
            "rw_code": rw["RW"].astype(str).str.strip() if "RW" in rw.columns else "",
            "kelurahan": rw["Kelurahan"].astype(str).str.strip() if "Kelurahan" in rw.columns else "",
            "kecamatan": rw["Kecamatan"].astype(str).str.strip() if "Kecamatan" in rw.columns else "",
            "kota_administrasi": rw["Kota Administrasi"].astype(str).str.strip() if "Kota Administrasi" in rw.columns else "",
            "source_luas_m2": pd.to_numeric(rw["Luas (m2)"], errors="coerce") if "Luas (m2)" in rw.columns else np.nan,
        },
        geometry=rw.geometry.map(keep_polygonal),
        crs=TARGET_CRS,
    )

    if rw_std["rw_id"].duplicated().any():
        dup_n = int(rw_std["rw_id"].duplicated().sum())
        raise ValueError(f"Found {dup_n} duplicate rw_id values in RW_DKI_2025.geojson.")

    empty_n = int(rw_std.geometry.isna().sum())
    if empty_n:
        print(f"  -> WARNING: Dropping {empty_n} RW rows with empty/non-polygonal geometry")
        rw_std = rw_std.loc[rw_std.geometry.notna()].copy()

    print(f"  -> Loaded {len(rw_std)} RW polygons | Population sum: {rw_std['population'].sum():,.0f}")
    rw_std.to_file(INTER_DIR / "00_input2_rw_dki.gpkg", driver="GPKG")
    return rw_std


# ---------------------------------------------------------------------------
# Main 8-Step Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    stops = load_input_stops()
    rw = load_input_rw()

    # PROCESS 1: BUFFER (500 m in EPSG:32748)
    print("[PROCESS 1] Generating 500 m buffers...")
    buffers = stops[["stop_id", "stop_name", "mode", "source", "geometry"]].copy()
    buffers["geometry"] = buffers.geometry.buffer(BUFFER_METERS)
    buffers.to_file(INTER_DIR / "01_buffers_500m.gpkg", driver="GPKG")

    # PROCESS 2: INTERSECTION (buffers x RW polygons)
    print("[PROCESS 2] Intersecting 500 m buffers with RW polygons...")
    rw_for_inter = rw[["rw_id", "population", "geometry"]].copy()
    intersection = gpd.overlay(
        rw_for_inter,
        buffers,
        how="intersection",
        keep_geom_type=True,
    )
    intersection["geometry"] = intersection.geometry.map(keep_polygonal)
    intersection = intersection.loc[intersection.geometry.notna()].copy()
    print(f"  -> Intersection features: {len(intersection)}")
    intersection.to_file(INTER_DIR / "02_intersection.gpkg", driver="GPKG")

    # PROCESS 3: DISSOLVE by rw_id (do NOT dissolve province-wide)
    print("[PROCESS 3] Dissolving intersections by rw_id...")
    if intersection.empty:
        dissolved = gpd.GeoDataFrame(
            columns=["rw_id", "population", "geometry"],
            geometry="geometry",
            crs=TARGET_CRS,
        )
    else:
        dissolved = intersection[["rw_id", "population", "geometry"]].dissolve(
            by="rw_id",
            aggfunc={"population": "first"},
            as_index=False,
        )
        dissolved["geometry"] = dissolved.geometry.map(keep_polygonal)
        dissolved = dissolved.loc[dissolved.geometry.notna()].copy()
    print(f"  -> RWs with any service overlap: {len(dissolved)} / {len(rw)}")
    dissolved.to_file(INTER_DIR / "03_dissolved_by_rw.gpkg", driver="GPKG")

    # PROCESS 4: SERVED AREA (m^2 in EPSG:32748; 0 for unserved RWs)
    print("[PROCESS 4] Calculating served_area_sqm per RW...")
    dissolved["served_area_sqm"] = dissolved.geometry.area
    dissolved.to_file(INTER_DIR / "04_served_area_dissolved.gpkg", driver="GPKG")

    rw_result = rw.merge(
        dissolved[["rw_id", "served_area_sqm"]],
        on="rw_id",
        how="left",
    )
    rw_result["served_area_sqm"] = rw_result["served_area_sqm"].fillna(0.0)
    rw_result.to_file(INTER_DIR / "04_served_area_all_rw.gpkg", driver="GPKG")

    # PROCESS 5: % SERVED AREA
    print("[PROCESS 5] Calculating total_area_sqm, unserved_area_sqm, area_coverage_pct...")
    rw_result["total_area_sqm"] = rw_result.geometry.area
    rw_result["served_area_sqm"] = np.clip(
        rw_result["served_area_sqm"].to_numpy(dtype=float),
        0.0,
        rw_result["total_area_sqm"].to_numpy(dtype=float),
    )
    rw_result["unserved_area_sqm"] = rw_result["total_area_sqm"] - rw_result["served_area_sqm"]
    rw_result["area_coverage_pct"] = np.where(
        rw_result["total_area_sqm"] > 0,
        (rw_result["served_area_sqm"] / rw_result["total_area_sqm"]) * 100.0,
        0.0,
    )
    rw_result.drop(columns="geometry").to_csv(
        INTER_DIR / "05_area_coverage_pct.csv", index=False, encoding="utf-8"
    )

    # PROCESS 6: SERVED POPULATION (uniform distribution within each RW)
    print("[PROCESS 6] Calculating served_population, unserved_population, population_coverage_pct...")
    rw_result["served_population"] = rw_result["population"] * (rw_result["area_coverage_pct"] / 100.0)
    rw_result["unserved_population"] = rw_result["population"] - rw_result["served_population"]
    rw_result["population_coverage_pct"] = np.where(
        rw_result["population"] > 0,
        (rw_result["served_population"] / rw_result["population"]) * 100.0,
        0.0,
    )
    rw_result.drop(columns="geometry").to_csv(
        INTER_DIR / "06_served_population.csv", index=False, encoding="utf-8"
    )

    # PROCESS 7: CAKUPAN POPULASI (province-wide weighted)
    print("[PROCESS 7] Calculating weighted DKI Jakarta population coverage...")
    total_rw = int(len(rw_result))
    total_population = float(rw_result["population"].sum())
    total_served_population = float(rw_result["served_population"].sum())
    total_unserved_population = float(rw_result["unserved_population"].sum())
    overall_population_coverage_pct = (
        (total_served_population / total_population) * 100.0
        if total_population > 0 else 0.0
    )
    cakupan_populasi = {
        "total_population": total_population,
        "total_served_population": total_served_population,
        "total_unserved_population": total_unserved_population,
        "population_coverage_pct": overall_population_coverage_pct,
    }
    (INTER_DIR / "07_cakupan_populasi.json").write_text(
        json.dumps(cakupan_populasi, indent=2), encoding="utf-8"
    )

    # PROCESS 8: CAKUPAN AREA (province-wide weighted)
    print("[PROCESS 8] Calculating weighted DKI Jakarta area coverage...")
    total_area_sqm = float(rw_result["total_area_sqm"].sum())
    total_served_area_sqm = float(rw_result["served_area_sqm"].sum())
    total_unserved_area_sqm = float(rw_result["unserved_area_sqm"].sum())
    overall_area_coverage_pct = (
        (total_served_area_sqm / total_area_sqm) * 100.0
        if total_area_sqm > 0 else 0.0
    )
    cakupan_area = {
        "total_area_sqm": total_area_sqm,
        "total_served_area_sqm": total_served_area_sqm,
        "total_unserved_area_sqm": total_unserved_area_sqm,
        "area_coverage_pct": overall_area_coverage_pct,
    }
    (INTER_DIR / "08_cakupan_area.json").write_text(
        json.dumps(cakupan_area, indent=2), encoding="utf-8"
    )

    # -----------------------------------------------------------------------
    # Final Output: HASIL CAKUPAN LAYANAN
    # -----------------------------------------------------------------------
    final_cols = [
        "rw_id",
        "population",
        "total_area_sqm",
        "served_area_sqm",
        "unserved_area_sqm",
        "area_coverage_pct",
        "served_population",
        "unserved_population",
        "population_coverage_pct",
        "rw_code",
        "kelurahan",
        "kecamatan",
        "kota_administrasi",
        "source_luas_m2",
        "geometry",
    ]
    final_gdf = rw_result[final_cols].copy()

    # Export GPKG + CSV
    gpkg_path = FINAL_DIR / "hasil_cakupan_layanan.gpkg"
    csv_path = FINAL_DIR / "hasil_cakupan_layanan.csv"
    final_gdf.to_file(gpkg_path, layer="hasil_cakupan_layanan", driver="GPKG")
    final_gdf.drop(columns="geometry").to_csv(csv_path, index=False, encoding="utf-8")

    # Weighted breakdown per Kota Administrasi (convenience for web UI)
    by_kota = []
    for kota, grp in final_gdf.groupby("kota_administrasi", dropna=False):
        k_area = float(grp["total_area_sqm"].sum())
        k_s_area = float(grp["served_area_sqm"].sum())
        k_pop = float(grp["population"].sum())
        k_s_pop = float(grp["served_population"].sum())
        by_kota.append(
            {
                "kota_administrasi": str(kota),
                "total_rw": int(len(grp)),
                "total_population": round(k_pop, 2),
                "total_area_sqm": round(k_area, 2),
                "served_area_sqm": round(k_s_area, 2),
                "served_population": round(k_s_pop, 2),
                "area_coverage_pct": round((k_s_area / k_area) * 100.0, 2) if k_area > 0 else 0.0,
                "population_coverage_pct": round((k_s_pop / k_pop) * 100.0, 2) if k_pop > 0 else 0.0,
            }
        )

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "crs": TARGET_CRS,
        "buffer_meters": BUFFER_METERS,
        "total_rw": total_rw,
        "zero_coverage_rw_count": int((final_gdf["served_area_sqm"] == 0).sum()),
        "total_population": round(total_population, 2),
        "total_area_sqm": round(total_area_sqm, 2),
        "total_served_area_sqm": round(total_served_area_sqm, 2),
        "total_unserved_area_sqm": round(total_unserved_area_sqm, 2),
        "total_served_population": round(total_served_population, 2),
        "total_unserved_population": round(total_unserved_population, 2),
        "overall_area_coverage_pct": round(overall_area_coverage_pct, 4),
        "overall_population_coverage_pct": round(overall_population_coverage_pct, 4),
        "total_stops_combined": int(len(stops)),
        "stops_by_source": {k: int(v) for k, v in stops["source"].value_counts().items()},
        "stops_by_mode": {k: int(v) for k, v in stops["mode"].value_counts().items()},
        "by_kota": by_kota,
        "sources": {
            "stops_txt": STOPS_TXT_URL,
            "extra_stations": EXTRA_STATIONS_URL,
            "rw_dki": RW_DKI_URL,
        },
    }

    (FINAL_DIR / "hasil_cakupan_layanan_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Lightweight web-ready GeoJSON + summary for the Leaflet app
    print("[WEB] Exporting lightweight GeoJSONs (EPSG:4326)...")
    write_light_geojson(final_gdf, WEB_DIR / "rw_coverage_4326.geojson", simplify_m=WEB_SIMPLIFY_TOLERANCE_M)
    write_light_geojson(stops, WEB_DIR / "stops_campuran_4326.geojson", simplify_m=0.0)
    (WEB_DIR / "coverage_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== DONE: HASIL CAKUPAN LAYANAN ===")
    print(f"Total RW:                    {total_rw:,} ({summary['zero_coverage_rw_count']:,} with 0% coverage)")
    print(f"Total Population:            {total_population:,.0f}")
    print(f"Total Administrative Area:   {total_area_sqm / 1e6:,.2f} km²")
    print(f"Total Served Area:           {total_served_area_sqm / 1e6:,.2f} km²")
    print(f"Total Served Population:     {total_served_population:,.0f}")
    print(f"Overall Area Coverage:       {overall_area_coverage_pct:.2f}%")
    print(f"Overall Population Coverage: {overall_population_coverage_pct:.2f}%")
    print(f"Exports: {gpkg_path} | {csv_path}")


if __name__ == "__main__":
    main()
