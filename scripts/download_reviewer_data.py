from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def download_bytes(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def download_json(url: str, timeout: int = 120) -> Any:
    return json.loads(download_bytes(url, timeout=timeout).decode("utf-8"))


def post_json(url: str, payload: dict[str, Any], timeout: int = 180) -> Any:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


@dataclass
class SnapshotConfig:
    city_tag: str = "nyc"
    latitude: float = 40.7128
    longitude: float = -74.0060
    sensor_radius_km: int = 15
    bbox: tuple[float, float, float, float] = (-74.30, 40.40, -73.60, 40.95)
    start_date: str = "2025-01-01"
    end_date: str = "2025-03-01"
    max_sentinel_items: int = 120
    cloud_cover_lt: float = 30.0
    aqs_parameter_code: str = "88101"  # PM2.5 FRM/FEM mass
    aqs_years: tuple[int, ...] = (2024, 2025)


def fetch_sensor_community(base_dir: Path, cfg: SnapshotConfig) -> dict[str, Any]:
    out_dir = base_dir / "sensor_community"
    ensure_dir(out_dir)
    url = (
        "https://api.sensor.community/v1/filter/area="
        f"{cfg.latitude},{cfg.longitude},{cfg.sensor_radius_km}"
    )
    data = download_json(url)
    out_path = out_dir / f"{cfg.city_tag}_radius{cfg.sensor_radius_km}km.json"
    write_json(out_path, data)
    return {
        "url": url,
        "file": str(out_path),
        "records": len(data) if isinstance(data, list) else None,
        "downloaded_at_utc": utc_now(),
    }


def fetch_sentinel_metadata(base_dir: Path, cfg: SnapshotConfig) -> dict[str, Any]:
    out_dir = base_dir / "sentinel2"
    ensure_dir(out_dir)

    payload = {
        "collections": ["sentinel-2-l2a"],
        "bbox": list(cfg.bbox),
        "datetime": f"{cfg.start_date}/{cfg.end_date}",
        "limit": 100,
        "query": {"eo:cloud_cover": {"lt": cfg.cloud_cover_lt}},
    }
    search_url = "https://planetarycomputer.microsoft.com/api/stac/v1/search"

    features: list[dict[str, Any]] = []
    links: list[dict[str, Any]] = []
    current_payload = payload.copy()
    while len(features) < cfg.max_sentinel_items:
        page = post_json(search_url, current_payload)
        page_features = page.get("features", [])
        for feat in page_features:
            if len(features) >= cfg.max_sentinel_items:
                break
            features.append(feat)
        links = page.get("links", [])

        next_link = next((lnk for lnk in links if lnk.get("rel") == "next"), None)
        if not next_link:
            break
        current_payload = next_link.get("body", {})
        if not current_payload:
            break

    feature_collection = {
        "type": "FeatureCollection",
        "features": features,
        "numberReturned": len(features),
        "links": links,
    }
    payload_path = out_dir / "search_payload.json"
    result_path = out_dir / f"{cfg.city_tag}_{cfg.start_date}_{cfg.end_date}_items.json"
    write_json(payload_path, payload)
    write_json(result_path, feature_collection)

    first_item = features[0]["id"] if features else None
    return {
        "url": search_url,
        "payload_file": str(payload_path),
        "file": str(result_path),
        "items": len(features),
        "first_item_id": first_item,
        "downloaded_at_utc": utc_now(),
    }


def fetch_aqs(base_dir: Path, cfg: SnapshotConfig) -> dict[str, Any]:
    out_dir = base_dir / "aqs"
    ensure_dir(out_dir)
    report: dict[str, Any] = {"parameter_code": cfg.aqs_parameter_code, "years": []}

    for year in cfg.aqs_years:
        name = f"daily_{cfg.aqs_parameter_code}_{year}"
        zip_url = f"https://aqs.epa.gov/aqsweb/airdata/{name}.zip"
        zip_path = out_dir / f"{name}.zip"
        extracted_dir = out_dir / name
        ensure_dir(extracted_dir)

        with urllib.request.urlopen(zip_url, timeout=300) as resp, zip_path.open("wb") as f:
            shutil.copyfileobj(resp, f)

        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extracted_dir)
            file_names = zf.namelist()

        csv_files = [p for p in extracted_dir.glob("*.csv")]
        row_count = None
        first_csv = None
        if csv_files:
            first_csv = csv_files[0]
            with first_csv.open("r", encoding="utf-8", errors="ignore", newline="") as f:
                row_count = sum(1 for _ in csv.reader(f)) - 1
                if row_count < 0:
                    row_count = 0

        report["years"].append(
            {
                "year": year,
                "zip_url": zip_url,
                "zip_file": str(zip_path),
                "extracted_dir": str(extracted_dir),
                "extracted_files": file_names,
                "rows_first_csv": row_count,
                "first_csv_file": str(first_csv) if first_csv else None,
                "downloaded_at_utc": utc_now(),
            }
        )
    return report


def fetch_openmeteo_era5_backed(base_dir: Path, cfg: SnapshotConfig) -> dict[str, Any]:
    out_dir = base_dir / "era5"
    ensure_dir(out_dir)
    params = {
        "latitude": cfg.latitude,
        "longitude": cfg.longitude,
        "start_date": cfg.start_date,
        "end_date": cfg.end_date,
        "hourly": "temperature_2m,relative_humidity_2m,surface_pressure,wind_speed_10m",
    }
    qs = urllib.parse.urlencode(params)
    url = f"https://archive-api.open-meteo.com/v1/archive?{qs}"
    data = download_json(url)
    out_path = out_dir / f"{cfg.city_tag}_{cfg.start_date}_{cfg.end_date}_openmeteo_archive.json"
    write_json(out_path, data)
    hourly_points = len(data.get("hourly", {}).get("time", []))
    return {
        "url": url,
        "file": str(out_path),
        "hourly_points": hourly_points,
        "note": "ERA5-backed meteorology via Open-Meteo archive API.",
        "downloaded_at_utc": utc_now(),
    }


def build_manifest(base_dir: Path, cfg: SnapshotConfig, results: dict[str, Any]) -> Path:
    manifest = {
        "snapshot_generated_at_utc": utc_now(),
        "city_tag": cfg.city_tag,
        "time_window": {"start_date": cfg.start_date, "end_date": cfg.end_date},
        "spatial_scope": {
            "center_lat": cfg.latitude,
            "center_lon": cfg.longitude,
            "sensor_radius_km": cfg.sensor_radius_km,
            "bbox": list(cfg.bbox),
        },
        "sources": results,
        "cds_era5_status": {
            "cdsapirc_present": Path.home().joinpath(".cdsapirc").exists(),
            "note": "Direct CDS ERA5 download requires CDS credentials and accepted dataset terms.",
        },
    }
    out_path = base_dir / "manifest.json"
    write_json(out_path, manifest)
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download reviewer-grade data snapshot.")
    parser.add_argument("--city-tag", default="nyc")
    parser.add_argument("--lat", type=float, default=40.7128)
    parser.add_argument("--lon", type=float, default=-74.0060)
    parser.add_argument("--radius-km", type=int, default=15)
    parser.add_argument("--bbox", default="-74.30,40.40,-73.60,40.95")
    parser.add_argument("--start-date", default="2025-01-01")
    parser.add_argument("--end-date", default="2025-03-01")
    parser.add_argument("--max-sentinel-items", type=int, default=120)
    parser.add_argument("--cloud-cover-lt", type=float, default=30.0)
    parser.add_argument("--aqs-param", default="88101")
    parser.add_argument("--aqs-years", default="2024,2025")
    parser.add_argument("--out-root", default="data/raw/reviewer_snapshot")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    bbox_vals = tuple(float(x.strip()) for x in args.bbox.split(","))
    years = tuple(int(y.strip()) for y in args.aqs_years.split(",") if y.strip())
    cfg = SnapshotConfig(
        city_tag=args.city_tag,
        latitude=args.lat,
        longitude=args.lon,
        sensor_radius_km=args.radius_km,
        bbox=bbox_vals,  # type: ignore[arg-type]
        start_date=args.start_date,
        end_date=args.end_date,
        max_sentinel_items=args.max_sentinel_items,
        cloud_cover_lt=args.cloud_cover_lt,
        aqs_parameter_code=args.aqs_param,
        aqs_years=years,
    )

    root = Path(args.out_root)
    ensure_dir(root)

    results: dict[str, Any] = {}
    results["sensor_community"] = fetch_sensor_community(root, cfg)
    results["sentinel2_l2a_metadata"] = fetch_sentinel_metadata(root, cfg)
    results["aqs_airdata"] = fetch_aqs(root, cfg)
    results["met_block"] = fetch_openmeteo_era5_backed(root, cfg)

    manifest_path = build_manifest(root, cfg, results)
    print(f"Snapshot complete. Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
