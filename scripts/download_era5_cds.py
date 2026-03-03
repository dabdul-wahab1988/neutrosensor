from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download ERA5 single-level data from CDS.")
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--month", type=int, default=1)
    parser.add_argument("--out", default="data/raw/reviewer_snapshot/era5/era5_cds_2025_01.nc")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        import cdsapi  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "cdsapi is not installed. Run: pip install 'cdsapi>=0.7.7'"
        ) from exc

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    year = f"{args.year:04d}"
    month = f"{args.month:02d}"
    days = [f"{d:02d}" for d in range(1, 32)]
    hours = [f"{h:02d}:00" for h in range(24)]

    request = {
        "product_type": ["reanalysis"],
        "variable": [
            "2m_temperature",
            "2m_dewpoint_temperature",
            "surface_pressure",
            "10m_u_component_of_wind",
            "10m_v_component_of_wind",
            "total_precipitation",
            "boundary_layer_height",
        ],
        "year": [year],
        "month": [month],
        "day": days,
        "time": hours,
        # North, West, South, East (NYC window)
        "area": [40.95, -74.30, 40.40, -73.60],
        "data_format": "netcdf",
        "download_format": "unarchived",
    }

    client = cdsapi.Client()
    client.retrieve(
        "reanalysis-era5-single-levels",
        request,
        str(out_path),
    )
    print(f"Downloaded ERA5 CDS file: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
