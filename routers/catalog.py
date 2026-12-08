from fastapi import APIRouter, Depends, HTTPException, Query
import planetary_computer
from pystac_client import Client

from core.auth import verificar_auth

router = APIRouter(tags=["Catálogo STAC"])

STAC_SENTINEL_URL = "https://earth-search.aws.element84.com/v1"
STAC_LANDSAT_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"


@router.get("/search")
@router.get("/search/")
def search_images(
    min_lon: float = Query(..., description="Longitud mínima (Bounding Box)"),
    min_lat: float = Query(..., description="Latitud mínima (Bounding Box)"),
    max_lon: float = Query(..., description="Longitud máxima (Bounding Box)"),
    max_lat: float = Query(..., description="Latitud máxima (Bounding Box)"),
    start_date: str = Query(..., description="Fecha de inicio (YYYY-MM-DD)"),
    end_date: str = Query(..., description="Fecha de fin (YYYY-MM-DD)"),
    max_cloud_cover: float = Query(
        20.0, description="Tolerancia máxima de nubosidad (%)"
    ),
    satelite: str = Query(
        "sentinel-2",
        description="Misión a consultar: 'sentinel-2' o 'landsat'",
    ),
    usuario: dict = Depends(verificar_auth),
):
  try:
    bbox = [min_lon, min_lat, max_lon, max_lat]
    date_range = f"{start_date}/{end_date}"
    sat_tipo = satelite.strip().lower()

    # =========================================================================
    # 1. BÚSQUEDA LANDSAT 8 Y 9 (PLANETARY COMPUTER STAC)
    # =========================================================================
    if sat_tipo == "landsat":
      client = Client.open(
          STAC_LANDSAT_URL, modifier=planetary_computer.sign_inplace
      )
      search = client.search(
          collections=["landsat-c2-l2"],
          bbox=bbox,
          datetime=date_range,
          query={
              "eo:cloud_cover": {"lt": max_cloud_cover},
              "platform": {"in": ["landsat-8", "landsat-9"]},
          },
          max_items=30,
          limit=30,
      )

      items = search.item_collection()
      results = []

      for item in items:
        assets = item.assets
        results.append({
            "id": item.id,
            "satelite": "Landsat-8/9",
            "date": item.properties.get("datetime"),
            "cloud_cover": round(item.properties.get("eo:cloud_cover", 100), 2),
            "thumbnail_url": (
                assets["rendered_preview"].href
                if "rendered_preview" in assets
                else (assets["thumbnail"].href if "thumbnail" in assets else None)
            ),
            "bands": {
                "red": assets["red"].href if "red" in assets else None,
                "green": assets["green"].href if "green" in assets else None,
                "blue": assets["blue"].href if "blue" in assets else None,
                "nir": assets["nir08"].href if "nir08" in assets else None,
                "swir1": (
                    assets["swir16"].href if "swir16" in assets else None
                ),  # B06 para FAI
                "thermal": (
                    assets["lwir11"].href
                    if "lwir11" in assets
                    else (assets["lwir"].href if "lwir" in assets else None)
                ),  # B10 térmica
            },
        })

      return {"count": len(results), "satelite": "Landsat-8/9", "results": results}

    # =========================================================================
    # 2. BÚSQUEDA SENTINEL-2 L2A (AWS ELEMENT84 STAC)
    # =========================================================================
    else:
      client = Client.open(STAC_SENTINEL_URL)
      search = client.search(
          collections=["sentinel-2-l2a"],
          bbox=bbox,
          datetime=date_range,
          query={"eo:cloud_cover": {"lt": max_cloud_cover}},
          max_items=30,
          limit=30,
      )

      items = search.item_collection()
      results = []

      for item in items:
        assets = item.assets
        results.append({
            "id": item.id,
            "satelite": "Sentinel-2",
            "date": item.properties.get("datetime"),
            "cloud_cover": round(item.properties.get("eo:cloud_cover", 100), 2),
            "thumbnail_url": (
                assets["thumbnail"].href if "thumbnail" in assets else None
            ),
            "bands": {
                "red": assets["red"].href if "red" in assets else None,
                "green": assets["green"].href if "green" in assets else None,
                "blue": assets["blue"].href if "blue" in assets else None,
                "nir": assets["nir"].href if "nir" in assets else None,
                "rededge1": (
                    assets["rededge1"].href if "rededge1" in assets else None
                ),  # B05 para NDCI
                "scl": (
                    assets["scl"].href if "scl" in assets else None
                ),  # Máscara de escena
            },
        })

      return {"count": len(results), "satelite": "Sentinel-2", "results": results}

  except Exception as e:
    raise HTTPException(status_code=500, detail=str(e))