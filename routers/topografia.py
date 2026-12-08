import math
from typing import List

from core.auth import verificar_auth
from core.geometry import extraer_poligonos_validos
from fastapi import APIRouter, Depends, HTTPException
import numpy as np
import planetary_computer
from pystac_client import Client
from pydantic import BaseModel
import rasterio
from rasterio.features import rasterize
from rasterio.windows import from_bounds
from shapely.geometry import Polygon

router = APIRouter(
    prefix="/topografia",
    tags=["Topografia Agricola - Altitud y Pendiente Real (Copernicus DEM 30m)"],
)

STAC_PLANETARY_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"


def item_at(seq, idx: int):
    return seq.__getitem__(idx)


class AreaTopografiaItem(BaseModel):
    id: str
    rings: List[List[List[float]]]


class PerfilTopograficoRequest(BaseModel):
    areas: List[AreaTopografiaItem]


@router.post("/perfil-areas")
@router.post("/perfil-areas/")
def obtener_perfil_topografico_areas(
    req: PerfilTopograficoRequest,
    usuario: dict = Depends(verificar_auth),
):
    if not req.areas:
        raise HTTPException(status_code=400, detail="No se recibieron areas para evaluar topografia.")

    try:
        all_lons = []
        all_lats = []
        poligonos_validos = {}

        for item in req.areas:
            if not item.rings:
                continue
            coords = item_at(item.rings, 0)
            if len(coords) < 3:
                continue

            for pt in coords:
                lon_val = float(item_at(pt, 0))
                lat_val = float(item_at(pt, 1))
                all_lons.append(lon_val)
                all_lats.append(lat_val)

            poly_raw = Polygon(coords)
            poly_ok = extraer_poligonos_validos(poly_raw)
            if poly_ok is not None and not poly_ok.is_empty:
                poligonos_validos[item.id] = poly_ok

        if not all_lons or not all_lats:
            raise HTTPException(status_code=400, detail="Coordenadas invalidas en las areas enviadas.")

        pad = 0.004
        minx = min(all_lons) - pad
        miny = min(all_lats) - pad
        maxx = max(all_lons) + pad
        maxy = max(all_lats) + pad

        catalog = Client.open(STAC_PLANETARY_URL, modifier=planetary_computer.sign_inplace)
        search = catalog.search(
            collections=list(("cop-dem-glo-30",)),
            bbox=list((minx, miny, maxx, maxy)),
        )
        items = list(search.items())
        if not items:
            return {
                "success": False,
                "fuente": "Copernicus DEM GLO-30 (Sin cobertura en bbox)",
                "perfiles": {},
            }

        gdal_env = rasterio.Env(
            GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
            CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF",
            GDAL_HTTP_TIMEOUT="30",
            VSI_CACHE="TRUE",
        )

        perfiles_out = {}

        with gdal_env:
            first_dem_item = item_at(items, 0)
            dem_href = first_dem_item.assets["data"].href
            with rasterio.open(dem_href) as src_dem:
                win = from_bounds(minx, miny, maxx, maxy, transform=src_dem.transform)
                dem_raw = src_dem.read(1, window=win, boundless=True, fill_value=-9999.0).astype(np.float32)
                dem_transform = rasterio.windows.transform(win, src_dem.transform)

                valid_dem = dem_raw > -500.0
                if not np.any(valid_dem):
                    return {
                        "success": False,
                        "fuente": "Copernicus DEM GLO-30 (Sin pixeles validos)",
                        "perfiles": {},
                    }

                mediana_global = float(np.median(dem_raw[valid_dem]))
                dem_clean = np.where(valid_dem, dem_raw, mediana_global)

                lat_media = (miny + maxy) / 2.0
                res_lon_deg = abs(float(dem_transform.a))
                res_lat_deg = abs(float(dem_transform.e))
                dx_m = max(1.0, res_lon_deg * 111320.0 * math.cos(math.radians(lat_media)))
                dy_m = max(1.0, res_lat_deg * 110540.0)

                H_d, W_d = dem_clean.shape
                if H_d >= 3 and W_d >= 3:
                    dz_dy, dz_dx = np.gradient(dem_clean, dy_m, dx_m)
                    slope_pct_arr = np.sqrt((dz_dx ** 2) + (dz_dy ** 2)) * 100.0
                else:
                    slope_pct_arr = np.zeros_like(dem_clean, dtype=np.float32)

                for area_it in req.areas:
                    aid = area_it.id
                    poly = poligonos_validos.get(aid)
                    if poly is None:
                        continue

                    mask_area = rasterize(
                        list(((poly, 1),)),
                        out_shape=(H_d, W_d),
                        transform=dem_transform,
                        fill=0,
                        default_value=1,
                        all_touched=True,
                    ) == 1

                    mask_efectiva = mask_area & valid_dem

                    if np.sum(mask_efectiva) >= 1:
                        vals_elev = dem_clean[mask_efectiva]
                        vals_slope = slope_pct_arr[mask_efectiva]
                        elev_media = round(float(np.mean(vals_elev)), 1)
                        elev_min = round(float(np.min(vals_elev)), 1)
                        elev_max = round(float(np.max(vals_elev)), 1)
                        pend_media = round(float(np.mean(vals_slope)), 1)
                    else:
                        cx, cy = poly.centroid.x, poly.centroid.y
                        col_c = int(np.clip((cx - dem_transform.c) / dem_transform.a, 0, W_d - 1))
                        row_c = int(np.clip((cy - dem_transform.f) / dem_transform.e, 0, H_d - 1))
                        elev_media = round(float(dem_clean[row_c, col_c]), 1)
                        elev_min = elev_media
                        elev_max = elev_media
                        pend_media = round(float(slope_pct_arr[row_c, col_c]), 1)

                    if pend_media <= 12.0:
                        clase_relieve = "Plano a suavemente ondulado (Mecanizable)"
                    elif pend_media <= 25.0:
                        clase_relieve = "Ladera moderada"
                    else:
                        clase_relieve = "Ladera pronunciada / Escarpada (Vocacion agroforestal o forestal)"

                    perfiles_out[aid] = {
                        "elevacion_msnm": elev_media,
                        "elevacion_min_msnm": elev_min,
                        "elevacion_max_msnm": elev_max,
                        "pendiente_pct": pend_media,
                        "clase_relieve": clase_relieve,
                    }

        return {
            "success": True,
            "fuente": "Copernicus DEM GLO-30 (30m Real)",
            "perfiles": perfiles_out,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail="Error en calculo topografico DEM: " + str(e))