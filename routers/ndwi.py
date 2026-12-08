from typing import Any, Dict, Optional
import traceback
import gc

from core.auth import verificar_auth
from core.geometry import (
    despertar_gpu_asincrono,
    dividir_geometria_en_cuadricula,
    extraer_poligonos_validos,
    generar_foto_rgb_base64,
    generar_raster_png_base64,
    obtener_raster_bounds_wgs84,
    super_resolver_bandas_esa,
)
from fastapi import APIRouter, Depends, HTTPException
import numpy as np
import planetary_computer
from pystac_client import Client
from pydantic import BaseModel
import pyproj
import rasterio
from rasterio.transform import Affine
from rasterio.features import geometry_mask, shapes, sieve, rasterize
from rasterio.windows import from_bounds
from shapely import make_valid
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.geometry.polygon import orient
from shapely.ops import transform as shapely_transform, unary_union

router = APIRouter(tags=["NDWI - Extensión de Agua y Altitud DEM (2.5m)"])


class ProcesarNdwiRequest(BaseModel):
    satelite: Optional[str] = "sentinel-2"
    green_url: str
    nir_url: str
    red_url: Optional[str] = None
    blue_url: Optional[str] = None
    geometry: Dict[str, Any]
    umbral: float = 0.0


def estimar_cota_con_dem(agua_mask, window_transform, crs_origen):
    try:
        geometrias_agua = []
        for geom, val in shapes(agua_mask.astype(np.uint8), mask=agua_mask, connectivity=8, transform=window_transform):
            s = shape(geom)
            if (s.area / 10000.0) >= 1.0:
                s_val = make_valid(s.simplify(10.0, preserve_topology=True))
                if not s_val.is_empty:
                    geometrias_agua.append(s_val)

        if not geometrias_agua:
            return None

        union_geom = unary_union(geometrias_agua)
        orilla_utm = union_geom.boundary
        
        transformer_to_wgs84 = pyproj.Transformer.from_crs(crs_origen, "EPSG:4326", always_xy=True).transform
        orilla_wgs84 = shapely_transform(transformer_to_wgs84, orilla_utm)

        minx, miny, maxx, maxy = orilla_wgs84.bounds
        catalog = Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=planetary_computer.sign_inplace)
        search = catalog.search(collections=["cop-dem-glo-30"], bbox=[minx, miny, maxx, maxy])
        items = list(search.items())
        if not items:
            return None

        with rasterio.open(items[0].assets["data"].href) as src_dem:
            window = from_bounds(minx, miny, maxx, maxy, transform=src_dem.transform)
            dem_data = src_dem.read(1, window=window, boundless=True, fill_value=-9999)
            dem_transform = rasterio.windows.transform(window, src_dem.transform)

            orilla_mask_dem = rasterize([orilla_wgs84], out_shape=dem_data.shape, transform=dem_transform, fill=0, default_value=1, all_touched=True)
            elevaciones = dem_data[(orilla_mask_dem == 1) & (dem_data > -500)]
            if len(elevaciones) == 0:
                return None
            return float(np.median(elevaciones))
    except Exception as e:
        print(f"⚠️ Error en cálculo DEM: {e}", flush=True)
        return None


@router.post("/analizar_agua_ndwi")
@router.post("/analizar_agua_ndwi/")
def procesar_ndwi(req: ProcesarNdwiRequest, usuario: dict = Depends(verificar_auth)):
    try:
        despertar_gpu_asincrono()

        satelite_tipo = (req.satelite or "sentinel-2").strip().lower()
        is_landsat = satelite_tipo == "landsat"

        g_url = req.green_url
        n_url = req.nir_url
        if is_landsat:
            g_url = planetary_computer.sign_url(g_url) if "blob" in g_url and "sig=" not in g_url else g_url
            n_url = planetary_computer.sign_url(n_url) if "blob" in n_url and "sig=" not in n_url else n_url

        gdal_env = rasterio.Env(
            aws_unsigned=True,
            GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
            CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF",
            GDAL_HTTP_TIMEOUT="60",
            VSI_CACHE="TRUE"
        )

        with gdal_env:
            with rasterio.open(g_url) as src_green:
                geom_raw = shape(req.geometry)
                geom_poligono = extraer_poligonos_validos(geom_raw)
                if geom_poligono is None or geom_poligono.is_empty:
                    raise HTTPException(status_code=400, detail="Geometría inválida o vacía.")

                transformer_to_utm = pyproj.Transformer.from_crs("EPSG:4326", src_green.crs, always_xy=True).transform
                transformer_to_wgs84 = pyproj.Transformer.from_crs(src_green.crs, "EPSG:4326", always_xy=True).transform
                geom_utm = extraer_poligonos_validos(shapely_transform(transformer_to_utm, geom_poligono))
                if geom_utm is None or geom_utm.is_empty:
                    raise HTTPException(status_code=400, detail="Error de reproyección UTM.")

                minx, miny, maxx, maxy = geom_utm.bounds
                window = from_bounds(minx, miny, maxx, maxy, transform=src_green.transform)
                window_transform = rasterio.windows.transform(window, src_green.transform)

                green = src_green.read(1, window=window, boundless=True, fill_value=0).astype(float)
                with rasterio.open(n_url) as src_nir:
                    nir = src_nir.read(1, window=window, boundless=True, fill_value=0).astype(float)

                red = None
                blue = None
                foto_rgb_base64 = None
                foto_rgb_10m_base64 = None

                if req.red_url and req.blue_url:
                    try:
                        r_url = planetary_computer.sign_url(req.red_url) if "blob" in req.red_url and "sig=" not in req.red_url else req.red_url
                        b_url = planetary_computer.sign_url(req.blue_url) if "blob" in req.blue_url and "sig=" not in req.blue_url else req.blue_url
                        with rasterio.open(r_url) as src_r, rasterio.open(b_url) as src_b:
                            red = src_r.read(1, window=window, boundless=True, fill_value=0).astype(float)
                            blue = src_b.read(1, window=window, boundless=True, fill_value=0).astype(float)
                    except Exception as e:
                        print(f"⚠️ Error leyendo bandas en NDWI: {e}", flush=True)

                if red is not None and blue is not None:
                    foto_rgb_10m_base64 = generar_foto_rgb_base64(red.copy(), green.copy(), blue.copy(), satelite=satelite_tipo, enhanced=False)

                if not is_landsat and red is not None and blue is not None:
                    cache_id = req.red_url or f"{minx}_{miny}"
                    red, green, blue, nir, window_transform, foto_rgb_base64 = super_resolver_bandas_esa(
                        red, green, blue, nir, window_transform, cache_id=cache_id
                    )

                out_shape = green.shape

                if foto_rgb_base64 is None and red is not None and blue is not None:
                    foto_rgb_base64 = generar_foto_rgb_base64(red, green, blue, satelite=satelite_tipo, enhanced=not is_landsat)

                geometrias_mascara = [geom_utm] if isinstance(geom_utm, Polygon) else list(geom_utm.geoms)
                poly_mask = geometry_mask(geometrias_mascara, out_shape=out_shape, transform=window_transform, invert=True)

                if is_landsat:
                    g_refl = np.clip(green * 0.0000275 - 0.2, 0.0, 1.0)
                    n_refl = np.clip(nir * 0.0000275 - 0.2, 0.0, 1.0)
                else:
                    g_refl = green / 10000.0
                    n_refl = nir / 10000.0

                np.seterr(divide="ignore", invalid="ignore")
                den = g_refl + n_refl
                ndwi = np.zeros_like(den, dtype=np.float32)
                valid_calc = (den != 0) & poly_mask
                ndwi[valid_calc] = (g_refl[valid_calc] - n_refl[valid_calc]) / den[valid_calc]

                agua_mask = valid_calc & (ndwi >= req.umbral)
                classified = np.zeros_like(ndwi, dtype=np.uint8)
                classified[agua_mask] = 1

                del den, ndwi, g_refl, n_refl, valid_calc
                gc.collect()

                cleaned_mask = sieve(classified, size=30 if not is_landsat else 10, connectivity=8)

                step_dem = 4 if not is_landsat else 1
                agua_dem_sample = (cleaned_mask[::step_dem, ::step_dem] == 1)
                trans_dem_sample = window_transform * Affine.scale(float(step_dem), float(step_dem))
                cota_real = estimar_cota_con_dem(agua_dem_sample, trans_dem_sample, src_green.crs)
                origen_cota = "Copernicus DEM 30m (Orilla 2.5m ESA)" if cota_real else "N/A"
                del agua_dem_sample

                area_mascara_ha = geom_utm.area / 10000.0
                num_valid = int(np.sum(cleaned_mask == 1))
                pixel_area_m2 = abs(window_transform[0] * window_transform[4])
                area_agua_ha = (num_valid * pixel_area_m2) / 10000.0

                raster_bounds = obtener_raster_bounds_wgs84(window, src_green.transform, transformer_to_wgs84)

                if num_valid == 0:
                    return {
                        "cota_referencia_msnm": None,
                        "origen_cota": "N/A",
                        "area_mascara_ha": round(area_mascara_ha, 2),
                        "area_evaluada_ha": round(area_mascara_ha, 2),
                        "area_detectada_ha": 0.0,
                        "porcentaje_cobertura_vegetal": 0.0,
                        "resolucion_analisis": "2.5 metros (ESA OpenSR)" if not is_landsat else "30 metros",
                        "geojson": None,
                        "raster_png_base64": None,
                        "raster_bounds": raster_bounds,
                        "foto_rgb_base64": foto_rgb_base64,
                        "foto_rgb_10m_base64": foto_rgb_10m_base64,
                    }

                raster_png_base64 = generar_raster_png_base64(cleaned_mask, {1: (59, 130, 246, 200)})

                geometries = []
                for geom, val in shapes(cleaned_mask, mask=(cleaned_mask > 0), connectivity=8, transform=window_transform):
                    # ⚡ simplify a 3.0m para reducir el peso del GeoJSON de agua un 60%
                    s = shape(geom).simplify(3.0, preserve_topology=True)
                    s = extraer_poligonos_validos(s)
                    if not s or s.is_empty:
                        continue

                    if (s.area / 10000.0) < 0.04:
                        continue

                    try:
                        s = s.intersection(geom_utm)
                    except Exception:
                        s = make_valid(s).intersection(geom_utm)
                    s = extraer_poligonos_validos(s)
                    if not s or s.is_empty:
                        continue

                    partes = dividir_geometria_en_cuadricula(s, 500.0) if s.area / 10000.0 > 5.0 else ([s] if isinstance(s, Polygon) else list(s.geoms))
                    for p in partes:
                        if not isinstance(p, Polygon) or p.is_empty:
                            continue
                        if (p.area / 10000.0) < 0.04:
                            continue
                        p_wgs84 = shapely_transform(transformer_to_wgs84, orient(p, sign=1.0))
                        geometries.append({
                            "type": "Feature",
                            "properties": {
                                "area_ha": round(p.area / 10000.0, 2),
                                "clase": "Agua",
                                "resolucion": "2.5m (ESA OpenSR)" if not is_landsat else "30m",
                            },
                            "geometry": mapping(p_wgs84),
                        })

                return {
                    "cota_referencia_msnm": round(cota_real, 2) if cota_real else None,
                    "origen_cota": origen_cota,
                    "area_mascara_ha": round(area_mascara_ha, 2),
                    "area_evaluada_ha": round(area_mascara_ha, 2),
                    "area_detectada_ha": round(area_agua_ha, 2),
                    "porcentaje_cobertura_vegetal": round((area_agua_ha / area_mascara_ha) * 100, 2),
                    "resolucion_analisis": "2.5 metros (ESA OpenSR)" if not is_landsat else "30 metros",
                    "formula": "NDWI = (Green - NIR) / (Green + NIR) [2.5m Super-Resolved]",
                    "geojson": {"type": "FeatureCollection", "features": geometries},
                    "raster_png_base64": raster_png_base64,
                    "raster_bounds": raster_bounds,
                    "foto_rgb_base64": foto_rgb_base64,
                    "foto_rgb_10m_base64": foto_rgb_10m_base64,
                }
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))