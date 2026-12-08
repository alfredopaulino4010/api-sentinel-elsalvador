from typing import Any, Dict, Optional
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
from pydantic import BaseModel
import pyproj
import rasterio
from rasterio.features import geometry_mask, shapes, sieve
from rasterio.windows import from_bounds
from shapely import make_valid
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.geometry.polygon import orient
from shapely.ops import transform as shapely_transform

router = APIRouter(tags=["NDVI - Vegetación (2.5m)"])


class ProcesarNdviRequest(BaseModel):
    red_url: str
    nir_url: str
    green_url: Optional[str] = None
    blue_url: Optional[str] = None
    geometry: Dict[str, Any]
    umbral: float = 0.3
    satelite: Optional[str] = "sentinel-2"


@router.post("/analizar_vegetacion_ndvi")
@router.post("/analizar_vegetacion_ndvi/")
def procesar_ndvi(req: ProcesarNdviRequest, usuario: dict = Depends(verificar_auth)):
    try:
        despertar_gpu_asincrono()

        red_url = req.red_url
        nir_url = req.nir_url
        satelite_tipo = (req.satelite or "sentinel-2").strip().lower()
        is_landsat = satelite_tipo == "landsat"

        if is_landsat:
            red_url = planetary_computer.sign_url(red_url) if "blob" in red_url and "sig=" not in red_url else red_url
            nir_url = planetary_computer.sign_url(nir_url) if "blob" in nir_url and "sig=" not in nir_url else nir_url

        gdal_env = rasterio.Env(
            aws_unsigned=True,
            GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
            CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF",
            GDAL_HTTP_TIMEOUT="180",
            VSI_CACHE="TRUE"
        )

        with gdal_env:
            with rasterio.open(red_url) as src_red, rasterio.open(nir_url) as src_nir:
                geom_raw = shape(req.geometry)
                geom_poligono = extraer_poligonos_validos(geom_raw)
                if geom_poligono is None or geom_poligono.is_empty:
                    raise HTTPException(status_code=400, detail="Geometría inválida o vacía.")

                transformer_to_utm = pyproj.Transformer.from_crs("EPSG:4326", src_red.crs, always_xy=True).transform
                transformer_to_wgs84 = pyproj.Transformer.from_crs(src_red.crs, "EPSG:4326", always_xy=True).transform

                geom_utm = extraer_poligonos_validos(shapely_transform(transformer_to_utm, geom_poligono))
                if geom_utm is None or geom_utm.is_empty:
                    raise HTTPException(status_code=400, detail="Error de reproyección UTM.")

                minx, miny, maxx, maxy = geom_utm.bounds
                window = from_bounds(minx, miny, maxx, maxy, transform=src_red.transform)
                window_transform = rasterio.windows.transform(window, src_red.transform)

                red = src_red.read(1, window=window, boundless=True, fill_value=0).astype(float)
                nir = src_nir.read(1, window=window, boundless=True, fill_value=0).astype(float)

                green = None
                blue = None
                foto_rgb_base64 = None
                foto_rgb_10m_base64 = None

                if req.green_url and req.blue_url:
                    try:
                        g_url = planetary_computer.sign_url(req.green_url) if "blob" in req.green_url and "sig=" not in req.green_url else req.green_url
                        b_url = planetary_computer.sign_url(req.blue_url) if "blob" in req.blue_url and "sig=" not in req.blue_url else req.blue_url
                        with rasterio.open(g_url) as src_g, rasterio.open(b_url) as src_b:
                            green = src_g.read(1, window=window, boundless=True, fill_value=0).astype(float)
                            blue = src_b.read(1, window=window, boundless=True, fill_value=0).astype(float)
                    except Exception:
                        pass

                # =========================================================================
                # 📸 CAPTURAR LA FOTO ORIGINAL DE 10m (Congelada en RAM con .copy())
                # =========================================================================
                if green is not None and blue is not None:
                    red_copy = red.copy()
                    green_copy = green.copy()
                    blue_copy = blue.copy()
                    foto_rgb_10m_base64 = generar_foto_rgb_base64(red_copy, green_copy, blue_copy, satelite=satelite_tipo, enhanced=False)
                # =========================================================================

                # 🚀 REUTILIZACIÓN EN RAM / SUPER-RESOLUCIÓN A 2.5m
                if not is_landsat and green is not None and blue is not None:
                    cache_id = red_url or f"{minx}_{miny}"
                    red, green, blue, nir, window_transform, foto_rgb_base64 = super_resolver_bandas_esa(
                        red, green, blue, nir, window_transform, cache_id=cache_id
                    )

                out_shape = red.shape

                # Fallback en caso de que no venga procesada por la IA
                if foto_rgb_base64 is None and green is not None and blue is not None:
                    foto_rgb_base64 = generar_foto_rgb_base64(red, green, blue, satelite=satelite_tipo, enhanced=not is_landsat)

                geometrias_mascara = [geom_utm] if isinstance(geom_utm, Polygon) else list(geom_utm.geoms)
                poly_mask = geometry_mask(geometrias_mascara, out_shape=out_shape, transform=window_transform, invert=True)

                has_data = (red > 0) | (nir > 0)
                valid_pixels = has_data & poly_mask
                num_valid_pixels = int(np.sum(valid_pixels))

                pixel_area_m2 = abs(window_transform[0] * window_transform[4])
                area_mascara_ha = geom_utm.area / 10000.0
                area_evaluada_ha = (num_valid_pixels * pixel_area_m2) / 10000.0

                if is_landsat:
                    red_refl = np.clip(red * 0.0000275 - 0.2, 0.0, 1.0)
                    nir_refl = np.clip(nir * 0.0000275 - 0.2, 0.0, 1.0)
                else:
                    red_refl = red / 10000.0
                    nir_refl = nir / 10000.0

                np.seterr(divide="ignore", invalid="ignore")
                denominator = nir_refl + red_refl
                ndvi = np.zeros_like(denominator)
                valid_calc = valid_pixels & (denominator != 0) & ~np.isnan(denominator)
                ndvi[valid_calc] = (nir_refl[valid_calc] - red_refl[valid_calc]) / denominator[valid_calc]

                classified = np.zeros_like(ndvi, dtype=np.uint8)
                classified[valid_calc & (ndvi >= req.umbral) & (ndvi < 0.5)] = 1
                classified[valid_calc & (ndvi >= max(req.umbral, 0.5)) & (ndvi < 0.7)] = 2
                classified[valid_calc & (ndvi >= max(req.umbral, 0.7))] = 3

                raster_bounds = obtener_raster_bounds_wgs84(window, src_red.transform, transformer_to_wgs84)

                if classified.sum() == 0:
                    return {
                        "area_mascara_ha": round(area_mascara_ha, 2),
                        "area_evaluada_ha": round(area_evaluada_ha, 2),
                        "area_vegetacion_ha": 0.0,
                        "porcentaje_cobertura_vegetal": 0.0,
                        "resolucion_analisis": "2.5 metros (ESA OpenSR)" if not is_landsat else "30 metros",
                        "formula": "NDVI = (NIR - RED) / (NIR + RED) [2.5m Super-Resolved]",
                        "geojson": None,
                        "raster_png_base64": None,
                        "raster_bounds": raster_bounds,
                        "foto_rgb_base64": foto_rgb_base64,
                        "foto_rgb_10m_base64": foto_rgb_10m_base64,
                    }

                # ⚡ Filtrar ruido adaptativo: size=30 para 2.5m (elimina speckles sin perder vegetación)
                cleaned_mask = sieve(classified, size=30 if not is_landsat else 10, connectivity=8)
                paleta_ndvi = {1: (250, 204, 21, 190), 2: (74, 222, 128, 200), 3: (21, 128, 61, 220)}
                raster_png_base64 = generar_raster_png_base64(cleaned_mask, paleta_ndvi)

                geometries = []
                total_vegetacion_ha = 0.0

                for geom, val in shapes(cleaned_mask, mask=(cleaned_mask > 0), connectivity=8, transform=window_transform):
                    val_int = int(val)
                    s = shape(geom).simplify(2.0, preserve_topology=True)
                    s = extraer_poligonos_validos(s)
                    if s is None or s.is_empty:
                        continue

                    # ⚡ DESCARTAR RUIDO (< 400 m²) ANTES DE LA INTERSECCIÓN GEOMÉTRICA PESADA
                    if (s.area / 10000.0) < 0.04:
                        continue

                    try:
                        s = s.intersection(geom_utm)
                    except Exception:
                        s = make_valid(s).intersection(geom_utm)
                    s = extraer_poligonos_validos(s)
                    if s is None or s.is_empty:
                        continue

                    partes = dividir_geometria_en_cuadricula(s, cell_size=500.0) if s.area / 10000.0 > 5.0 else ([s] if isinstance(s, Polygon) else list(s.geoms))
                    for p in partes:
                        if not isinstance(p, Polygon) or p.is_empty:
                            continue
                        area_ha = p.area / 10000.0
                        if area_ha < 0.04:
                            continue

                        p_orientado = orient(p, sign=1.0)
                        total_vegetacion_ha += area_ha
                        p_wgs84 = shapely_transform(transformer_to_wgs84, p_orientado)

                        geometries.append({
                            "type": "Feature",
                            "properties": {
                                "area_ha": round(area_ha, 2),
                                "clase_ndvi": val_int,
                                "resolucion": "2.5m (ESA OpenSR)" if not is_landsat else "30m",
                                "vigor": "Alto" if val_int == 3 else ("Medio" if val_int == 2 else "Bajo"),
                            },
                            "geometry": mapping(p_wgs84),
                        })

                porcentaje_cobertura = (total_vegetacion_ha / area_evaluada_ha) * 100 if area_evaluada_ha > 0 else 0

                return {
                    "area_mascara_ha": round(area_mascara_ha, 2),
                    "area_evaluada_ha": round(area_evaluada_ha, 2),
                    "area_vegetacion_ha": round(total_vegetacion_ha, 2),
                    "porcentaje_cobertura_vegetal": round(porcentaje_cobertura, 2),
                    "resolucion_analisis": "2.5 metros (ESA OpenSR)" if not is_landsat else "30 metros",
                    "umbral": req.umbral,
                    "formula": "NDVI = (NIR - RED) / (NIR + RED) [2.5m Super-Resolved]",
                    "geojson": {"type": "FeatureCollection", "features": geometries} if geometries else None,
                    "raster_png_base64": raster_png_base64,
                    "raster_bounds": raster_bounds,
                    "foto_rgb_base64": foto_rgb_base64,
                    "foto_rgb_10m_base64": foto_rgb_10m_base64,
                }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))