from typing import Any, Dict, Optional
from core.auth import verificar_auth
from core.geometry import (
    despertar_gpu_asincrono,
    dividir_geometria_en_cuadricula,
    extraer_poligonos_validos,
    generar_foto_rgb_base64,
    generar_raster_png_base64,
    obtener_raster_bounds_wgs84,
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

router = APIRouter(tags=["WST - Temperatura del Agua (Landsat 8/9)"])


class ProcesarTemperaturaRequest(BaseModel):
    thermal_url: str
    red_url: Optional[str] = None
    green_url: Optional[str] = None
    blue_url: Optional[str] = None
    geometry: Dict[str, Any]
    umbral_alerta: float = 27.0


@router.post("/analizar_temperatura_agua")
@router.post("/analizar_temperatura_agua/")
def procesar_temperatura_agua(req: ProcesarTemperaturaRequest, usuario: dict = Depends(verificar_auth)):
    try:
        despertar_gpu_asincrono()

        thermal_url = req.thermal_url
        if "blob.core.windows.net" in thermal_url and "sig=" not in thermal_url:
            thermal_url = planetary_computer.sign_url(thermal_url)

        gdal_env = rasterio.Env(
            aws_unsigned=True,
            GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
            CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF",
            GDAL_HTTP_TIMEOUT="180",
            VSI_CACHE="TRUE"
        )

        with gdal_env:
            with rasterio.open(thermal_url) as src_thermal:
                geom_raw = shape(req.geometry)
                geom_poligono = extraer_poligonos_validos(geom_raw)
                if geom_poligono is None or geom_poligono.is_empty:
                    raise HTTPException(status_code=400, detail="Geometría inválida o vacía.")

                transformer_to_utm = pyproj.Transformer.from_crs("EPSG:4326", src_thermal.crs, always_xy=True).transform
                transformer_to_wgs84 = pyproj.Transformer.from_crs(src_thermal.crs, "EPSG:4326", always_xy=True).transform

                geom_utm = extraer_poligonos_validos(shapely_transform(transformer_to_utm, geom_poligono))
                if geom_utm is None or geom_utm.is_empty:
                    raise HTTPException(status_code=400, detail="Error de reproyección UTM.")

                minx, miny, maxx, maxy = geom_utm.bounds
                window = from_bounds(minx, miny, maxx, maxy, transform=src_thermal.transform)
                window_transform = rasterio.windows.transform(window, src_thermal.transform)

                thermal_raw = src_thermal.read(1, window=window, boundless=True, fill_value=0).astype(float)

                foto_rgb_base64 = None
                if req.red_url and req.green_url and req.blue_url:
                    try:
                        r_url = planetary_computer.sign_url(req.red_url) if "blob" in req.red_url and "sig=" not in req.red_url else req.red_url
                        g_url = planetary_computer.sign_url(req.green_url) if "blob" in req.green_url and "sig=" not in req.green_url else req.green_url
                        b_url = planetary_computer.sign_url(req.blue_url) if "blob" in req.blue_url and "sig=" not in req.blue_url else req.blue_url

                        with rasterio.open(r_url) as s_r, rasterio.open(g_url) as s_g, rasterio.open(b_url) as s_b:
                            r_img = s_r.read(1, window=window, boundless=True, fill_value=0).astype(float)
                            g_img = s_g.read(1, window=window, boundless=True, fill_value=0).astype(float)
                            b_img = s_b.read(1, window=window, boundless=True, fill_value=0).astype(float)
                            foto_rgb_base64 = generar_foto_rgb_base64(r_img, g_img, b_img, satelite="landsat")
                    except Exception:
                        foto_rgb_base64 = None

                geometrias_mascara = [geom_utm] if isinstance(geom_utm, Polygon) else list(geom_utm.geoms)
                water_mask = geometry_mask(geometrias_mascara, out_shape=thermal_raw.shape, transform=window_transform, invert=True)

                valid_pixels = (thermal_raw > 0) & water_mask
                num_valid = int(np.sum(valid_pixels))

                pixel_area_m2 = abs(window_transform[0] * window_transform[4])
                area_mascara_ha = geom_utm.area / 10000.0
                area_evaluada_ha = (num_valid * pixel_area_m2) / 10000.0
                raster_bounds = obtener_raster_bounds_wgs84(window, src_thermal.transform, transformer_to_wgs84)

                if num_valid == 0:
                    return {
                        "temp_promedio": None,
                        "temp_min": None,
                        "temp_max": None,
                        "area_mascara_ha": round(area_mascara_ha, 2),
                        "area_evaluada_ha": 0.0,
                        "porcentaje_evaluado": 0.0,
                        "area_detectada_ha": 0.0,
                        "porcentaje_cobertura_vegetal": 0.0,
                        "resolucion_analisis": "30 metros (Landsat 8/9 TIRS)",
                        "formula": "T (°C) = (DN * 0.00341802) - 124.15 [USGS Collection 2 Level 2]",
                        "geojson": None,
                        "raster_png_base64": None,
                        "raster_bounds": raster_bounds,
                        "foto_rgb_base64": foto_rgb_base64,
                    }

                # Calibración térmica USGS Collection 2 Level 2
                temp_celsius = np.zeros_like(thermal_raw)
                temp_celsius[valid_pixels] = (thermal_raw[valid_pixels] * 0.00341802) - 124.15

                valores_agua = temp_celsius[valid_pixels]
                valores_agua = valores_agua[(valores_agua >= 10.0) & (valores_agua <= 45.0)]

                t_prom = float(np.mean(valores_agua)) if len(valores_agua) > 0 else None
                t_min = float(np.min(valores_agua)) if len(valores_agua) > 0 else None
                t_max = float(np.max(valores_agua)) if len(valores_agua) > 0 else None

                classified = np.zeros_like(temp_celsius, dtype=np.uint8)
                classified[valid_pixels & (temp_celsius < 24.0)] = 1
                classified[valid_pixels & (temp_celsius >= 24.0) & (temp_celsius < 27.0)] = 2
                classified[valid_pixels & (temp_celsius >= 27.0) & (temp_celsius < 30.0)] = 3
                classified[valid_pixels & (temp_celsius >= 30.0)] = 4

                cleaned_mask = sieve(classified, size=5, connectivity=8)
                paleta_wst = {1: (59, 130, 246, 190), 2: (34, 197, 94, 190), 3: (249, 115, 22, 200), 4: (239, 68, 68, 220)}
                raster_png_base64 = generar_raster_png_base64(cleaned_mask, paleta_wst)

                area_alerta_ha = 0.0
                geometries = []

                for geom, val in shapes(cleaned_mask, mask=(cleaned_mask > 0), connectivity=8, transform=window_transform):
                    val_int = int(val)
                    s = shape(geom).simplify(3.0, preserve_topology=True)
                    s = extraer_poligonos_validos(s)
                    if s is None or s.is_empty:
                        continue

                    # ⚡ Descartar ruido microscópico (< 400 m²) antes de la intersección pesada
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

                        # Se suma al área de alerta si la clase térmica supera el umbral configurado
                        if (val_int == 3 and req.umbral_alerta <= 27.0) or (val_int == 4 and req.umbral_alerta <= 30.0):
                            area_alerta_ha += area_ha

                        p_orientado = orient(p, sign=1.0)
                        p_wgs84 = shapely_transform(transformer_to_wgs84, p_orientado)

                        labels = {1: "< 24°C (Fresca)", 2: "24°C - 27°C (Normal)", 3: "27°C - 30°C (Cálida)", 4: "> 30°C (Crítica)"}
                        geometries.append({
                            "type": "Feature",
                            "properties": {
                                "area_ha": round(area_ha, 2),
                                "clase_temp": val_int,
                                "rango_temp": labels.get(val_int, "N/A"),
                                "resolucion": "30m (Landsat 8/9 TIRS)",
                            },
                            "geometry": mapping(p_wgs84),
                        })

                porcentaje_evaluado = (area_evaluada_ha / area_mascara_ha) * 100 if area_mascara_ha > 0 else 0
                porcentaje_alerta = round((area_alerta_ha / area_evaluada_ha) * 100, 2) if area_evaluada_ha > 0 else 0

                return {
                    "temp_promedio": round(t_prom, 2) if t_prom is not None else None,
                    "temp_min": round(t_min, 2) if t_min is not None else None,
                    "temp_max": round(t_max, 2) if t_max is not None else None,
                    "area_mascara_ha": round(area_mascara_ha, 2),
                    "area_evaluada_ha": round(area_evaluada_ha, 2),
                    "porcentaje_evaluado": round(porcentaje_evaluado, 2),
                    "area_detectada_ha": round(area_alerta_ha, 2),
                    "porcentaje_cobertura_vegetal": porcentaje_alerta,
                    "resolucion_analisis": "30 metros (Landsat 8/9 TIRS)",
                    "formula": "T (°C) = (DN * 0.00341802) - 124.15 [USGS Collection 2 Level 2]",
                    "geojson": {"type": "FeatureCollection", "features": geometries} if geometries else None,
                    "raster_png_base64": raster_png_base64,
                    "raster_bounds": raster_bounds,
                    "foto_rgb_base64": foto_rgb_base64,
                }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))