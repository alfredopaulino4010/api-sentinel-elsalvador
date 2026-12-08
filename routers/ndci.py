from typing import Any, Dict, Optional
import traceback
import base64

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
from PIL import Image
import planetary_computer
from pydantic import BaseModel
import pyproj
import rasterio
from rasterio.features import geometry_mask, shapes, sieve
from rasterio.windows import from_bounds
from rasterio.warp import reproject, Resampling
from shapely import make_valid
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.geometry.polygon import orient
from shapely.ops import transform as shapely_transform

# Desactivar límite de píxeles en Pillow por seguridad
Image.MAX_IMAGE_PIXELS = None

router = APIRouter(tags=["Riesgo Algal - Cianobacterias (NDCI / FAI a 2.5m)"])


class ProcesarNdciRequest(BaseModel):
    satelite: Optional[str] = "sentinel-2"
    red_url: str
    rededge_url: Optional[str] = None
    nir_url: Optional[str] = None
    green_url: Optional[str] = None
    blue_url: Optional[str] = None
    scl_url: Optional[str] = None
    swir1_url: Optional[str] = None
    geometry: Dict[str, Any]
    umbral: float = 0.15


@router.post("/analizar_cianobacterias_ndci")
@router.post("/analizar_cianobacterias_ndci/")
def procesar_ndci(req: ProcesarNdciRequest, usuario: dict = Depends(verificar_auth)):
    try:
        despertar_gpu_asincrono()

        satelite_tipo = (req.satelite or "sentinel-2").strip().lower()
        is_landsat = satelite_tipo == "landsat"

        if is_landsat:
            if not req.nir_url or not req.swir1_url:
                raise HTTPException(status_code=400, detail="Para Landsat se requieren 'nir_url' (B05) y 'swir1_url' (B06).")
            red_url = planetary_computer.sign_url(req.red_url) if "blob" in req.red_url and "sig=" not in req.red_url else req.red_url
            nir_url = planetary_computer.sign_url(req.nir_url) if "blob" in req.nir_url and "sig=" not in req.nir_url else req.nir_url
            swir1_url = planetary_computer.sign_url(req.swir1_url) if "blob" in req.swir1_url and "sig=" not in req.swir1_url else req.swir1_url
        else:
            if not req.rededge_url:
                raise HTTPException(status_code=400, detail="Para Sentinel-2 se requiere 'rededge_url' (B05).")
            red_url = req.red_url
            rededge_url = req.rededge_url

        gdal_env = rasterio.Env(
            aws_unsigned=True,
            GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
            CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF",
            GDAL_HTTP_TIMEOUT="180",
            VSI_CACHE="TRUE"
        )

        with gdal_env:
            with rasterio.open(red_url) as src_red:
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

                green = None
                blue = None
                nir = None
                foto_rgb_base64 = None
                foto_rgb_10m_base64 = None

                # 📸 Capturar copia de 10m antes de super-resolución
                if req.green_url and req.blue_url:
                    try:
                        with rasterio.open(req.green_url) as s_g, rasterio.open(req.blue_url) as s_b:
                            green = s_g.read(1, window=window, boundless=True, fill_value=0).astype(float)
                            blue = s_b.read(1, window=window, boundless=True, fill_value=0).astype(float)
                        if green is not None and blue is not None:
                            foto_rgb_10m_base64 = generar_foto_rgb_base64(red.copy(), green.copy(), blue.copy(), satelite=satelite_tipo)
                    except Exception as e:
                        print(f"⚠️ Error foto 10m NDCI: {e}")

                # 🚀 REUTILIZACIÓN EN RAM / SUPER-RESOLUCIÓN A 2.5m
                if not is_landsat and req.nir_url:
                    try:
                        with rasterio.open(req.nir_url) as s_nir:
                            nir = s_nir.read(1, window=window, boundless=True, fill_value=0).astype(float)

                        if green is not None and blue is not None:
                            cache_id = red_url or f"{minx}_{miny}"
                            red, green, blue, nir, window_transform, foto_rgb_base64 = super_resolver_bandas_esa(
                                red, green, blue, nir, window_transform, cache_id=cache_id
                            )
                    except Exception as e:
                        print(f"⚠️ Error SR en NDCI: {e}")

                out_shape = red.shape

                if foto_rgb_base64 is None and green is not None and blue is not None:
                    foto_rgb_base64 = generar_foto_rgb_base64(red, green, blue, satelite=satelite_tipo, enhanced=not is_landsat)

                geometrias_mascara = [geom_utm] if isinstance(geom_utm, Polygon) else list(geom_utm.geoms)
                water_mask = geometry_mask(geometrias_mascara, out_shape=out_shape, transform=window_transform, invert=True)

                np.seterr(divide="ignore", invalid="ignore")

                if is_landsat:
                    with rasterio.open(nir_url) as src_nir, rasterio.open(swir1_url) as src_swir1:
                        nir = src_nir.read(1, window=window, boundless=True, fill_value=0).astype(float)
                        swir1 = src_swir1.read(1, window=window, boundless=True, fill_value=0).astype(float)

                        valid_pixels = (red > 0) & (nir > 0) & (swir1 > 0) & water_mask
                        r_refl = np.clip(red * 0.0000275 - 0.2, 0.0, 1.0)
                        nir_refl = np.clip(nir * 0.0000275 - 0.2, 0.0, 1.0)
                        swir_refl = np.clip(swir1 * 0.0000275 - 0.2, 0.0, 1.0)

                        baseline = r_refl + (swir_refl - r_refl) * 0.2201
                        indice_algal = np.zeros_like(r_refl)
                        valid_calc = valid_pixels & ~np.isnan(r_refl) & ~np.isnan(nir_refl) & ~np.isnan(swir_refl)
                        indice_algal[valid_calc] = nir_refl[valid_calc] - baseline[valid_calc]

                        classified = np.zeros_like(indice_algal, dtype=np.uint8)
                        classified[valid_calc & (indice_algal >= 0.00) & (indice_algal < 0.05)] = 1
                        classified[valid_calc & (indice_algal >= 0.05) & (indice_algal < 0.10)] = 2
                        classified[valid_calc & (indice_algal >= 0.10) & (indice_algal < 0.20)] = 3
                        classified[valid_calc & (indice_algal >= 0.20)] = 4
                        formula_usada = "FAI = B05 - [B04 + (B06 - B04) * 0.2201] [Landsat 8/9]"
                else:
                    with rasterio.open(rededge_url) as src_re:
                        re_window = from_bounds(minx, miny, maxx, maxy, transform=src_re.transform)
                        re_data = src_re.read(1, window=re_window, boundless=True, fill_value=0).astype(np.float32)
                        re_transform = rasterio.windows.transform(re_window, src_re.transform)

                        # ⚡ GDAL REPROJECT NATIVO: Interpolar RedEdge (20m) a 2.5m sin límites de Pillow
                        rededge = np.zeros(out_shape, dtype=np.float32)
                        reproject(
                            source=re_data,
                            destination=rededge,
                            src_transform=re_transform,
                            src_crs=src_re.crs,
                            dst_transform=window_transform,
                            dst_crs=src_red.crs,
                            resampling=Resampling.bilinear
                        )

                        valid_scl = np.ones(out_shape, dtype=bool)
                        if req.scl_url:
                            try:
                                with rasterio.open(req.scl_url) as src_scl:
                                    scl_window = from_bounds(minx, miny, maxx, maxy, transform=src_scl.transform)
                                    scl_data = src_scl.read(1, window=scl_window, boundless=True, fill_value=0).astype(np.uint8)
                                    scl_transform = rasterio.windows.transform(scl_window, src_scl.transform)
                                    
                                    scl = np.zeros(out_shape, dtype=np.uint8)
                                    reproject(
                                        source=scl_data,
                                        destination=scl,
                                        src_transform=scl_transform,
                                        src_crs=src_scl.crs,
                                        dst_transform=window_transform,
                                        dst_crs=src_red.crs,
                                        resampling=Resampling.nearest
                                    )
                                    # 1: saturado/glint solar, 3: sombras, 8,9: nubes, 10: cirros
                                    valid_scl = (scl != 1) & (scl != 3) & (scl != 8) & (scl != 9) & (scl != 10)
                            except Exception as e:
                                print(f"⚠️ Error SCL: {e}")

                        # 🌊 Máscara NDWI previa: Excluye vegetación terrestre en las orillas (NDWI > 0.0)
                        is_water_pixel = np.ones(out_shape, dtype=bool)
                        if green is not None and nir is not None and green.shape == out_shape and nir.shape == out_shape:
                            den_ndwi = green + nir
                            valid_ndwi = den_ndwi != 0
                            ndwi = np.zeros_like(den_ndwi, dtype=np.float32)
                            ndwi[valid_ndwi] = (green[valid_ndwi] - nir[valid_ndwi]) / den_ndwi[valid_ndwi]
                            # El agua real tiene NDWI > 0.0 (en vegetación terrestre NDWI es < -0.15)
                            is_water_pixel = valid_ndwi & (ndwi > 0.0)

                        valid_pixels = (red > 0) & (rededge > 0) & water_mask & valid_scl & is_water_pixel
                        denominator = rededge + red
                        indice_algal = np.zeros_like(denominator)
                        valid_calc = valid_pixels & (denominator != 0) & ~np.isnan(denominator)
                        indice_algal[valid_calc] = (rededge[valid_calc] - red[valid_calc]) / denominator[valid_calc]

                        # ⚡ Clasificación dinámica según el umbral configurado por el usuario (req.umbral)
                        u = float(req.umbral)
                        step1 = u
                        step2 = u + 0.10
                        step3 = u + 0.20
                        step4 = u + 0.35

                        classified = np.zeros_like(indice_algal, dtype=np.uint8)
                        classified[valid_calc & (indice_algal >= step1) & (indice_algal < step2)] = 1
                        classified[valid_calc & (indice_algal >= step2) & (indice_algal < step3)] = 2
                        classified[valid_calc & (indice_algal >= step3) & (indice_algal < step4)] = 3
                        classified[valid_calc & (indice_algal >= step4)] = 4
                        formula_usada = "NDCI = (B05 - B04) / (B05 + B04) [2.5m Super-Resolved]"

                num_valid_pixels = int(np.sum(valid_pixels))
                pixel_area_m2 = abs(window_transform[0]  * window_transform[4] )
                area_mascara_ha = geom_utm.area / 10000.0
                area_evaluada_ha = (num_valid_pixels * pixel_area_m2) / 10000.0

                p90 = float(np.percentile(indice_algal[valid_calc], 90)) if np.sum(valid_calc) > 0 else 0.0
                raster_bounds = obtener_raster_bounds_wgs84(window, src_red.transform, transformer_to_wgs84)

                if classified.sum() == 0:
                    return {
                        "area_mascara_ha": round(area_mascara_ha, 2),
                        "area_evaluada_ha": round(area_evaluada_ha, 2),
                        "area_detectada_ha": 0.0,
                        "porcentaje_cobertura_vegetal": 0.0,
                        "p90": round(p90, 4),
                        "resolucion_analisis": "2.5 metros (ESA OpenSR)" if not is_landsat else "30 metros",
                        "formula": formula_usada,
                        "geojson": None,
                        "raster_png_base64": None,
                        "raster_bounds": raster_bounds,
                        "foto_rgb_base64": foto_rgb_base64,
                        "foto_rgb_10m_base64": foto_rgb_10m_base64,
                    }

                # ⚡ Filtrar ruido adaptado a 2.5m
                cleaned_mask = sieve(classified, size=30 if not is_landsat else 10, connectivity=8)
                paleta_ndci = {1: (103, 232, 249, 180), 2: (6, 182, 212, 200), 3: (2, 132, 199, 220), 4: (124, 58, 237, 230)}
                raster_png_base64 = generar_raster_png_base64(cleaned_mask, paleta_ndci)

                geometries = []
                total_bloom_ha = 0.0

                for geom, val in shapes(cleaned_mask, mask=(cleaned_mask > 0), connectivity=8, transform=window_transform):
                    val_int = int(val)
                    s = shape(geom).simplify(2.0, preserve_topology=True)
                    s = extraer_poligonos_validos(s)
                    if s is None or s.is_empty:
                        continue

                    # ⚡ Pre-filtro: descartar micro-polígonos antes de la intersección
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
                        total_bloom_ha += area_ha
                        p_wgs84 = shapely_transform(transformer_to_wgs84, p_orientado)

                        etiquetas_riesgo = {
                            1: "Medio Riesgo (Alerta Temprana)",
                            2: "Alto Riesgo (Floración Activa)",
                            3: "Muy Alto Riesgo (Bloom Severo)",
                            4: "Bloom Extremo (Nata Tóxica)",
                        }

                        geometries.append({
                            "type": "Feature",
                            "properties": {
                                "area_ha": round(area_ha, 2),
                                "clase_ndci": val_int,
                                "resolucion": "2.5m (ESA OpenSR)" if not is_landsat else "30m",
                                "nivel_riesgo": etiquetas_riesgo.get(val_int, "Riesgo Algal"),
                            },
                            "geometry": mapping(p_wgs84),
                        })

                porcentaje_cobertura = (total_bloom_ha / area_evaluada_ha) * 100 if area_evaluada_ha > 0 else 0

                return {
                    "area_mascara_ha": round(area_mascara_ha, 2),
                    "area_evaluada_ha": round(area_evaluada_ha, 2),
                    "area_detectada_ha": round(total_bloom_ha, 2),
                    "porcentaje_cobertura_vegetal": round(porcentaje_cobertura, 2),
                    "p90": round(p90, 4),
                    "resolucion_analisis": "2.5 metros (ESA OpenSR)" if not is_landsat else "30 metros",
                    "umbral": req.umbral,
                    "formula": formula_usada,
                    "geojson": {"type": "FeatureCollection", "features": geometries} if geometries else None,
                    "raster_png_base64": raster_png_base64,
                    "raster_bounds": raster_bounds,
                    "foto_rgb_base64": foto_rgb_base64,
                    "foto_rgb_10m_base64": foto_rgb_10m_base64,
                }
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))