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
from pystac_client import Client
from pydantic import BaseModel
import pyproj
import rasterio
from rasterio.io import MemoryFile
from rasterio.features import geometry_mask, shapes, sieve, rasterize
from rasterio.windows import from_bounds
from shapely import make_valid
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.geometry.polygon import orient
from shapely.ops import transform as shapely_transform, unary_union
import base64
import gc

router = APIRouter(tags=["SDB - Batimetría Satelital y Topografía (2.5m)"])


class ProcesarBatimetriaRequest(BaseModel):
    satelite: Optional[str] = "sentinel-2"
    blue_url: str
    green_url: str
    nir_url: str
    red_url: Optional[str] = None
    geometry: Dict[str, Any]
    m1: float = 35.0
    m0: float = 0.0
    cota_msnm: Optional[float] = None


def estimar_cota_con_dem(agua_mask, window_transform, crs_origen):
    try:
        geometrias_agua = []
        for geom, val in shapes(agua_mask.astype(np.uint8), mask=agua_mask, connectivity=8, transform=window_transform):
            s = shape(geom)
            if (s.area / 10000.0) >= 0.1:
                geometrias_agua.append(s.simplify(10.0))
        if not geometrias_agua:
            return None

        orilla_utm = unary_union(geometrias_agua).boundary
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
        print(f"⚠️ Error DEM en SDB: {e}")
        return None


@router.post("/analizar_batimetria_sdb")
@router.post("/analizar_batimetria_sdb/")
def procesar_batimetria(req: ProcesarBatimetriaRequest, usuario: dict = Depends(verificar_auth)):
    try:
        despertar_gpu_asincrono()

        satelite_tipo = (req.satelite or "sentinel-2").strip().lower()
        is_landsat = satelite_tipo == "landsat"

        b_url = req.blue_url
        g_url = req.green_url
        n_url = req.nir_url
        r_url = req.red_url

        if is_landsat:
            b_url = planetary_computer.sign_url(b_url) if "blob" in b_url and "sig=" not in b_url else b_url
            g_url = planetary_computer.sign_url(g_url) if "blob" in g_url and "sig=" not in g_url else g_url
            n_url = planetary_computer.sign_url(n_url) if "blob" in n_url and "sig=" not in n_url else n_url
            if r_url:
                r_url = planetary_computer.sign_url(r_url) if "blob" in r_url and "sig=" not in r_url else r_url

        gdal_env = rasterio.Env(
            aws_unsigned=True,
            GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
            CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF",
            GDAL_HTTP_TIMEOUT="180",
            VSI_CACHE="TRUE"
        )

        with gdal_env:
            with rasterio.open(b_url) as src_blue:
                geom_raw = shape(req.geometry)
                geom_poligono = extraer_poligonos_validos(geom_raw)
                if geom_poligono is None or geom_poligono.is_empty:
                    raise HTTPException(status_code=400, detail="Geometría inválida.")

                transformer_to_utm = pyproj.Transformer.from_crs("EPSG:4326", src_blue.crs, always_xy=True).transform
                transformer_to_wgs84 = pyproj.Transformer.from_crs(src_blue.crs, "EPSG:4326", always_xy=True).transform

                geom_utm = extraer_poligonos_validos(shapely_transform(transformer_to_utm, geom_poligono))
                if geom_utm is None or geom_utm.is_empty:
                    raise HTTPException(status_code=400, detail="Error UTM.")

                minx, miny, maxx, maxy = geom_utm.bounds
                window = from_bounds(minx, miny, maxx, maxy, transform=src_blue.transform)
                window_transform = rasterio.windows.transform(window, src_blue.transform)

                blue = src_blue.read(1, window=window, boundless=True, fill_value=0).astype(np.float32)
                with rasterio.open(g_url) as src_green, rasterio.open(n_url) as src_nir:
                    green = src_green.read(1, window=window, boundless=True, fill_value=0).astype(np.float32)
                    nir = src_nir.read(1, window=window, boundless=True, fill_value=0).astype(np.float32)

                red = None
                foto_rgb_base64 = None
                if r_url:
                    try:
                        with rasterio.open(r_url) as src_red:
                            red = src_red.read(1, window=window, boundless=True, fill_value=0).astype(np.float32)
                    except Exception:
                        pass

                # 🚀 REUTILIZACIÓN EN RAM / SUPER-RESOLUCIÓN A 2.5m
                if not is_landsat and red is not None:
                    cache_id = r_url or f"{minx}_{miny}"
                    red, green, blue, nir, window_transform, foto_rgb_base64 = super_resolver_bandas_esa(
                        red, green, blue, nir, window_transform, cache_id=cache_id
                    )

                if foto_rgb_base64 is None and red is not None:
                    foto_rgb_base64 = generar_foto_rgb_base64(red, green, blue, satelite=satelite_tipo, enhanced=not is_landsat)

                geometrias_mascara = [geom_utm] if isinstance(geom_utm, Polygon) else list(geom_utm.geoms)
                poly_mask = geometry_mask(geometrias_mascara, out_shape=blue.shape, transform=window_transform, invert=True)

                if is_landsat:
                    b_refl = np.clip(blue * 0.0000275 - 0.2, 0.0001, 1.0)
                    g_refl = np.clip(green * 0.0000275 - 0.2, 0.0001, 1.0)
                    n_refl = np.clip(nir * 0.0000275 - 0.2, 0.0001, 1.0)
                else:
                    b_refl = np.clip(blue / 10000.0, 0.0001, 1.0)
                    g_refl = np.clip(green / 10000.0, 0.0001, 1.0)
                    n_refl = np.clip(nir / 10000.0, 0.0001, 1.0)

                np.seterr(divide="ignore", invalid="ignore")
                ndwi_den = g_refl + n_refl
                ndwi = np.zeros_like(ndwi_den, dtype=np.float32)
                valid_ndwi = (ndwi_den != 0)
                ndwi[valid_ndwi] = (g_refl[valid_ndwi] - n_refl[valid_ndwi]) / ndwi_den[valid_ndwi]
                agua_mask = (ndwi > 0.0) & poly_mask

                cota_real = req.cota_msnm
                origen_cota = "Datos de Campo (CEL / BD)"
                if cota_real is None:
                    cota_real = estimar_cota_con_dem(agua_mask, window_transform, src_blue.crs)
                    origen_cota = "Copernicus DEM 30m" if cota_real else "N/A"

                # =============================================================
                # 🌊 AUTO-CALIBRACIÓN BATIMÉTRICA DE ORILLA (STUMPF AJUSTADO)
                # =============================================================
                n_const = 1000.0
                sdb_ratio = np.zeros_like(b_refl, dtype=np.float32)
                valid_calc = agua_mask & (b_refl > 0) & (g_refl > 0)
                sdb_ratio[valid_calc] = np.log(n_const * b_refl[valid_calc]) / np.log(n_const * g_refl[valid_calc])

                depth_z = np.zeros_like(b_refl, dtype=np.float32)

                if np.any(valid_calc):
                    # 1. Detectar la línea de orilla en NumPy puro (agua adyacente a tierra)
                    # Un píxel de agua es orilla si tiene al menos un vecino que es tierra
                    h_m, w_m = agua_mask.shape
                    es_orilla = np.zeros_like(agua_mask, dtype=bool)
                    if h_m > 2 and w_m > 2:
                        interior_agua = (
                            agua_mask[:-2, 1:-1] &  # Norte
                            agua_mask[2:, 1:-1] &   # Sur
                            agua_mask[1:-1, :-2] &  # Oeste
                            agua_mask[1:-1, 2:]     # Este
                        )
                        es_orilla[1:-1, 1:-1] = agua_mask[1:-1, 1:-1] & (~interior_agua)

                    orilla_ratios = sdb_ratio[es_orilla & valid_calc]

                    # 2. Si req.m0 no fue calibrado a mano (es 0.0), auto-calibrarlo con la orilla
                    if req.m0 == 0.0:
                        if len(orilla_ratios) > 10:
                            ratio_orilla = float(np.percentile(orilla_ratios, 15))
                        else:
                            ratio_orilla = float(np.percentile(sdb_ratio[valid_calc], 5))

                        # En agua dulce con sedimentos/algas, la penetración óptica máxima útil es ~15m
                        max_penetration_m = min(req.m1, 18.0) if req.m1 > 0 else 15.0
                        ratio_profundo = float(np.percentile(sdb_ratio[valid_calc], 95))
                        rango_ratio = max(ratio_profundo - ratio_orilla, 1e-4)

                        # Profundidad normalizada desde la orilla (0m) hacia el centro profundo
                        p_norm = np.clip((sdb_ratio[valid_calc] - ratio_orilla) / rango_ratio, 0.0, 1.0)
                        depth_z[valid_calc] = p_norm * max_penetration_m
                    else:
                        # Si el usuario mandó m0 manual explícito, respetarlo
                        depth_z[valid_calc] = (req.m1 * sdb_ratio[valid_calc]) - req.m0

                valid_depth = valid_calc & (depth_z >= 0.0) & (depth_z <= 40.0)

                # Clasificación por rangos náuticos IHO S-44
                classified = np.zeros_like(depth_z, dtype=np.uint8)
                classified[valid_depth & (depth_z >= 0.0) & (depth_z <= 2.0)] = 1   # Muy Somero (Rojo)
                classified[valid_depth & (depth_z > 2.0) & (depth_z <= 5.0)] = 2   # Somero (Ámbar)
                classified[valid_depth & (depth_z > 5.0) & (depth_z <= 10.0)] = 3  # Medio (Celeste)
                classified[valid_depth & (depth_z > 10.0)] = 4                     # Profundo (Azul marino)

                # Limpieza de píxeles aislados adaptada a 2.5m
                cleaned_mask = sieve(classified, size=30 if not is_landsat else 10, connectivity=8)

                # =============================================================
                # 🎨 GEOTIFF RGBA A TODO COLOR (Visible en Windows y en QGIS/ArcGIS)
                # =============================================================
                raster_tiff_base64 = None
                h, w = cleaned_mask.shape
                valid_any = np.any(cleaned_mask > 0)

                if valid_any:
                    # Matriz de 4 canales uint8 (440 MB sin comprimir, ~3 MB con compresión DEFLATE)
                    rgba_tiff = np.zeros((4, h, w), dtype=np.uint8)

                    m1 = (cleaned_mask == 1)
                    m2 = (cleaned_mask == 2)
                    m3 = (cleaned_mask == 3)
                    m4 = (cleaned_mask == 4)

                    # Canal Rojo
                    rgba_tiff[0, m1] = 220
                    rgba_tiff[0, m2] = 245
                    rgba_tiff[0, m3] = 56
                    rgba_tiff[0, m4] = 30

                    # Canal Verde
                    rgba_tiff[1, m1] = 38
                    rgba_tiff[1, m2] = 158
                    rgba_tiff[1, m3] = 189
                    rgba_tiff[1, m4] = 58

                    # Canal Azul
                    rgba_tiff[2, m1] = 38
                    rgba_tiff[2, m2] = 11
                    rgba_tiff[2, m3] = 248
                    rgba_tiff[2, m4] = 138

                    # Canal Alfa (Opaco en el agua, transparente fuera)
                    rgba_tiff[3, (m1 | m2 | m3 | m4)] = 255

                    with MemoryFile() as memfile:
                        with memfile.open(
                            driver='GTiff',
                            height=h,
                            width=w,
                            count=4,
                            dtype=rasterio.uint8,
                            crs=src_blue.crs,
                            transform=window_transform,
                            nodata=0,
                            compress='deflate',
                            zlevel=6,
                            photometric='RGB'
                        ) as dataset:
                            dataset.write(rgba_tiff)
                            dataset.colorinterp = [
                                rasterio.enums.ColorInterp.red,
                                rasterio.enums.ColorInterp.green,
                                rasterio.enums.ColorInterp.blue,
                                rasterio.enums.ColorInterp.alpha,
                            ]
                        raster_tiff_base64 = base64.b64encode(memfile.read()).decode('utf-8')

                    # ⚡ Liberación inmediata de memoria antes de la vectorización
                    del rgba_tiff, m1, m2, m3, m4
                    gc.collect()

                raster_bounds = obtener_raster_bounds_wgs84(window, src_blue.transform, transformer_to_wgs84)
                area_mascara_ha = geom_utm.area / 10000.0
                num_valid = int(np.sum(valid_depth))
                pixel_area_m2 = abs(window_transform[0] * window_transform[4])
                area_evaluada_ha = (num_valid * pixel_area_m2) / 10000.0

                if num_valid == 0:
                    return {
                        "profundidad_promedio_m": None, "area_evaluada_ha": 0.0,
                        "resolucion_analisis": "2.5 metros (ESA OpenSR)" if not is_landsat else "30 metros",
                        "geojson": None, "raster_png_base64": None, "raster_tiff_base64": None,
                        "raster_bounds": raster_bounds, "foto_rgb_base64": foto_rgb_base64
                    }

                z_promedio = float(np.mean(depth_z[valid_depth]))
                z_maxima = float(np.percentile(depth_z[valid_depth], 95))
                elevacion_fondo_promedio = (cota_real - z_promedio) if cota_real else None

                paleta_bat = {1: (220, 38, 38, 200), 2: (245, 158, 11, 200), 3: (56, 189, 248, 200), 4: (30, 58, 138, 220)}
                raster_png_base64 = generar_raster_png_base64(cleaned_mask, paleta_bat)

                geometries = []
                for geom, val in shapes(cleaned_mask, mask=(cleaned_mask > 0), connectivity=8, transform=window_transform):
                    val_int = int(val)
                    s = shape(geom).simplify(2.0, preserve_topology=True)
                    s = extraer_poligonos_validos(s)
                    if s is None or s.is_empty:
                        continue

                    # ⚡ Descartar ruido microscópico (< 400 m²) antes del recorte pesado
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
                        p_wgs84 = shapely_transform(transformer_to_wgs84, p_orientado)

                        rango_elev = "N/A"
                        if cota_real is not None:
                            c = cota_real
                            if val_int == 1: rango_elev = f"{round(c-2, 1)}m a {round(c, 1)}m"
                            elif val_int == 2: rango_elev = f"{round(c-5, 1)}m a {round(c-2, 1)}m"
                            elif val_int == 3: rango_elev = f"{round(c-10, 1)}m a {round(c-5, 1)}m"
                            elif val_int == 4: rango_elev = f"< {round(c-10, 1)}m"

                        labels = {1: "0m - 2m", 2: "2m - 5m", 3: "5m - 10m", 4: "> 10m"}
                        geometries.append({
                            "type": "Feature",
                            "properties": {
                                "area_ha": round(area_ha, 2),
                                "clase_sdb": val_int,
                                "rango_profundidad": labels.get(val_int, "N/A"),
                                "rango_elevacion_msnm": rango_elev,
                                "resolucion": "2.5m (ESA OpenSR)" if not is_landsat else "30m",
                            },
                            "geometry": mapping(p_wgs84),
                        })

                return {
                    "profundidad_promedio_m": round(z_promedio, 2),
                    "profundidad_maxima_optica_m": round(z_maxima, 2),
                    "cota_referencia_msnm": round(cota_real, 2) if cota_real else None,
                    "origen_cota": origen_cota,
                    "elevacion_fondo_promedio_msnm": round(elevacion_fondo_promedio, 2) if elevacion_fondo_promedio else None,
                    "area_mascara_ha": round(area_mascara_ha, 2),
                    "area_evaluada_ha": round(area_evaluada_ha, 2),
                    "formula": "Z = m1 * (ln(1000*B02) / ln(1000*B03)) - m0 [2.5m Super-Resolved]",
                    "resolucion_analisis": "2.5 metros (ESA OpenSR)" if not is_landsat else "30 metros",
                    "geojson": {"type": "FeatureCollection", "features": geometries} if geometries else None,
                    "raster_png_base64": raster_png_base64,
                    "raster_tiff_base64": raster_tiff_base64,
                    "raster_bounds": raster_bounds,
                    "foto_rgb_base64": foto_rgb_base64,
                }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))