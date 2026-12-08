import base64
import datetime
import io
import time
from typing import List, Optional

from core.auth import verificar_auth
from core.geometry import (
    BUCKET_NAME,
    VISION_ENGINE_AUDIENCE,
    VISION_ENGINE_HEALTH,
    get_storage_client,
    super_resolver_bandas_esa,
)
from fastapi import APIRouter, Depends, HTTPException
import google.auth.transport.requests
import google.oauth2.id_token
import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel
import pyproj
from pystac_client import Client
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.windows import from_bounds
import requests

router = APIRouter(
    prefix="/incendios",
    tags=["SATIF - Multitemporal Sentinel-2 Incendios (2.5m IA OpenSR + Real-ESRGAN)"],
)

STAC_SENTINEL_URL = "https://earth-search.aws.element84.com/v1"


class PoolCopernicusRequest(BaseModel):
    codigo_unidad: str
    latitud: float
    longitud: float
    fecha_fin: Optional[str] = None
    dias: int = 30
    radio_ventana_m: float = 1200.0
    radio_anillo_m: float = 1000.0
    usar_super_resolucion: bool = True
    fechas_existentes: List[str] = []


def asegurar_gpu_despierta(max_espera_seg: int = 150) -> bool:
    """Despierta el motor GPU (api-vision-engine NVIDIA L4) con paciencia antes de enviar los lotes."""
    inicio = time.time()
    intento = 0
    while (time.time() - inicio) < max_espera_seg:
        intento += 1
        try:
            auth_req = google.auth.transport.requests.Request()
            token = google.oauth2.id_token.fetch_id_token(auth_req, VISION_ENGINE_AUDIENCE)
            res = requests.get(
                VISION_ENGINE_HEALTH,
                headers={"Authorization": f"Bearer {token}"},
                timeout=90,
            )
            if res.status_code == 200:
                print(
                    "⚡ [GPU Warmup OK] Motor IA 2.5m listo en "
                    + str(round(time.time() - inicio, 1))
                    + "s (intento "
                    + str(intento)
                    + ").",
                    flush=True,
                )
                return True
        except Exception as err:
            print(
                "⏳ [GPU Warmup intento " + str(intento) + "] Despertando contenedor GPU... (" + str(err) + ")",
                flush=True,
            )
        time.sleep(4)
    print("⚠️ [GPU Warmup] Tiempo de espera agotado; se procesará con respaldo si la GPU no responde.", flush=True)
    return False


def _estampar_anillo_y_guardar_png(rgb_arr: np.ndarray, radio_fraccion: float = 0.833, size_out: int = 800) -> bytes:
    """Conserva la definición de 2.5m (800x800 px) dibujando el anillo amarillo de 1.0 km y cruz central."""
    img = Image.fromarray(rgb_arr, mode="RGB")
    if img.size != (size_out, size_out):
        img = img.resize((size_out, size_out), Image.BICUBIC)

    draw = ImageDraw.Draw(img)
    w, h = img.size
    cx, cy = w // 2, h // 2
    r_px = int((w // 2) * radio_fraccion)

    draw.ellipse([cx - r_px, cy - r_px, cx + r_px, cy + r_px], outline=(250, 204, 21), width=3)
    draw.line([cx - 12, cy, cx + 12, cy], fill=(255, 255, 255), width=2)
    draw.line([cx, cy - 12, cx, cy + 12], fill=(255, 255, 255), width=2)

    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=3)
    return buf.getvalue()


def _generar_rgb_real(r: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Calibración óptica: Ganancia 3.6x + Curva Gamma 1.25 (muestra terreno y nubes tal cual)."""
    r_n = np.clip((r / 10000.0) * 3.6, 0.0, 1.0)
    g_n = np.clip((g / 10000.0) * 3.6, 0.0, 1.0)
    b_n = np.clip((b / 10000.0) * 3.6, 0.0, 1.0)
    gamma = 1.25
    r_out = (np.power(r_n, 1.0 / gamma) * 255.0).clip(0, 255).astype(np.uint8)
    g_out = (np.power(g_n, 1.0 / gamma) * 255.0).clip(0, 255).astype(np.uint8)
    b_out = (np.power(b_n, 1.0 / gamma) * 255.0).clip(0, 255).astype(np.uint8)
    return np.dstack([r_out, g_out, b_out])


def _generar_swir_real(swir22: np.ndarray, nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    """Composición Falso Color SWIR real a 2.5m (R=B12 2190nm, G=B08 842nm, B=B04 665nm)."""
    s_n = np.clip((swir22 / 10000.0) * 2.8, 0.0, 1.0)
    n_n = np.clip((nir / 10000.0) * 2.6, 0.0, 1.0)
    r_n = np.clip((red / 10000.0) * 3.2, 0.0, 1.0)

    gamma = 1.20
    r_out = (np.power(s_n, 1.0 / gamma) * 255.0).clip(0, 255).astype(np.uint8)
    g_out = (np.power(n_n, 1.0 / gamma) * 255.0).clip(0, 255).astype(np.uint8)
    b_out = (np.power(r_n, 1.0 / gamma) * 255.0).clip(0, 255).astype(np.uint8)
    return np.dstack([r_out, g_out, b_out])


def _generar_nbr_real(nbr: np.ndarray, luminancia_base: np.ndarray) -> np.ndarray:
    """Mapa espectral continuo de NBR = (B08 - B12) / (B08 + B12) modulado por textura."""
    norm = np.clip((nbr + 0.35) / 1.05, 0.0, 1.0)
    tex = np.clip(0.65 + 0.55 * luminancia_base, 0.5, 1.25)

    r = np.where(norm < 0.45, 235.0 - norm * 90.0, (1.0 - norm) * 380.0) * tex
    g = np.where(norm < 0.35, norm * 330.0, 115.0 + (norm - 0.35) * 195.0) * tex
    b = np.where(norm < 0.22, 110.0 - norm * 250.0, 25.0 + (1.0 - norm) * 40.0) * tex

    return np.dstack([
        np.clip(r, 0, 255).astype(np.uint8),
        np.clip(g, 0, 255).astype(np.uint8),
        np.clip(b, 0, 255).astype(np.uint8),
    ])


@router.post("/pool-multitemporal")
@router.post("/pool-multitemporal/")
def generar_pool_multitemporal_sentinel2(req: PoolCopernicusRequest, usuario: dict = Depends(verificar_auth)):
    try:
        fecha_hasta = (
            datetime.date.fromisoformat(req.fecha_fin[:10])
            if req.fecha_fin
            else datetime.date.today()
        )
        fecha_desde = fecha_hasta - datetime.timedelta(days=max(10, req.dias))

        delta_deg = 0.015
        bbox_wgs84 = [
            req.longitud - delta_deg,
            req.latitud - delta_deg,
            req.longitud + delta_deg,
            req.latitud + delta_deg,
        ]

        # 1. Búsqueda SIN FILTRO DE NUBES (trae el 100% de las pasadas del mes, de 0% a 100% de nubosidad)
        client = Client.open(STAC_SENTINEL_URL)
        search = client.search(
            collections=["sentinel-2-l2a"],
            bbox=bbox_wgs84,
            datetime=f"{fecha_desde.isoformat()}T00:00:00Z/{fecha_hasta.isoformat()}T23:59:59Z",
            max_items=100,
            limit=100,
        )

        items = list(search.item_collection())
        if not items:
            raise HTTPException(
                status_code=404,
                detail="No se encontraron escenas Sentinel-2 L2A en el rango seleccionado para esta coordenada.",
            )

        # Conservar TODAS las fechas del mes (si el mismo día hay 2 tiles solapados, elige el que cubra mejor)
        por_fecha = {}
        for item in items:
            dt_str = (item.properties.get("datetime") or "")[:10]
            if not dt_str:
                continue
            nubes = float(item.properties.get("eo:cloud_cover", 100.0))
            if dt_str not in por_fecha or nubes < por_fecha[dt_str]["nubes"]:
                por_fecha[dt_str] = {"fecha": dt_str, "nubes": round(nubes, 1), "item": item}

        # Ordenadas cronológicamente sin recortar fechas por nubosidad
        seleccionadas = sorted(por_fecha.values(), key=lambda x: x["fecha"])
        fechas_omitir = set(req.fechas_existentes or [])

        hay_pendientes = any(e["fecha"] not in fechas_omitir for e in seleccionadas)
        gpu_lista = False
        if req.usar_super_resolucion and hay_pendientes:
            gpu_lista = asegurar_gpu_despierta(max_espera_seg=150)

        gdal_env = rasterio.Env(
            aws_unsigned=True,
            GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
            CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF",
            GDAL_HTTP_TIMEOUT="60",
            VSI_CACHE="TRUE",
        )

        storage_client = get_storage_client()
        bucket = storage_client.bucket(BUCKET_NAME)
        codigo_limpio = "".join(c if c.isalnum() or c in "_-" else "_" for c in req.codigo_unidad)
        prefijo_gcs = f"fire_copernicus/unidad_{codigo_limpio}"

        capturas_procesadas = []
        radio_fraccion = min(0.95, req.radio_anillo_m / max(500.0, req.radio_ventana_m))

        with gdal_env:
            for entrada in seleccionadas:
                fecha = entrada["fecha"]
                if fecha in fechas_omitir:
                    continue

                item = entrada["item"]
                assets = item.assets
                red_href = assets["red"].href if "red" in assets else None
                green_href = assets["green"].href if "green" in assets else None
                blue_href = assets["blue"].href if "blue" in assets else None
                nir_href = assets["nir"].href if "nir" in assets else None
                swir22_href = (
                    assets["swir22"].href
                    if "swir22" in assets
                    else (assets["swir16"].href if "swir16" in assets else None)
                )

                if not (red_href and green_href and blue_href and nir_href and swir22_href):
                    continue

                try:
                    with rasterio.open(red_href) as src_r:
                        to_utm = pyproj.Transformer.from_crs("EPSG:4326", src_r.crs, always_xy=True).transform
                        cx_utm, cy_utm = to_utm(req.longitud, req.latitud)
                        R = req.radio_ventana_m
                        minx, miny, maxx, maxy = cx_utm - R, cy_utm - R, cx_utm + R, cy_utm + R

                        win_10m = from_bounds(minx, miny, maxx, maxy, transform=src_r.transform)
                        win_transform = rasterio.windows.transform(win_10m, src_r.transform)
                        red = src_r.read(1, window=win_10m, boundless=True, fill_value=0).astype(np.float32)

                        if red.shape[0] < 10 or red.shape[1] < 10 or not np.any(red > 0):
                            continue

                        with rasterio.open(green_href) as src_g, rasterio.open(blue_href) as src_b, rasterio.open(nir_href) as src_n:
                            green = src_g.read(1, window=win_10m, boundless=True, fill_value=0).astype(float)
                            blue = src_b.read(1, window=win_10m, boundless=True, fill_value=0).astype(float)
                            nir = src_n.read(1, window=win_10m, boundless=True, fill_value=0).astype(float)

                        # 🚀 SÚPER-RESOLUCIÓN IA A 2.5 METROS (incluso con nubes, muestra la escena real a 2.5m)
                        foto_gan_b64 = None
                        resolucion_usada = "10m Nativo"
                        if req.usar_super_resolucion and gpu_lista:
                            cache_id = f"fire_{codigo_limpio}_{fecha}"
                            red_sr, green_sr, blue_sr, nir_sr, win_transform_sr, foto_gan_b64 = super_resolver_bandas_esa(
                                red, green, blue, nir, win_transform, cache_id=cache_id
                            )
                            if red_sr.shape[0] > red.shape[0]:
                                red, green, blue, nir, win_transform = red_sr, green_sr, blue_sr, nir_sr, win_transform_sr
                                resolucion_usada = "2.5m IA (OpenSR)"

                        out_shape = red.shape

                        with rasterio.open(swir22_href) as src_swir:
                            win_20m = from_bounds(minx, miny, maxx, maxy, transform=src_swir.transform)
                            swir_raw = src_swir.read(1, window=win_20m, boundless=True, fill_value=0).astype(np.float32)
                            swir_transform = rasterio.windows.transform(win_20m, src_swir.transform)

                            swir22 = np.zeros(out_shape, dtype=np.float32)
                            reproject(
                                source=swir_raw,
                                destination=swir22,
                                src_transform=swir_transform,
                                src_crs=src_swir.crs,
                                dst_transform=win_transform,
                                dst_crs=src_r.crs,
                                resampling=Resampling.cubic,
                            )

                    np.seterr(divide="ignore", invalid="ignore")
                    r_refl = np.clip(red / 10000.0, 0.0, 1.0)
                    g_refl = np.clip(green / 10000.0, 0.0, 1.0)
                    b_refl = np.clip(blue / 10000.0, 0.0, 1.0)
                    n_refl = np.clip(nir / 10000.0, 0.0, 1.0)
                    s_refl = np.clip(swir22 / 10000.0, 0.0, 1.0)

                    den_ndvi = n_refl + r_refl
                    ndvi = np.where(den_ndvi > 1e-4, (n_refl - r_refl) / den_ndvi, 0.0)

                    den_nbr = n_refl + s_refl
                    nbr = np.where(den_nbr > 1e-4, (n_refl - s_refl) / den_nbr, 0.0)

                    luminancia = 0.299 * r_refl + 0.587 * g_refl + 0.114 * b_refl

                    # Las imágenes se generan y muestran SIEMPRE completas (con o sin nubes)
                    if foto_gan_b64:
                        gan_img = Image.open(io.BytesIO(base64.b64decode(foto_gan_b64))).convert("RGB")
                        arr_rgb = np.array(gan_img)
                    else:
                        arr_rgb = _generar_rgb_real(red, green, blue)

                    arr_swir = _generar_swir_real(swir22, nir, red)
                    arr_nbr = _generar_nbr_real(nbr, luminancia / (np.mean(luminancia) + 1e-4))

                    png_rgb = _estampar_anillo_y_guardar_png(arr_rgb, radio_fraccion, size_out=800)
                    png_swir = _estampar_anillo_y_guardar_png(arr_swir, radio_fraccion, size_out=800)
                    png_nbr = _estampar_anillo_y_guardar_png(arr_nbr, radio_fraccion, size_out=800)

                    objetos = {
                        "rgb": f"{prefijo_gcs}/{fecha}_rgb.png",
                        "swir": f"{prefijo_gcs}/{fecha}_swir.png",
                        "nbr": f"{prefijo_gcs}/{fecha}_nbr.png",
                    }
                    bucket.blob(objetos["rgb"]).upload_from_string(png_rgb, content_type="image/png")
                    bucket.blob(objetos["swir"]).upload_from_string(png_swir, content_type="image/png")
                    bucket.blob(objetos["nbr"]).upload_from_string(png_nbr, content_type="image/png")

                    # Detectar qué píxeles dentro del recorte son suelo/vegetación despejada vs. nube blanca
                    # para que la gráfica de NDVI/NBR no se distorsione en días nublados
                    es_nube_blanca = (b_refl > 0.28) & (r_refl > 0.28) & (g_refl > 0.28)
                    pixeles_suelo = ~es_nube_blanca & (r_refl > 0.005)
                    if np.sum(pixeles_suelo) > 50:
                        ndvi_medio = round(float(np.mean(ndvi[pixeles_suelo])), 3)
                        nbr_medio = round(float(np.mean(nbr[pixeles_suelo])), 3)
                    else:
                        ndvi_medio = round(float(np.mean(ndvi)), 3)
                        nbr_medio = round(float(np.mean(nbr)), 3)

                    area_pixel_ha = abs(win_transform[0] * win_transform[4]) / 10000.0
                    mascara_estres = pixeles_suelo & (nbr < 0.05) & (s_refl > n_refl)
                    area_estres_ha = round(float(np.sum(mascara_estres) * area_pixel_ha), 2)

                    plataforma = f"{str(item.properties.get('platform', 'SENTINEL-2')).upper()} ({resolucion_usada})"
                    capturas_procesadas.append({
                        "fecha": fecha,
                        "escena_id": item.id,
                        "plataforma": plataforma,
                        "nubosidad_pct": entrada["nubes"],
                        "ndvi_medio": ndvi_medio,
                        "nbr_medio": nbr_medio,
                        "area_estres_ha": area_estres_ha,
                        "objetos": objetos,
                    })
                except Exception as e_item:
                    print("⚠️ Error procesando escena: " + str(e_item), flush=True)
                    continue

        return {
            "success": True,
            "codigo_unidad": req.codigo_unidad,
            "capturas": capturas_procesadas,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))