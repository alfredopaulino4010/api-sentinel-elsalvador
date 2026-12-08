import os
import io
import base64
import time
import threading
import uuid
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
import rasterio.windows
from rasterio.transform import Affine
from shapely import make_valid
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import unary_union
import requests
import google.auth.transport.requests
import google.oauth2.id_token
from google.cloud import storage

BUCKET_NAME = "geoportal-simacc"
VISION_ENGINE_AUDIENCE = "https://api-vision-engine-710050554249.us-central1.run.app"
VISION_ENGINE_SR_URL = f"{VISION_ENGINE_AUDIENCE}/super-resolver-4bandas"
VISION_ENGINE_HEALTH = f"{VISION_ENGINE_AUDIENCE}/health"

CACHE_BANDAS_25M = {}
CACHE_LOCK = threading.Lock()
CACHE_TTL = 300
storage_client_sentinel = None


def get_storage_client():
    global storage_client_sentinel
    if storage_client_sentinel is None:
        storage_client_sentinel = storage.Client()
    return storage_client_sentinel


def despertar_gpu_asincrono():
    def _ping():
        try:
            auth_req = google.auth.transport.requests.Request()
            token = google.oauth2.id_token.fetch_id_token(auth_req, VISION_ENGINE_AUDIENCE)
            requests.get(VISION_ENGINE_HEALTH, headers={"Authorization": f"Bearer {token}"}, timeout=10)
        except Exception:
            pass
    threading.Thread(target=_ping, daemon=True).start()


def extraer_poligonos_validos(geom):
    if geom is None or geom.is_empty:
        return None
    geom_valida = make_valid(geom)
    if geom_valida.is_empty:
        return None
    if isinstance(geom_valida, (Polygon, MultiPolygon)):
        return geom_valida
    if hasattr(geom_valida, "geoms"):
        poligonos = []
        for g in geom_valida.geoms:
            if isinstance(g, Polygon):
                poligonos.append(g)
            elif isinstance(g, MultiPolygon):
                poligonos.extend(list(g.geoms))
        if poligonos:
            union = unary_union(poligonos)
            if isinstance(union, (Polygon, MultiPolygon)):
                return union
            if hasattr(union, "geoms"):
                poligonos_finales = [p for p in union.geoms if isinstance(p, Polygon)]
                return MultiPolygon(poligonos_finales) if poligonos_finales else None
    return None


def dividir_geometria_en_cuadricula(geom, cell_size=500.0):
    minx, miny, maxx, maxy = geom.bounds
    x_coords = np.arange(minx, maxx + cell_size, cell_size)
    y_coords = np.arange(miny, maxy + cell_size, cell_size)
    trozos = []
    for i in range(len(x_coords) - 1):
        for j in range(len(y_coords) - 1):
            celda = box(x_coords[i], y_coords[j], x_coords[i + 1], y_coords[j + 1])
            if geom.intersects(celda):
                inter = geom.intersection(celda)
                if not inter.is_empty:
                    inter_p = extraer_poligonos_validos(inter)
                    if inter_p:
                        if isinstance(inter_p, Polygon):
                            trozos.append(inter_p)
                        elif isinstance(inter_p, MultiPolygon):
                            trozos.extend(list(inter_p.geoms))
    return trozos


def generar_raster_png_base64(classified_array: np.ndarray, paleta_colores: dict) -> str:
    """
    Genera un PNG con transparencia (RGBA) optimizado en memoria.
    Submuestrea si supera 4000px para la vista previa web sin agotar la RAM.
    """
    h, w = classified_array.shape
    step = 2 if max(h, w) > 4000 else 1
    sub_arr = classified_array[::step, ::step]
    sub_h, sub_w = sub_arr.shape

    rgba = np.zeros((sub_h, sub_w, 4), dtype=np.uint8)
    for val_clase, color_rgba in paleta_colores.items():
        mask = (sub_arr == val_clase)
        rgba[mask] = color_rgba

    img = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=4)
    del rgba, sub_arr
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def obtener_raster_bounds_wgs84(window, transform, transformer_to_wgs84: callable) -> list:
    win_bounds = rasterio.windows.bounds(window, transform)
    min_lon, min_lat = transformer_to_wgs84(win_bounds[0], win_bounds[1])
    max_lon, max_lat = transformer_to_wgs84(win_bounds[2], win_bounds[3])
    return [
        round(float(min_lon), 6),
        round(float(min_lat), 6),
        round(float(max_lon), 6),
        round(float(max_lat), 6),
    ]


# =========================================================================
# 📸 FÓRMULA IDÉNTICA AL MAPA BASE: Multiplicador 3.6x + Gamma 1.25
# =========================================================================
def generar_foto_rgb_base64(red_arr, green_arr, blue_arr, satelite="sentinel-2", enhanced=False):
    """
    Genera un JPEG RGB utilizando exactamente la misma calibración del Mapa Base:
    Multiplicador 3.6x + Curva Gamma 1.25 pura.
    Elimina los filtros destructivos de UnsharpMask y Contrast que saturaban de blanco el agua.
    """
    r = np.nan_to_num(red_arr, nan=0.0).astype(np.float32)
    g = np.nan_to_num(green_arr, nan=0.0).astype(np.float32)
    b = np.nan_to_num(blue_arr, nan=0.0).astype(np.float32)

    div_sat = 10000.0 if satelite == "sentinel-2" else 40000.0
    scale = 3.6 if satelite == "sentinel-2" else 4.0

    # 1. Ganancia idéntica a basemap.py
    r_norm = np.clip((r / div_sat) * scale, 0.0, 1.0)
    g_norm = np.clip((g / div_sat) * scale, 0.0, 1.0)
    b_norm = np.clip((b / div_sat) * scale, 0.0, 1.0)

    # 2. Curva Gamma 1.25 que mantiene el color verde natural y sombras del relieve
    gamma = 1.25
    r_out = (np.power(r_norm, 1.0 / gamma) * 255.0).clip(1, 255).astype(np.uint8)
    g_out = (np.power(g_norm, 1.0 / gamma) * 255.0).clip(1, 255).astype(np.uint8)
    b_out = (np.power(b_norm, 1.0 / gamma) * 255.0).clip(1, 255).astype(np.uint8)

    # 3. Guardado en JPEG con calidad fotográfica 88%
    rgb_stack = np.dstack([r_out, g_out, b_out])
    img = Image.fromarray(rgb_stack, mode="RGB")

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def super_resolver_bandas_esa(r, g, b, nir, window_transform, cache_id=None):
    global CACHE_BANDAS_25M
    if g is None or b is None or nir is None or r is None:
        return r, g, b, nir, window_transform, None

    # 1. Caché en RAM local para reutilizar entre NDWI, SDB, NDVI y NDCI
    if cache_id:
        with CACHE_LOCK:
            if cache_id in CACHE_BANDAS_25M:
                item = CACHE_BANDAS_25M[cache_id]
                if time.time() - item["timestamp"] < CACHE_TTL:
                    print(f"⚡ [RAM Cache Hit] Bandas 2.5m reutilizadas para {cache_id}.")
                    return (
                        item["r_25m"],
                        item["g_25m"],
                        item["b_25m"],
                        item["nir_25m"],
                        item["new_transform"],
                        item["foto_rgb_25m"],
                    )
                else:
                    del CACHE_BANDAS_25M[cache_id]

    client = get_storage_client()
    bucket = client.bucket(BUCKET_NAME)
    session_id = str(uuid.uuid4())[:8]
    gcs_in_path = f"temp_sr/input_{session_id}.npz"
    gcs_out_path = f"temp_sr/output_{session_id}.npz"

    try:
        # 2. Subir bandas de 10m a GCS comprimidas
        in_buf = io.BytesIO()
        np.savez_compressed(
            in_buf,
            r=r.astype(np.float32),
            g=g.astype(np.float32),
            b=b.astype(np.float32),
            nir=nir.astype(np.float32),
        )
        in_buf.seek(0)
        bucket.blob(gcs_in_path).upload_from_file(in_buf, content_type="application/octet-stream")

        # 3. Invocar api-vision-engine con el puente GCS
        auth_req = google.auth.transport.requests.Request()
        token = google.oauth2.id_token.fetch_id_token(auth_req, VISION_ENGINE_AUDIENCE)
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        payload = {"gcs_input_path": gcs_in_path, "gcs_output_path": gcs_out_path}

        # Timeout de 1200s (20 minutos) para que la GPU procese ambos modelos (ESA + Real-ESRGAN)
        res = requests.post(VISION_ENGINE_SR_URL, json=payload, headers=headers, timeout=1200)

        if res.status_code == 200:
            data = res.json()
            if data.get("success"):
                # 4. Descargar bandas científicas procesadas a 2.5m desde GCS
                blob_out = bucket.blob(gcs_out_path)
                out_bytes = blob_out.download_as_bytes()
                blob_out.delete()  # Limpieza inmediata de la matriz pesada temporal

                with np.load(io.BytesIO(out_bytes)) as out_data:
                    r_25m = out_data["r"]
                    g_25m = out_data["g"]
                    b_25m = out_data["b"]
                    nir_25m = out_data["nir"]

                # 📸 5. Descargar la fotografía nítida reconstruida por Real-ESRGAN desde GCS
                foto_rgb_25m = None
                gcs_jpg_path = data.get("gcs_jpg_path", gcs_out_path.replace(".npz", ".jpg"))
                blob_jpg = bucket.blob(gcs_jpg_path)
                if blob_jpg.exists():
                    jpg_bytes = blob_jpg.download_as_bytes()
                    blob_jpg.delete()  # Limpieza inmediata de la imagen temporal en GCS
                    foto_rgb_25m = base64.b64encode(jpg_bytes).decode("utf-8")
                else:
                    # Fallback fotográfico si no viniera el JPEG del GAN
                    foto_rgb_25m = generar_foto_rgb_base64(r_25m, g_25m, b_25m, enhanced=True)

                new_transform = window_transform * Affine.scale(0.25, 0.25)

                # 6. Guardar en memoria RAM local para los siguientes índices de la misma escena
                if cache_id:
                    with CACHE_LOCK:
                        if len(CACHE_BANDAS_25M) > 2:
                            CACHE_BANDAS_25M.clear()
                        CACHE_BANDAS_25M[cache_id] = {
                            "r_25m": r_25m,
                            "g_25m": g_25m,
                            "b_25m": b_25m,
                            "nir_25m": nir_25m,
                            "new_transform": new_transform,
                            "foto_rgb_25m": foto_rgb_25m,
                            "timestamp": time.time(),
                        }

                print(f"🚀 [Dual Pipeline GCS] Éxito 2.5m ({r_25m.shape[0]}x{r_25m.shape[1]}).")
                return r_25m, g_25m, b_25m, nir_25m, new_transform, foto_rgb_25m
        else:
            print(f"⚠️ [Vision Engine] HTTP {res.status_code}: {res.text}")

    except Exception as e:
        print(f"⚠️ Error en Puente GCS con Vision Engine: {e}")
        try:
            bucket.blob(gcs_in_path).delete()
        except Exception:
            pass

    # Sistema de respaldo: si falla el motor de IA, usa bandas nativas de 10m
    print("⚠️ [Respaldo] Usando bandas nativas de 10m por fallo en el motor de IA.")
    return r, g, b, nir, window_transform, None