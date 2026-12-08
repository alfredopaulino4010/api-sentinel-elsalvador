import io
import os
import time
import datetime
import base64
import requests
import numpy as np
from PIL import Image
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel
import pyproj
import rasterio
from rasterio.enums import Resampling, ColorInterp
from rasterio.warp import calculate_default_transform, reproject, transform_bounds
from rasterio.windows import Window, from_bounds as window_from_bounds
from shapely.geometry import box, shape
from shapely.ops import transform as shapely_transform
import google.auth.transport.requests
import google.oauth2.id_token

from core.auth import verificar_auth
from core.geometry import (
    extraer_poligonos_validos,
    get_storage_client,
    super_resolver_bandas_esa,
    despertar_gpu_asincrono,
    VISION_ENGINE_AUDIENCE,
    VISION_ENGINE_HEALTH,
    BUCKET_NAME
)

router = APIRouter(prefix="/basemap", tags=["Mapa Base Satelital IA Nacional (XYZ Tiles)"])

ORIGIN_SHIFT = 20037508.342789244

CUADRANTES_NACIONALES = [
    {"id": "sv_15PZR", "bbox": [-90.20, 13.50, -89.50, 14.45]},  # Occidente / Ahuachapán
    {"id": "sv_16PBV", "bbox": [-90.05, 13.45, -89.35, 14.05]},  # Sonsonate / Acajutla
    {"id": "sv_16PBA", "bbox": [-89.45, 13.35, -88.80, 14.10]},  # Central / San Salvador
    {"id": "sv_16PBB", "bbox": [-89.60, 14.05, -88.90, 14.45]},  # Norte / Metapán
    {"id": "sv_16PCV", "bbox": [-88.85, 13.15, -88.10, 13.75]},  # Usulután / Jiquilisco
    {"id": "sv_16PCA", "bbox": [-88.85, 13.65, -88.00, 14.10]},  # San Vicente / San Miguel
    {"id": "sv_16PDV", "bbox": [-88.10, 13.15, -87.65, 13.70]},  # Golfo de Fonseca / La Unión
    {"id": "sv_16PDA", "bbox": [-88.10, 13.65, -87.65, 14.10]},  # La Unión Norte
]


def tile_to_web_mercator_bounds(x: int, y: int, z: int) -> tuple:
    n_tiles = 2 ** z
    tile_size = (2 * ORIGIN_SHIFT) / n_tiles
    minx = -ORIGIN_SHIFT + (x * tile_size)
    maxx = -ORIGIN_SHIFT + ((x + 1) * tile_size)
    maxy = ORIGIN_SHIFT - (y * tile_size)
    miny = ORIGIN_SHIFT - ((y + 1) * tile_size)
    return minx, miny, maxx, maxy


def bboxes_intersect(b1: list, b2: list) -> bool:
    return not (b1[2] < b2[0] or b1[0] > b2[2] or b1[3] < b2[1] or b1[1] > b2[3])


class GenerarMapaBaseRequest(BaseModel):
    anio: int = 2026
    basemap_id: str
    red_url: str
    green_url: str
    blue_url: str
    nir_url: str
    geometry: Optional[Dict[str, Any]] = None
    bbox: Optional[List[float]] = None


class ConstruirMosaicoRequest(BaseModel):
    anio: int
    cuadrantes_ids: List[str]


# =========================================================================
# ⚡ PUENTE INTERNO DE CALENTAMIENTO (WARM-UP DE GPU)
# =========================================================================
@router.get("/warmup")
@router.post("/warmup")
def warmup_gpu_interno(usuario: dict = Depends(verificar_auth)):
    """
    Actúa como puente de red: recibe la solicitud desde Laravel y
    despierta a api-vision-engine por la red interna privada de Google Cloud.
    """
    try:
        auth_req = google.auth.transport.requests.Request()
        token = google.oauth2.id_token.fetch_id_token(auth_req, VISION_ENGINE_AUDIENCE)
        headers = {"Authorization": f"Bearer {token}"}
        
        # Espera hasta 120s a que la GPU arranque en frío y compile los pesos en VRAM
        res = requests.get(VISION_ENGINE_HEALTH, headers=headers, timeout=120)
        
        if res.status_code == 200:
            return {
                "success": True, 
                "message": "GPU NVIDIA L4 despierta y modelos listos en VRAM.",
                "details": res.json()
            }
        return {"success": False, "status": res.status_code, "detail": res.text}
    except Exception as e:
        return {"success": False, "error": str(e)}


# =========================================================================
# 1. GENERACIÓN DE COG 2.5m (CHUNK_SIZE = 2500 CON PISTAS DE AUDITORÍA)
# =========================================================================
@router.post("/generar")
def generar_mapa_base_cog(req: GenerarMapaBaseRequest, usuario: dict = Depends(verificar_auth)):
    t_inicio_total = time.time()
    hora_inicio = datetime.datetime.now().strftime("%H:%M:%S")
    memmap_path = None
    local_tif_path = None

    print(f"\n{'='*70}", flush=True)
    print(f"🛰️  [AUDITORÍA-START] [{hora_inicio}] Iniciando Cuadrante: {req.basemap_id} ({req.anio})", flush=True)
    print(f"{'='*70}", flush=True)

    try:
        gdal_env = rasterio.Env(
            aws_unsigned=True,
            GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
            CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF",
            VSI_CACHE="TRUE",
            GDAL_NUM_THREADS="ALL_CPUS",
            NUM_THREADS="ALL_CPUS"
        )

        with gdal_env:
            with rasterio.open(req.red_url) as src_red, \
                 rasterio.open(req.green_url) as src_green, \
                 rasterio.open(req.blue_url) as src_blue, \
                 rasterio.open(req.nir_url) as src_nir:

                if req.geometry:
                    transformer_to_utm = pyproj.Transformer.from_crs("EPSG:4326", src_red.crs, always_xy=True).transform
                    geom_utm = extraer_poligonos_validos(shapely_transform(transformer_to_utm, shape(req.geometry)))
                    minx, miny, maxx, maxy = geom_utm.bounds
                    inter_minx = max(minx, src_red.bounds.left)
                    inter_miny = max(miny, src_red.bounds.bottom)
                    inter_maxx = min(maxx, src_red.bounds.right)
                    inter_maxy = min(maxy, src_red.bounds.top)
                    full_window = rasterio.windows.from_bounds(inter_minx, inter_miny, inter_maxx, inter_maxy, transform=src_red.transform)
                else:
                    full_window = Window(0, 0, src_red.width, src_red.height)

                full_transform = rasterio.windows.transform(full_window, src_red.transform)
                W_total_10m = int(round(full_window.width))
                H_total_10m = int(round(full_window.height))

                W_total_25m = W_total_10m * 4
                H_total_25m = H_total_10m * 4
                full_transform_25m = full_transform * rasterio.Affine.scale(0.25, 0.25)

                memmap_path = f"/tmp/{req.basemap_id}_utm25m.raw"
                if os.path.exists(memmap_path):
                    os.remove(memmap_path)

                rgba_utm_25m = np.memmap(
                    memmap_path,
                    dtype='uint8',
                    mode='w+',
                    shape=(4, H_total_25m, W_total_25m)
                )
                rgba_utm_25m[:] = 0

                # ⚡ CHUNK_SIZE = 2500 píxeles (~25 km): Reduce llamadas a solo 12-16 por cuadrante
                CHUNK_SIZE = 2500
                y_offsets = list(range(0, H_total_10m, CHUNK_SIZE))
                x_offsets = list(range(0, W_total_10m, CHUNK_SIZE))
                total_bloques = len(y_offsets) * len(x_offsets)

                print(f"📊 [AUDITORÍA-METADATOS] Dimensiones: {W_total_10m}x{H_total_10m} px (10m) ➔ {W_total_25m}x{H_total_25m} px (2.5m)", flush=True)
                print(f"🧩 [AUDITORÍA-BLOQUES] Total a procesar: {total_bloques} bloques (CHUNK_SIZE = {CHUNK_SIZE} px / 25 km)", flush=True)
                print(f"{'-'*70}", flush=True)

                bloques_procesados = 0
                bloques_omitidos = 0
                bloque_idx = 0

                for r_i, y_off in enumerate(y_offsets):
                    for c_i, x_off in enumerate(x_offsets):
                        bloque_idx += 1
                        faltan = total_bloques - bloque_idx
                        t_bloque_inicio = time.time()
                        hora_bloque = datetime.datetime.now().strftime("%H:%M:%S")

                        w_chunk = min(CHUNK_SIZE, W_total_10m - x_off)
                        h_chunk = min(CHUNK_SIZE, H_total_10m - y_off)

                        col_start = int(full_window.col_off + x_off)
                        row_start = int(full_window.row_off + y_off)
                        chunk_win = Window(col_start, row_start, w_chunk, h_chunk)
                        chunk_transform = rasterio.windows.transform(chunk_win, src_red.transform)

                        r = src_red.read(1, window=chunk_win, boundless=True, fill_value=0).astype(np.float32)
                        g = src_green.read(1, window=chunk_win, boundless=True, fill_value=0).astype(np.float32)
                        b = src_blue.read(1, window=chunk_win, boundless=True, fill_value=0).astype(np.float32)
                        nir = src_nir.read(1, window=chunk_win, boundless=True, fill_value=0).astype(np.float32)

                        # Omitir si es océano o espacio vacío
                        if not np.any((r > 0) | (g > 0) | (b > 0)):
                            bloques_omitidos += 1
                            print(f"🌊 [{hora_bloque}] [Bloque {bloque_idx}/{total_bloques}] (Faltan {faltan}) -> Omitido (Océano/Vacío).", flush=True)
                            continue

                        print(f"🚀 [{hora_bloque}] [Bloque {bloque_idx}/{total_bloques}] (Faltan {faltan}) -> Enviando {w_chunk}x{h_chunk} px a GPU...", flush=True)

                        chunk_id = f"{req.basemap_id}_c{r_i}_{c_i}"
                        r_25m, g_25m, b_25m, _, _, foto_rgb_base64 = super_resolver_bandas_esa(
                            r, g, b, nir, chunk_transform, cache_id=chunk_id
                        )

                        target_w_25m = w_chunk * 4
                        target_h_25m = h_chunk * 4

                        if foto_rgb_base64:
                            jpg_b = base64.b64decode(foto_rgb_base64)
                            img_gan = Image.open(io.BytesIO(jpg_b)).convert("RGB")
                            if img_gan.size != (target_w_25m, target_h_25m):
                                img_gan = img_gan.resize((target_w_25m, target_h_25m), Image.BILINEAR)

                            gan_np = np.array(img_gan)
                            r_8u = gan_np[:, :, 0]
                            g_8u = gan_np[:, :, 1]
                            b_8u = gan_np[:, :, 2]
                        else:
                            r_norm = np.clip((r / 10000.0) * 3.6, 0.0, 1.0)
                            g_norm = np.clip((g / 10000.0) * 3.6, 0.0, 1.0)
                            b_norm = np.clip((b / 10000.0) * 3.6, 0.0, 1.0)
                            gamma = 1.25

                            r_raw = (np.power(r_norm, 1.0 / gamma) * 255.0).clip(1, 255).astype(np.uint8)
                            g_raw = (np.power(g_norm, 1.0 / gamma) * 255.0).clip(1, 255).astype(np.uint8)
                            b_raw = (np.power(b_norm, 1.0 / gamma) * 255.0).clip(1, 255).astype(np.uint8)

                            img_fb = Image.fromarray(np.dstack([r_raw, g_raw, b_raw]), mode="RGB")
                            fb_np = np.array(img_fb.resize((target_w_25m, target_h_25m), Image.BILINEAR))

                            r_8u = fb_np[:, :, 0]
                            g_8u = fb_np[:, :, 1]
                            b_8u = fb_np[:, :, 2]

                        alpha_8u = np.where((r_8u > 0) | (g_8u > 0) | (b_8u > 0), 255, 0).astype(np.uint8)

                        y_start_25m = y_off * 4
                        x_start_25m = x_off * 4
                        y_end_25m = y_start_25m + target_h_25m
                        x_end_25m = x_start_25m + target_w_25m

                        rgba_utm_25m[0, y_start_25m:y_end_25m, x_start_25m:x_end_25m] = r_8u
                        rgba_utm_25m[1, y_start_25m:y_end_25m, x_start_25m:x_end_25m] = g_8u
                        rgba_utm_25m[2, y_start_25m:y_end_25m, x_start_25m:x_end_25m] = b_8u
                        rgba_utm_25m[3, y_start_25m:y_end_25m, x_start_25m:x_end_25m] = alpha_8u

                        bloques_procesados += 1
                        t_bloque_total = time.time() - t_bloque_inicio
                        print(f"   ✅ [Bloque {bloque_idx}/{total_bloques}] Estampado en matriz UTM en {t_bloque_total:.2f}s.", flush=True)

                rgba_utm_25m.flush()
                dur_inferencia = time.time() - t_inicio_total
                print(f"\n🎉 [AUDITORÍA-IA] Inferencia completa: {bloques_procesados} bloques procesados ({bloques_omitidos} omitidos) en {dur_inferencia/60:.2f} min.", flush=True)

                # =============================================================
                # 📸 AUDITORÍA: GENERAR Y SUBIR JPEG PANORÁMICO
                # =============================================================
                t_jpg_inicio = time.time()
                client = get_storage_client()
                bucket = client.bucket(BUCKET_NAME)
                gcs_jpg_path = f"basemaps/{req.anio}/{req.basemap_id}.jpg"

                print(f"🖼️  [{datetime.datetime.now().strftime('%H:%M:%S')}] Generando fotografía JPEG panorámica...", flush=True)
                step_jpg = 2 if max(H_total_25m, W_total_25m) > 12000 else 1
                jpg_r = rgba_utm_25m[0, ::step_jpg, ::step_jpg]
                jpg_g = rgba_utm_25m[1, ::step_jpg, ::step_jpg]
                jpg_b = rgba_utm_25m[2, ::step_jpg, ::step_jpg]
                full_img_jpg = Image.fromarray(np.dstack([jpg_r, jpg_g, jpg_b]), mode="RGB")
                buf_jpg = io.BytesIO()
                full_img_jpg.save(buf_jpg, format="JPEG", quality=88, optimize=True)
                jpg_bytes = buf_jpg.getvalue()
                bucket.blob(gcs_jpg_path).upload_from_string(jpg_bytes, content_type="image/jpeg")
                del full_img_jpg, buf_jpg
                print(f"   ✅ JPEG subido a GCS: {gcs_jpg_path} ({len(jpg_bytes)/1024/1024:.2f} MB) en {time.time()-t_jpg_inicio:.2f}s.", flush=True)

                # =============================================================
                # 📦 AUDITORÍA: EMPAQUETADO GEOTIFF COG (ACELERADO zlevel=1)
                # =============================================================
                t_tif_inicio = time.time()
                local_tif_path = f"/tmp/{req.basemap_id}.tif"
                if os.path.exists(local_tif_path):
                    os.remove(local_tif_path)

                hora_tif = datetime.datetime.now().strftime("%H:%M:%S")
                print(f"📦 [{hora_tif}] [AUDITORÍA-EMPAQUETADO] Iniciando escritura GeoTIFF COG acelerada (zlevel=1, num_threads=all_cpus)...", flush=True)

                with rasterio.open(
                    local_tif_path,
                    'w',
                    driver='GTiff',
                    height=H_total_25m,
                    width=W_total_25m,
                    count=4,
                    dtype=rasterio.uint8,
                    crs=src_red.crs,
                    transform=full_transform_25m,
                    tiled=True,
                    blockxsize=256,
                    blockysize=256,
                    compress='deflate',
                    predictor=2,
                    zlevel=1,                # ⚡ zlevel=1: Compresión ultra-rápida (baja de 11 min a ~90s)
                    num_threads='all_cpus',
                    bigtiff='IF_SAFER',
                    photometric='RGB'
                ) as dst_ds:
                    dst_ds.colorinterp = [
                        ColorInterp.red,
                        ColorInterp.green,
                        ColorInterp.blue,
                        ColorInterp.alpha
                    ]

                    for b_i in range(4):
                        dst_ds.write(rgba_utm_25m[b_i], b_i + 1)

                    print(f"   ⚡ [{datetime.datetime.now().strftime('%H:%M:%S')}] Bandas escritas. Construyendo pirámides de resolución (Overviews)...", flush=True)
                    with rasterio.Env(GDAL_NUM_THREADS="ALL_CPUS", COMPRESS_OVERVIEWS="DEFLATE", ZLEVEL_OVERVIEWS="1"):
                        dst_ds.build_overviews([2, 4, 8, 16], Resampling.average)

                dur_empaquetado = time.time() - t_tif_inicio
                peso_tif_mb = os.path.getsize(local_tif_path) / (1024 * 1024)
                print(f"✅ [{datetime.datetime.now().strftime('%H:%M:%S')}] GeoTIFF empaquetado en disco en {dur_empaquetado:.2f}s ({dur_empaquetado/60:.2f} min). Tamaño: {peso_tif_mb:.2f} MB.", flush=True)

                # 🧹 LIBERACIÓN CRÍTICA DE RAM: Eliminar memmap de 7.7 GB antes de subir a GCS
                del rgba_utm_25m
                if os.path.exists(memmap_path):
                    os.remove(memmap_path)
                    print(f"🧹 [MEMORIA LIBERADA] Buffer temporal .raw eliminado de /tmp. RAM restaurada.", flush=True)

                # =============================================================
                # ☁️ AUDITORÍA: SUBIDA EN RÁFAGAS (128 MB) A GOOGLE CLOUD STORAGE
                # =============================================================
                t_subida_inicio = time.time()
                gcs_tif_path = f"basemaps/{req.anio}/{req.basemap_id}.tif"
                print(f"☁️  [{datetime.datetime.now().strftime('%H:%M:%S')}] [AUDITORÍA-SUBIDA] Subiendo {peso_tif_mb:.2f} MB a GCS: {gcs_tif_path}...", flush=True)

                blob_tif = bucket.blob(gcs_tif_path)
                blob_tif.chunk_size = 128 * 1024 * 1024  # 🚀 Ráfagas de 128 MB para subida rápida

                with open(local_tif_path, "rb") as f_tif:
                    blob_tif.upload_from_file(f_tif, content_type="image/tiff")

                dur_subida = time.time() - t_subida_inicio
                velocidad_mb_s = peso_tif_mb / max(dur_subida, 0.1)
                print(f"✅ [{datetime.datetime.now().strftime('%H:%M:%S')}] Subida a GCS finalizada en {dur_subida:.2f}s (Velocidad: {velocidad_mb_s:.2f} MB/s).", flush=True)

                os.remove(local_tif_path)

                t_total_final = time.time() - t_inicio_total
                print(f"{'='*70}", flush=True)
                print(f"🏁 [AUDITORÍA-FINALIZADO] Cuadrante {req.basemap_id} completado con éxito en {t_total_final/60:.2f} minutos.", flush=True)
                print(f"{'='*70}\n", flush=True)

                return {
                    "success": True,
                    "anio": req.anio,
                    "basemap_id": req.basemap_id,
                    "gcs_path": gcs_tif_path,
                    "gcs_jpg_path": gcs_jpg_path,
                    "resolucion": "2.5 metros / píxel",
                    "duracion_minutos": round(t_total_final / 60.0, 2),
                    "crs": str(src_red.crs),
                    "tile_url_template": f"/basemap/tiles/{req.anio}/{req.basemap_id}/{{z}}/{{x}}/{{y}}.webp"
                }

    except Exception as e:
        if memmap_path and os.path.exists(memmap_path):
            os.remove(memmap_path)
        if local_tif_path and os.path.exists(local_tif_path):
            os.remove(local_tif_path)
        print(f"⚠️ [ERROR AUDITORÍA-BASEMAP]: {e}", flush=True)
        raise HTTPException(status_code=500, detail=str(e))


# =========================================================================
# 2. CONSTRUCTOR DE MANIFIESTO NACIONAL
# =========================================================================
@router.post("/construir-mosaico-nacional")
def construir_mosaico_nacional(req: ConstruirMosaicoRequest, usuario: dict = Depends(verificar_auth)):
    mosaico_id = f"el_salvador_{req.anio}"
    return {
        "success": True,
        "anio": req.anio,
        "mosaico_id": mosaico_id,
        "cuadrantes_ensamblados": len(req.cuadrantes_ids),
        "tile_url_template": f"/basemap/tiles/{req.anio}/{mosaico_id}/{{z}}/{{x}}/{{y}}.webp"
    }


# =========================================================================
# 3. PREFLIGHT OPTIONS (CORS)
# =========================================================================
@router.options("/tiles/{rest_of_path:path}")
def options_tiles_cors(rest_of_path: str):
    return Response(
        status_code=200,
        headers={
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "GET, OPTIONS",
            "Access-Control-Allow-Headers": "*",
        }
    )


# =========================================================================
# 4. SERVIDOR DE TESELAS DINÁMICAS (LOD Y REPROYECCIÓN SIN HUECOS)
# =========================================================================
def servir_tesela_binaria(anio: int, basemap_id: str, z: int, x: int, y: int, formato: str = "webp"):
    media_type = "image/webp" if formato == "webp" else "image/png"
    CORS_HEADERS = {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "GET, OPTIONS",
        "Access-Control-Allow-Headers": "*",
        "Cache-Control": "public, max-age=86400, immutable"
    }

    transparent_buf = io.BytesIO()
    Image.new("RGBA", (256, 256), (0, 0, 0, 0)).save(transparent_buf, format=formato.upper())
    transparent_bytes = transparent_buf.getvalue()

    if z < 7:
        return Response(content=transparent_bytes, media_type=media_type, headers=CORS_HEADERS)

    tile_minx, tile_miny, tile_maxx, tile_maxy = tile_to_web_mercator_bounds(x, y, z)
    tile_dst_transform = rasterio.transform.from_bounds(tile_minx, tile_miny, tile_maxx, tile_maxy, 256, 256)

    t_3857_to_wgs84 = pyproj.Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True).transform
    tile_wgs_minx, tile_wgs_miny = t_3857_to_wgs84(tile_minx, tile_miny)
    tile_wgs_maxx, tile_wgs_maxy = t_3857_to_wgs84(tile_maxx, tile_maxy)
    tile_bbox = [tile_wgs_minx, tile_wgs_miny, tile_wgs_maxx, tile_wgs_maxy]

    if not bboxes_intersect(tile_bbox, [-90.25, 13.05, -87.60, 14.55]):
        return Response(content=transparent_bytes, media_type=media_type, headers=CORS_HEADERS)

    cuadrantes_a_consultar = []
    if basemap_id.startswith("el_salvador"):
        for c in CUADRANTES_NACIONALES:
            if bboxes_intersect(tile_bbox, c["bbox"]):
                cuadrantes_a_consultar.append(f"{c['id']}_{anio}")
    else:
        cuadrantes_a_consultar.append(basemap_id)

    if not cuadrantes_a_consultar:
        return Response(content=transparent_bytes, media_type=media_type, headers=CORS_HEADERS)

    composite_tile = np.zeros((4, 256, 256), dtype=np.uint8)

    gdal_env = rasterio.Env(
        aws_unsigned=True,
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        VSI_CACHE="TRUE",
        VSI_CACHE_SIZE="67108864",
        GDAL_HTTP_TIMEOUT="15"
    )

    try:
        with gdal_env:
            for cid in cuadrantes_a_consultar:
                gcs_uri = f"/vsigs/{BUCKET_NAME}/basemaps/{anio}/{cid}.tif"
                try:
                    with rasterio.open(gcs_uri) as src:
                        src_bounds_3857 = transform_bounds(src.crs, "EPSG:3857", *src.bounds)
                        if (tile_maxx < src_bounds_3857[0] or tile_minx > src_bounds_3857[2] or 
                            tile_maxy < src_bounds_3857[1] or tile_miny > src_bounds_3857[3]):
                            continue

                        quad_tile = np.zeros((4, 256, 256), dtype=np.uint8)
                        for b_idx in range(1, 5):
                            reproject(
                                source=rasterio.band(src, b_idx),
                                destination=quad_tile[b_idx - 1],
                                dst_transform=tile_dst_transform,
                                dst_crs="EPSG:3857",
                                resampling=Resampling.bilinear if b_idx < 4 else Resampling.nearest
                            )

                        mask_valid = quad_tile[3] > 10
                        stamp_mask = mask_valid & (composite_tile[3] == 0)
                        for b_i in range(4):
                            composite_tile[b_i][stamp_mask] = quad_tile[b_i][stamp_mask]

                except Exception:
                    continue

        if np.all(composite_tile[3] == 0):
            return Response(content=transparent_bytes, media_type=media_type, headers=CORS_HEADERS)

        rgba = np.transpose(composite_tile, (1, 2, 0))
        img = Image.fromarray(rgba, mode="RGBA")

        out_io = io.BytesIO()
        if formato == "webp":
            img.save(out_io, format="WEBP", quality=85, method=2)
        else:
            img.save(out_io, format="PNG", compress_level=1)

        return Response(content=out_io.getvalue(), media_type=media_type, headers=CORS_HEADERS)

    except Exception:
        return Response(content=transparent_bytes, media_type=media_type, headers=CORS_HEADERS)


@router.get("/tiles/{anio}/{basemap_id}/{z}/{x}/{y}.webp")
def get_xyz_tile_webp(anio: int, basemap_id: str, z: int, x: int, y: int):
    return servir_tesela_binaria(anio, basemap_id, z, x, y, formato="webp")


@router.get("/tiles/{anio}/{basemap_id}/{z}/{x}/{y}.png")
def get_xyz_tile_png(anio: int, basemap_id: str, z: int, x: int, y: int):
    return servir_tesela_binaria(anio, basemap_id, z, x, y, formato="png")