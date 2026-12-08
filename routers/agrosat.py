import base64
import calendar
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
from rasterio.features import geometry_mask
from rasterio.warp import reproject
from rasterio.windows import from_bounds
import requests
from shapely.geometry import Polygon, mapping

router = APIRouter(
    prefix="/agrosat",
    tags=["AGROSAT - Fenologia 12 Meses y Salud de Cultivos a 2.5m IA (OpenSR + Real-ESRGAN)"],
)

STAC_SENTINEL_URL = "https://earth-search.aws.element84.com/v1"
NOMBRES_MESES = ("Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic")


def item_at(seq, idx):
    return seq.__getitem__(idx)


def sub_str(texto: str, ini: int, fin: Optional[int] = None) -> str:
    return texto.__getitem__(slice(ini, fin))


class AgroSatPoolRequest(BaseModel):
    codigo_lote: str
    latitud: float
    longitud: float
    rings: Optional[List[List[List[float]]]] = None
    modo: str = "12_meses"
    fecha_fin: Optional[str] = None
    radio_ventana_m: float = 500.0
    usar_super_resolucion: bool = True
    incluir_base64: bool = True
    fechas_existentes: List[str] = []


class AreaZonaInput(BaseModel):
    id: str
    clave_catastral: str
    rings: List[List[List[float]]]


class AgroSatZonaRequest(BaseModel):
    areas: List[AreaZonaInput]
    fecha_fin: Optional[str] = None
    usar_super_resolucion: bool = True
    incluir_base64: bool = True


def _asegurar_vision_engine_listo(max_espera_seg: int = 150) -> bool:
    inicio = time.time()
    while (time.time() - inicio) < max_espera_seg:
        try:
            auth_req = google.auth.transport.requests.Request()
            token = google.oauth2.id_token.fetch_id_token(auth_req, VISION_ENGINE_AUDIENCE)
            res = requests.get(
                VISION_ENGINE_HEALTH,
                headers={"Authorization": "Bearer " + str(token)},
                timeout=60,
            )
            if res.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(4)
    return False


def _calcular_offset_boa_sentinel2(props: dict) -> float:
    if bool(props.get("earthsearch:boa_offset_applied", False)):
        return 0.0
    baseline = str(props.get("s2:processing_baseline", "00.00"))
    return 1000.0 if baseline >= "04.00" else 0.0


def _generar_ventanas_12_meses(fecha_hasta: datetime.date) -> list:
    ventanas = []
    y, m = fecha_hasta.year, fecha_hasta.month
    for _ in range(12):
        _, ultimo_dia = calendar.monthrange(y, m)
        dia_fin = min(ultimo_dia, fecha_hasta.day) if (y == fecha_hasta.year and m == fecha_hasta.month) else ultimo_dia
        ym_key = str(y) + "-" + str(m).zfill(2)
        mes_txt = item_at(NOMBRES_MESES, m - 1)
        anio_corto = sub_str(str(y), 2, 4)
        ventanas.append({
            "ym_key": ym_key,
            "year": y,
            "month": m,
            "month_label": mes_txt + " " + anio_corto,
            "start_date": ym_key + "-01",
            "end_date": ym_key + "-" + str(dia_fin).zfill(2),
        })
        m -= 1
        if m == 0:
            m = 12
            y -= 1
    ventanas.reverse()
    return ventanas


def _generar_rgb_real_reflectancia(r_refl: np.ndarray, g_refl: np.ndarray, b_refl: np.ndarray) -> np.ndarray:
    gamma = 1.25
    return np.dstack((
        (np.power(np.clip(r_refl * 3.6, 0.0, 1.0), 1.0 / gamma) * 255.0).clip(0, 255).astype(np.uint8),
        (np.power(np.clip(g_refl * 3.6, 0.0, 1.0), 1.0 / gamma) * 255.0).clip(0, 255).astype(np.uint8),
        (np.power(np.clip(b_refl * 3.6, 0.0, 1.0), 1.0 / gamma) * 255.0).clip(0, 255).astype(np.uint8),
    ))


def _generar_swir_real_reflectancia(s22_refl: np.ndarray, n_refl: np.ndarray, r_refl: np.ndarray) -> np.ndarray:
    gamma = 1.20
    return np.dstack((
        (np.power(np.clip(s22_refl * 2.8, 0.0, 1.0), 1.0 / gamma) * 255.0).clip(0, 255).astype(np.uint8),
        (np.power(np.clip(n_refl * 2.6, 0.0, 1.0), 1.0 / gamma) * 255.0).clip(0, 255).astype(np.uint8),
        (np.power(np.clip(r_refl * 3.2, 0.0, 1.0), 1.0 / gamma) * 255.0).clip(0, 255).astype(np.uint8),
    ))


def _generar_semaforo_ndvi_real(rgb_u8: np.ndarray, ndvi: np.ndarray, es_nube: np.ndarray, mask_poly: Optional[np.ndarray] = None) -> np.ndarray:
    out = (rgb_u8.astype(np.float32) * 0.52).astype(np.uint8)
    zona_eval = (~es_nube) if mask_poly is None else (mask_poly & (~es_nube))
    out[zona_eval & (ndvi >= 0.52)] = (30, 215, 96)
    out[zona_eval & (ndvi >= 0.34) & (ndvi < 0.52)] = (255, 193, 7)
    out[zona_eval & (ndvi < 0.34)] = (244, 67, 54)
    m_nube = es_nube if mask_poly is None else (mask_poly & es_nube)
    out[m_nube] = (148, 163, 184)
    return out


def _recortar_y_estampar_png(
    arr_u8: np.ndarray,
    rings_utm: Optional[List[tuple]],
    win_bounds_utm: tuple,
    crop_bounds_utm: tuple,
    size_out: int = 640,
) -> bytes:
    H, W, _ = arr_u8.shape
    w_minx, w_miny, w_maxx, w_maxy = win_bounds_utm
    c_minx, c_miny, c_maxx, c_maxy = crop_bounds_utm

    c0 = int(np.clip(((c_minx - w_minx) / max(w_maxx - w_minx, 1.0)) * W, 0, max(0, W - 2)))
    c1 = int(np.clip(((c_maxx - w_minx) / max(w_maxx - w_minx, 1.0)) * W, c0 + 1, W))
    r0 = int(np.clip(((w_maxy - c_maxy) / max(w_maxy - w_miny, 1.0)) * H, 0, max(0, H - 2)))
    r1 = int(np.clip(((w_maxy - c_miny) / max(w_maxy - w_miny, 1.0)) * H, r0 + 1, H))

    sub_arr = arr_u8[r0:r1, c0:c1]
    img = Image.fromarray(sub_arr, mode="RGB")
    if img.size != (size_out, size_out):
        img = img.resize((size_out, size_out), Image.BICUBIC)

    draw = ImageDraw.Draw(img)
    if rings_utm and len(rings_utm) >= 3:
        pts_px = []
        for ux, uy in rings_utm:
            px = int(np.clip(((ux - c_minx) / max(c_maxx - c_minx, 1.0)) * size_out, 2, size_out - 3))
            py = int(np.clip(((c_maxy - uy) / max(c_maxy - c_miny, 1.0)) * size_out, 2, size_out - 3))
            pts_px.append((px, py))
        draw.line(pts_px + list((item_at(pts_px, 0),)), fill=(0, 255, 255), width=3)

    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=3)
    return buf.getvalue()


def _leer_cubo_sentinel2_ventana(
    item,
    minx_u: float,
    miny_u: float,
    maxx_u: float,
    maxy_u: float,
    aplicar_sr_25m: bool = True,
    cache_tag: str = "",
) -> Optional[dict]:
    assets = item.assets
    red_href = assets["red"].href if "red" in assets else None
    green_href = assets["green"].href if "green" in assets else None
    blue_href = assets["blue"].href if "blue" in assets else None
    nir_href = assets["nir"].href if "nir" in assets else None
    re1_href = assets["rededge1"].href if "rededge1" in assets else None
    swir16_href = assets["swir16"].href if "swir16" in assets else None
    swir22_href = assets["swir22"].href if "swir22" in assets else swir16_href
    scl_href = assets["scl"].href if "scl" in assets else None

    if not (red_href and green_href and blue_href and nir_href and swir22_href):
        return None

    offset_dn = _calcular_offset_boa_sentinel2(item.properties)

    with rasterio.open(red_href) as src_r:
        crs_utm = src_r.crs
        win_10m = from_bounds(minx_u, miny_u, maxx_u, maxy_u, transform=src_r.transform)
        win_transform = rasterio.windows.transform(win_10m, src_r.transform)
        red = src_r.read(1, window=win_10m, boundless=True, fill_value=0).astype(np.float32)

        h_red, w_red = red.shape
        if h_red < 8 or w_red < 8 or not np.any(red > 0) or float(np.mean(red <= 0)) > 0.50:
            return None

        with rasterio.open(green_href) as src_g, rasterio.open(blue_href) as src_b, rasterio.open(nir_href) as src_n:
            green = src_g.read(1, window=win_10m, boundless=True, fill_value=0).astype(np.float32)
            blue = src_b.read(1, window=win_10m, boundless=True, fill_value=0).astype(np.float32)
            nir = src_n.read(1, window=win_10m, boundless=True, fill_value=0).astype(np.float32)

        # Enviar bandas crudas originales a super_resolver_bandas_esa tal como espera api-vision-engine (OpenSR + Real-ESRGAN)
        foto_gan_b64 = None
        resolucion_etiqueta = "10m Nativo"
        if aplicar_sr_25m:
            red_sr, green_sr, blue_sr, nir_sr, win_tr_sr, foto_gan_b64 = super_resolver_bandas_esa(
                red, green, blue, nir, win_transform, cache_id=cache_tag
            )
            h_sr, _ = red_sr.shape
            if h_sr > h_red:
                red, green, blue, nir = red_sr, green_sr, blue_sr, nir_sr
                win_transform = win_tr_sr
                resolucion_etiqueta = "2.5m IA (OpenSR + Real-ESRGAN)"

        out_shape = red.shape
        h_out, w_out = out_shape

        def _leer_y_reproyectar_20m(href_banda: Optional[str], metodo_resampling) -> Optional[np.ndarray]:
            if not href_banda:
                return None
            with rasterio.open(href_banda) as src_20:
                w20 = from_bounds(minx_u, miny_u, maxx_u, maxy_u, transform=src_20.transform)
                raw_20 = src_20.read(1, window=w20, boundless=True, fill_value=0).astype(np.float32)
                tr_20 = rasterio.windows.transform(w20, src_20.transform)
                dst_out = np.zeros(out_shape, dtype=np.float32)
                reproject(
                    source=raw_20,
                    destination=dst_out,
                    src_transform=tr_20,
                    src_crs=src_20.crs,
                    dst_transform=win_transform,
                    dst_crs=crs_utm,
                    resampling=metodo_resampling,
                )
                return dst_out

        swir22 = _leer_y_reproyectar_20m(swir22_href, Resampling.cubic)
        swir16 = _leer_y_reproyectar_20m(swir16_href, Resampling.cubic)
        if swir16 is None:
            swir16 = swir22
        rededge1 = _leer_y_reproyectar_20m(re1_href, Resampling.cubic)
        scl_arr = _leer_y_reproyectar_20m(scl_href, Resampling.nearest)

    r_refl = np.clip((red - offset_dn) / 10000.0, 0.0001, 1.0)
    g_refl = np.clip((green - offset_dn) / 10000.0, 0.0001, 1.0)
    b_refl = np.clip((blue - offset_dn) / 10000.0, 0.0001, 1.0)
    n_refl = np.clip((nir - offset_dn) / 10000.0, 0.0001, 1.0)
    s16_refl = np.clip((swir16 - offset_dn) / 10000.0, 0.0001, 1.0)
    s22_refl = np.clip((swir22 - offset_dn) / 10000.0, 0.0001, 1.0)
    re1_refl = np.clip((rededge1 - offset_dn) / 10000.0, 0.0001, 1.0) if rededge1 is not None else None

    if scl_arr is not None:
        scl_int = np.rint(scl_arr).astype(np.int16)
        es_nube = np.isin(scl_int, (0, 1, 3, 8, 9, 10))
    else:
        es_nube = ((b_refl > 0.26) & (r_refl > 0.26) & (g_refl > 0.26)) | (red <= 0)

    np.seterr(divide="ignore", invalid="ignore")
    ndvi = np.where((n_refl + r_refl) > 1e-4, (n_refl - r_refl) / (n_refl + r_refl), 0.0)
    savi = np.where((n_refl + r_refl + 0.5) > 1e-4, ((n_refl - r_refl) / (n_refl + r_refl + 0.5)) * 1.5, 0.0)
    evi_den = n_refl + 6.0 * r_refl - 7.5 * b_refl + 1.0
    evi = np.clip(np.where(np.abs(evi_den) > 1e-3, 2.5 * ((n_refl - r_refl) / evi_den), 0.0), -1.0, 1.0)
    ndre = np.where((n_refl + re1_refl) > 1e-4, (n_refl - re1_refl) / (n_refl + re1_refl), 0.0) if re1_refl is not None else np.zeros_like(ndvi)
    ndmi = np.where((n_refl + s16_refl) > 1e-4, (n_refl - s16_refl) / (n_refl + s16_refl), 0.0)
    nbr = np.where((n_refl + s22_refl) > 1e-4, (n_refl - s22_refl) / (n_refl + s22_refl), 0.0)
    bsi_den = s16_refl + r_refl + n_refl + b_refl
    bsi = np.where(bsi_den > 1e-4, ((s16_refl + r_refl) - (n_refl + b_refl)) / bsi_den, 0.0)

    if foto_gan_b64:
        try:
            gan_img = Image.open(io.BytesIO(base64.b64decode(foto_gan_b64))).convert("RGB")
            if gan_img.size != (w_out, h_out):
                gan_img = gan_img.resize((w_out, h_out), Image.BICUBIC)
            rgb_u8 = np.array(gan_img, dtype=np.uint8)
        except Exception:
            rgb_u8 = _generar_rgb_real_reflectancia(r_refl, g_refl, b_refl)
    else:
        rgb_u8 = _generar_rgb_real_reflectancia(r_refl, g_refl, b_refl)

    swir_u8 = _generar_swir_real_reflectancia(s22_refl, n_refl, r_refl)

    return {
        "crs": crs_utm,
        "win_transform": win_transform,
        "win_bounds_utm": (minx_u, miny_u, maxx_u, maxy_u),
        "out_shape": out_shape,
        "resolucion_etiqueta": resolucion_etiqueta,
        "r_refl": r_refl,
        "g_refl": g_refl,
        "b_refl": b_refl,
        "n_refl": n_refl,
        "s16_refl": s16_refl,
        "s22_refl": s22_refl,
        "has_rededge": bool(re1_refl is not None),
        "es_nube": es_nube,
        "nubosidad_local_pct": round(float(np.mean(es_nube)) * 100.0, 1),
        "ndvi": ndvi,
        "ndre": ndre,
        "evi": evi,
        "savi": savi,
        "ndmi": ndmi,
        "nbr": nbr,
        "bsi": bsi,
        "rgb_u8": rgb_u8,
        "swir_u8": swir_u8,
    }


@router.post("/analizar-zona-multitemporal")
@router.post("/analizar-zona-multitemporal/")
def analizar_zona_multitemporal_sentinel2(
    req: AgroSatZonaRequest,
    usuario: dict = Depends(verificar_auth),
):
    if not req.areas:
        raise HTTPException(status_code=400, detail="No se enviaron parcelas de Catastro para analizar.")

    try:
        fecha_hasta = (
            datetime.date.fromisoformat(sub_str(req.fecha_fin, 0, 10))
            if req.fecha_fin
            else datetime.date.today()
        )
        ventanas = _generar_ventanas_12_meses(fecha_hasta)
        primera_vent = item_at(ventanas, 0)
        ultima_vent = item_at(ventanas, -1)

        all_lons, all_lats = [], []
        for area in req.areas:
            for pt in item_at(area.rings, 0):
                all_lons.append(float(item_at(pt, 0)))
                all_lats.append(float(item_at(pt, 1)))

        min_lon, max_lon = min(all_lons), max(all_lons)
        min_lat, max_lat = min(all_lats), max(all_lats)
        bbox_wgs84 = list((min_lon - 0.008, min_lat - 0.008, max_lon + 0.008, max_lat + 0.008))

        client = Client.open(STAC_SENTINEL_URL)
        rango_dt = primera_vent["start_date"] + "T00:00:00Z/" + ultima_vent["end_date"] + "T23:59:59Z"
        search = client.search(
            collections=list(("sentinel-2-l2a",)),
            bbox=bbox_wgs84,
            datetime=rango_dt,
            max_items=250,
            limit=250,
        )

        items = list(search.item_collection())
        if not items:
            raise HTTPException(status_code=404, detail="No se encontraron escenas Sentinel-2 L2A para la zona.")

        candidatos_por_mes = {}
        for it in items:
            dt_full = it.properties.get("datetime") or ""
            dt_str = sub_str(dt_full, 0, 10)
            if not dt_str:
                continue
            ym = sub_str(dt_str, 0, 7)
            nubes_meta = float(it.properties.get("eo:cloud_cover", 100.0))
            if ym not in candidatos_por_mes:
                candidatos_por_mes[ym] = []
            candidatos_por_mes[ym].append((nubes_meta, dt_str, it))

        for ym in candidatos_por_mes:
            candidatos_por_mes[ym].sort(key=lambda tupla_c: (item_at(tupla_c, 0), item_at(tupla_c, 1)))

        gpu_sr_disponible = False
        if req.usar_super_resolucion:
            gpu_sr_disponible = _asegurar_vision_engine_listo(max_espera_seg=150)

        gdal_env = rasterio.Env(
            aws_unsigned=True,
            GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
            CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF",
            GDAL_HTTP_TIMEOUT="60",
            VSI_CACHE="TRUE",
        )

        cubos_mensuales = []

        with gdal_env:
            crs_ref = None
            for it_probe in item_at(items, slice(0, 5)):
                if "red" in it_probe.assets:
                    with rasterio.open(it_probe.assets["red"].href) as src_probe:
                        crs_ref = src_probe.crs
                        break
            if crs_ref is None:
                raise HTTPException(status_code=500, detail="No se pudo determinar el CRS UTM de la escena.")

            to_utm = pyproj.Transformer.from_crs("EPSG:4326", crs_ref, always_xy=True).transform

            areas_utm = []
            u_lons_all, u_lats_all = [], []
            for area in req.areas:
                anillo_ext = item_at(area.rings, 0)
                pts_u = [to_utm(float(item_at(pt, 0)), float(item_at(pt, 1))) for pt in anillo_ext]
                for ux, uy in pts_u:
                    u_lons_all.append(ux)
                    u_lats_all.append(uy)
                areas_utm.append({
                    "id": area.id,
                    "clave_catastral": area.clave_catastral,
                    "rings_utm": pts_u,
                })

            pad_m = 320.0
            m_minx = min(u_lons_all) - pad_m
            m_miny = min(u_lats_all) - pad_m
            m_maxx = max(u_lons_all) + pad_m
            m_maxy = max(u_lats_all) + pad_m

            for vent in ventanas:
                ym = vent["ym_key"]
                cands = candidatos_por_mes.get(ym, [])
                if not cands:
                    continue

                mejor_cubo = None
                for _, dt_str, item_cand in item_at(cands, slice(0, 3)):
                    try:
                        if "red" in item_cand.assets:
                            with rasterio.open(item_cand.assets["red"].href) as s_chk:
                                if s_chk.crs != crs_ref:
                                    continue
                        tag_sr = "agrosat25m_" + str(int(m_minx)) + "_" + str(int(m_miny)) + "_" + dt_str
                        cubo = _leer_cubo_sentinel2_ventana(
                            item_cand,
                            m_minx,
                            m_miny,
                            m_maxx,
                            m_maxy,
                            aplicar_sr_25m=gpu_sr_disponible,
                            cache_tag=tag_sr,
                        )
                        if cubo is None:
                            continue
                        cubo["fecha"] = dt_str
                        cubo["month_label"] = vent["month_label"]
                        cubo["month_num"] = vent["month"]
                        cubo["year_num"] = vent["year"]
                        cubo["escena_id"] = item_cand.id
                        cubo["plataforma"] = (
                            str(item_cand.properties.get("platform", "SENTINEL-2")).upper()
                            + " (" + cubo["resolucion_etiqueta"] + ")"
                        )

                        if mejor_cubo is None or cubo["nubosidad_local_pct"] < mejor_cubo["nubosidad_local_pct"]:
                            mejor_cubo = cubo

                        if cubo["nubosidad_local_pct"] <= 20.0:
                            break
                    except Exception:
                        continue

                if mejor_cubo is not None:
                    cubos_mensuales.append(mejor_cubo)

        if not cubos_mensuales:
            raise HTTPException(status_code=404, detail="No se lograron extraer ventanas validas de Sentinel-2.")

        cubos_ordenados_ref = sorted(
            cubos_mensuales,
            key=lambda c: (0 if c["nubosidad_local_pct"] <= 22.0 else 1, c["nubosidad_local_pct"], -int(c["fecha"].replace("-", ""))),
        )
        cubo_referencia_optica = item_at(cubos_ordenados_ref, 0)

        mosaico_img = Image.fromarray(cubo_referencia_optica["rgb_u8"], mode="RGB").resize((640, 640), Image.BICUBIC)
        draw_m = ImageDraw.Draw(mosaico_img)
        w_minx, w_miny, w_maxx, w_maxy = cubo_referencia_optica["win_bounds_utm"]
        for idx_a, a_u in enumerate(areas_utm):
            pts_m = []
            for ux, uy in a_u["rings_utm"]:
                px = int(np.clip(((ux - w_minx) / max(w_maxx - w_minx, 1.0)) * 640, 2, 637))
                py = int(np.clip(((w_maxy - uy) / max(w_maxy - w_miny, 1.0)) * 640, 2, 637))
                pts_m.append((px, py))
            if len(pts_m) >= 3:
                draw_m.line(pts_m + list((item_at(pts_m, 0),)), fill=(0, 255, 255), width=2)
                cx_p = int(np.mean([px_i for px_i, _ in pts_m]))
                cy_p = int(np.mean([py_i for _, py_i in pts_m]))
                draw_m.text((cx_p - 5, cy_p - 5), str(idx_a + 1), fill=(255, 255, 0))

        buf_mos = io.BytesIO()
        mosaico_img.save(buf_mos, format="JPEG", quality=88, optimize=True)
        mosaico_contexto_b64 = base64.b64encode(buf_mos.getvalue()).decode("ascii")

        resultados_por_area = {}

        for a_u in areas_utm:
            aid = a_u["id"]
            rings_u = a_u["rings_utm"]
            poly_u = Polygon(rings_u)
            cx_poly, cy_poly = poly_u.centroid.x, poly_u.centroid.y
            ux_list = [ux_i for ux_i, _ in rings_u]
            uy_list = [uy_i for _, uy_i in rings_u]
            ancho_a = max(ux_list) - min(ux_list)
            alto_a = max(uy_list) - min(uy_list)
            # Ventana cuadrada con radio minimo de 275m (550m x 550m = 220x220 px reales a 2.5m) para nitidez optima
            radio_crop = float(np.clip(max(ancho_a, alto_a) * 0.85, 275.0, 1200.0))
            crop_bounds = (
                max(m_minx, cx_poly - radio_crop),
                max(m_miny, cy_poly - radio_crop),
                min(m_maxx, cx_poly + radio_crop),
                min(m_maxy, cy_poly + radio_crop),
            )

            capturas_area = []
            quema_detectada = False
            fecha_quema = None
            prev_ndvi_limpio = None

            for cubo in cubos_mensuales:
                out_shape = cubo["out_shape"]
                h_sh, w_sh = out_shape
                win_tr = cubo["win_transform"]
                mask_geom = ~geometry_mask(list((mapping(poly_u),)), out_shape=out_shape, transform=win_tr, invert=False)
                if np.sum(mask_geom) < 1:
                    col_i = int(np.clip((cx_poly - win_tr.c) / win_tr.a, 0, w_sh - 1))
                    row_i = int(np.clip((cy_poly - win_tr.f) / win_tr.e, 0, h_sh - 1))
                    mask_geom[row_i, col_i] = True

                nubosidad_area_pct = round(float(np.mean(cubo["es_nube"][mask_geom])) * 100.0, 1)
                mask_limpia = mask_geom & (~cubo["es_nube"])
                nublado_severo = bool(np.sum(mask_limpia) < 1 or nubosidad_area_pct > 75.0)

                if not nublado_severo:
                    v_ndvi = round(float(np.mean(cubo["ndvi"][mask_limpia])), 3)
                    v_ndre = round(float(np.mean(cubo["ndre"][mask_limpia])), 3) if cubo["has_rededge"] else None
                    v_evi = round(float(np.mean(cubo["evi"][mask_limpia])), 3)
                    v_savi = round(float(np.mean(cubo["savi"][mask_limpia])), 3)
                    v_ndmi = round(float(np.mean(cubo["ndmi"][mask_limpia])), 3)
                    v_nbr = round(float(np.mean(cubo["nbr"][mask_limpia])), 3)
                    v_bsi = round(float(np.mean(cubo["bsi"][mask_limpia])), 3)

                    vals_n = cubo["ndvi"][mask_limpia]
                    cv_pct = round((float(np.std(vals_n)) / max(abs(float(np.mean(vals_n))), 0.12)) * 100.0, 1)
                    unif_pct = round(float(np.clip(100.0 - cv_pct * 1.4, 15.0, 99.0)), 1)
                    p_opt = round(float(np.mean(vals_n >= 0.52)) * 100.0, 1)
                    p_mod = round(float(np.mean((vals_n >= 0.34) & (vals_n < 0.52))) * 100.0, 1)
                    p_crit = round(max(0.0, 100.0 - p_opt - p_mod), 1)

                    s22_m = float(np.mean(cubo["s22_refl"][mask_limpia]))
                    nir_m = float(np.mean(cubo["n_refl"][mask_limpia]))
                    if prev_ndvi_limpio is not None and (prev_ndvi_limpio - v_ndvi) >= 0.18 and v_nbr <= -0.06 and s22_m > nir_m:
                        quema_detectada = True
                        fecha_quema = cubo["fecha"]
                    prev_ndvi_limpio = v_ndvi
                else:
                    v_ndvi, v_ndre, v_evi, v_savi, v_ndmi, v_nbr, v_bsi = None, None, None, None, None, None, None
                    p_opt, p_mod, p_crit, unif_pct, cv_pct = None, None, None, None, None

                semaforo_u8 = _generar_semaforo_ndvi_real(cubo["rgb_u8"], cubo["ndvi"], cubo["es_nube"], mask_geom)

                urls_cap = {}
                if req.incluir_base64:
                    png_rgb = _recortar_y_estampar_png(cubo["rgb_u8"], rings_u, cubo["win_bounds_utm"], crop_bounds, 640)
                    png_swir = _recortar_y_estampar_png(cubo["swir_u8"], rings_u, cubo["win_bounds_utm"], crop_bounds, 640)
                    png_sem = _recortar_y_estampar_png(semaforo_u8, rings_u, cubo["win_bounds_utm"], crop_bounds, 640)
                    urls_cap = {
                        "rgb": "data:image/png;base64," + base64.b64encode(png_rgb).decode("ascii"),
                        "swir": "data:image/png;base64," + base64.b64encode(png_swir).decode("ascii"),
                        "nbr": "data:image/png;base64," + base64.b64encode(png_sem).decode("ascii"),
                    }

                capturas_area.append({
                    "fecha": cubo["fecha"],
                    "month_label": cubo["month_label"],
                    "month_num": cubo["month_num"],
                    "year_num": cubo["year_num"],
                    "escena_id": cubo["escena_id"],
                    "plataforma": cubo["plataforma"],
                    "nubosidad_pct": nubosidad_area_pct,
                    "nublado_severo": nublado_severo,
                    "ndvi": v_ndvi,
                    "ndre": v_ndre,
                    "evi": v_evi,
                    "savi": v_savi,
                    "ndmi": v_ndmi,
                    "nbr": v_nbr,
                    "bsi": v_bsi,
                    "salud_lote": None if nublado_severo else {
                        "optimo_pct": p_opt,
                        "moderado_pct": p_mod,
                        "critico_pct": p_crit,
                        "uniformidad_pct": unif_pct,
                        "cv_pct": cv_pct,
                    },
                    "urls": urls_cap,
                })

            out_sh_ref = cubo_referencia_optica["out_shape"]
            tr_ref = cubo_referencia_optica["win_transform"]
            m_ref = ~geometry_mask(list((mapping(poly_u),)), out_shape=out_sh_ref, transform=tr_ref, invert=False)
            m_ref_limpia = m_ref & (~cubo_referencia_optica["es_nube"])
            if np.sum(m_ref_limpia) < 1:
                m_ref_limpia = m_ref if np.sum(m_ref) >= 1 else np.ones(out_sh_ref, dtype=bool)

            R_p = cubo_referencia_optica["r_refl"][m_ref_limpia] * 3.2
            G_p = cubo_referencia_optica["g_refl"][m_ref_limpia] * 3.2
            B_p = cubo_referencia_optica["b_refl"][m_ref_limpia] * 3.2
            luma_p = 0.299 * R_p + 0.587 * G_p + 0.114 * B_p
            exg_p = 2.0 * G_p - R_p - B_p
            sat_p = np.maximum(np.maximum(R_p, G_p), B_p) - np.minimum(np.minimum(R_p, G_p), B_p)
            bsi_p = cubo_referencia_optica["bsi"][m_ref_limpia]

            resultados_por_area[aid] = {
                "quema_detectada": quema_detectada,
                "fecha_quema": fecha_quema,
                "metricas_superficie_s2": {
                    "fecha_escena_optica": cubo_referencia_optica["fecha"],
                    "resolucion": cubo_referencia_optica["resolucion_etiqueta"],
                    "exg": round(float(np.mean(exg_p)), 4),
                    "luma": round(float(np.mean(luma_p)), 4),
                    "luma_std": round(float(np.std(luma_p)), 4),
                    "row_texture": round(float(np.std(exg_p)), 4),
                    "soil_ratio": round(float(np.mean(bsi_p > 0.06)), 3),
                    "infra_ratio": round(float(np.mean(((sat_p < 0.14) & (exg_p < 0.04) & (luma_p > 0.28)) | (luma_p > 0.60))), 3),
                },
                "capturas": capturas_area,
            }

        return {
            "success": True,
            "resolucion_usada": cubo_referencia_optica["resolucion_etiqueta"],
            "fuente_optica": "Sentinel-2 L2A (" + cubo_referencia_optica["resolucion_etiqueta"] + ") + Mascara SCL",
            "fecha_mosaico_contexto": cubo_referencia_optica["fecha"],
            "mosaico_contexto_b64": mosaico_contexto_b64,
            "areas": resultados_por_area,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail="Error en analizar-zona-multitemporal: " + str(e))


@router.post("/pool-multitemporal")
@router.post("/pool-multitemporal/")
def generar_pool_agrosat_sentinel2(
    req: AgroSatPoolRequest,
    usuario: dict = Depends(verificar_auth),
):
    rings_eff = req.rings
    if not rings_eff or len(item_at(rings_eff, 0)) < 3:
        d = max(0.001, req.radio_ventana_m / 111000.0)
        anillo_cuadro = list((
            list((req.longitud - d, req.latitud - d)),
            list((req.longitud + d, req.latitud - d)),
            list((req.longitud + d, req.latitud + d)),
            list((req.longitud - d, req.latitud + d)),
            list((req.longitud - d, req.latitud - d)),
        ))
        rings_eff = list((anillo_cuadro,))

    zona_req = AgroSatZonaRequest(
        areas=list((AreaZonaInput(id="area_unica", clave_catastral=req.codigo_lote, rings=rings_eff),)),
        fecha_fin=req.fecha_fin,
        usar_super_resolucion=req.usar_super_resolucion,
        incluir_base64=req.incluir_base64,
    )
    res_zona = analizar_zona_multitemporal_sentinel2(zona_req, usuario=usuario)
    datos_area = res_zona["areas"].get("area_unica", {})
    caps_out = []

    storage_client = get_storage_client()
    bucket = storage_client.bucket(BUCKET_NAME)
    codigo_limpio = "".join(c if c.isalnum() or c in "_-" else "_" for c in req.codigo_lote)
    prefijo_gcs = "agrosat_copernicus/lote_" + codigo_limpio

    for cap in datos_area.get("capturas", ()):
        if cap["fecha"] in (req.fechas_existentes or ()):
            continue
        objetos = {
            "rgb": prefijo_gcs + "/" + cap["fecha"] + "_rgb.png",
            "swir": prefijo_gcs + "/" + cap["fecha"] + "_swir.png",
            "nbr": prefijo_gcs + "/" + cap["fecha"] + "_nbr.png",
        }
        if cap.get("urls"):
            for k_img in ("rgb", "swir", "nbr"):
                u_str = cap["urls"].get(k_img, "")
                if "," in u_str:
                    partes_u = u_str.split(",", 1)
                    raw_bytes = base64.b64decode(item_at(partes_u, 1))
                    bucket.blob(objetos[k_img]).upload_from_string(raw_bytes, content_type="image/png")

        caps_out.append({
            "fecha": cap["fecha"],
            "month_label": cap["month_label"],
            "month_num": cap["month_num"],
            "escena_id": cap["escena_id"],
            "plataforma": cap["plataforma"],
            "nubosidad_pct": cap["nubosidad_pct"],
            "nublado_severo": cap["nublado_severo"],
            "ndvi_medio": cap["ndvi"],
            "ndre_medio": cap["ndre"],
            "evi_medio": cap["evi"],
            "savi_medio": cap["savi"],
            "ndmi_medio": cap["ndmi"],
            "nbr_medio": cap["nbr"],
            "bsi_medio": cap["bsi"],
            "salud_lote": cap["salud_lote"],
            "objetos": objetos,
            "urls": cap.get("urls", {}),
        })

    return {
        "success": True,
        "codigo_lote": req.codigo_lote,
        "resolucion": res_zona.get("resolucion_usada"),
        "quema_detectada": datos_area.get("quema_detectada", False),
        "fecha_quema": datos_area.get("fecha_quema"),
        "metricas_superficie_s2": datos_area.get("metricas_superficie_s2"),
        "mosaico_contexto_b64": res_zona.get("mosaico_contexto_b64"),
        "total_capturas": len(caps_out),
        "capturas": caps_out,
    }