# AGENT.MD — Guía Arquitectónica y Operativa para Agentes de IA

Bienvenido a **`api-sentinel-elsalvador`**. Este documento es la referencia técnica, conceptual y operativa diseñada para que cualquier agente de IA o desarrollador comprenda a fondo la arquitectura, el flujo de datos geoespaciales, los modelos espectrales, el pipeline de inteligencia artificial y las directrices de modificación del código fuente.

---

## 1. Resumen Ejecutivo del Proyecto

- **Nombre del Servicio:** API Satelital El Salvador (Plataforma de Observación Satelital Multi-Misión)
- **Versión Actual:** `8.11.0`
- **Destinatario Institucional:** SIMACC (Sistema de Información para la Gestión del Cambio Climático) / MARN (Ministerio de Medio Ambiente y Recursos Naturales de El Salvador).
- **Objetivo Principal:** Ingesta, procesamiento en memoria, análisis multitemporal y generación de productos cartográficos e índices espectrales derivados de misiones satelitales (**Sentinel-2 L2A**, **Landsat 8/9 C2-L2** y **Copernicus DEM GLO-30**), con escalado a **super-resolución de 2.5 metros** mediante modelos de Deep Learning ejecutados en GPU externa.

---

## 2. Arquitectura Global del Sistema

```
                        ┌────────────────────────────────────────────────────────┐
                        │             Clientes (SIMACC / WebGIS / GIS)           │
                        └───────────────────────────┬────────────────────────────┘
                                                    │ HTTPS + Google OAuth2 ID Token
                                                    ▼
                        ┌────────────────────────────────────────────────────────┐
                        │               FastAPI (api-sentinel-elsalvador)        │
                        │           Cloud Run / Port 8080 / Python 3.11          │
                        │                                                        │
                        │  • GZipMiddleware (>1000 bytes)                        │
                        │  • CORSMiddleware (allow_origins=["*"])                │
                        │  • Auth Dependency: core.auth.verificar_auth           │
                        └───────┬───────────────────────────────┬────────────────┘
                                │                               │
                 STAC & Cloud   │                               │ Tensor Inter-Process Bridge
                 Optimized GeoTIFF                              │ (npz comprimido + ID Token)
                                ▼                               ▼
┌──────────────────────────────────────────────┐  ┌──────────────────────────────────────────┐
│             Proveedores STAC / COG           │  │       api-vision-engine (NVIDIA L4)      │
│                                              │  │             Google Cloud Run             │
│ • AWS Element84 (Sentinel-2 L2A COG)         │  │                                          │
│ • Microsoft Planetary Computer (Landsat/DEM) │  │ • ESA OpenSR (10m -> 2.5m físico/reflect)│
│ • Google Cloud Storage (geoportal-simacc)    │  │ • Real-ESRGAN (Reconstrucción Textura)   │
└──────────────────────────────────────────────┘  └──────────────────────────────────────────┘
```

---

## 3. Stack Tecnológico

| Componente | Tecnología | Versión / Detalle |
| :--- | :--- | :--- |
| **Framework Web** | FastAPI + Uvicorn | `fastapi==0.110.0`, `uvicorn==0.28.0` |
| **Procesamiento Raster** | Rasterio + GDAL | `rasterio==1.3.9`, `libgdal-dev` (Debian Bookworm) |
| **Cálculo Numérico** | NumPy | `numpy==1.26.4` |
| **Geometría y Proyecciones** | Shapely + PyProj | `shapely==2.0.3`, `pyproj==3.6.1` |
| **Procesamiento de Imagen** | Pillow (PIL) | `Pillow>=10.0.0` |
| **Clientes STAC** | PySTAC Client + Planetary Computer | `pystac-client==0.7.6`, `planetary-computer>=1.0.0` |
| **Nube y Almacenamiento** | Google Cloud SDK | `google-cloud-storage==2.14.0`, `google-auth==2.28.1` |
| **Contenedorización** | Docker | Base `python:3.11-slim` con GDAL compilado |

---

## 4. Seguridad y Autenticación

Ubicación: `core/auth.py`

### 4.1. Esquema de Autenticación
- Utiliza **HTTP Bearer Tokens** (`FastAPI HTTPBearer`).
- Los tokens son **Google OAuth2 ID Tokens** emitidos para las identidades del proyecto de Google Cloud.
- La función de dependencia `verificar_auth` valida la firma del token y la audiencia contra dos URLs válidas:
  1. `AUDIENCE_URL`: `https://api-sentinel-marn-funb4qds5q-uc.a.run.app`
  2. `LEGACY_AUDIENCE_URL`: `https://api-sentinel-marn-710050554249.us-central1.run.app`
- Todas las rutas analíticas y de catálogo requieren `usuario: dict = Depends(verificar_auth)`, excepto los endpoints de teselas públicas (`/basemap/tiles/...`) y el preflight CORS (`OPTIONS`).

### 4.2. Autenticación Servicio a Servicio (S2S)
- Cuando el API se comunica con el motor de visión (`api-vision-engine`) o con Google Cloud Storage:
  - Obtiene credenciales de servicio con `google.oauth2.id_token.fetch_id_token` usando la audiencia `VISION_ENGINE_AUDIENCE = "https://api-vision-engine-710050554249.us-central1.run.app"`.

---

## 5. Pipeline de Super-Resolución (ESA OpenSR + Real-ESRGAN)

Ubicación: `core/geometry.py` (`super_resolver_bandas_esa`)

Para superar la limitación de resolución espacial nativa de Sentinel-2 (10 metros en B02, B03, B04, B08):

1. **Extracción Ventana:** Se leen las 4 bandas ópticas (Red, Green, Blue, NIR) recortadas a la ventana UTM de interés.
2. **Caché en RAM Local:** Se verifica `CACHE_BANDAS_25M` usando una clave única (`cache_id`, usualmente la URL o coordenadas). Si existe y su edad es menor a `CACHE_TTL = 300` segundos, se reutilizan las matrices directamente sin invocar GPU.
3. **Puente GCS:**
   - Si no está en caché, las bandas float32 se empaquetan en `np.savez_compressed` en memoria.
   - Se suben a `gs://geoportal-simacc/temp_sr/input_{session_id}.npz`.
4. **Llamada a GPU (`api-vision-engine`):**
   - Invoca `/super-resolver-4bandas` pasando las rutas GCS de entrada y salida con un timeout de 1200s (20 minutos) para dar tiempo a la compilación en VRAM y procesamiento.
5. **Recepción y Limpieza Inmediata:**
   - Descarga `output_{session_id}.npz` con las 4 bandas super-resueltas a 2.5 metros.
   - Elimina de inmediato los blobs temporales en GCS para ahorrar costos de almacenamiento.
   - Actualiza la matriz de transformación afín escalando 4x (`Affine.scale(0.25, 0.25)`).
   - Genera o descarga la fotografía ultranítida generada por Real-ESRGAN.
6. **Mecanismo de Respaldo (Fallback):** Si el motor de visión no responde, arroja error HTTP o agota el tiempo de espera, el sistema automáticamente retorna las bandas originales de 10 metros sin interrumpir el servicio.

---

## 6. Módulos Espectrales y Modelos Matemáticos

### 6.1. Calibración Óptica RGB Real
- **Fórmula:** Reflectancia escalada por `Ganancia 3.6x` y corrección de contraste por `Curva Gamma = 1.25`.
- Se omiten deliberadamente filtros destructivos (`UnsharpMask`, contrastes forzados) que queman el agua o saturan la vegetación.
- Soporta tanto reflectancias de Sentinel-2 (`DN / 10000.0`) como Landsat Collection 2 (`DN * 0.0000275 - 0.2`).

### 6.2. NDVI — Índice de Vegetación de Diferencia Normalizada
- **Archivo:** `routers/ndvi.py`
- **Fórmula:**
  $$\text{NDVI} = \frac{\text{NIR} - \text{RED}}{\text{NIR} + \text{RED}}$$
- **Resolución:** 2.5 metros (Sentinel-2 IA) o 30 metros (Landsat).
- **Clasificación de Vigor:**
  - Clase 1 (Bajo): `umbral <= NDVI < 0.5` (Amarillo: `#FAC415`)
  - Clase 2 (Medio): `0.5 <= NDVI < 0.7` (Verde claro: `#4ADE80`)
  - Clase 3 (Alto): `NDVI >= 0.7` (Verde oscuro: `#15803D`)
- **Filtrado Morfológico:** Aplica `rasterio.features.sieve(size=30)` para eliminar ruido y salpicaduras menores a 400 m².

### 6.3. NDWI — Índice de Diferencia Normalizada de Agua y Cota DEM
- **Archivo:** `routers/ndwi.py`
- **Fórmula:**
  $$\text{NDWI} = \frac{\text{GREEN} - \text{NIR}}{\text{GREEN} + \text{NIR}}$$
- **Umbral de Agua:** Típicamente `>= 0.0`.
- **Estimación de Cota (DEM):** Extrae el contorno vectorial del cuerpo de agua (`union_geom.boundary`), consulta el catálogo STAC de Copernicus DEM 30m (`cop-dem-glo-30`), lee las elevaciones sobre la orilla y calcula la cota media, mínima y máxima en msnm.

### 6.4. NDCI / FAI — Detección de Floraciones Algales y Cianobacterias
- **Archivo:** `routers/ndci.py`
- **Fórmulas:**
  - **Sentinel-2 (NDCI):** Usa Banda 5 (RedEdge1, 705nm) y Banda 4 (Red, 665nm):
    $$\text{NDCI} = \frac{\text{B05} - \text{B04}}{\text{B05} + \text{B04}}$$
  - **Landsat 8/9 (FAI - Floating Algae Index):**
    $$\text{FAI} = \text{NIR} - \left( \text{RED} + (\text{SWIR1} - \text{RED}) \times \frac{\lambda_{\text{NIR}} - \lambda_{\text{RED}}}{\lambda_{\text{SWIR1}} - \lambda_{\text{RED}}} \right)$$
    Donde $\lambda_{\text{RED}} = 655\text{nm}$, $\lambda_{\text{NIR}} = 865\text{nm}$, $\lambda_{\text{SWIR1}} = 1609\text{nm}$.
- **Niveles de Alerta Algal:**
  - Bajo / Sin floración: `< 0.1`
  - Moderado: `0.1 a 0.25`
  - Severo / Floración densa: `>= 0.25` (o según umbral parametrizado).

### 6.5. WST — Temperatura de Superficie del Agua
- **Archivo:** `routers/temperatura.py`
- **Sensor:** Landsat 8/9 TIRS (Banda 10 térmica, `lwir11`).
- **Conversión Radiométrica:**
  $$\text{Kelvin} = \text{DN} \times 0.00341802 + 149.0$$
  $$\text{Celsius} = \text{Kelvin} - 273.15$$
- **Segmentación:**
  - Falla/Ruido: `< 15.0^\circ\text{C}` o `> 40.0^\circ\text{C}`
  - Fría: `< 24.0^\circ\text{C}` (Azul)
  - Óptima: `24.0^\circ\text{C} - 27.0^\circ\text{C}` (Cyan/Verde)
  - Alerta Térmica: `>= 27.0^\circ\text{C}` (Rojo/Naranja)

### 6.6. SDB — Batimetría Satelital y Modelo de Stumpf
- **Archivo:** `routers/batimetria.py`
- **Modelo:** Ratio logarítmico de Stumpf:
  $$Z = m_1 \times \frac{\ln(1000 \times \text{Blue})}{\ln(1000 \times \text{Green})} - m_0$$
- **Filtro de Agua Óptica:** Solo se evalúan píxeles donde $\text{NIR} < 0.10$ y $\text{Green} > \text{NIR}$ para aislar aguas someras y excluir tierra/espuma.
- **Topografía Sumergida:** Calcula la elevación absoluta del lecho como $\text{Elevación} = \text{Cota}_{\text{msnm}} - Z$.

### 6.7. SATIF — Monitoreo Multitemporal de Incendios
- **Archivo:** `routers/incendios.py`
- **Monitoreo Multiespectral a 2.5m:**
  - **RGB Real:** Inspección visual directa del humo y terreno.
  - **Falso Color SWIR:** $R=\text{B12}\ (2190\text{nm}),\ G=\text{B08}\ (842\text{nm}),\ B=\text{B04}\ (665\text{nm})$ para penetrar columnas de humo y resaltar frentes activos de fuego en naranja incandescente.
  - **NBR (Normalized Burn Ratio):**
    $$\text{NBR} = \frac{\text{B08} - \text{B12}}{\text{B08} + \text{B12}}$$
  - **Estampado Gráfico:** Genera composiciones PNG de 800x800 píxeles con anillo perimetral amarillo de 1.0 km y cruz de mira georreferenciada sobre el foco de calor.

### 6.8. AGROSAT — Fenología de 12 Meses y Salud de Cultivos
- **Archivo:** `routers/agrosat.py`
- **Análisis por Parcelas Catastrales:** Evalúa series temporales de 12 meses seleccionando la escena mensual con menor cobertura de nubes.
- **Índices Calculados:**
  - **NDVI:** Vigor general.
  - **NDMI:** Contenido de humedad foliar $\frac{\text{B08} - \text{B11}}{\text{B08} + \text{B11}}$.
  - **NDRE:** Estrés por nitrógeno $\frac{\text{B08} - \text{B05}}{\text{B08} + \text{B05}}$.
  - **BSI:** Suelo desnudo.
  - **EVI:** Índice de vegetación mejorado ajustado para dosel denso.

### 6.9. Topografía Agrícola — Copernicus DEM 30m
- **Archivo:** `routers/topografia.py`
- **Cálculo de Pendiente (%):** Derivadas espaciales de elevación ajustadas por la distorsión métrica de latitud:
  $$dx = \Delta\text{lon} \times 111320 \times \cos(\text{lat}), \quad dy = \Delta\text{lat} \times 110540$$
  $$\text{Pendiente } [\%] = \sqrt{\left(\frac{\partial z}{\partial x}\right)^2 + \left(\frac{\partial z}{\partial y}\right)^2} \times 100$$
- **Clasificación de Capacidad de Uso:**
  - `<= 12.0%`: Plano a suavemente ondulado (Mecanizable)
  - `12.1% - 25.0%`: Ladera moderada
  - `> 25.0%`: Ladera pronunciada / Escarpada (Vocación forestal/agroforestal)

### 6.10. Mosaico Nacional y Servidor de Teselas XYZ
- **Archivo:** `routers/basemap.py`
- **División Cuadrantal:** 8 cuadrantes nacionales oficiales (`sv_15PZR`, `sv_16PBV`, `sv_16PBA`, `sv_16PBB`, `sv_16PCV`, `sv_16PCA`, `sv_16PDV`, `sv_16PDA`).
- **Pipeline:** Generación de COG por lotes de 2500x2500 píxeles a 2.5m de resolución y servidor dinámico de teselas Web Mercator (`EPSG:3857`) en formato WebP / PNG sin huecos ni fisuras radiométricas entre hojas.

---

## 7. Mapa de Archivos del Repositorio

```
api-sentinel-elsalvador/
├── main.py                     # Punto de entrada FastAPI, middlewares y montaje de routers
├── Dockerfile                  # Configuración de contenedorización Linux + GDAL
├── requirements.txt            # Dependencias de Python fijadas
├── agent.md                    # Documento de arquitectura y guía para agentes de IA
├── core/
│   ├── auth.py                 # Validación OAuth2 de tokens Bearer de Google Cloud
│   └── geometry.py             # Utilidades geométricas, proyecciones, super-resolución y renderizado
└── routers/
    ├── catalog.py              # Búsqueda unificada STAC (Sentinel-2 AWS y Landsat Planetary)
    ├── ndvi.py                 # Análisis de vegetación a 2.5m / 30m
    ├── ndwi.py                 # Extracción de cuerpos de agua y cota con DEM
    ├── ndci.py                 # Detección de cianobacterias y floraciones algales
    ├── temperatura.py          # Temperatura superficial del agua (Landsat térmico)
    ├── batimetria.py           # Batimetría satelital (modelo Stumpf) y topografía de fondo
    ├── incendios.py            # Módulo SATIF para incendios y análisis multitemporal NBR/SWIR
    ├── agrosat.py              # Análisis fenológico multitemporal y curvas anuales de cultivos
    ├── basemap.py              # Mosaicos nacionales 2.5m COG y teselas XYZ dinámicas
    └── topografia.py           # Altitud, pendientes y aptitud del relieve con DEM
```

---

## 8. Catálogo de Rutas y Endpoints de la API

| Prefijo / Ruta | Método | Descripción | Autenticación |
| :--- | :--- | :--- | :--- |
| `/` o `/health` | `GET` | Health check del servicio y versión activa | Pública |
| `/search` | `GET` | Búsqueda en catálogos STAC (Sentinel-2 / Landsat) | Bearer Token |
| `/analizar_vegetacion_ndvi` | `POST` | Procesamiento de NDVI (2.5m / 30m) + GeoJSON + PNG | Bearer Token |
| `/analizar_agua_ndwi` | `POST` | Delimitación de agua, cálculo de espejo y cota DEM | Bearer Token |
| `/analizar_cianobacterias_ndci` | `POST` | Detección de riesgo algal NDCI/FAI | Bearer Token |
| `/analizar_temperatura_agua` | `POST` | Temperatura superficial del agua Landsat TIRS | Bearer Token |
| `/analizar_batimetria_sdb` | `POST` | Batimetría satelital log-ratio de Stumpf | Bearer Token |
| `/incendios/pool-multitemporal` | `POST` | Serie temporal SATIF de focos de calor a 2.5m | Bearer Token |
| `/agrosat/pool-multitemporal` | `POST` | Serie fenológica de 12 meses por lote | Bearer Token |
| `/agrosat/analizar-zona-multitemporal` | `POST` | Análisis masivo de zonas y parcelas catastrales | Bearer Token |
| `/basemap/warmup` | `GET`/`POST` | Despertar del motor GPU en frío | Bearer Token |
| `/basemap/generar` | `POST` | Generación de cuadrante COG 2.5m en GCS | Bearer Token |
| `/basemap/construir-mosaico-nacional` | `POST` | Registro de mosaico unificado nacional | Bearer Token |
| `/basemap/tiles/{anio}/{id}/{z}/{x}/{y}.webp` | `GET` | Teselas dinámicas Web Mercator para mapas web | Pública (CORS *) |
| `/topografia/perfil-areas` | `POST` | Perfil de altitud, pendiente media y relieve | Bearer Token |

---

## 9. Directrices de Rendimiento y Memoria (Crítico)

Los agentes de IA que mantengan o amplíen este código deben respetar estrictamente las siguientes reglas operativas:

1. **Evitar Sobrecarga de RAM en Lecturas Raster:**
   - Nunca leer una escena satelital completa a memoria. Usar siempre `rasterio.windows.from_bounds` con las coordenadas UTM calculadas.
   - Configurar siempre `rasterio.Env(aws_unsigned=True, GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF", VSI_CACHE="TRUE")` para optimizar accesos HTTP por rangos de bytes (Cloud Optimized GeoTIFF).
2. **Submuestreo en Visualizaciones Web:**
   - La función `generar_raster_png_base64` evalúa si el tamaño de la matriz supera `4000px`. De ser así, aplica submuestreo (`step = 2`) para evitar agotar la memoria en la serialización Base64.
3. **División de Geometrías Complejas:**
   - Para geometrías grandes que generan poligonizaciones pesadas, utilizar `dividir_geometria_en_cuadricula(geom, cell_size=500.0)` para particionar el cálculo espacial y evitar bloqueos en operaciones de intersección de Shapely.
4. **Despertar Asíncrono de GPU:**
   - Al inicio de las solicitudes intensivas, se invoca `despertar_gpu_asincrono()`, la cual envía en un hilo desacoplado (`threading.Thread(daemon=True)`) un ping al health check del motor de visión para minimizar el impacto del arranque en frío (*cold start*) de la máquina con NVIDIA L4.
5. **Caché de Tensores en RAM:**
   - Si se procesan múltiples índices (NDWI, NDVI, SDB) sobre el mismo recorte geográfico, la caché de tensores de 2.5m en RAM (`CACHE_BANDAS_25M`) previene llamadas duplicadas al backend de GPU. Almacenar únicamente un número controlado de entradas (`len > 2` provoca purga) y respetar el TTL de 300 segundos.

---

## 10. Despliegue y Ejecución Local

### Ejecución Local con Python
```bash
# 1. Crear y activar entorno virtual
python -m venv venv
venv\Scripts\activate  # En Windows
source venv/bin/activate  # En Linux/macOS

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Iniciar servidor de desarrollo
uvicorn main:app --host 0.0.0.0 --port 8080 --reload
```

### Construcción y Ejecución con Docker
```bash
# Construir la imagen
docker build -t api-sentinel-elsalvador:8.11.0 .

# Ejecutar el contenedor
docker run -d -p 8080:8080 \
  -e PORT=8080 \
  -e GOOGLE_APPLICATION_CREDENTIALS=/app/credentials.json \
  api-sentinel-elsalvador:8.11.0
```

---

## 11. Normas para Futuras Contribuciones de Agentes IA

1. **Inclusión de Nuevos Routers:** Al agregar un nuevo módulo en `routers/`, asegurarse de montarlo explícitamente en `main.py` mediante `app.include_router(nuevo_router)`.
2. **Validación de Polígonos:** Utilizar siempre `extraer_poligonos_validos()` sobre los resultados de operaciones booleanas de Shapely para prevenir geometrías vacías, `GeometryCollection` no homogéneas o auto-intersecciones inválidas.
3. **Manejo de Errores y Códigos HTTP:**
   - Entrada inválida o geometría vacía: `HTTPException(status_code=400)`.
   - Token inválido o ausente: `HTTPException(status_code=401)`.
   - Fallo de procesamiento interno: capturar la traza y emitir `HTTPException(status_code=500)`.
4. **Preservar la Calibración Fotográfica:** No alterar los multiplicadores de ganancia (`3.6x`) ni el exponente gamma (`1.25`) en las composiciones RGB sin validación visual previa con el equipo de SIMACC/MARN.
