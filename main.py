import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
import uvicorn

from routers.catalog import router as catalog_router
from routers.ndvi import router as ndvi_router
from routers.ndci import router as ndci_router
from routers.temperatura import router as temperatura_router
from routers.batimetria import router as batimetria_router
from routers.ndwi import router as ndwi_router
from routers.basemap import router as basemap_router
from routers.incendios import router as incendios_router
from routers.agrosat import router as agrosat_router

app = FastAPI(
    title="API Satelital El Salvador",
    description="Plataforma de Observación Satelital Multi-Misión para SIMACC (MARN)",
    version="8.11.0",
)

# Compresión GZip para acelerar la entrega de GeoJSON, PNGs y teselas
app.add_middleware(GZipMiddleware, minimum_size=1000)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": "API Satelital Multi-Misión",
        "version": "8.11.0",
    }


# Inclusión de todos los módulos analíticos y de catálogo
app.include_router(catalog_router)
app.include_router(ndwi_router)
app.include_router(ndvi_router)
app.include_router(ndci_router)
app.include_router(temperatura_router)
app.include_router(batimetria_router)
app.include_router(basemap_router)
app.include_router(incendios_router)
app.include_router(agrosat_router)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port)