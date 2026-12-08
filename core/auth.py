from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token

AUDIENCE_URL = "https://api-sentinel-marn-funb4qds5q-uc.a.run.app"
LEGACY_AUDIENCE_URL = "https://api-sentinel-marn-710050554249.us-central1.run.app"

security = HTTPBearer()

def verificar_auth(credentials: HTTPAuthorizationCredentials = Depends(security)):
    token = credentials.credentials
    try:
        req = google_requests.Request()
        try:
            id_info = id_token.verify_oauth2_token(token, req, audience=AUDIENCE_URL)
        except Exception:
            id_info = id_token.verify_oauth2_token(token, req, audience=LEGACY_AUDIENCE_URL)
        return id_info
    except Exception as e:
        raise HTTPException(status_code=401, detail="Token inválido o expirado.") from e