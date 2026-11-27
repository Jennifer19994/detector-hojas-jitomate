from datetime import datetime, timedelta, timezone
import os
import cv2
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
import jwt
import numpy as np
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

# ==============================================================================
# MITIGACIÓN CRÍTICA 2: AUTENTICACIÓN Y AUTORIZACIÓN MEDIANTE JWT
# ==============================================================================
SECRET_KEY = os.getenv("JWT_SECRET_KEY", "clave_secreta_jitomate_2026_segura")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60

APP_CLIENT_ID = "maui_jitomate_app"
APP_CLIENT_SECRET = "ClaveSeguraJitomate2026!"

security = HTTPBearer()


def crear_token_acceso(data: dict, expires_delta: timedelta | None = None):
  to_encode = data.copy()
  expire = datetime.now(timezone.utc) + (
      expires_delta or timedelta(minutes=15)
  )
  to_encode.update({"exp": expire})
  return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


def verificar_token(
    credentials: HTTPAuthorizationCredentials = Depends(security),
):
  token = credentials.credentials
  try:
    payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    usuario: str = payload.get("sub")
    if usuario is None:
      raise HTTPException(
          status_code=status.HTTP_401_UNAUTHORIZED,
          detail="Token inválido.",
      )
    return usuario
  except jwt.ExpiredSignatureError:
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="El token ha expirado.",
    )
  except jwt.InvalidTokenError:
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="No autorizado: token inválido.",
    )


# ==============================================================================
# MITIGACIÓN CRÍTICA 3: PROTECCIÓN CONTRA DoS (RATE LIMITING)
# ==============================================================================
limiter = Limiter(key_func=get_remote_address)
app = FastAPI(title="API Detección Hojas de Jitomate - YOLOv12")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


@app.post("/token")
@limiter.limit("5/minute")
async def login_para_token(request: Request, client_id: str, client_secret: str):
  if client_id != APP_CLIENT_ID or client_secret != APP_CLIENT_SECRET:
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Credenciales incorrectas.",
    )
  access_token = crear_token_acceso(
      data={"sub": client_id},
      expires_delta=timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES),
  )
  return {"access_token": access_token, "token_type": "bearer"}


@app.post("/predict")
@limiter.limit("3/minute")
async def predict(
    request: Request,
    file: UploadFile = File(...),
    usuario_actual: str = Depends(verificar_token),
):
  contents = await file.read()
  nparr = np.frombuffer(contents, np.uint8)
  img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

  if img is None:
    raise HTTPException(
        status_code=400, detail="El archivo no es una imagen válida."
    )

  return {
      "status": "ok",
      "usuario": usuario_actual,
      "mensaje": "Detección procesada con éxito.",
  }