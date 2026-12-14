from fastapi import FastAPI

from app.api.auth import router as auth_router
from app.api.chat import router as chat_router
from app.api.upload_documents import router as upload_router

app = FastAPI(title="Order Management API")
app.include_router(auth_router)
app.include_router(chat_router)
app.include_router(upload_router)
