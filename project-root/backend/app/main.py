from fastapi import FastAPI
from app.api import endpoints

app = FastAPI(title="Hybrid Agentic API Tester (dev)")

app.include_router(endpoints.router, prefix="/v1")

@app.get("/health")
async def health():
    return {"status": "ok"}
