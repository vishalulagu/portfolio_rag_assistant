from fastapi import FastAPI, Request 
from fastapi.middleware.cors import CORSMiddleware 
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field 
from slowapi import Limiter 
from slowapi.errors import RateLimitExceeded 
from slowapi.util import get_remote_address

from src.agent import call_pa
from src.vectorstore import get_vectorstore

app = FastAPI()

def get_client_ip(request: Request) -> str:
    forwarded_for = request.headers.get("X-Forwarded-For")
    if forwarded_for:
        return forwarded_for.split(",")[0].strip()
    return get_remote_address(request)

limiter = Limiter(key_func = get_client_ip)

@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(
        status_code = 429,
        content = {"detail": "Too many requests. Please wait a minute and try again."}
    )

class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=500)
    thread_id: str = Field(..., min_length=1, max_length= 100)

app.add_middleware(
    CORSMiddleware,
    allow_origins = ["*"],
    allow_methods = ["*"],
    allow_headers = ["*"]
)


@app.get("/health")
def health_check():
    return {"health": "200 OK"}

@app.post("/chat")
@limiter.limit("10/minute")
@limiter.limit("60/hour")
def get_response(request: Request, req: ChatRequest):
    response = call_pa(prompt=req.prompt, thread_id=req.thread_id)
    return {"response": response}


if __name__ == "__main__":
    get_vectorstore()