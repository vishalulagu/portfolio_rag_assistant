from fastapi import FastAPI 

app = FastAPI()

@app.get("/health")
def health_check():
    return {"health": "200 OK"}