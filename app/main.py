from fastapi import FastAPI
from app.routes import matricule

app = FastAPI(
    title="Service Détection Matricule",
    version="1.0"
)

app.include_router(matricule.router, prefix="/matricule", tags=["Matricule"])

@app.get("/")
def root():
    return {"message": "Service de détection de plaque opérationnel"}
