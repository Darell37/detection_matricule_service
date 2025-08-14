from fastapi import APIRouter, UploadFile, File, HTTPException, Form
from fastapi.responses import JSONResponse
from app.services.matricule_service import get_detector
from typing import Optional
import logging

logger = logging.getLogger(__name__)
router = APIRouter()

@router.post("/detect")
async def detect_matricule(
    file: UploadFile = File(...),
    confidence: Optional[float] = Form(0.5)
):
    """
    Détecte une matricule dans une image uploadée
    
    Args:
        file: Image uploadée (jpg, png, etc.)
        confidence: Seuil de confiance (0.1 à 0.9, défaut: 0.5)
    
    Returns:
        JSON avec le matricule détecté et les informations associées
    """
    
    # Validation du type de fichier
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="Le fichier doit être une image")
    
    # Validation de la confiance
    if not 0.1 <= confidence <= 0.9:
        confidence = 0.5
    
    try:
        # Lecture du fichier
        image_bytes = await file.read()
        
        if len(image_bytes) == 0:
            raise HTTPException(status_code=400, detail="Fichier image vide")
        
        # Détection
        detector = get_detector()
        result = detector.detect_from_file_bytes(image_bytes, confidence)
        
        # Log pour debug
        if result['success']:
            logger.info(f"Matricule détecté: {result['matricule']} (conf: {result['confidence']})")
        else:
            logger.warning(f"Échec détection: {result['message']}")
        
        return JSONResponse(
            status_code=200 if result['success'] else 200,  # 200 même si pas de détection
            content={
                "success": result['success'],
                "message": result['message'],
                "data": {
                    "matricule": result['matricule'],
                    "confidence": result['confidence'],
                    "plate_found": result['plate_found'],
                    "details": {
                        "char_count": result.get('char_count', 0),
                        "raw_classes": result.get('raw_classes', []),
                        "converted_chars": result.get('converted_chars', []),
                        "plate_coords": result.get('plate_coords', [])
                    }
                }
            }
        )
        
    except Exception as e:
        logger.error(f"Erreur API détection matricule: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Erreur serveur lors de la détection: {str(e)}"
        )

@router.get("/test")
async def test_endpoint():
    """Test de l'endpoint matricule"""
    try:
        detector = get_detector()
        return {
            "status": "OK",
            "message": "Service de détection matricule opérationnel",
            "models_loaded": True
        }
    except Exception as e:
        return {
            "status": "ERROR",
            "message": f"Erreur modèles: {str(e)}",
            "models_loaded": False
        }

@router.get("/info")
async def get_info():
    """Informations sur le service de détection"""
    return {
        "service": "Détection Matricule YOLO",
        "supported_formats": ["jpg", "jpeg", "png", "bmp"],
        "confidence_range": [0.1, 0.9],
        "default_confidence": 0.5,
        "description": "Détection automatique de matricules véhicules avec OCR"
    }