from ultralytics import YOLO
import cv2
import numpy as np
from typing import Optional, Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)

class MatriculeDetector:
    def __init__(self, plate_model_path: str = 'app/services/best.pt', ocr_model_path: str = 'app/services/bestchars.pt'):
        """
        Initialise le détecteur de matricule
        
        Args:
            plate_model_path: Chemin vers le modèle YOLO de détection de plaque
            ocr_model_path: Chemin vers le modèle YOLO OCR
        """
        try:
            self.plate_detector = YOLO(plate_model_path)
            self.ocr_model = YOLO(ocr_model_path)
            logger.info("Modèles YOLO chargés avec succès")
        except Exception as e:
            logger.error(f"Erreur lors du chargement des modèles: {e}")
            raise
        
        # Mapping des classes vers les noms
        self.names = ['0', '1', '10', '11', '12', '13', '14', '15', '16', '17', '2', '3', '4', '5', '6', '7', '8', '9']
        
        # Mapping final des caractères
        self.mapping = {
            '0': '0', '1': '1', '2': 'A', '3': 'B', '4': 'E', '5': 'D',
            '6': 'H', '7': 'T', '8': 'Y', '9': '2', '10': '3', '11': '4',
            '12': '5', '13': '6', '14': '7', '15': '8', '16': '9', '17': 'W'
        }
    
    def detect_matricule(self, image_array: np.ndarray, conf_threshold: float = 0.5) -> Dict:
        """
        Détecte et décode une matricule dans une image
        
        Args:
            image_array: Image sous forme de numpy array (format OpenCV)
            conf_threshold: Seuil de confiance pour la détection
        
        Returns:
            Dict contenant le matricule et les informations de détection
        """
        try:
            # Étape 1: Détection de la plaque
            results_plate = self.plate_detector.predict(image_array, save=False, conf=conf_threshold)
            
            if len(results_plate[0].boxes) == 0:
                return {
                    'success': False,
                    'message': 'Aucune plaque détectée',
                    'matricule': '',
                    'confidence': 0.0,
                    'plate_found': False
                }
            
            # Prendre la première plaque détectée (la plus probable)
            box = results_plate[0].boxes.xyxy[0]
            x1, y1, x2, y2 = map(int, box)
            plate_crop = image_array[y1:y2, x1:x2]
            
            # Étape 2: OCR sur la plaque recadrée
            results_chars = self.ocr_model.predict(plate_crop, save=False, conf=conf_threshold)
            boxes = results_chars[0].boxes
            
            if len(boxes) == 0:
                return {
                    'success': False,
                    'message': 'Plaque détectée mais aucun caractère reconnu',
                    'matricule': '',
                    'confidence': 0.0,
                    'plate_found': True,
                    'plate_coords': [x1, y1, x2, y2]
                }
            
            # Étape 3: Traitement et tri des caractères
            detected = []
            confidences = []
            
            for i in range(len(boxes)):
                xmin = boxes.xyxy[i][0].item()
                cls_id = int(boxes.cls[i])
                confidence = boxes.conf[i].item()
                detected.append((xmin, cls_id))
                confidences.append(confidence)
            
            # Tri par position horizontale (gauche vers droite)
            detected.sort(key=lambda x: x[0])
            
            # Étape 4: Conversion en caractères
            converted = [self.names[cls] for _, cls in detected]
            decoded_plate = [self.mapping[val] for val in converted]
            matricule = "".join(decoded_plate)
            
            # Confiance moyenne
            avg_confidence = sum(confidences) / len(confidences)
            
            return {
                'success': True,
                'message': 'Matricule détecté avec succès',
                'matricule': matricule,
                'confidence': round(avg_confidence, 3),
                'plate_found': True,
                'plate_coords': [x1, y1, x2, y2],
                'char_count': len(detected),
                'raw_classes': [cls for _, cls in detected],
                'converted_chars': converted
            }
            
        except Exception as e:
            logger.error(f"Erreur lors de la détection: {e}")
            return {
                'success': False,
                'message': f'Erreur de traitement: {str(e)}',
                'matricule': '',
                'confidence': 0.0,
                'plate_found': False
            }
    
    def detect_from_file_bytes(self, image_bytes: bytes, conf_threshold: float = 0.5) -> Dict:
        """
        Détecte une matricule à partir de bytes d'image (upload file)
        
        Args:
            image_bytes: Image sous forme de bytes
            conf_threshold: Seuil de confiance
        
        Returns:
            Résultat de détection
        """
        try:
            # Conversion bytes vers numpy array
            nparr = np.frombuffer(image_bytes, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                return {
                    'success': False,
                    'message': 'Impossible de décoder l\'image',
                    'matricule': '',
                    'confidence': 0.0,
                    'plate_found': False
                }
            
            return self.detect_matricule(image, conf_threshold)
            
        except Exception as e:
            logger.error(f"Erreur lors de la lecture de l'image: {e}")
            return {
                'success': False,
                'message': f'Erreur de lecture d\'image: {str(e)}',
                'matricule': '',
                'confidence': 0.0,
                'plate_found': False
            }

# Instance globale pour éviter de recharger les modèles à chaque requête
detector = None

def get_detector() -> MatriculeDetector:
    """Retourne l'instance du détecteur (singleton)"""
    global detector
    if detector is None:
        detector = MatriculeDetector()
    return detector
