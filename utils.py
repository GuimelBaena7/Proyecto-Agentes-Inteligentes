"""
Utilidades para el sistema de detección de placas
"""

import cv2
import numpy as np
import sqlite3
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
import config

logger = logging.getLogger(__name__)

class DatabaseManager:
    """Gestor de base de datos para el sistema"""
    
    def __init__(self, db_path: str = None):
        self.db_path = db_path or str(config.DATABASE_PATH)
    
    def get_all_detections(self) -> List[Dict[str, Any]]:
        """Obtener todas las detecciones de la base de datos"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT * FROM records 
                    ORDER BY created_at DESC
                """)
                return [dict(row) for row in cursor.fetchall()]
        except sqlite3.Error as e:
            logger.error(f"Error consultando detecciones: {e}")
            return []
    
    def get_detections_by_date(self, date: str) -> List[Dict[str, Any]]:
        """Obtener detecciones por fecha (YYYY-MM-DD)"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT * FROM records 
                    WHERE DATE(created_at) = ?
                    ORDER BY created_at DESC
                """, (date,))
                return [dict(row) for row in cursor.fetchall()]
        except sqlite3.Error as e:
            logger.error(f"Error consultando detecciones por fecha: {e}")
            return []
    
    def get_statistics(self) -> Dict[str, Any]:
        """Obtener estadísticas del sistema"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                # Total de detecciones
                cursor.execute("SELECT COUNT(*) FROM records")
                total_detections = cursor.fetchone()[0]
                
                # Detecciones por día
                cursor.execute("""
                    SELECT DATE(created_at) as date, COUNT(*) as count
                    FROM records 
                    GROUP BY DATE(created_at)
                    ORDER BY date DESC
                    LIMIT 7
                """)
                daily_stats = cursor.fetchall()
                
                # Placas más frecuentes
                cursor.execute("""
                    SELECT plate, COUNT(*) as count
                    FROM records 
                    GROUP BY plate
                    ORDER BY count DESC
                    LIMIT 10
                """)
                frequent_plates = cursor.fetchall()
                
                # Confianza promedio
                cursor.execute("""
                    SELECT AVG(detection_confidence) as avg_det_conf,
                           AVG(ocr_confidence) as avg_ocr_conf
                    FROM records
                """)
                avg_confidence = cursor.fetchone()
                
                return {
                    "total_detections": total_detections,
                    "daily_stats": daily_stats,
                    "frequent_plates": frequent_plates,
                    "avg_detection_confidence": avg_confidence[0] or 0,
                    "avg_ocr_confidence": avg_confidence[1] or 0
                }
                
        except sqlite3.Error as e:
            logger.error(f"Error obteniendo estadísticas: {e}")
            return {}

class ImageProcessor:
    """Procesador de imágenes con técnicas de mejora"""
    
    @staticmethod
    def enhance_image(image: np.ndarray) -> np.ndarray:
        """Mejorar imagen para mejor detección OCR"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Aplicar CLAHE para mejorar contraste
        clahe = cv2.createCLAHE(
            clipLimit=config.CLAHE_CLIP_LIMIT, 
            tileGridSize=config.CLAHE_TILE_GRID_SIZE
        )
        enhanced = clahe.apply(gray)
        
        # Aplicar filtro bilateral para reducir ruido
        denoised = cv2.bilateralFilter(enhanced, 9, 75, 75)
        
        return denoised
    
    @staticmethod
    def preprocess_for_ocr(image: np.ndarray) -> np.ndarray:
        """Preprocesar imagen específicamente para OCR"""
        # Mejorar imagen
        enhanced = ImageProcessor.enhance_image(image)
        
        # Aplicar threshold adaptativo
        thresh = cv2.adaptiveThreshold(
            enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2
        )
        
        # Operaciones morfológicas para limpiar
        kernel = np.ones((2, 2), np.uint8)
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        return cleaned
    
    @staticmethod
    def resize_image(image: np.ndarray, max_width: int = 800, max_height: int = 600) -> np.ndarray:
        """Redimensionar imagen manteniendo aspecto"""
        height, width = image.shape[:2]
        
        if width <= max_width and height <= max_height:
            return image
        
        # Calcular factor de escala
        scale_w = max_width / width
        scale_h = max_height / height
        scale = min(scale_w, scale_h)
        
        new_width = int(width * scale)
        new_height = int(height * scale)
        
        return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)

class PlateValidator:
    """Validador de placas con diferentes patrones"""
    
    @staticmethod
    def clean_plate_text(text: str) -> str:
        """Limpiar texto de placa"""
        # Remover espacios y caracteres especiales
        cleaned = ''.join(c.upper() for c in text if c.isalnum())
        return cleaned
    
    @staticmethod
    def validate_colombian_plate(plate: str) -> bool:
        """Validar placa colombiana"""
        import re
        clean_plate = PlateValidator.clean_plate_text(plate)
        
        for pattern in config.PLATE_PATTERNS:
            if re.match(pattern, clean_plate):
                return True
        return False
    
    @staticmethod
    def get_plate_type(plate: str) -> str:
        """Determinar tipo de placa"""
        import re
        clean_plate = PlateValidator.clean_plate_text(plate)
        
        if re.match(r'^[A-Z]{3}[0-9]{3}$', clean_plate):
            return "Automóvil"
        elif re.match(r'^[A-Z]{3}[0-9]{2}[A-Z]$', clean_plate):
            return "Automóvil (Nuevo)"
        elif re.match(r'^[A-Z]{2}[0-9]{4}$', clean_plate):
            return "Motocicleta"
        elif re.match(r'^[A-Z]{1}[0-9]{5}$', clean_plate):
            return "Servicio Público"
        else:
            return "Desconocido"

def setup_logging():
    """Configurar sistema de logging"""
    config.create_directories()
    
    logging.basicConfig(
        level=getattr(logging, config.LOG_LEVEL),
        format=config.LOG_FORMAT,
        handlers=[
            logging.FileHandler(config.LOG_FILE),
            logging.StreamHandler()
        ]
    )

def get_system_info() -> Dict[str, Any]:
    """Obtener información del sistema"""
    import platform
    import psutil
    
    return {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_count": psutil.cpu_count(),
        "memory_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "opencv_version": cv2.__version__,
        "config": config.get_config_summary()
    }