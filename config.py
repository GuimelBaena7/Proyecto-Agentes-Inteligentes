"""
Configuración del Sistema de Detección de Placas
"""

import os
from pathlib import Path

# Configuración de directorios
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
INVOICES_DIR = BASE_DIR / "invoices"
LOGS_DIR = BASE_DIR / "logs"

# Configuración de base de datos
DATABASE_PATH = BASE_DIR / "db.sqlite"

# Configuración de modelos
YOLO_MODEL_PATH = BASE_DIR / "yolov8n.pt"
OCR_LANGUAGES = ["en", "es"]

# Configuración de detección
DETECTION_CONFIDENCE_THRESHOLD = 0.5
OCR_CONFIDENCE_THRESHOLD = 0.6
MAX_FILENAME_LENGTH = 100

# Configuración de cámara
DEFAULT_CAMERA_INDEX = 0
DEFAULT_CAPTURE_INTERVAL = 3
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 30

# Configuración de facturación
DEFAULT_TOLL_FEE = 2500.0
INVOICE_CURRENCY = "COP"

# Patrones de placas válidas (Colombia)
PLATE_PATTERNS = [
    r'^[A-Z]{3}[0-9]{3}$',      # ABC123 (placas normales)
    r'^[A-Z]{3}[0-9]{2}[A-Z]$', # ABC12D (placas nuevas)
    r'^[A-Z]{2}[0-9]{4}$',      # AB1234 (motos)
    r'^[A-Z]{1}[0-9]{5}$',      # A12345 (servicio público)
]

# Configuración de logging
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_FILE = LOGS_DIR / "plate_detector.log"

# Extensiones de archivo permitidas
ALLOWED_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}

# Configuración de procesamiento de imagen
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)

# Configuración de preview
PREVIEW_WIDTH = 640
PREVIEW_HEIGHT = 480
PREVIEW_FPS = 30

def create_directories():
    """Crear todos los directorios necesarios"""
    directories = [DATA_DIR, RAW_DIR, PROCESSED_DIR, INVOICES_DIR, LOGS_DIR]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

def get_config_summary():
    """Obtener resumen de configuración"""
    return {
        "base_dir": str(BASE_DIR),
        "database": str(DATABASE_PATH),
        "yolo_model": str(YOLO_MODEL_PATH),
        "detection_threshold": DETECTION_CONFIDENCE_THRESHOLD,
        "ocr_threshold": OCR_CONFIDENCE_THRESHOLD,
        "toll_fee": DEFAULT_TOLL_FEE,
        "camera_resolution": f"{CAMERA_WIDTH}x{CAMERA_HEIGHT}",
        "supported_patterns": len(PLATE_PATTERNS)
    }