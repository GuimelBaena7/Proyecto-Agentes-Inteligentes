import cv2
import time
import os
import sqlite3
import re
import logging
from contextlib import contextmanager
from pathlib import Path
from typing import List, Tuple, Optional
from ultralytics import YOLO
import easyocr
from fpdf import FPDF
import config
from utils import setup_logging

# Configurar logging
setup_logging()
logger = logging.getLogger(__name__)

class PlateDetector:
    def __init__(self):
        self._setup_directories()
        self._setup_database()
        self._load_models()
    
    def _setup_directories(self):
        """Crear directorios necesarios de forma segura"""
        config.create_directories()
        logger.info("Directorios configurados correctamente")
    
    def _setup_database(self):
        """Configurar base de datos con manejo de errores"""
        try:
            self.db_path = str(config.DATABASE_PATH)
            with self._get_db_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS records (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        plate TEXT NOT NULL,
                        timestamp TEXT NOT NULL,
                        file_path TEXT NOT NULL,
                        detection_confidence REAL NOT NULL,
                        ocr_confidence REAL NOT NULL,
                        invoice_path TEXT,
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                    )
                ''')
                conn.commit()
                logger.info("Base de datos configurada correctamente")
        except sqlite3.Error as e:
            logger.error(f"Error configurando base de datos: {e}")
            raise
    
    @contextmanager
    def _get_db_connection(self):
        """Context manager para conexiones de base de datos"""
        conn = None
        try:
            conn = sqlite3.connect(self.db_path, check_same_thread=False)
            yield conn
        except sqlite3.Error as e:
            if conn:
                conn.rollback()
            logger.error(f"Error de base de datos: {e}")
            raise
        finally:
            if conn:
                conn.close()
    
    def _load_models(self):
        """Cargar modelos YOLO y OCR con manejo de errores"""
        try:
            self.model = YOLO(str(config.YOLO_MODEL_PATH))
            logger.info("Modelo YOLO cargado correctamente")
        except Exception as e:
            logger.error(f"Error cargando modelo YOLO: {e}")
            raise
        
        try:
            self.reader = easyocr.Reader(config.OCR_LANGUAGES, gpu=False)
            logger.info("Modelo OCR cargado correctamente")
        except Exception as e:
            logger.error(f"Error cargando modelo OCR: {e}")
            raise

    def _sanitize_filename(self, filename: str) -> str:
        """Sanitizar nombre de archivo para prevenir path traversal"""
        # Remover caracteres peligrosos
        sanitized = re.sub(r'[<>:"/\\|?*]', '_', filename)
        # Limitar longitud
        if len(sanitized) > config.MAX_FILENAME_LENGTH:
            sanitized = sanitized[:config.MAX_FILENAME_LENGTH]
        return sanitized
    
    def _validate_plate_format(self, plate: str) -> bool:
        """Validar formato de placa colombiana"""
        plate_clean = plate.upper().replace(' ', '').replace('-', '')
        return any(re.match(pattern, plate_clean) for pattern in config.PLATE_PATTERNS)
    
    def _generate_invoice(self, plate: str, fee: float = None) -> Optional[str]:
        """Generar factura PDF de forma segura"""
        if fee is None:
            fee = config.DEFAULT_TOLL_FEE
            
        try:
            # Sanitizar placa para nombre de archivo
            safe_plate = self._sanitize_filename(plate)
            timestamp = int(time.time())
            filename = f"invoice_{safe_plate}_{timestamp}.pdf"
            output_path = config.INVOICES_DIR / filename
            
            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Arial", size=12)
            
            current_time = time.strftime("%Y-%m-%d %H:%M:%S")
            
            # Escapar contenido para PDF
            safe_plate_display = plate.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
            
            pdf.cell(200, 10, txt=f"Factura de Peaje - {current_time}", ln=1, align='C')
            pdf.ln(10)
            pdf.cell(200, 10, txt=f"Placa del Vehiculo: {safe_plate_display}", ln=1)
            pdf.cell(200, 10, txt=f"Valor del Peaje: ${fee:.2f} {config.INVOICE_CURRENCY}", ln=1)
            pdf.cell(200, 10, txt=f"Fecha y Hora: {current_time}", ln=1)
            
            pdf.output(str(output_path))
            logger.info(f"Factura generada: {output_path}")
            return str(output_path)
            
        except Exception as e:
            logger.error(f"Error generando factura para placa {plate}: {e}")
            return None

    def process_image(self, img, save_name: str = "frame.jpg") -> List[Tuple[str, float, float]]:
        """Procesar imagen para detectar placas de forma robusta"""
        if img is None or img.size == 0:
            logger.warning("Imagen vacía o inválida")
            return []
        
        try:
            # Sanitizar nombre de archivo
            safe_name = self._sanitize_filename(save_name)
            raw_path = config.RAW_DIR / safe_name
            
            # Guardar imagen original
            success = cv2.imwrite(str(raw_path), img)
            if not success:
                logger.error(f"No se pudo guardar la imagen: {raw_path}")
                return []
            
            # Detectar objetos con YOLO
            results = self.model(img)[0]
            plates = []
            
            if not hasattr(results, 'boxes') or results.boxes is None:
                logger.info("No se detectaron objetos en la imagen")
                return []
            
            for box, score in zip(results.boxes.xyxy.cpu().numpy(), results.boxes.conf.cpu().numpy()):
                detection_confidence = float(score)
                
                if detection_confidence < config.DETECTION_CONFIDENCE_THRESHOLD:
                    continue
                
                # Extraer región de la placa
                x1, y1, x2, y2 = map(int, box[:4])
                
                # Validar coordenadas
                if x1 >= x2 or y1 >= y2 or x1 < 0 or y1 < 0:
                    continue
                
                crop = img[y1:y2, x1:x2]
                
                if crop.size == 0:
                    continue
                
                # Preprocesar imagen para OCR
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                
                # Mejorar contraste
                clahe = cv2.createCLAHE(
                    clipLimit=config.CLAHE_CLIP_LIMIT, 
                    tileGridSize=config.CLAHE_TILE_GRID_SIZE
                )
                enhanced = clahe.apply(gray)
                
                # OCR
                try:
                    ocr_results = self.reader.readtext(enhanced)
                    
                    if not ocr_results:
                        continue
                    
                    # Obtener mejor resultado OCR
                    best_result = max(ocr_results, key=lambda x: x[2])
                    text, ocr_confidence = best_result[1], float(best_result[2])
                    
                    if ocr_confidence < config.OCR_CONFIDENCE_THRESHOLD:
                        continue
                    
                    # Limpiar y validar texto de placa
                    clean_text = text.upper().replace(' ', '').replace('-', '')
                    
                    if not self._validate_plate_format(clean_text):
                        logger.warning(f"Formato de placa inválido: {clean_text}")
                        continue
                    
                    # Generar factura
                    invoice_path = self._generate_invoice(clean_text)
                    
                    # Guardar en base de datos
                    self._save_detection(clean_text, str(raw_path), detection_confidence, 
                                       ocr_confidence, invoice_path)
                    
                    plates.append((clean_text, detection_confidence, ocr_confidence))
                    logger.info(f"Placa detectada: {clean_text} (Det: {detection_confidence:.2f}, OCR: {ocr_confidence:.2f})")
                    
                except Exception as e:
                    logger.error(f"Error en OCR: {e}")
                    continue
            
            return plates
            
        except Exception as e:
            logger.error(f"Error procesando imagen: {e}")
            return []
    
    def _save_detection(self, plate: str, file_path: str, det_conf: float, 
                       ocr_conf: float, invoice_path: Optional[str]):
        """Guardar detección en base de datos"""
        try:
            with self._get_db_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    """INSERT INTO records 
                       (plate, timestamp, file_path, detection_confidence, ocr_confidence, invoice_path) 
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (plate, time.strftime("%Y-%m-%d %H:%M:%S"), file_path, 
                     det_conf, ocr_conf, invoice_path)
                )
                conn.commit()
                logger.info(f"Detección guardada en BD: {plate}")
        except sqlite3.Error as e:
            logger.error(f"Error guardando en BD: {e}")

# Instancia global del detector
detector = PlateDetector()

def procesar_imagen(img, save_name: str = "frame.jpg") -> List[Tuple[str, float, float]]:
    """Función de compatibilidad con la API anterior"""
    return detector.process_image(img, save_name)
