"""
Script de instalación y configuración inicial del sistema
"""

import os
import sys
import subprocess
import sqlite3
from pathlib import Path
import logging

def setup_logging():
    """Configurar logging básico"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)

def check_python_version():
    """Verificar versión de Python"""
    logger = logging.getLogger(__name__)
    
    if sys.version_info < (3, 8):
        logger.error("Se requiere Python 3.8 o superior")
        logger.error(f"Versión actual: {sys.version}")
        return False
    
    logger.info(f"Python {sys.version} - ✓")
    return True

def create_directories():
    """Crear estructura de directorios"""
    logger = logging.getLogger(__name__)
    
    directories = [
        "data",
        "data/raw", 
        "data/processed",
        "invoices",
        "logs"
    ]
    
    for directory in directories:
        try:
            Path(directory).mkdir(parents=True, exist_ok=True)
            logger.info(f"Directorio creado: {directory} - ✓")
        except Exception as e:
            logger.error(f"Error creando directorio {directory}: {e}")
            return False
    
    return True

def install_requirements():
    """Instalar dependencias"""
    logger = logging.getLogger(__name__)
    
    if not Path("requirements.txt").exists():
        logger.error("Archivo requirements.txt no encontrado")
        return False
    
    try:
        logger.info("Instalando dependencias...")
        result = subprocess.run([
            sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
        ], capture_output=True, text=True, check=True)
        
        logger.info("Dependencias instaladas - ✓")
        return True
        
    except subprocess.CalledProcessError as e:
        logger.error(f"Error instalando dependencias: {e}")
        logger.error(f"Salida: {e.stdout}")
        logger.error(f"Error: {e.stderr}")
        return False

def setup_database():
    """Configurar base de datos inicial"""
    logger = logging.getLogger(__name__)
    
    try:
        conn = sqlite3.connect("db.sqlite")
        cursor = conn.cursor()
        
        # Crear tabla principal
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
        
        # Crear índices para mejor rendimiento
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_plate ON records(plate)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_timestamp ON records(timestamp)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_created_at ON records(created_at)')
        
        conn.commit()
        conn.close()
        
        logger.info("Base de datos configurada - ✓")
        return True
        
    except Exception as e:
        logger.error(f"Error configurando base de datos: {e}")
        return False

def test_camera():
    """Probar acceso a cámara"""
    logger = logging.getLogger(__name__)
    
    try:
        import cv2
        
        # Probar cámaras disponibles
        available_cameras = []
        for i in range(5):  # Probar primeras 5 cámaras
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                available_cameras.append(i)
                cap.release()
        
        if available_cameras:
            logger.info(f"Cámaras disponibles: {available_cameras} - ✓")
            return True
        else:
            logger.warning("No se encontraron cámaras disponibles")
            return False
            
    except ImportError:
        logger.error("OpenCV no está instalado correctamente")
        return False
    except Exception as e:
        logger.error(f"Error probando cámara: {e}")
        return False

def test_models():
    """Probar carga de modelos"""
    logger = logging.getLogger(__name__)
    
    try:
        # Probar YOLO
        from ultralytics import YOLO
        model = YOLO("yolov8n.pt")
        logger.info("Modelo YOLO cargado - ✓")
        
        # Probar EasyOCR
        import easyocr
        reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        logger.info("Modelo OCR cargado - ✓")
        
        return True
        
    except Exception as e:
        logger.error(f"Error cargando modelos: {e}")
        return False

def create_sample_config():
    """Crear archivo de configuración de ejemplo"""
    logger = logging.getLogger(__name__)
    
    config_content = """# Configuración Local del Sistema
# Copia este archivo como 'local_config.py' y ajusta los valores

# Configuración de cámara
CAMERA_INDEX = 0
CAPTURE_INTERVAL = 3

# Umbrales de confianza
DETECTION_THRESHOLD = 0.5
OCR_THRESHOLD = 0.6

# Configuración de facturación
TOLL_FEE = 2500.0
COMPANY_NAME = "Mi Empresa de Peajes"
COMPANY_ADDRESS = "Dirección de la empresa"

# Configuración de logging
LOG_LEVEL = "INFO"
ENABLE_FILE_LOGGING = True

# Configuración de base de datos
DATABASE_BACKUP_ENABLED = True
BACKUP_INTERVAL_HOURS = 24
"""
    
    try:
        with open("config_example.py", "w", encoding="utf-8") as f:
            f.write(config_content)
        logger.info("Archivo de configuración de ejemplo creado - ✓")
        return True
    except Exception as e:
        logger.error(f"Error creando configuración de ejemplo: {e}")
        return False

def run_basic_test():
    """Ejecutar prueba básica del sistema"""
    logger = logging.getLogger(__name__)
    
    try:
        import numpy as np
        import cv2
        from detect import detector
        
        # Crear imagen de prueba
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(test_image, "TEST IMAGE", (200, 240), 
                   cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
        
        # Probar detección
        results = detector.process_image(test_image, "test_image.jpg")
        
        logger.info("Prueba básica del sistema completada - ✓")
        return True
        
    except Exception as e:
        logger.error(f"Error en prueba básica: {e}")
        return False

def main():
    """Función principal de instalación"""
    logger = setup_logging()
    
    print("=" * 60)
    print("🚗 INSTALADOR DEL SISTEMA DE DETECCIÓN DE PLACAS")
    print("=" * 60)
    
    steps = [
        ("Verificando versión de Python", check_python_version),
        ("Creando directorios", create_directories),
        ("Instalando dependencias", install_requirements),
        ("Configurando base de datos", setup_database),
        ("Probando acceso a cámara", test_camera),
        ("Probando modelos de IA", test_models),
        ("Creando configuración de ejemplo", create_sample_config),
        ("Ejecutando prueba básica", run_basic_test),
    ]
    
    failed_steps = []
    
    for step_name, step_function in steps:
        print(f"\n📋 {step_name}...")
        try:
            if step_function():
                print(f"✅ {step_name} - COMPLETADO")
            else:
                print(f"❌ {step_name} - FALLÓ")
                failed_steps.append(step_name)
        except Exception as e:
            print(f"❌ {step_name} - ERROR: {e}")
            failed_steps.append(step_name)
    
    print("\n" + "=" * 60)
    
    if not failed_steps:
        print("🎉 ¡INSTALACIÓN COMPLETADA EXITOSAMENTE!")
        print("\n📖 Próximos pasos:")
        print("1. Revisar el archivo README.md para instrucciones detalladas")
        print("2. Ejecutar: python capture.py --help")
        print("3. Iniciar captura: python capture.py")
        print("4. Ver análisis: python analyze.py --help")
    else:
        print("⚠️  INSTALACIÓN COMPLETADA CON ADVERTENCIAS")
        print(f"\n❌ Pasos que fallaron: {len(failed_steps)}")
        for step in failed_steps:
            print(f"   - {step}")
        print("\n🔧 Revisa los logs arriba para más detalles")
        print("💡 Puedes continuar, pero algunas funciones pueden no trabajar correctamente")
    
    print("\n📞 Para soporte, revisa el archivo README.md")
    print("=" * 60)

if __name__ == "__main__":
    main()