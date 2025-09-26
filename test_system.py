"""
Pruebas unitarias para el sistema de detección de placas
"""

import unittest
import tempfile
import shutil
import os
import cv2
import numpy as np
from pathlib import Path
import sqlite3

# Importar módulos del sistema
import config
from detect import PlateDetector
from utils import DatabaseManager, ImageProcessor, PlateValidator

class TestPlateDetector(unittest.TestCase):
    """Pruebas para el detector de placas"""
    
    def setUp(self):
        """Configurar entorno de prueba"""
        self.temp_dir = tempfile.mkdtemp()
        self.original_base_dir = config.BASE_DIR
        config.BASE_DIR = Path(self.temp_dir)
        
        # Actualizar rutas
        config.DATA_DIR = config.BASE_DIR / "data"
        config.RAW_DIR = config.DATA_DIR / "raw"
        config.PROCESSED_DIR = config.DATA_DIR / "processed"
        config.INVOICES_DIR = config.BASE_DIR / "invoices"
        config.DATABASE_PATH = config.BASE_DIR / "test.sqlite"
        
        # Crear directorios
        config.create_directories()
    
    def tearDown(self):
        """Limpiar entorno de prueba"""
        config.BASE_DIR = self.original_base_dir
        shutil.rmtree(self.temp_dir)
    
    def test_sanitize_filename(self):
        """Probar sanitización de nombres de archivo"""
        detector = PlateDetector()
        
        # Casos de prueba
        test_cases = [
            ("normal.jpg", "normal.jpg"),
            ("file<>name.jpg", "file__name.jpg"),
            ("path/traversal/../attack.jpg", "path_traversal_.._attack.jpg"),
            ("very_long_filename_" + "x" * 200 + ".jpg", "very_long_filename_" + "x" * 67 + ".jpg")
        ]
        
        for input_name, expected in test_cases:
            result = detector._sanitize_filename(input_name)
            self.assertEqual(result, expected)
    
    def test_validate_plate_format(self):
        """Probar validación de formatos de placa"""
        detector = PlateDetector()
        
        # Placas válidas
        valid_plates = ["ABC123", "XYZ456", "AB1234", "A12345", "DEF12G"]
        for plate in valid_plates:
            self.assertTrue(detector._validate_plate_format(plate), f"Placa válida rechazada: {plate}")
        
        # Placas inválidas
        invalid_plates = ["12345", "ABCDEF", "AB12", "A1B2C3", ""]
        for plate in invalid_plates:
            self.assertFalse(detector._validate_plate_format(plate), f"Placa inválida aceptada: {plate}")
    
    def test_process_empty_image(self):
        """Probar procesamiento de imagen vacía"""
        detector = PlateDetector()
        
        # Imagen vacía
        empty_image = None
        result = detector.process_image(empty_image)
        self.assertEqual(result, [])
        
        # Imagen con tamaño cero
        zero_image = np.array([])
        result = detector.process_image(zero_image)
        self.assertEqual(result, [])

class TestDatabaseManager(unittest.TestCase):
    """Pruebas para el gestor de base de datos"""
    
    def setUp(self):
        """Configurar base de datos de prueba"""
        self.temp_db = tempfile.NamedTemporaryFile(delete=False, suffix='.sqlite')
        self.temp_db.close()
        self.db_manager = DatabaseManager(self.temp_db.name)
        
        # Crear tabla manualmente para pruebas
        with sqlite3.connect(self.temp_db.name) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                CREATE TABLE records (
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
            
            # Insertar datos de prueba
            test_data = [
                ('ABC123', '2024-01-01 10:00:00', 'test1.jpg', 0.9, 0.8, 'invoice1.pdf'),
                ('XYZ456', '2024-01-01 11:00:00', 'test2.jpg', 0.85, 0.75, 'invoice2.pdf'),
                ('ABC123', '2024-01-02 09:00:00', 'test3.jpg', 0.92, 0.82, 'invoice3.pdf'),
            ]
            
            cursor.executemany(
                'INSERT INTO records (plate, timestamp, file_path, detection_confidence, ocr_confidence, invoice_path) VALUES (?, ?, ?, ?, ?, ?)',
                test_data
            )
            conn.commit()
    
    def tearDown(self):
        """Limpiar base de datos de prueba"""
        os.unlink(self.temp_db.name)
    
    def test_get_all_detections(self):
        """Probar obtención de todas las detecciones"""
        detections = self.db_manager.get_all_detections()
        self.assertEqual(len(detections), 3)
        self.assertEqual(detections[0]['plate'], 'ABC123')  # Ordenado por created_at DESC
    
    def test_get_detections_by_date(self):
        """Probar obtención de detecciones por fecha"""
        detections = self.db_manager.get_detections_by_date('2024-01-01')
        self.assertEqual(len(detections), 2)
        
        detections = self.db_manager.get_detections_by_date('2024-01-02')
        self.assertEqual(len(detections), 1)
        
        detections = self.db_manager.get_detections_by_date('2024-01-03')
        self.assertEqual(len(detections), 0)
    
    def test_get_statistics(self):
        """Probar obtención de estadísticas"""
        stats = self.db_manager.get_statistics()
        
        self.assertEqual(stats['total_detections'], 3)
        self.assertAlmostEqual(stats['avg_detection_confidence'], 0.89, places=2)
        self.assertAlmostEqual(stats['avg_ocr_confidence'], 0.79, places=2)

class TestImageProcessor(unittest.TestCase):
    """Pruebas para el procesador de imágenes"""
    
    def test_enhance_image(self):
        """Probar mejora de imagen"""
        # Crear imagen de prueba
        test_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        
        enhanced = ImageProcessor.enhance_image(test_image)
        
        # Verificar que la imagen mejorada tiene el tamaño correcto
        self.assertEqual(enhanced.shape, (100, 100))
        self.assertEqual(enhanced.dtype, np.uint8)
    
    def test_resize_image(self):
        """Probar redimensionamiento de imagen"""
        # Imagen grande
        large_image = np.zeros((1200, 1600, 3), dtype=np.uint8)
        resized = ImageProcessor.resize_image(large_image, max_width=800, max_height=600)
        
        # Verificar que se redimensionó correctamente
        self.assertLessEqual(resized.shape[1], 800)  # width
        self.assertLessEqual(resized.shape[0], 600)  # height
        
        # Imagen pequeña (no debe cambiar)
        small_image = np.zeros((300, 400, 3), dtype=np.uint8)
        not_resized = ImageProcessor.resize_image(small_image, max_width=800, max_height=600)
        
        self.assertEqual(not_resized.shape, small_image.shape)

class TestPlateValidator(unittest.TestCase):
    """Pruebas para el validador de placas"""
    
    def test_clean_plate_text(self):
        """Probar limpieza de texto de placa"""
        test_cases = [
            ("ABC 123", "ABC123"),
            ("abc-123", "ABC123"),
            ("A B C 1 2 3", "ABC123"),
            ("ABC@123#", "ABC123"),
            ("  abc123  ", "ABC123"),
        ]
        
        for input_text, expected in test_cases:
            result = PlateValidator.clean_plate_text(input_text)
            self.assertEqual(result, expected)
    
    def test_validate_colombian_plate(self):
        """Probar validación de placas colombianas"""
        # Placas válidas
        valid_plates = ["ABC123", "XYZ456", "AB1234", "A12345", "DEF12G"]
        for plate in valid_plates:
            self.assertTrue(PlateValidator.validate_colombian_plate(plate))
        
        # Placas inválidas
        invalid_plates = ["12345", "ABCDEF", "AB12", "A1B2C3", ""]
        for plate in invalid_plates:
            self.assertFalse(PlateValidator.validate_colombian_plate(plate))
    
    def test_get_plate_type(self):
        """Probar determinación de tipo de placa"""
        test_cases = [
            ("ABC123", "Automóvil"),
            ("DEF12G", "Automóvil (Nuevo)"),
            ("AB1234", "Motocicleta"),
            ("A12345", "Servicio Público"),
            ("INVALID", "Desconocido"),
        ]
        
        for plate, expected_type in test_cases:
            result = PlateValidator.get_plate_type(plate)
            self.assertEqual(result, expected_type)

class TestIntegration(unittest.TestCase):
    """Pruebas de integración"""
    
    def setUp(self):
        """Configurar entorno de prueba de integración"""
        self.temp_dir = tempfile.mkdtemp()
        self.original_base_dir = config.BASE_DIR
        config.BASE_DIR = Path(self.temp_dir)
        
        # Actualizar rutas
        config.DATA_DIR = config.BASE_DIR / "data"
        config.RAW_DIR = config.DATA_DIR / "raw"
        config.PROCESSED_DIR = config.DATA_DIR / "processed"
        config.INVOICES_DIR = config.BASE_DIR / "invoices"
        config.DATABASE_PATH = config.BASE_DIR / "test.sqlite"
        
        # Crear directorios
        config.create_directories()
    
    def tearDown(self):
        """Limpiar entorno de prueba"""
        config.BASE_DIR = self.original_base_dir
        shutil.rmtree(self.temp_dir)
    
    def test_create_directories(self):
        """Probar creación de directorios"""
        config.create_directories()
        
        # Verificar que todos los directorios existen
        self.assertTrue(config.DATA_DIR.exists())
        self.assertTrue(config.RAW_DIR.exists())
        self.assertTrue(config.PROCESSED_DIR.exists())
        self.assertTrue(config.INVOICES_DIR.exists())

def create_test_image_with_text(text="ABC123", size=(200, 100)):
    """Crear imagen de prueba con texto"""
    image = np.ones((*size, 3), dtype=np.uint8) * 255  # Fondo blanco
    
    # Añadir texto
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1
    color = (0, 0, 0)  # Negro
    thickness = 2
    
    # Calcular posición del texto
    text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
    text_x = (size[1] - text_size[0]) // 2
    text_y = (size[0] + text_size[1]) // 2
    
    cv2.putText(image, text, (text_x, text_y), font, font_scale, color, thickness)
    
    return image

if __name__ == '__main__':
    # Configurar suite de pruebas
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Añadir todas las clases de prueba
    test_classes = [
        TestPlateDetector,
        TestDatabaseManager,
        TestImageProcessor,
        TestPlateValidator,
        TestIntegration
    ]
    
    for test_class in test_classes:
        tests = loader.loadTestsFromTestCase(test_class)
        suite.addTests(tests)
    
    # Ejecutar pruebas
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Mostrar resumen
    print(f"\n{'='*50}")
    print(f"RESUMEN DE PRUEBAS")
    print(f"{'='*50}")
    print(f"Pruebas ejecutadas: {result.testsRun}")
    print(f"Errores: {len(result.errors)}")
    print(f"Fallos: {len(result.failures)}")
    print(f"Éxito: {result.wasSuccessful()}")
    
    if result.errors:
        print(f"\nERRORES:")
        for test, error in result.errors:
            print(f"- {test}: {error}")
    
    if result.failures:
        print(f"\nFALLOS:")
        for test, failure in result.failures:
            print(f"- {test}: {failure}")