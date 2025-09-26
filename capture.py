import cv2
import time
import logging
import argparse
import signal
import sys
from typing import Optional
from detect import procesar_imagen

# Configuración de logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class CameraCapture:
    def __init__(self, camera_index: int = 0, capture_interval: int = 3):
        self.camera_index = camera_index
        self.capture_interval = capture_interval
        self.cap: Optional[cv2.VideoCapture] = None
        self.running = False
        
        # Configurar manejo de señales para cierre limpio
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
    
    def _signal_handler(self, signum, frame):
        """Manejar señales de interrupción para cierre limpio"""
        logger.info(f"Señal {signum} recibida. Cerrando aplicación...")
        self.stop()
        sys.exit(0)
    
    def _initialize_camera(self) -> bool:
        """Inicializar cámara con configuración optimizada"""
        try:
            self.cap = cv2.VideoCapture(self.camera_index)
            
            if not self.cap.isOpened():
                logger.error(f"No se puede abrir la cámara {self.camera_index}")
                return False
            
            # Configurar propiedades de la cámara
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            
            # Verificar configuración
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = int(self.cap.get(cv2.CAP_PROP_FPS))
            
            logger.info(f"Cámara inicializada: {width}x{height} @ {fps}fps")
            return True
            
        except Exception as e:
            logger.error(f"Error inicializando cámara: {e}")
            return False
    
    def start(self):
        """Iniciar captura de video"""
        if not self._initialize_camera():
            return
        
        self.running = True
        logger.info("Iniciando captura de placas...")
        logger.info(f"Intervalo de captura: {self.capture_interval} segundos")
        logger.info("Presiona Ctrl+C para detener")
        
        frame_count = 0
        last_capture_time = 0
        
        try:
            while self.running:
                ret, frame = self.cap.read()
                
                if not ret:
                    logger.warning("No se pudo leer frame de la cámara")
                    time.sleep(0.1)
                    continue
                
                frame_count += 1
                current_time = time.time()
                
                # Procesar frame según intervalo configurado
                if current_time - last_capture_time >= self.capture_interval:
                    self._process_frame(frame, frame_count)
                    last_capture_time = current_time
                
                # Mostrar preview (opcional)
                self._show_preview(frame)
                
                # Pequeña pausa para no saturar CPU
                time.sleep(0.03)  # ~30 FPS
                
        except KeyboardInterrupt:
            logger.info("Interrupción por teclado detectada")
        except Exception as e:
            logger.error(f"Error durante captura: {e}")
        finally:
            self.stop()
    
    def _process_frame(self, frame, frame_count: int):
        """Procesar frame para detección de placas"""
        try:
            timestamp = int(time.time())
            filename = f"frame_{timestamp}_{frame_count}.jpg"
            
            logger.info(f"Procesando frame {frame_count}...")
            
            plates = procesar_imagen(frame, save_name=filename)
            
            if plates:
                logger.info(f"¡Placas detectadas en frame {frame_count}!")
                for plate, det_conf, ocr_conf in plates:
                    logger.info(f"  - Placa: {plate} (Detección: {det_conf:.2f}, OCR: {ocr_conf:.2f})")
            else:
                logger.info(f"No se detectaron placas en frame {frame_count}")
                
        except Exception as e:
            logger.error(f"Error procesando frame {frame_count}: {e}")
    
    def _show_preview(self, frame):
        """Mostrar preview de la cámara (opcional)"""
        try:
            # Redimensionar para preview
            preview = cv2.resize(frame, (640, 480))
            
            # Añadir información en pantalla
            cv2.putText(preview, "Detector de Placas - Presiona 'q' para salir", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(preview, f"Intervalo: {self.capture_interval}s", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow('Captura de Placas', preview)
            
            # Verificar si se presionó 'q' para salir
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                logger.info("Salida solicitada por usuario")
                self.running = False
                
        except Exception as e:
            logger.warning(f"Error mostrando preview: {e}")
    
    def stop(self):
        """Detener captura y liberar recursos"""
        self.running = False
        
        if self.cap is not None:
            self.cap.release()
            logger.info("Cámara liberada")
        
        cv2.destroyAllWindows()
        logger.info("Ventanas cerradas")

def main():
    """Función principal con argumentos de línea de comandos"""
    parser = argparse.ArgumentParser(description='Captura y detección de placas vehiculares')
    parser.add_argument('--camera', '-c', type=int, default=0, 
                       help='Índice de la cámara (default: 0)')
    parser.add_argument('--interval', '-i', type=int, default=3, 
                       help='Intervalo entre capturas en segundos (default: 3)')
    parser.add_argument('--no-preview', action='store_true', 
                       help='Deshabilitar preview de video')
    
    args = parser.parse_args()
    
    # Crear y configurar capturador
    capture = CameraCapture(camera_index=args.camera, capture_interval=args.interval)
    
    # Iniciar captura
    capture.start()

if __name__ == "__main__":
    main()
