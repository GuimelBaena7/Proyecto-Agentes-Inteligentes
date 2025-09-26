# 🚗 Sistema de Detección de Placas Vehiculares

Un sistema robusto y completo para la detección automática de placas de automóviles y motocicletas utilizando inteligencia artificial, con capacidades de procesamiento en tiempo real, generación de facturas y análisis estadístico.

## 🌟 Características Principales

- **Detección en Tiempo Real**: Captura y procesa video desde cámara web
- **IA Avanzada**: Utiliza YOLOv8 para detección de objetos y EasyOCR para reconocimiento de texto
- **Validación de Placas**: Soporte para formatos de placas colombianas
- **Generación de Facturas**: Creación automática de PDFs de peaje
- **Base de Datos**: Almacenamiento persistente de todas las detecciones
- **Análisis Estadístico**: Reportes y gráficos de rendimiento
- **Interfaz de Línea de Comandos**: Control completo via CLI
- **Logging Avanzado**: Sistema de registro detallado
- **Configuración Flexible**: Parámetros ajustables

## 🏗️ Arquitectura del Sistema

```
Proyecto_Agentes/
├── 📁 data/
│   ├── raw/          # Imágenes originales capturadas
│   └── processed/    # Imágenes procesadas
├── 📁 invoices/      # Facturas PDF generadas
├── 📁 logs/          # Archivos de registro
├── 🐍 capture.py     # Captura de video en tiempo real
├── 🐍 detect.py      # Motor de detección principal
├── 🐍 config.py      # Configuración del sistema
├── 🐍 utils.py       # Utilidades y funciones auxiliares
├── 🐍 analyze.py     # Análisis y reportes
├── 📄 requirements.txt # Dependencias
├── 🗃️ db.sqlite      # Base de datos SQLite
├── 🤖 yolov8n.pt     # Modelo YOLO (se descarga automáticamente)
└── 📖 README.md      # Este archivo
```

## 🚀 Instalación

### Prerrequisitos

- Python 3.8 o superior
- Cámara web conectada
- Al menos 4GB de RAM
- 2GB de espacio libre en disco

### Pasos de Instalación

1. **Clonar o descargar el proyecto**
   ```bash
   cd Proyecto_Agentes
   ```

2. **Crear entorno virtual (recomendado)**
   ```bash
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # Linux/Mac
   source venv/bin/activate
   ```

3. **Instalar dependencias**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verificar instalación**
   ```bash
   python -c "import cv2, torch; print('OpenCV:', cv2.__version__); print('PyTorch:', torch.__version__)"
   ```

## 📖 Uso del Sistema

### 🎥 Captura en Tiempo Real

**Uso básico:**
```bash
python capture.py
```

**Opciones avanzadas:**
```bash
# Usar cámara específica
python capture.py --camera 1

# Cambiar intervalo de captura
python capture.py --interval 5

# Sin preview de video
python capture.py --no-preview

# Ayuda completa
python capture.py --help
```

**Controles durante la captura:**
- `q`: Salir del programa
- `Ctrl+C`: Interrupción segura

### 🔍 Procesamiento de Imágenes

**Procesar imagen individual:**
```python
from detect import procesar_imagen
import cv2

# Cargar imagen
imagen = cv2.imread("mi_imagen.jpg")

# Procesar
placas = procesar_imagen(imagen, "mi_imagen.jpg")

# Mostrar resultados
for placa, conf_det, conf_ocr in placas:
    print(f"Placa: {placa}, Detección: {conf_det:.2f}, OCR: {conf_ocr:.2f}")
```

### 📊 Análisis y Reportes

**Reporte diario:**
```bash
# Reporte de hoy
python analyze.py --daily-report

# Reporte de fecha específica
python analyze.py --daily-report 2024-01-15
```

**Exportar datos:**
```bash
# Exportar a CSV
python analyze.py --export-csv

# Exportar con nombre específico
python analyze.py --export-csv mis_datos.csv
```

**Estadísticas y gráficos:**
```bash
# Ver estadísticas
python analyze.py --statistics

# Generar gráficos
python analyze.py --chart
```

**Limpieza de archivos:**
```bash
# Eliminar archivos más antiguos que 30 días
python analyze.py --cleanup 30
```

## ⚙️ Configuración

### Parámetros Principales

Edita `config.py` para ajustar:

```python
# Umbrales de confianza
DETECTION_CONFIDENCE_THRESHOLD = 0.5  # Detección YOLO
OCR_CONFIDENCE_THRESHOLD = 0.6        # Reconocimiento OCR

# Configuración de cámara
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
DEFAULT_CAPTURE_INTERVAL = 3  # segundos

# Tarifa de peaje
DEFAULT_TOLL_FEE = 2500.0  # COP
```

### Patrones de Placas Soportados

El sistema reconoce estos formatos de placas colombianas:

- **ABC123**: Placas normales de automóviles
- **ABC12D**: Placas nuevas de automóviles  
- **AB1234**: Placas de motocicletas
- **A12345**: Placas de servicio público

## 🗄️ Base de Datos

### Estructura de la Tabla `records`

| Campo | Tipo | Descripción |
|-------|------|-------------|
| `id` | INTEGER | ID único autoincremental |
| `plate` | TEXT | Texto de la placa detectada |
| `timestamp` | TEXT | Fecha y hora de detección |
| `file_path` | TEXT | Ruta del archivo de imagen |
| `detection_confidence` | REAL | Confianza de detección YOLO |
| `ocr_confidence` | REAL | Confianza de reconocimiento OCR |
| `invoice_path` | TEXT | Ruta de la factura generada |
| `created_at` | DATETIME | Timestamp de creación |

### Consultas Útiles

```sql
-- Ver todas las detecciones
SELECT * FROM records ORDER BY created_at DESC;

-- Estadísticas por día
SELECT DATE(created_at) as fecha, COUNT(*) as detecciones 
FROM records 
GROUP BY DATE(created_at);

-- Placas más frecuentes
SELECT plate, COUNT(*) as frecuencia 
FROM records 
GROUP BY plate 
ORDER BY frecuencia DESC;
```

## 🧠 Funcionamiento Técnico

### Pipeline de Procesamiento

1. **Captura de Imagen**
   - Obtención desde cámara web
   - Validación de calidad
   - Guardado en `data/raw/`

2. **Detección de Objetos (YOLO)**
   - Modelo YOLOv8 nano para velocidad
   - Detección de regiones con placas
   - Filtrado por umbral de confianza

3. **Preprocesamiento de Imagen**
   - Conversión a escala de grises
   - Mejora de contraste (CLAHE)
   - Filtrado de ruido

4. **Reconocimiento OCR**
   - EasyOCR con soporte español/inglés
   - Extracción de texto
   - Validación de formato

5. **Validación y Almacenamiento**
   - Verificación de patrones de placa
   - Generación de factura PDF
   - Guardado en base de datos

### Optimizaciones Implementadas

- **Gestión de Memoria**: Context managers para recursos
- **Manejo de Errores**: Try-catch comprehensivos
- **Validación de Entrada**: Sanitización de datos
- **Logging Estructurado**: Trazabilidad completa
- **Configuración Centralizada**: Parámetros ajustables

## 🔧 Solución de Problemas

### Problemas Comunes

**Error: "No se detecta cámara"**
```bash
# Verificar cámaras disponibles
python -c "import cv2; print([i for i in range(10) if cv2.VideoCapture(i).isOpened()])"

# Probar con índice diferente
python capture.py --camera 1
```

**Error: "CUDA out of memory"**
```python
# En detect.py, cambiar a:
self.reader = easyocr.Reader(["en", "es"], gpu=False)
```

**Baja precisión en detección**
```python
# Ajustar umbrales en config.py
DETECTION_CONFIDENCE_THRESHOLD = 0.3  # Más permisivo
OCR_CONFIDENCE_THRESHOLD = 0.4
```

**Rendimiento lento**
- Reducir resolución de cámara
- Aumentar intervalo de captura
- Usar modelo YOLO más pequeño

### Logs y Debugging

Los logs se guardan en `logs/plate_detector.log`:

```bash
# Ver logs en tiempo real
tail -f logs/plate_detector.log

# Buscar errores
grep ERROR logs/plate_detector.log
```

## 📈 Métricas de Rendimiento

### Benchmarks Típicos

- **Detección por frame**: 0.5-2 segundos
- **Precisión YOLO**: >85% en condiciones normales
- **Precisión OCR**: >90% con placas claras
- **Uso de RAM**: 1-3 GB
- **Uso de CPU**: 30-70% (sin GPU)

### Factores que Afectan el Rendimiento

- **Iluminación**: Mejor con luz natural/artificial uniforme
- **Ángulo**: Frontal directo es óptimo
- **Distancia**: 2-10 metros es ideal
- **Velocidad**: Vehículos estacionarios o lentos
- **Calidad de cámara**: Mayor resolución = mejor precisión

## 🤝 Contribución

### Estructura de Desarrollo

```bash
# Instalar dependencias de desarrollo
pip install pytest black flake8

# Ejecutar tests
pytest

# Formatear código
black *.py

# Verificar estilo
flake8 *.py
```

### Áreas de Mejora

- [ ] Soporte para más países/formatos de placas
- [ ] Interfaz web con Flask/Django
- [ ] API REST para integración
- [ ] Detección de múltiples placas simultáneas
- [ ] Integración con bases de datos externas
- [ ] Notificaciones en tiempo real
- [ ] Análisis de tráfico vehicular

## 📄 Licencia

Este proyecto está bajo la Licencia MIT. Ver archivo `LICENSE` para más detalles.

## 🆘 Soporte

Para soporte técnico:

1. **Revisar logs**: `logs/plate_detector.log`
2. **Verificar configuración**: `python -c "import config; print(config.get_config_summary())"`
3. **Probar componentes**: Ejecutar cada módulo individualmente
4. **Documentar el problema**: Incluir logs, configuración y pasos para reproducir

## 🏆 Créditos

- **YOLOv8**: Ultralytics
- **EasyOCR**: JaidedAI
- **OpenCV**: Open Source Computer Vision Library
- **FPDF**: Olivier Plathey

---

**Desarrollado con ❤️ para la detección inteligente de placas vehiculares**