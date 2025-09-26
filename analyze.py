"""
Script para análisis y generación de reportes del sistema de detección de placas
"""

import argparse
import json
import csv
from datetime import datetime, timedelta
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from utils import DatabaseManager, setup_logging
import config

def generate_daily_report(db_manager: DatabaseManager, date: str = None):
    """Generar reporte diario"""
    if date is None:
        date = datetime.now().strftime("%Y-%m-%d")
    
    detections = db_manager.get_detections_by_date(date)
    
    print(f"\n=== REPORTE DIARIO - {date} ===")
    print(f"Total de detecciones: {len(detections)}")
    
    if not detections:
        print("No hay detecciones para esta fecha.")
        return
    
    # Estadísticas de confianza
    det_confidences = [d['detection_confidence'] for d in detections]
    ocr_confidences = [d['ocr_confidence'] for d in detections]
    
    print(f"Confianza promedio detección: {sum(det_confidences)/len(det_confidences):.2f}")
    print(f"Confianza promedio OCR: {sum(ocr_confidences)/len(ocr_confidences):.2f}")
    
    # Placas únicas
    unique_plates = set(d['plate'] for d in detections)
    print(f"Placas únicas detectadas: {len(unique_plates)}")
    
    # Horarios de mayor actividad
    hours = {}
    for detection in detections:
        hour = detection['timestamp'].split(' ')[1].split(':')[0]
        hours[hour] = hours.get(hour, 0) + 1
    
    if hours:
        peak_hour = max(hours, key=hours.get)
        print(f"Hora de mayor actividad: {peak_hour}:00 ({hours[peak_hour]} detecciones)")
    
    print("\nPrimeras 10 detecciones:")
    for i, detection in enumerate(detections[:10], 1):
        print(f"{i:2d}. {detection['plate']} - {detection['timestamp']} "
              f"(Det: {detection['detection_confidence']:.2f}, OCR: {detection['ocr_confidence']:.2f})")

def export_to_csv(db_manager: DatabaseManager, output_file: str = None):
    """Exportar datos a CSV"""
    if output_file is None:
        output_file = f"detections_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    
    detections = db_manager.get_all_detections()
    
    if not detections:
        print("No hay datos para exportar.")
        return
    
    with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['id', 'plate', 'timestamp', 'file_path', 'detection_confidence', 
                     'ocr_confidence', 'invoice_path', 'created_at']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        for detection in detections:
            writer.writerow(detection)
    
    print(f"Datos exportados a: {output_file}")
    print(f"Total de registros: {len(detections)}")

def generate_statistics_chart(db_manager: DatabaseManager):
    """Generar gráfico de estadísticas"""
    stats = db_manager.get_statistics()
    
    if not stats or not stats.get('daily_stats'):
        print("No hay suficientes datos para generar gráficos.")
        return
    
    # Preparar datos para gráfico
    dates = [stat[0] for stat in stats['daily_stats']]
    counts = [stat[1] for stat in stats['daily_stats']]
    
    # Crear gráfico
    plt.figure(figsize=(12, 8))
    
    # Subplot 1: Detecciones por día
    plt.subplot(2, 2, 1)
    plt.bar(dates, counts, color='skyblue')
    plt.title('Detecciones por Día (Últimos 7 días)')
    plt.xlabel('Fecha')
    plt.ylabel('Número de Detecciones')
    plt.xticks(rotation=45)
    
    # Subplot 2: Placas más frecuentes
    if stats.get('frequent_plates'):
        plt.subplot(2, 2, 2)
        plates = [plate[0] for plate in stats['frequent_plates'][:5]]
        counts = [plate[1] for plate in stats['frequent_plates'][:5]]
        plt.bar(plates, counts, color='lightcoral')
        plt.title('Top 5 Placas Más Detectadas')
        plt.xlabel('Placa')
        plt.ylabel('Frecuencia')
        plt.xticks(rotation=45)
    
    # Subplot 3: Confianza promedio
    plt.subplot(2, 2, 3)
    confidences = ['Detección', 'OCR']
    values = [stats.get('avg_detection_confidence', 0), stats.get('avg_ocr_confidence', 0)]
    plt.bar(confidences, values, color=['lightgreen', 'orange'])
    plt.title('Confianza Promedio')
    plt.ylabel('Confianza (%)')
    plt.ylim(0, 1)
    
    # Subplot 4: Resumen general
    plt.subplot(2, 2, 4)
    plt.text(0.1, 0.8, f"Total Detecciones: {stats.get('total_detections', 0)}", fontsize=12)
    plt.text(0.1, 0.6, f"Confianza Det. Promedio: {stats.get('avg_detection_confidence', 0):.2f}", fontsize=12)
    plt.text(0.1, 0.4, f"Confianza OCR Promedio: {stats.get('avg_ocr_confidence', 0):.2f}", fontsize=12)
    plt.text(0.1, 0.2, f"Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M')}", fontsize=10)
    plt.title('Resumen General')
    plt.axis('off')
    
    plt.tight_layout()
    
    # Guardar gráfico
    chart_file = f"statistics_chart_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    plt.savefig(chart_file, dpi=300, bbox_inches='tight')
    print(f"Gráfico guardado como: {chart_file}")
    
    # Mostrar gráfico
    plt.show()

def cleanup_old_files(days_old: int = 30):
    """Limpiar archivos antiguos"""
    cutoff_date = datetime.now() - timedelta(days=days_old)
    
    # Limpiar imágenes antiguas
    raw_dir = Path(config.RAW_DIR)
    processed_dir = Path(config.PROCESSED_DIR)
    
    deleted_count = 0
    
    for directory in [raw_dir, processed_dir]:
        if directory.exists():
            for file_path in directory.iterdir():
                if file_path.is_file():
                    file_time = datetime.fromtimestamp(file_path.stat().st_mtime)
                    if file_time < cutoff_date:
                        try:
                            file_path.unlink()
                            deleted_count += 1
                        except Exception as e:
                            print(f"Error eliminando {file_path}: {e}")
    
    print(f"Archivos eliminados: {deleted_count}")

def main():
    """Función principal"""
    parser = argparse.ArgumentParser(description='Análisis y reportes del sistema de detección de placas')
    parser.add_argument('--daily-report', '-d', metavar='DATE', 
                       help='Generar reporte diario (formato: YYYY-MM-DD)')
    parser.add_argument('--export-csv', '-e', metavar='FILE', nargs='?', const='auto',
                       help='Exportar datos a CSV')
    parser.add_argument('--statistics', '-s', action='store_true',
                       help='Mostrar estadísticas generales')
    parser.add_argument('--chart', '-c', action='store_true',
                       help='Generar gráfico de estadísticas')
    parser.add_argument('--cleanup', metavar='DAYS', type=int,
                       help='Limpiar archivos más antiguos que N días')
    
    args = parser.parse_args()
    
    # Configurar logging
    setup_logging()
    
    # Crear gestor de base de datos
    db_manager = DatabaseManager()
    
    if args.daily_report:
        generate_daily_report(db_manager, args.daily_report)
    elif args.daily_report is not None:  # Sin fecha específica
        generate_daily_report(db_manager)
    
    if args.export_csv:
        output_file = None if args.export_csv == 'auto' else args.export_csv
        export_to_csv(db_manager, output_file)
    
    if args.statistics:
        stats = db_manager.get_statistics()
        print("\n=== ESTADÍSTICAS GENERALES ===")
        print(json.dumps(stats, indent=2, ensure_ascii=False))
    
    if args.chart:
        generate_statistics_chart(db_manager)
    
    if args.cleanup:
        cleanup_old_files(args.cleanup)
    
    # Si no se especifica ningún argumento, mostrar ayuda
    if not any(vars(args).values()):
        parser.print_help()

if __name__ == "__main__":
    main()