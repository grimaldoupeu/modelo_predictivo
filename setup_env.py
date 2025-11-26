#!/usr/bin/env python3
"""
Script de Verificación y Configuración del Entorno
Comprueba que todas las dependencias estén correctamente instaladas
"""

import sys
import subprocess
from pathlib import Path

def print_header(text):
    print(f"\n{'='*60}")
    print(f"  {text}")
    print(f"{'='*60}\n")

def check_python_version():
    """Verifica la versión de Python"""
    print_header("Verificando Versión de Python")
    version = sys.version_info
    print(f"✓ Python {version.major}.{version.minor}.{version.micro}")
    print(f"  Ejecutable: {sys.executable}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("⚠ Se recomienda Python 3.8 o superior")
        return False
    return True

def check_module(module_name, package_name=None):
    """Verifica si un módulo está instalado"""
    try:
        __import__(module_name)
        print(f"✓ {module_name}")
        return True
    except ImportError:
        if package_name:
            print(f"✗ {module_name} (instalar: pip install {package_name})")
        else:
            print(f"✗ {module_name} (no instalado)")
        return False

def check_dependencies():
    """Verifica todas las dependencias"""
    print_header("Verificando Dependencias")
    
    modules = [
        ("pandas", "pandas"),
        ("numpy", "numpy"),
        ("matplotlib", "matplotlib"),
        ("seaborn", "seaborn"),
        ("sklearn", "scikit-learn"),
        ("scipy", "scipy"),
        ("tensorflow", "tensorflow"),
        ("keras", "keras"),
    ]
    
    results = []
    for module, package in modules:
        results.append(check_module(module, package))
    
    return all(results)

def check_config_files():
    """Verifica archivos de configuración"""
    print_header("Verificando Archivos de Configuración")
    
    files = [
        "pyrightconfig.json",
        ".vscode/settings.json",
        "requirements.txt",
        ".env",
        ".pylintrc",
        "py.typed",
    ]
    
    for file in files:
        path = Path(file)
        if path.exists():
            print(f"✓ {file} - OK")
        else:
            print(f"✗ {file} - NO ENCONTRADO")

def install_requirements():
    """Instala las dependencias desde requirements.txt"""
    print_header("Instalando Dependencias")
    try:
        print("Instalando packages desde requirements.txt...\n")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", 
            "-r", "requirements.txt", "--upgrade"
        ])
        print("\n✓ Dependencias instaladas exitosamente")
        return True
    except subprocess.CalledProcessError:
        print("\n✗ Error al instalar dependencias")
        return False

def main():
    print("\n")
    print("╔════════════════════════════════════════════════════════╗")
    print("║  VERIFICACIÓN Y CONFIGURACIÓN DEL ENTORNO PYTHON      ║")
    print("║  Proyecto: Análisis Multivariado - Tiempo de Viaje    ║")
    print("╚════════════════════════════════════════════════════════╝")
    
    # Verificaciones
    python_ok = check_python_version()
    deps_ok = check_dependencies()
    check_config_files()
    
    # Resumen
    print_header("RESUMEN")
    
    if deps_ok:
        print("✓ Todas las dependencias están instaladas")
        print("✓ El entorno está correctamente configurado")
        print("\nPuedes ejecutar el modelo: python predictivo.py")
    else:
        print("⚠ Algunas dependencias no están instaladas")
        print("\nOpciones:")
        print("  1. Ejecutar: pip install -r requirements.txt")
        print("  2. O ejecutar este script con: python setup_env.py --install")
    
    print("\n✓ Para más información, ver: SOLUCION_PYLANCE.md\n")

if __name__ == "__main__":
    if "--install" in sys.argv:
        install_requirements()
    
    main()
