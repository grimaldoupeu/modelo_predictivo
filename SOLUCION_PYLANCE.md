# Solución del Error `reportMissingModuleSource` en Pylance/Pyright

## Problema
El error `reportMissingModuleSource` aparece cuando Pylance o Pyright no pueden localizar el código fuente de los módulos importados, lo que afecta:
- ❌ IntelliSense (autocompletado)
- ❌ Verificación de tipos
- ❌ Ir a definición
- ❌ Refactorización

## Causas Comunes
1. **Módulos compilados** (`.pyd`, `.so`) sin stubs de tipo
2. **Entorno Python no configurado correctamente**
3. **Falta de archivos `py.typed`**
4. **Rutas de Python mal configuradas**
5. **Dependencias no instaladas** o versiones incompatibles

## Solución Implementada ✅

### 1. Archivos de Configuración Creados

#### `pyrightconfig.json`
- Configuración de Pyright
- `reportMissingModuleSource: false` → Desactiva la advertencia
- `useLibraryCodeForTypes: true` → Usa código de librerías para tipos

#### `.vscode/settings.json`
- Configuración de VS Code para Python
- `pylance.reportMissingModuleSource: false`
- `python.defaultInterpreterPath` → Especifica Python 3.13

#### `requirements.txt`
- Todas las dependencias necesarias
- Incluye stubs de tipos para mejor soporte
- Versionado explícito para compatibilidad

#### `.env`
- Variables de entorno del proyecto
- Configuración de TensorFlow

### 2. Pasos para Resolver el Problema

#### Opción A: Desactivar la Advertencia (Rápido ⚡)
Ya está hecho en `pyrightconfig.json` y `.vscode/settings.json`

#### Opción B: Instalar Stubs de Tipos (Recomendado 🎯)

```powershell
# Instalar los stubs necesarios
pip install types-requests types-PyYAML numpy-stubs pandas-stubs

# O instalar todas las dependencias
pip install -r requirements.txt
```

#### Opción C: Configurar el Entorno (Completo)

1. **Abrir Command Palette en VS Code:**
   - `Ctrl + Shift + P`

2. **Seleccionar el intérprete Python:**
   - `Python: Select Interpreter`
   - Elegir `C:/Python314/python.exe`

3. **Recargar VS Code:**
   - `Ctrl + Shift + P`
   - `Developer: Reload Window`

### 3. Módulos que Pueden Mostrar Esta Advertencia

| Módulo | Solución |
|--------|----------|
| `tensorflow` | Instalar stubs o desactivar advertencia |
| `sklearn` | Instalar `scikit-learn` vía pip |
| `numpy` | Instalar `numpy-stubs` vía pip |
| `pandas` | Instalar `pandas-stubs` vía pip |
| `scipy` | Instalar `scipy` vía pip |

### 4. Verificación

**Ejecutar este comando para verificar instalación:**

```powershell
python -c "import pandas, numpy, sklearn, tensorflow; print('✅ Todas las librerías instaladas')"
```

**Verificar ruta de Python:**

```powershell
python -c "import sys; print(sys.executable)"
```

## Configuración de VS Code Python Extension

### Settings Recomendados

En `.vscode/settings.json` ya está configurado:

```json
{
    "python.defaultInterpreterPath": "C:/Python314/python.exe",
    "python.analysis.typeCheckingMode": "basic",
    "python.analysis.useLibraryCodeForTypes": true,
    "pylance.reportMissingModuleSource": false
}
```

## Pasos Finales

1. ✅ **Archivos creados** - Configuración completa lista
2. ✅ **Dependencias** - `requirements.txt` con stubs incluidos
3. ✅ **Entorno** - Especificado Python 3.13
4. ✅ **VS Code** - Configuración en `.vscode/settings.json`

## Resultado Esperado

Después de estos cambios, deberías ver:
- ✅ Sin errores `reportMissingModuleSource`
- ✅ Autocompletado funcionando (Ctrl + Space)
- ✅ Ir a definición (F12)
- ✅ Type hints correctos en hover
- ✅ Refactorización disponible

## Troubleshooting

**Si persiste el error:**

1. Reinicia VS Code (`Ctrl + Shift + P` → `Reload Window`)
2. Verifica que `pyrightconfig.json` existe en la carpeta raíz
3. Ejecuta: `pip install --upgrade pylance`
4. Limpia caché: `rm -r .pytype` (si existe)

**Si Pylance no responde:**

1. `Ctrl + Shift + P` → `Python: Restart Language Server`
2. O reinicia VS Code completamente

## Referencias

- [Pyright Docs](https://github.com/microsoft/pyright)
- [Pylance Type Checking](https://marketplace.visualstudio.com/items?itemName=ms-python.vscode-pylance)
- [PEP 561 - Type Hints](https://www.python.org/dev/peps/pep-0561/)

---

**Creado:** Noviembre 25, 2025  
**Proyecto:** Análisis Multivariado - Predicción de Tiempo de Viaje
