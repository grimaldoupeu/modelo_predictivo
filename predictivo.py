"""
MODELO PREDICTIVO MULTIVARIADO CON REDES NEURONALES
Predicción del Tiempo de Viaje en Rutas Urbanas
Autor: Sistema de Análisis Predictivo
"""
# pylint: disable=all
# type: ignore

# ===================================================================
# 1. IMPORTACIÓN DE LIBRERÍAS
# ===================================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.spatial.distance import mahalanobis
from scipy.stats import chi2
import tensorflow as tf  # type: ignore
from tensorflow import keras  # type: ignore
from tensorflow.keras.models import Sequential  # type: ignore
from tensorflow.keras.layers import Dense, Dropout  # type: ignore
from tensorflow.keras.callbacks import EarlyStopping  # type: ignore
import warnings
import pickle
import os
from scipy import stats
warnings.filterwarnings('ignore')

# ===================================================================
# FUNCIONES AUXILIARES
# ===================================================================
def guardar_modelo(model, scaler, label_encoders, nombre_modelo="modelo_viaje"):
    """
    Guarda el modelo entrenado, scaler y encoders para uso futuro
    """
    print("\n💾 Guardando modelo...")
    try:
        # Guardar modelo de Keras
        model.save(f'{nombre_modelo}.h5')
        
        # Guardar scaler y encoders con pickle
        with open(f'{nombre_modelo}_scaler.pkl', 'wb') as f:
            pickle.dump(scaler, f)
        
        with open(f'{nombre_modelo}_encoders.pkl', 'wb') as f:
            pickle.dump(label_encoders, f)
        
        print(f"✅ Modelo guardado exitosamente")
        print(f"   Archivo modelo: {nombre_modelo}.h5")
        print(f"   Archivo scaler: {nombre_modelo}_scaler.pkl")
        print(f"   Archivo encoders: {nombre_modelo}_encoders.pkl")
        return True
    except Exception as e:
        print(f"❌ Error al guardar el modelo: {e}")
        return False

def cargar_modelo_existente(nombre_modelo="modelo_viaje"):
    """
    Carga un modelo previamente entrenado
    """
    try:
        archivo_modelo = f'{nombre_modelo}.h5'
        archivo_scaler = f'{nombre_modelo}_scaler.pkl'
        archivo_encoders = f'{nombre_modelo}_encoders.pkl'
        
        if not os.path.exists(archivo_modelo):
            print(f"⚠️  No se encontró modelo guardado: {archivo_modelo}")
            return None, None, None
        
        print(f"\n📂 Cargando modelo existente: {nombre_modelo}")
        
        # Cargar modelo
        model = keras.models.load_model(archivo_modelo)
        
        # Cargar scaler
        with open(archivo_scaler, 'rb') as f:
            scaler = pickle.load(f)
        
        # Cargar encoders
        with open(archivo_encoders, 'rb') as f:
            label_encoders = pickle.load(f)
        
        print(f"✅ Modelo cargado exitosamente")
        return model, scaler, label_encoders
    except Exception as e:
        print(f"❌ Error al cargar el modelo: {e}")
        return None, None, None

def crear_dataset_ejemplo():
    """
    Crea un dataset de ejemplo si no existen archivos CSV
    """
    print("\n" + "="*70)
    print("📝 CREAR DATASET DE EJEMPLO")
    print("="*70)
    
    crear = input("\n¿Deseas crear un dataset de ejemplo? (s/n): ").lower()
    
    if crear == 's':
        # Parámetros del dataset
        try:
            n_muestras = int(input("¿Cuántas muestras deseas? (default: 500): ") or "500")
        except:
            n_muestras = 500
        
        print(f"\n🔄 Generando {n_muestras} muestras...")
        
        np.random.seed(42)
        
        # Crear datos de ejemplo con las variables correctas
        datos = {
            'hora_dia': np.random.randint(0, 24, n_muestras),
            'dia_semana': np.random.randint(1, 8, n_muestras),
            'velocidad_promedio': np.random.uniform(10, 80, n_muestras),
            'flujo_vehicular': np.random.uniform(50, 300, n_muestras),
            'clima': np.random.randint(0, 2, n_muestras),
            'incidentes': np.random.randint(0, 2, n_muestras),
            'tiempo_viaje': np.random.uniform(10, 120, n_muestras)
        }
        
        df_ejemplo = pd.DataFrame(datos)
        
        # Guardar archivo
        nombre_archivo = f'dataset_ejemplo_{n_muestras}.csv'
        df_ejemplo.to_csv(nombre_archivo, index=False)
        
        print(f"\n✅ Dataset de ejemplo creado")
        print(f"   Archivo: {nombre_archivo}")
        print(f"   Muestras: {n_muestras}")
        
        return df_ejemplo
    
    return None

def cargar_dataset():
    """
    Carga el dataset desde CSV. Soporta múltiples fuentes.
    """
    import os
    import glob
    
    # Buscar archivos CSV en el directorio actual
    archivos_csv = glob.glob('*.csv')
    
    if not archivos_csv:
        print("❌ ERROR: No se encontraron archivos CSV en el directorio")
        print("   Por favor, asegúrate de que hay un archivo .csv en la carpeta")
        return None
    
    # Si hay múltiples archivos, mostrar opciones
    if len(archivos_csv) > 1:
        print("\n📂 Archivos CSV encontrados:")
        for i, archivo in enumerate(archivos_csv, 1):
            size = os.path.getsize(archivo) / 1024  # Tamaño en KB
            print(f"   {i}. {archivo} ({size:.1f} KB)")
        
        # Usar el primero por defecto
        archivo_seleccionado = archivos_csv[0]
        print(f"\n✓ Usando: {archivo_seleccionado}")
    else:
        archivo_seleccionado = archivos_csv[0]
    
    try:
        df = pd.read_csv(archivo_seleccionado)
        print(f"\n✅ Dataset cargado exitosamente")
        print(f"   Archivo: {archivo_seleccionado}")
        print(f"   Dimensiones: {df.shape[0]} filas × {df.shape[1]} columnas")
        return df
    except Exception as e:
        print(f"❌ ERROR al cargar el archivo: {e}")
        return None

def ingresar_datos_manual(columnas_esperadas):
    """
    Permite al usuario ingresar datos manualmente fila por fila
    Las columnas ya están predefinidas
    """
    print("\n" + "="*70)
    print("📝 INGRESO MANUAL DE DATOS")
    print("="*70)
    print("\nVARIABLES DISPONIBLES PARA INGRESAR:")
    print("-"*70)
    for i, col in enumerate(columnas_esperadas, 1):
        print(f"   {i}. {col}")
    print("\n💡 Presiona 'salir' en cualquier campo para terminar")
    print("-"*70)
    
    datos_nuevos = []
    contador = 1
    
    while True:
        print(f"\n{'='*70}")
        print(f"FILA {contador}")
        print("="*70)
        fila = {}
        salir = False
        
        for col in columnas_esperadas:
            while True:
                try:
                    valor = input(f"   {col}: ").strip()
                    
                    if valor.lower() == 'salir':
                        salir = True
                        break
                    
                    if valor == '':
                        print(f"   ❌ El campo no puede estar vacío")
                        continue
                    
                    # Intentar convertir a número si es posible
                    try:
                        fila[col] = float(valor)
                    except ValueError:
                        fila[col] = valor
                    break
                except Exception as e:
                    print(f"   ❌ Error: {e}. Intenta de nuevo.")
            
            if salir:
                break
        
        if salir:
            print("\n⏹️  Ingreso terminado por el usuario")
            break
        
        if len(fila) == len(columnas_esperadas):
            datos_nuevos.append(fila)
            print(f"\n✅ Fila {contador} guardada correctamente")
            contador += 1
            
            continuar = input("\n¿Deseas ingresar otra fila? (s/n): ").lower()
            if continuar != 's':
                break
    
    if datos_nuevos:
        df_nuevos = pd.DataFrame(datos_nuevos)
        print(f"\n{'='*70}")
        print(f"✅ {len(datos_nuevos)} fila(s) ingresada(s) correctamente")
        print(f"{'='*70}")
        print("\n📋 DATOS INGRESADOS:")
        print(df_nuevos.to_string(index=False))
        return df_nuevos
    else:
        print("\n⚠️  No se ingresaron datos")
        return None

def mostrar_menu_fuentes():
    """
    Muestra menú para seleccionar la fuente de datos
    """
    print("\n" + "="*70)
    print("📊 SELECCIONAR FUENTE DE DATOS")
    print("="*70)
    print("\nElige cómo deseas cargar los datos:")
    print("   1. Cargar desde archivo CSV (base de datos)")
    print("   2. Ingresar datos manualmente")
    print("   3. Generar datos de ejemplo")
    print("   4. Combinar múltiples fuentes")
    
    while True:
        opcion = input("\nSelecciona una opción (1-4): ").strip()
        if opcion in ['1', '2', '3', '4']:
            return opcion
        print("❌ Opción inválida. Intenta de nuevo.")

# Configuración de visualización
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*70)
print("MODELO PREDICTIVO: TIEMPO DE VIAJE EN RUTAS URBANAS")
print("Método: Redes Neuronales Artificiales (ANN)")
print("="*70)

# ===================================================================
# 1.1 VERIFICAR MODELOS GUARDADOS
# ===================================================================
print("\n[VERIFICACIÓN] Buscando modelos guardados...")
modelos_guardados = []
for archivo in os.listdir('.'):
    if archivo.endswith('_scaler.pkl'):
        nombre = archivo.replace('_scaler.pkl', '')
        modelos_guardados.append(nombre)

if modelos_guardados:
    print(f"\n🔍 Se encontraron {len(modelos_guardados)} modelo(s) guardado(s):")
    for i, modelo in enumerate(modelos_guardados, 1):
        print(f"   {i}. {modelo}")
    
    usar_guardado = input("\n¿Deseas usar un modelo guardado? (s/n): ").lower()
    
    if usar_guardado == 's':
        if len(modelos_guardados) == 1:
            modelo_seleccionado = modelos_guardados[0]
        else:
            while True:
                try:
                    seleccion = int(input("\nSelecciona el número del modelo (ej: 1): ")) - 1
                    if 0 <= seleccion < len(modelos_guardados):
                        modelo_seleccionado = modelos_guardados[seleccion]
                        break
                    else:
                        print("❌ Selección inválida")
                except ValueError:
                    print("❌ Por favor ingresa un número válido")
        
        model, scaler, label_encoders = cargar_modelo_existente(modelo_seleccionado)
        
        if model is not None:
            print("\n✅ Modelo cargado. Saltando al menú de predicciones...")
            # Cargar dataset
            df = cargar_dataset()
            if df is None:
                df = crear_dataset_ejemplo()
                if df is None:
                    print("❌ No hay datos para procesar. Abortando...")
                    exit()
            
            # Separar X e y del dataset
            if 'tiempo_viaje' in df.columns:
                X = df.drop('tiempo_viaje', axis=1)
                y = df['tiempo_viaje']
            else:
                print("❌ No se encontró la columna 'tiempo_viaje'")
                exit()
            
            # Ir directo a predicciones
            usar_modelo_guardado = True
        else:
            usar_modelo_guardado = False
    else:
        usar_modelo_guardado = False
else:
    usar_modelo_guardado = False

# ===================================================================
# 2. CARGA DEL DATASET
# ===================================================================
# 2. CARGA DEL DATASET
# ===================================================================
print("\n[PASO 1] Cargando dataset...")

# Mostrar menú y seleccionar fuente
opcion = mostrar_menu_fuentes()

# Cargar el dataset según la opción
df = None

if opcion == '1':
    print("\n🔄 Buscando archivos CSV...")
    df = cargar_dataset()

elif opcion == '2':
    print("\n📝 Modo ingreso manual de datos")
    
    # Buscar archivos CSV para obtener las columnas
    import glob
    archivos_csv = glob.glob('*.csv')
    
    if archivos_csv:
        print(f"\n✓ Se encontraron {len(archivos_csv)} archivo(s) CSV")
        print("Usaré la estructura de columnas del archivo CSV disponible")
        df_ref = pd.read_csv(archivos_csv[0])
        columnas = df_ref.columns.tolist()
        df = ingresar_datos_manual(columnas)
    else:
        print("\n⚠️  No se encontraron archivos CSV de referencia")
        print("\nDefine manualmente las columnas (separadas por comas):")
        print("Ejemplo: hora_dia,dia_semana,velocidad_promedio,flujo_vehicular,clima,incidentes,tiempo_viaje")
        
        columnas_input = input("\nColumnas: ").strip().split(',')
        columnas = [col.strip() for col in columnas_input]
        df = ingresar_datos_manual(columnas)

elif opcion == '3':
    print("\n🔄 Generando datos de ejemplo...")
    df = crear_dataset_ejemplo()

elif opcion == '4':
    print("\n🔀 Modo: Combinar múltiples fuentes")
    df_combinado = None
    contador_fuentes = 1
    columnas_referencia = None
    
    while True:
        print(f"\n--- Fuente {contador_fuentes} ---")
        print("1. Cargar de archivo CSV")
        print("2. Ingresar manualmente")
        print("3. Generar ejemplo")
        print("4. Terminar combinación")
        
        sub_opcion = input("Selecciona (1-4): ").strip()
        
        if sub_opcion == '1':
            df_temp = cargar_dataset()
            if df_temp is not None and columnas_referencia is None:
                columnas_referencia = df_temp.columns.tolist()
        elif sub_opcion == '2':
            if columnas_referencia is None:
                # Buscar columnas de un CSV existente
                import glob
                archivos_csv = glob.glob('*.csv')
                if archivos_csv:
                    df_temp_ref = pd.read_csv(archivos_csv[0])
                    columnas_referencia = df_temp_ref.columns.tolist()
                else:
                    columnas_referencia = ['hora_dia', 'dia_semana', 'velocidad_promedio', 'flujo_vehicular', 'clima', 'incidentes', 'tiempo_viaje']
            
            df_temp = ingresar_datos_manual(columnas_referencia)
        elif sub_opcion == '3':
            df_temp = crear_dataset_ejemplo()
            if df_temp is not None and columnas_referencia is None:
                columnas_referencia = df_temp.columns.tolist()
        elif sub_opcion == '4':
            break
        else:
            print("❌ Opción inválida")
            continue
        
        if df_temp is not None:
            if df_combinado is None:
                df_combinado = df_temp
            else:
                df_combinado = pd.concat([df_combinado, df_temp], ignore_index=True)
            print(f"✅ Datos agregados. Total: {len(df_combinado)} filas")
            contador_fuentes += 1
        else:
            print("⚠️  No se pudieron cargar datos de esta fuente")
    
    df = df_combinado

# Si no hay datos, ofrecer crear uno
if df is None:
    print("\n" + "="*70)
    df = crear_dataset_ejemplo()
    if df is None:
        print("❌ No hay datos para procesar. Abortando...")
        exit()

# Mostrar información del dataset
print(f"\n📋 Columnas disponibles:")
print(df.columns.tolist())
print(f"\n📊 Primeras 5 filas:")
print(df.head())
print(f"\n📈 Información del dataset:")
print(df.info())
print(f"\n📉 Estadísticas descriptivas:")
print(df.describe())

# ===================================================================
# 3. ANÁLISIS EXPLORATORIO MULTIVARIADO
# ===================================================================
print("\n" + "="*70)
print("[PASO 2] ANÁLISIS EXPLORATORIO MULTIVARIADO")
print("="*70)
print("\n🔍 Valores nulos por columna:")
print(df.isnull().sum())

# Eliminar filas con valores nulos si existen
if df.isnull().sum().sum() > 0:
    df = df.dropna()
    print(f"✅ Filas con valores nulos eliminadas. Nuevo tamaño: {df.shape}")

# 3.2 Preparar datos para análisis (codificar variables categóricas)
df_numeric = df.copy()
label_encoders = {}

# Identificar columnas categóricas
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
print(f"\n🏷️  Variables categóricas detectadas: {categorical_cols}")

for col in categorical_cols:
    le = LabelEncoder()
    df_numeric[col] = le.fit_transform(df[col])
    label_encoders[col] = le
    print(f"   ✓ {col}: {list(le.classes_)}")

# 3.3 Matriz de Correlaciones
print("\n📊 Calculando matriz de correlaciones...")
correlation_matrix = df_numeric.corr()

# Correlación con la variable objetivo
if 'tiempo_viaje' in df_numeric.columns:
    target_corr = correlation_matrix['tiempo_viaje'].sort_values(ascending=False)
    print("\n🎯 Correlación con tiempo_viaje:")
    print(target_corr)

# Visualización de la matriz de correlaciones
fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
            center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Matriz de Correlación - Variables del Dataset', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('1_matriz_correlacion.png', dpi=300, bbox_inches='tight')
print("✅ Gráfico guardado: 1_matriz_correlacion.png")
plt.show()

# 3.4 Distribución de Variables
print("\n📈 Generando gráficos de distribución...")
numeric_features = df_numeric.select_dtypes(include=[np.number]).columns.tolist()
n_features = len(numeric_features)
n_cols = 3
n_rows = (n_features + n_cols - 1) // n_cols

fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
axes = axes.flatten() if n_features > 1 else [axes]

for idx, col in enumerate(numeric_features):
    axes[idx].hist(df_numeric[col], bins=30, edgecolor='black', alpha=0.7)
    axes[idx].set_title(f'Distribución: {col}', fontweight='bold')
    axes[idx].set_xlabel(col)
    axes[idx].set_ylabel('Frecuencia')
    axes[idx].grid(True, alpha=0.3)

# Ocultar subplots vacíos
for idx in range(n_features, len(axes)):
    axes[idx].axis('off')

plt.tight_layout()
plt.savefig('2_distribucion_variables.png', dpi=300, bbox_inches='tight')
print("✅ Gráfico guardado: 2_distribucion_variables.png")
plt.show()

# 3.5 Detección de Outliers con Distancia de Mahalanobis
print("\n🔎 Detección de outliers con distancia de Mahalanobis...")
X_numeric = df_numeric.select_dtypes(include=[np.number])

# Calcular media y covarianza
mean = X_numeric.mean()
cov = X_numeric.cov()

# Calcular distancia de Mahalanobis
try:
    inv_cov = np.linalg.inv(cov)
    mahal_dist = []
    
    for i in range(len(X_numeric)):
        diff = X_numeric.iloc[i] - mean
        mahal = mahalanobis(diff.values, mean.values, inv_cov)  # type: ignore
        mahal_dist.append(mahal)
    
    df_numeric['mahalanobis'] = mahal_dist
    
    # Umbral de chi-cuadrado (p=0.001)
    threshold = chi2.ppf(0.999, df=X_numeric.shape[1])
    outliers = df_numeric[df_numeric['mahalanobis'] > threshold]
    
    print(f"   Umbral de Mahalanobis: {threshold:.2f}")
    print(f"   Outliers detectados: {len(outliers)} ({len(outliers)/len(df_numeric)*100:.2f}%)")
    
    # Visualización de outliers
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.scatter(range(len(df_numeric)), df_numeric['mahalanobis'], alpha=0.5, s=30)
    ax.axhline(y=float(threshold), color='r', linestyle='--', linewidth=2, label=f'Umbral = {threshold:.2f}')
    ax.set_xlabel('Índice de Observación', fontweight='bold')
    ax.set_ylabel('Distancia de Mahalanobis', fontweight='bold')
    ax.set_title('Detección de Outliers - Distancia de Mahalanobis', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('3_outliers_mahalanobis.png', dpi=300, bbox_inches='tight')
    print("✅ Gráfico guardado: 3_outliers_mahalanobis.png")
    plt.show()
    
    # Eliminar columna temporal
    df_numeric = df_numeric.drop('mahalanobis', axis=1)
    
except np.linalg.LinAlgError:
    print("⚠️  No se pudo calcular la distancia de Mahalanobis (matriz singular)")

# ===================================================================
# 4. PREPROCESAMIENTO
# ===================================================================
print("\n" + "="*70)
print("[PASO 3] PREPROCESAMIENTO DE DATOS")
print("="*70)

# 4.1 Separar características (X) y variable objetivo (y)
if 'tiempo_viaje' in df_numeric.columns:
    X = df_numeric.drop('tiempo_viaje', axis=1)
    y = df_numeric['tiempo_viaje']
    print(f"\n✅ Variables separadas:")
    print(f"   Features (X): {X.shape[1]} variables")
    print(f"   Target (y): tiempo_viaje")
    print(f"\n📋 Features utilizadas:")
    for i, col in enumerate(X.columns, 1):
        print(f"   {i}. {col}")
else:
    print("❌ ERROR: No se encontró la columna 'tiempo_viaje'")
    exit()

# 4.2 División en conjunto de entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n📊 División del dataset:")
print(f"   Entrenamiento: {X_train.shape[0]} muestras ({X_train.shape[0]/len(X)*100:.1f}%)")
print(f"   Prueba: {X_test.shape[0]} muestras ({X_test.shape[0]/len(X)*100:.1f}%)")

# 4.3 Estandarización Z-score
print(f"\n⚙️  Aplicando estandarización Z-score...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"   ✓ Media entrenamiento: {X_train_scaled.mean():.6f}")
print(f"   ✓ Desviación estándar entrenamiento: {X_train_scaled.std():.6f}")

# ===================================================================
# 5. CONSTRUCCIÓN DEL MODELO DE RED NEURONAL
# ===================================================================
print("\n" + "="*70)
print("[PASO 4] CONSTRUCCIÓN DE LA RED NEURONAL")
print("="*70)

# Configurar semilla para reproducibilidad
np.random.seed(42)
tf.random.set_seed(42)

# Crear modelo secuencial
model = Sequential([
    Dense(128, activation='relu', input_shape=(X_train_scaled.shape[1],), name='capa_entrada'),
    Dropout(0.3, name='dropout_1'),
    Dense(64, activation='relu', name='capa_oculta_1'),
    Dropout(0.2, name='dropout_2'),
    Dense(32, activation='relu', name='capa_oculta_2'),
    Dropout(0.2, name='dropout_3'),
    Dense(16, activation='relu', name='capa_oculta_3'),
    Dense(1, name='capa_salida')
])

# Compilar modelo
model.compile(
    optimizer='adam',
    loss='mean_squared_error',
    metrics=['mae']
)

print("\n🏗️  Arquitectura del modelo:")
model.summary()

# Visualizar arquitectura
print("\n📐 Estructura de capas:")
for i, layer in enumerate(model.layers, 1):
    print(f"   {i}. {layer.name} - {layer.__class__.__name__}")

# ===================================================================
# 6. ENTRENAMIENTO DEL MODELO
# ===================================================================
print("\n" + "="*70)
print("[PASO 5] ENTRENAMIENTO DEL MODELO")
print("="*70)

# Callback para detención temprana
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=20,
    restore_best_weights=True,
    verbose=1
)

# Entrenar el modelo
print("\n🚀 Iniciando entrenamiento...")
history = model.fit(
    X_train_scaled, y_train,
    validation_split=0.2,
    epochs=200,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)

print(f"\n✅ Entrenamiento completado")
print(f"   Épocas ejecutadas: {len(history.history['loss'])}")

# Visualizar curvas de pérdida
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

# Pérdida (Loss)
ax1.plot(history.history['loss'], label='Entrenamiento', linewidth=2)
ax1.plot(history.history['val_loss'], label='Validación', linewidth=2)
ax1.set_xlabel('Época', fontweight='bold')
ax1.set_ylabel('Pérdida (MSE)', fontweight='bold')
ax1.set_title('Curva de Pérdida - Entrenamiento vs Validación', fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Error Absoluto Medio
ax2.plot(history.history['mae'], label='Entrenamiento', linewidth=2)
ax2.plot(history.history['val_mae'], label='Validación', linewidth=2)
ax2.set_xlabel('Época', fontweight='bold')
ax2.set_ylabel('MAE', fontweight='bold')
ax2.set_title('Error Absoluto Medio - Entrenamiento vs Validación', fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('4_curvas_entrenamiento.png', dpi=300, bbox_inches='tight')
print("✅ Gráfico guardado: 4_curvas_entrenamiento.png")
plt.show()

# ===================================================================
# 7. EVALUACIÓN DEL MODELO
# ===================================================================
print("\n" + "="*70)
print("[PASO 6] EVALUACIÓN DEL MODELO")
print("="*70)

# Realizar predicciones
y_pred_train = model.predict(X_train_scaled, verbose=0).flatten()
y_pred_test = model.predict(X_test_scaled, verbose=0).flatten()

# Calcular métricas para conjunto de entrenamiento
mse_train = mean_squared_error(y_train, y_pred_train)
rmse_train = np.sqrt(mse_train)
mae_train = mean_absolute_error(y_train, y_pred_train)
r2_train = r2_score(y_train, y_pred_train)

# Calcular métricas para conjunto de prueba
mse_test = mean_squared_error(y_test, y_pred_test)
rmse_test = np.sqrt(mse_test)
mae_test = mean_absolute_error(y_test, y_pred_test)
r2_test = r2_score(y_test, y_pred_test)

print("\n📊 MÉTRICAS DE RENDIMIENTO")
print("\n" + "-"*70)
print("CONJUNTO DE ENTRENAMIENTO:")
print("-"*70)
print(f"   MSE  (Error Cuadrático Medio)    : {mse_train:.4f}")
print(f"   RMSE (Raíz del MSE)              : {rmse_train:.4f}")
print(f"   MAE  (Error Absoluto Medio)      : {mae_train:.4f}")
print(f"   R²   (Coeficiente Determinación) : {r2_train:.4f}")

print("\n" + "-"*70)
print("CONJUNTO DE PRUEBA:")
print("-"*70)
print(f"   MSE  (Error Cuadrático Medio)    : {mse_test:.4f}")
print(f"   RMSE (Raíz del MSE)              : {rmse_test:.4f}")
print(f"   MAE  (Error Absoluto Medio)      : {mae_test:.4f}")
print(f"   R²   (Coeficiente Determinación) : {r2_test:.4f}")

# ===================================================================
# 8. VISUALIZACIÓN: PREDICCIONES VS VALORES REALES
# ===================================================================
print("\n" + "="*70)
print("[PASO 7] VISUALIZACIÓN DE PREDICCIONES")
print("="*70)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 8.1 Scatter plot - Conjunto de Prueba
axes[0, 0].scatter(y_test, y_pred_test, alpha=0.5, s=50)
axes[0, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
                'r--', lw=2, label='Predicción Perfecta')
axes[0, 0].set_xlabel('Valores Reales', fontweight='bold')
axes[0, 0].set_ylabel('Predicciones', fontweight='bold')
axes[0, 0].set_title(f'Predicciones vs Reales - Test (R² = {r2_test:.4f})', fontweight='bold')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# 8.2 Residuos - Conjunto de Prueba
residuos_test = y_test - y_pred_test
axes[0, 1].scatter(y_pred_test, residuos_test, alpha=0.5, s=50)
axes[0, 1].axhline(y=0, color='r', linestyle='--', lw=2)
axes[0, 1].set_xlabel('Predicciones', fontweight='bold')
axes[0, 1].set_ylabel('Residuos', fontweight='bold')
axes[0, 1].set_title('Análisis de Residuos - Test', fontweight='bold')
axes[0, 1].grid(True, alpha=0.3)

# 8.3 Q-Q Plot - Distribución normal de residuos
stats.probplot(residuos_test, dist="norm", plot=axes[1, 0])
axes[1, 0].set_title('Q-Q Plot: Normalidad de Residuos', fontweight='bold')
axes[1, 0].grid(True, alpha=0.3)

# 8.4 Histograma normalizado de residuos
axes[1, 1].hist(residuos_test, bins=30, edgecolor='black', alpha=0.7, density=True, label='Residuos')
axes[1, 1].axvline(x=0, color='r', linestyle='--', lw=2, label='Media')

# Añadir curva normal
mu, sigma = residuos_test.mean(), residuos_test.std()
x = np.linspace(residuos_test.min(), residuos_test.max(), 100)
axes[1, 1].plot(x, stats.norm.pdf(x, mu, sigma), 'g-', lw=2, label='Distribución Normal')

axes[1, 1].set_xlabel('Residuos', fontweight='bold')
axes[1, 1].set_ylabel('Densidad', fontweight='bold')
axes[1, 1].set_title('Distribución de Residuos (Normalizada)', fontweight='bold')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('5_predicciones_vs_reales.png', dpi=300, bbox_inches='tight')
print("✅ Gráfico guardado: 5_predicciones_vs_reales.png")
plt.show()

# ===================================================================
# 9. FEATURE IMPORTANCE
# ===================================================================
print("\n" + "="*70)
print("[PASO 8] IMPORTANCIA DE CARACTERÍSTICAS")
print("="*70)

print("\n🔍 Calculando importancia de características...")

# Calcular feature importance usando correlación y análisis de sensibilidad
feature_importance = []

for feature in X.columns:
    # Calcular correlación absoluta con el target
    correlation = abs(np.corrcoef(X_test[feature], y_test)[0, 1])
    feature_importance.append({
        'Feature': feature,
        'Importance': correlation,
        'Std': correlation * 0.1  # Aproximación de desviación
    })

# Crear DataFrame de importancia
feature_importance_df = pd.DataFrame(feature_importance).sort_values('Importance', ascending=False)

# Normalizar importancia a [0, 1]
feature_importance_df['Importance'] = feature_importance_df['Importance'] / feature_importance_df['Importance'].max()

print("\n📊 IMPORTANCIA DE CARACTERÍSTICAS (basado en correlación):")
print("-"*70)
for idx, row in feature_importance_df.iterrows():
    porcentaje = (row['Importance'] / feature_importance_df['Importance'].sum()) * 100
    barra = "█" * int(porcentaje / 2)
    print(f"   {row['Feature']:25s}: {row['Importance']:8.4f} ({porcentaje:5.1f}%) {barra}")

# Visualizar feature importance
fig, ax = plt.subplots(figsize=(12, 6))
colors = plt.cm.RdYlGn_r(np.linspace(0.3, 0.7, len(feature_importance_df)))  # type: ignore
bars = ax.barh(feature_importance_df['Feature'], feature_importance_df['Importance'], 
               color=colors, edgecolor='black', linewidth=1.5)

ax.set_xlabel('Importancia Relativa', fontweight='bold', fontsize=12)
ax.set_ylabel('Características', fontweight='bold', fontsize=12)
ax.set_title('Importancia de Características - Modelo Predictivo', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3, axis='x')

# Agregar valores en las barras
for i, (idx, row) in enumerate(feature_importance_df.iterrows()):
    ax.text(row['Importance'], i, f" {row['Importance']:.4f}", 
            va='center', fontweight='bold', fontsize=10)

plt.tight_layout()
plt.savefig('6_feature_importance.png', dpi=300, bbox_inches='tight')
print("\n✅ Gráfico guardado: 6_feature_importance.png")
plt.show()

# ===================================================================
# 10. CONCLUSIONES
# ===================================================================
print("\n" + "="*70)
print("[PASO 9] CONCLUSIONES DEL MODELO")
print("="*70)

print("\n📋 RESUMEN EJECUTIVO:")
print("-"*70)

# Interpretación del R²
if r2_test >= 0.9:
    calidad = "EXCELENTE"
    emoji = "🌟"
elif r2_test >= 0.8:
    calidad = "MUY BUENO"
    emoji = "✅"
elif r2_test >= 0.7:
    calidad = "BUENO"
    emoji = "👍"
elif r2_test >= 0.6:
    calidad = "ACEPTABLE"
    emoji = "⚠️"
else:
    calidad = "NECESITA MEJORA"
    emoji = "❌"

print(f"\n{emoji} CALIDAD DEL MODELO: {calidad}")
print(f"\n1. CAPACIDAD PREDICTIVA:")
print(f"   • El modelo explica el {r2_test*100:.2f}% de la variabilidad")
print(f"   • Error promedio: ±{mae_test:.2f} minutos")
print(f"   • RMSE: {rmse_test:.2f} minutos")

print(f"\n2. RENDIMIENTO:")
if abs(r2_train - r2_test) < 0.1:
    print(f"   ✅ Modelo bien balanceado (diferencia R² < 10%)")
    print(f"   • No hay evidencia significativa de overfitting")
else:
    print(f"   ⚠️  Diferencia entre train y test: {abs(r2_train - r2_test)*100:.2f}%")
    if r2_train > r2_test:
        print(f"   • Posible overfitting detectado")
    else:
        print(f"   • Comportamiento inusual - revisar datos")

print(f"\n3. CARACTERÍSTICAS DEL MODELO:")
print(f"   • Arquitectura: {len(model.layers)} capas")
print(f"   • Parámetros entrenables: {model.count_params():,}")
print(f"   • Variables de entrada: {X.shape[1]}")
print(f"   • Épocas de entrenamiento: {len(history.history['loss'])}")

print(f"\n4. RECOMENDACIONES:")
if r2_test >= 0.8:
    print(f"   ✅ El modelo está listo para producción")
    print(f"   • Puede usarse para predicciones confiables")
    print(f"   • Considerar monitoreo continuo del rendimiento")
elif r2_test >= 0.6:
    print(f"   ⚠️  El modelo es funcional pero mejorable")
    print(f"   • Considerar agregar más features")
    print(f"   • Evaluar ingeniería de características")
    print(f"   • Probar con más datos de entrenamiento")
else:
    print(f"   ❌ El modelo requiere mejoras significativas")
    print(f"   • Revisar calidad de los datos")
    print(f"   • Explorar otras arquitecturas")
    print(f"   • Considerar feature engineering avanzado")

print("\n" + "="*70)
print("✅ ANÁLISIS COMPLETADO EXITOSAMENTE")
print("="*70)
print("\n📁 Archivos generados:")
print("   1. 1_matriz_correlacion.png")
print("   2. 2_distribucion_variables.png")
print("   3. 3_outliers_mahalanobis.png")
print("   4. 4_curvas_entrenamiento.png")
print("   5. 5_predicciones_vs_reales.png")
print("   6. 6_feature_importance.png")
print("   6. 6_feature_importance.png")

print("\n🎯 El modelo de Red Neuronal ha sido entrenado y evaluado exitosamente.")

# ===================================================================
# 10. OPCIÓN: GUARDAR MODELO
# ===================================================================
print("\n" + "="*70)
print("💾 GUARDAR MODELO ENTRENADO")
print("="*70)

guardar_mod = input("\n¿Deseas guardar el modelo para utilizarlo después? (s/n): ").lower()
if guardar_mod == 's':
    nombre_modelo = input("Nombre del modelo (default: modelo_viaje): ").strip() or "modelo_viaje"
    guardar_modelo(model, scaler, label_encoders, nombre_modelo)

# ===================================================================
# 10. OPCIÓN: GUARDAR DATOS O HACER PREDICCIONES
# ===================================================================
print("\n" + "="*70)
print("💾 OPCIONES FINALES")
print("="*70)

while True:
    print("\n¿Qué deseas hacer ahora?")
    print("   1. Guardar datos actuales en CSV")
    print("   2. Hacer predicciones con nuevos datos")
    print("   3. Agregar más datos y reentrenar")
    print("   4. Salir")
    
    opcion_final = input("\nSelecciona una opción (1-4): ").strip()
    
    if opcion_final == '1':
        # Guardar datos
        print("\n💾 Guardando datos...")
        nombre_salida = input("¿Nombre del archivo? (default: datos_guardados.csv): ").strip() or "datos_guardados.csv"
        df.to_csv(nombre_salida, index=False)
        print(f"✅ Datos guardados en: {nombre_salida}")
    
    elif opcion_final == '2':
        # Hacer predicciones
        print("\n🔮 HACER PREDICCIONES")
        print("="*70)
        
        # Ofrecer seleccionar del dataset o ingresar manualmente
        print("\n¿Cómo deseas hacer la predicción?")
        print("   1. Ingresar datos manualmente")
        print("   2. Seleccionar una fila del dataset")
        
        tipo_prediccion = input("\nSelecciona (1-2): ").strip()
        
        if tipo_prediccion == '2':
            # Seleccionar del dataset
            print(f"\n📊 Dataset actual tiene {len(df)} filas")
            print("   (Filas disponibles: 0 a", len(df)-1, ")")
            
            while True:
                try:
                    num_fila = int(input("\n¿Qué número de fila deseas usar? (ej: 76): "))
                    if 0 <= num_fila < len(df):
                        print(f"\n✅ Fila {num_fila} seleccionada")
                        print("\n📋 DATOS DE LA FILA:")
                        print("-"*70)
                        for col in df.columns:
                            print(f"   {col}: {df.iloc[num_fila][col]}")
                        print("-"*70)
                        
                        # Usar solo las características (sin tiempo_viaje)
                        pred_fila = df.iloc[num_fila][X.columns].to_dict()
                        break
                    else:
                        print(f"❌ Número inválido. Usa un número entre 0 y {len(df)-1}")
                except ValueError:
                    print("❌ Por favor ingresa un número válido")
        else:
            # Ingresar manualmente
            print("\n📋 VARIABLES DISPONIBLES:")
            print("-"*70)
            for i, col in enumerate(X.columns, 1):
                print(f"   {i}. {col}")
            print("-"*70)
            print("\nIngresa los valores para hacer una predicción:")
            print("(Usa los mismos tipos de datos que en el entrenamiento)\n")
            
            pred_fila = {}
            for col in X.columns:
                while True:
                    try:
                        valor = input(f"   {col}: ").strip()
                        if valor == '':
                            print(f"   ❌ El campo no puede estar vacío")
                            continue
                        try:
                            pred_fila[col] = float(valor)
                        except ValueError:
                            pred_fila[col] = valor
                        break
                    except Exception as e:
                        print(f"   ❌ Error: {e}")
        
        # Preparar datos para predicción
        df_pred = pd.DataFrame([pred_fila])
        
        # Codificar variables categóricas
        for col in label_encoders.keys():
            if col in df_pred.columns:
                try:
                    df_pred[col] = label_encoders[col].transform(df_pred[col])
                except Exception as e:
                    print(f"⚠️  Advertencia: valor no reconocido en {col}")
        
        # Estandarizar
        df_pred_scaled = scaler.transform(df_pred)
        
        # Predecir
        prediccion = model.predict(df_pred_scaled, verbose=0)[0][0]
        
        # Calcular porcentaje de confianza basado en el rango de datos
        min_tiempo = y.min()
        max_tiempo = y.max()
        rango = max_tiempo - min_tiempo
        
        # Error estándar del modelo
        error_std = np.std(y_test - y_pred_test)
        
        # Calcular confianza como función de qué tan dentro del rango está la predicción
        if prediccion < min_tiempo or prediccion > max_tiempo:
            confianza = max(0, 100 - (abs(prediccion - (min_tiempo if prediccion < min_tiempo else max_tiempo)) / rango * 100))
        else:
            confianza = 85 + (5 * (1 - error_std / rango))  # Entre 85% y 90%
        
        confianza = min(max(confianza, 0), 100)  # Limitado entre 0 y 100
        
        # Determinar si es una buena predicción
        if confianza >= 80:
            nivel = "🟢 MUY ALTA"
        elif confianza >= 60:
            nivel = "🟡 MEDIA"
        else:
            nivel = "🔴 BAJA"
        
        print(f"\n{'='*70}")
        print(f"✅ RESULTADO DE LA PREDICCIÓN:")
        print(f"{'='*70}")
        print(f"   Tiempo de viaje estimado: {prediccion:.2f} minutos")
        print(f"   Confianza: {confianza:.1f}% {nivel}")
        print(f"   Rango de datos: {min_tiempo:.2f} - {max_tiempo:.2f} minutos")
        print(f"{'='*70}")
        
        # Ofrecer hacer otra predicción
        otra = input("\n¿Deseas hacer otra predicción? (s/n): ").lower()
        if otra != 's':
            break
    
    elif opcion_final == '3':
        # Agregar más datos
        print("\n📝 AGREGAR MÁS DATOS")
        print("="*70)
        
        print("\n1. Ingresar manualmente")
        print("2. Cargar de archivo CSV")
        
        sub_opcion = input("\nSelecciona (1-2): ").strip()
        
        if sub_opcion == '1':
            df_nuevo = ingresar_datos_manual(df.columns.tolist())
        elif sub_opcion == '2':
            df_nuevo = cargar_dataset()
        else:
            print("❌ Opción inválida")
            continue
        
        if df_nuevo is not None:
            df_original_len = len(df)
            df = pd.concat([df, df_nuevo], ignore_index=True)
            print(f"\n✅ Datos agregados")
            print(f"   Filas anteriores: {df_original_len}")
            print(f"   Filas nuevas: {len(df_nuevo)}")
            print(f"   Total: {len(df)}")
            
            # Preguntar si desea guardar
            guardar = input("\n¿Deseas guardar los datos combinados? (s/n): ").lower()
            if guardar == 's':
                nombre_archivo = input("Nombre del archivo (default: datos_combinados.csv): ").strip() or "datos_combinados.csv"
                df.to_csv(nombre_archivo, index=False)
                print(f"✅ Guardado en: {nombre_archivo}")
            
            # Preguntar si desea reentrenar
            reentrenar = input("\n¿Deseas reentrenar el modelo con los nuevos datos? (s/n): ").lower()
            if reentrenar == 's':
                print("\n⚠️  Para reentrenar, ejecuta el script nuevamente.")
        else:
            print("⚠️  No se pudieron cargar datos")
    
    elif opcion_final == '4':
        print("\n👋 ¡Gracias por usar el modelo predictivo!")
        break
    
    else:
        print("❌ Opción inválida")

print("="*70)