# =============================================================================
# MODELO PREDICTIVO DE CALIDAD DE LECHE CRUDA DURANTE EL TRANSPORTE
# Paper: "Digitalization Architecture for Raw Milk Transport Based on the
#         Asset Administration Shell Standard: A Proposal under the RAMI 4.0
#         Framework for Production Planning Decision-Making"
#         Iberoamerican Journal of Industrial Engineering (IJIE)
# Roldán, M.L. · Querini, P. · Torres, J.L. — UTN FRSF / INGAR (CONICET)
#
# Versión 2.0 (revisión IJIE). Cambios respecto de la versión 1.0:
#   - Rutas relativas a la carpeta del script (antes: rutas fijas de Windows).
#   - Registro explícito de si cada modelo usó datos reales o sintéticos;
#     el origen se imprime y se agrega a los títulos de los gráficos.
#   - Datos reales de Mendeley: se eliminó la asignación constante de 6 h
#     a hours_since_milking. Si el dato no existe, el Modelo A se ajusta sin
#     las variables de tiempo, para evitar colinealidad perfecta.
#   - Integral térmica calculada como suma de lecturas (aprox. de ∫T(t)dt)
#     cuando hay serie de temperaturas; T×h queda como caso particular.
#   - La función de integración separa horas en el tambo y horas de
#     transporte; el Modelo A recibe el total desde el ordeñe.
#   - Umbrales de categoría por UFC/ml unificados en una sola constante.
#   - Tabla del gráfico (i): precisión y recall calculados, no estimados.
#   - Aviso de extrapolación cuando la temperatura de consulta está fuera
#     del rango de entrenamiento del Dataset B.
#
# Compatible con: Python 3.8+, Spyder (Anaconda)
# Librerías requeridas: ver requirements.txt
#   pip install -r requirements.txt
#
# INSTRUCCIONES DE USO:
# 1. Instalar las librerías (requirements.txt).
# 2. Descargar los datasets (ver README.md) y copiarlos en la carpeta data/
#    junto a este script, o ajustar las rutas en las Secciones 1A y 1B.
# 3. Si un dataset no está disponible, el script usa datos sintéticos y lo
#    informa en pantalla y en los gráficos (ver DATA_SOURCE).
# 4. Ejecutar el script completo con F5 o por secciones con Ctrl+Enter.
# =============================================================================

# %% [SECCIÓN 0] IMPORTACIONES Y CONFIGURACIÓN
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
import os

from sklearn.linear_model    import LinearRegression
from sklearn.ensemble        import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree            import DecisionTreeClassifier
from sklearn.neighbors       import KNeighborsClassifier
from sklearn.svm             import SVC
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics         import (classification_report, confusion_matrix,
                                      ConfusionMatrixDisplay, mean_squared_error,
                                      r2_score, accuracy_score)
from sklearn.preprocessing   import LabelEncoder, StandardScaler

warnings.filterwarnings('ignore')
np.random.seed(42)

# ── Carpeta base: rutas relativas al script ──────────────────────────────
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:          # ejecución interactiva sin __file__
    BASE_DIR = os.getcwd()
DATA_DIR = os.path.join(BASE_DIR, "data")

# Origen de los datos usados por cada modelo ("real" o "sintético").
# Se completa al cargar cada dataset y se informa en pantalla y gráficos.
DATA_SOURCE = {"A": None, "B": None}

# ── Categorías de calidad por recuento bacteriano (UFC/ml) ────────────────
# Escala de pago de leche cruda de la empresa láctea del caso de estudio
# (nombre reservado por confidencialidad). Son categorías comerciales, no
# normativas. Referencias nacionales: CAA art. 556 tris, máximo 200.000
# UFC/cm3 (Res. Conj. 252/2014); "Leche de Referencia" ≤ 100.000 UFC/cm3
# (Res. SAGyP 229/2016, mod. Res. 94/2017). Única fuente de umbrales del script.
QUALITY_THRESHOLDS = [            # (límite superior exclusivo, categoría)
    (100_000,   "A"),
    (300_000,   "B"),
    (800_000,   "C"),
    (2_000_000, "D"),
]

def quality_category(cfu):
    """Devuelve la categoría A–E según QUALITY_THRESHOLDS."""
    for limit, cat in QUALITY_THRESHOLDS:
        if cfu < limit:
            return cat
    return "E"

def thermal_integral(temps_c=None, dt_hours=None, temp_c=None, hours=None):
    """
    Exposición térmica acumulada en grados-hora.
    - Con serie de temperaturas (temps_c) y paso dt_hours: suma de T_i·dt,
      aproximación discreta de ∫T(t)dt. Es la forma correcta con temperatura
      variable, que es lo esperable en una cisterna sin refrigeración.
    - Con un único valor (temp_c, hours): T×h, caso particular válido solo
      si la temperatura se mantuvo aproximadamente constante.
    """
    if temps_c is not None:
        temps_c = np.asarray(temps_c, dtype=float)
        return float(np.sum(temps_c) * dt_hours)
    return float(temp_c * hours)

# Estilo de gráficos
plt.style.use('seaborn-v0_8-whitegrid')
COLORS = {'low': '#E74C3C', 'medium': '#F39C12', 'high': '#27AE60'}

print("=" * 65)
print("  MODELO PREDICTIVO DE CALIDAD DE LECHE — UTN FRSF / INGAR")
print("=" * 65)
print(f"  Librerías cargadas correctamente.")
print()


# %% [SECCIÓN 1A] DATASET A — BULK MILK TANK (MENDELEY DATA)
# =============================================================================
# Referencia: Cantarero Navarro et al. (2024). Dataset on Bulk Milk Tank
#   Performance. Mendeley Data, V2. DOI: 10.17632/2sw758pw38.2
#   Licencia: CC BY 4.0
#
# Los datos reales se cargan y se diagnostican; el Modelo A se ajusta por
# defecto con datos sintéticos (ver MODEL_A_USE_SYNTHETIC).
# =============================================================================

# ── Rutas del dataset de Mendeley ─────────────────────────────────────────
# Por defecto: data/mendeley/ junto a este script. Ajustar si hace falta.
# Estructura publicada en Mendeley (V2):
#   tank_temperature_probes/  → un CSV por día, separador ';', lecturas cada
#                               minuto ("Surface temperature (ºC)")
#   laboratory_sample_analysis.csv → una muestra cada ~2 días, separador ';',
#                               fechas dd/mm/aaaa, columna "Bacteriology"
#   weather_station.csv       → una fila por día, coma decimal ("30,0")
#   6_DoF_IMU/                → no se usa en este estudio
MENDELEY_BASE_PATH  = os.path.join(DATA_DIR, "mendeley")
MENDELEY_SENSOR_DIR = os.path.join(MENDELEY_BASE_PATH, "tank_temperature_probes")
MENDELEY_LAB_PATH   = os.path.join(MENDELEY_BASE_PATH, "laboratory_sample_analysis.csv")
MENDELEY_METEO_PATH = os.path.join(MENDELEY_BASE_PATH, "weather_station.csv")

# Parámetros del procesamiento de los datos reales
MENDELEY_WINDOW_H   = 48     # horas de almacenamiento previas a cada muestra
                             # (la recolección es cada ~2 días)
WASH_THRESHOLD_C    = 15.0   # lecturas por encima se consideran ciclos de
                             # lavado del tanque (llegan a ~70 °C) y se excluyen
BACT_UNIT_FACTOR    = 1000   # "Bacteriology" está en miles de UFC/ml

# Uso de datos para el Modelo A.
# Los datos reales de Mendeley se cargan y se diagnostican, pero por defecto el
# Modelo A se ajusta con datos sintéticos: en el dataset real el tanque está
# refrigerado, el recuento casi no varía y la temperatura no tiene relación
# detectable con él (ver diagnóstico en pantalla). Poner False para ajustar el
# Modelo A con los datos reales.
MODEL_A_USE_SYNTHETIC = True


def generate_synthetic_mendeley(n_days=73, seed=42):
    """
    Genera datos sintéticos con la estructura usada por el Modelo A.
    Es el generador con el que se obtuvieron los resultados de la Tabla 4.

    Limitaciones (declaradas en el paper):
    - El recuento bacteriano se genera a partir de temperatura interna, horas
      desde el ordeñe y su producto, que son también los predictores de la
      regresión: los coeficientes reflejan los supuestos del generador.
    - La escala resultante (cientos a pocos miles de UFC/ml) es inferior a la
      de la leche cruda real del Dataset A (10.000–28.000 UFC/ml).
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-08-03", periods=n_days, freq="D")

    # Temperatura ambiente: verano/otoño 18–38°C con variación estacional
    T_amb = 28 + 8 * np.sin(np.linspace(0, np.pi, n_days)) + rng.normal(0, 2, n_days)
    T_amb = np.clip(T_amb, 15, 40)

    # Temperatura interna: función de T_amb y del tiempo desde el ordeñe
    hours_since_milking = rng.uniform(1, 10, n_days)
    rate = 0.1 + 0.015 * (T_amb - 15)
    T_int = 4.0 + rate * hours_since_milking + rng.normal(0, 0.5, n_days)
    T_int = np.clip(T_int, 3.5, 20)

    # Recuento bacteriano: log(UFC/ml) ~ a + b*T + c*t + d*T*t + ruido
    log_bacteria = (4.5
                    + 0.12 * T_int
                    + 0.08 * hours_since_milking
                    + 0.005 * T_int * hours_since_milking
                    + rng.normal(0, 0.3, n_days))
    log_bacteria = np.clip(log_bacteria, 3.5, 8.0)
    bacteria_cfu = np.expm1(log_bacteria).astype(int)

    return pd.DataFrame({
        "date":                dates,
        "internal_temp":       T_int,
        "ambient_temp":        T_amb,
        "hours_since_milking": hours_since_milking,
        "bacteria_count_cfu":  bacteria_cfu,
        "log_bacteria":        log_bacteria,
        "thermal_integral":    T_int * hours_since_milking,  # T constante
    })


def _read_semicolon_csv(path):
    """Lee CSV separados por ';' y limpia espacios en los nombres de columna."""
    df = pd.read_csv(path, sep=";", dtype=str)
    df.columns = [c.strip() for c in df.columns]
    return df


def load_mendeley_real():
    """
    Carga los archivos reales del dataset de Mendeley y arma una fila por
    muestra de laboratorio con:
      internal_temp    : temperatura media del tanque en la ventana previa
      thermal_integral : exposición acumulada en grados-hora, calculada como
                         suma de lecturas por minuto (∫T(t)dt) en la ventana
      ambient_temp     : temperatura media diaria de la estación meteorológica
      bacteria_count_cfu, log_bacteria
    El dataset no informa el tiempo desde el ordeñe de cada muestra, por lo
    que hours_since_milking queda como NaN (no se imputa un valor constante).
    """
    # --- Sondas de temperatura del tanque (un CSV por día) ------------------
    files = sorted(f for f in os.listdir(MENDELEY_SENSOR_DIR) if f.lower().endswith(".csv"))
    if not files:
        raise FileNotFoundError("No hay CSV en tank_temperature_probes/")
    probes = pd.concat([_read_semicolon_csv(os.path.join(MENDELEY_SENSOR_DIR, f))
                        for f in files], ignore_index=True)
    ts_col = next(c for c in probes.columns if "epoch" in c.lower())
    t_col  = next(c for c in probes.columns if c.lower().startswith("surface temp"))
    probes["ts"] = pd.to_datetime(pd.to_numeric(probes[ts_col], errors="coerce"), unit="s")
    probes["T"]  = pd.to_numeric(probes[t_col], errors="coerce")
    probes = probes.dropna(subset=["ts", "T"]).sort_values("ts")
    n_all = len(probes)
    probes = probes[probes["T"] < WASH_THRESHOLD_C]
    print(f"   Sondas: {len(files)} archivos, {n_all:,} lecturas; "
          f"{n_all - len(probes):,} excluidas por lavado (>{WASH_THRESHOLD_C:.0f} °C)")

    # --- Laboratorio --------------------------------------------------------
    lab = _read_semicolon_csv(MENDELEY_LAB_PATH)
    lab["date"] = pd.to_datetime(lab["Collection Date"].str.strip(), format="%d/%m/%Y",
                                 errors="coerce")
    bact = pd.to_numeric(lab["Bacteriology"].str.replace("!", "").str.strip(),
                         errors="coerce")
    lab["bacteria_count_cfu"] = bact * BACT_UNIT_FACTOR
    lab = lab.dropna(subset=["date", "bacteria_count_cfu"])
    print(f"   Laboratorio: {len(lab)} muestras válidas")

    # --- Estación meteorológica (coma decimal) ------------------------------
    meteo = pd.read_csv(MENDELEY_METEO_PATH, dtype=str)
    meteo["date"] = pd.to_datetime(meteo["Date"], errors="coerce")
    meteo["ambient_temp"] = pd.to_numeric(meteo["tmed"].str.replace(",", "."),
                                          errors="coerce")

    # --- Una fila por muestra: ventana de almacenamiento previa -------------
    rows = []
    for _, r in lab.iterrows():
        end   = r["date"] + pd.Timedelta(days=1)          # fin del día de colecta
        start = end - pd.Timedelta(hours=MENDELEY_WINDOW_H)
        w = probes[(probes["ts"] >= start) & (probes["ts"] < end)]
        if len(w) < 60:                                    # menos de 1 h de datos
            continue
        dt_h = (w["ts"].diff().dt.total_seconds().fillna(60).clip(upper=600)) / 3600
        amb = meteo.loc[meteo["date"].between(start.normalize(), r["date"]), "ambient_temp"]
        rows.append({
            "date":               r["date"],
            "internal_temp":      w["T"].mean(),
            "thermal_integral":   float((w["T"] * dt_h).sum()),
            "ambient_temp":       amb.mean(),
            "hours_since_milking": np.nan,
            "bacteria_count_cfu": r["bacteria_count_cfu"],
        })
    df = pd.DataFrame(rows)
    df["ambient_temp"] = df["ambient_temp"].fillna(df["ambient_temp"].mean())
    df["log_bacteria"] = np.log1p(df["bacteria_count_cfu"])
    return df


def diagnose_mendeley(df):
    """
    Describe la variabilidad del recuento real y su relación con la
    temperatura. Devuelve un dict con los valores que se citan en el paper.
    """
    from sklearn.model_selection import LeaveOneOut, cross_val_predict
    cfu = df["bacteria_count_cfu"]
    floor = cfu.min()
    d = {
        "n": len(df),
        "cfu_min": cfu.min(), "cfu_max": cfu.max(),
        "n_at_floor": int((cfu == floor).sum()),
        "categories": sorted({quality_category(c) for c in cfu}),
        "temp_median": df["internal_temp"].median(),
        "corr_temp": df["internal_temp"].corr(df["log_bacteria"]),
        "corr_integral": df["thermal_integral"].corr(df["log_bacteria"]),
    }
    y = df["log_bacteria"].values
    for name, cols in [("loo_r2_temp", ["internal_temp"]),
                       ("loo_r2_temp_amb_int", ["internal_temp", "ambient_temp",
                                                "thermal_integral"])]:
        p = cross_val_predict(LinearRegression(), df[cols].values, y, cv=LeaveOneOut())
        d[name] = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    print("   Diagnóstico de los datos reales (Dataset A):")
    print(f"     Muestras: {d['n']}  ·  recuento {d['cfu_min']:,.0f}–{d['cfu_max']:,.0f} UFC/ml"
          f"  ·  {d['n_at_floor']} en el valor mínimo informado")
    print(f"     Categorías presentes: {', '.join(d['categories'])}"
          f"  ·  temperatura mediana del tanque: {d['temp_median']:.1f} °C")
    print(f"     Correlación con log(UFC): temperatura media {d['corr_temp']:+.2f}, "
          f"integral térmica {d['corr_integral']:+.2f}")
    print(f"     R² leave-one-out: solo temperatura {d['loo_r2_temp']:.2f}; "
          f"temperatura + ambiente + integral {d['loo_r2_temp_amb_int']:.2f}")
    print("     (R² < 0: el modelo predice peor que el promedio del recuento)")
    return d


# --- Cargar datos reales si están; elegir datos para el Modelo A ----------
MENDELEY_DIAG = None
mendeley_available = (os.path.isdir(MENDELEY_SENSOR_DIR) and
                      os.path.exists(MENDELEY_LAB_PATH) and
                      os.path.exists(MENDELEY_METEO_PATH))

if mendeley_available:
    print("[Dataset A] Archivos de Mendeley encontrados. Cargando datos reales...")
    try:
        df_A_real = load_mendeley_real()
        MENDELEY_DIAG = diagnose_mendeley(df_A_real)
    except Exception as e:
        print(f"   Error al cargar los datos reales: {e}")
        df_A_real = None
else:
    df_A_real = None
    print("[Dataset A] Archivos de Mendeley no encontrados.")
    print("   Para el diagnóstico con datos reales, descargar de")
    print("   https://data.mendeley.com/datasets/2sw758pw38/2 y copiar en")
    print(f"   {MENDELEY_BASE_PATH}: tank_temperature_probes/, "
          "laboratory_sample_analysis.csv, weather_station.csv")

if MODEL_A_USE_SYNTHETIC or df_A_real is None:
    df_A = generate_synthetic_mendeley()
    DATA_SOURCE["A"] = "sintético"
    if df_A_real is not None:
        print("   Modelo A: se ajusta con datos sintéticos (MODEL_A_USE_SYNTHETIC=True),")
        print("   porque los datos reales no muestran relación entre temperatura y recuento.")
else:
    df_A = df_A_real
    DATA_SOURCE["A"] = "real"


print(f">>> Modelo A usará datos: {DATA_SOURCE['A'].upper()}")
if DATA_SOURCE["A"] == "sintético":
    print("    Atención: el recuento bacteriano sintético se genera a partir de las")
    print("    mismas variables que usa la regresión. Los coeficientes reflejan los")
    print("    supuestos del generador, no relaciones observadas en leche.")
print("Estadísticas descriptivas — Dataset A:")
print(df_A[["internal_temp", "ambient_temp",
            "hours_since_milking", "log_bacteria"]].describe().round(3))
print("Nota de escala: el generador sintético produce recuentos de cientos a pocos")
print("miles de UFC/ml, inferiores a los de la leche cruda del Dataset A real.")
print()


# %% [SECCIÓN 1B] DATASET B — MILK QUALITY CLASSIFICATION (KAGGLE)
# =============================================================================
# Referencia: Shrijayan. (2022). Milk Quality Prediction [Data set].
#   Kaggle. Licencia no indicada en la documentación del dataset.
#   URL: https://www.kaggle.com/datasets/cpluzshrijayan/milkquality
#
# DESCARGA MANUAL (recomendada):
#   1. Ir a https://www.kaggle.com/datasets/cpluzshrijayan/milkquality
#   2. Hacer click en "Download" → descargar milknew.csv
#   3. Copiar milknew.csv al mismo directorio que este script
#
# DESCARGA AUTOMÁTICA (requiere cuenta Kaggle):
#   pip install kaggle
#   Crear ~/.kaggle/kaggle.json con tu API key de Kaggle
#   Luego descomentar el bloque de código a continuación.
# =============================================================================

# --- Descarga automática (descomentar si tenés API key de Kaggle) ----------
# import subprocess
# subprocess.run(["kaggle", "datasets", "download",
#                 "-d", "cpluzshrijayan/milkquality", "--unzip"], check=True)
# ---------------------------------------------------------------------------

# Por defecto: data/milknew.csv junto a este script. Ajustar si hace falta.
KAGGLE_PATH = os.path.join(DATA_DIR, "milknew.csv")

def generate_synthetic_kaggle(n=1059, seed=42):
    """
    Genera datos sintéticos que replican la distribución documentada del
    dataset de Kaggle de calidad de leche.
    Variables: pH, temperatura, sabor, olor, grasa, turbidez, color → calidad
    """
    rng = np.random.default_rng(seed)

    n_high   = int(n * 0.476)   # ~504 high
    n_medium = int(n * 0.267)   # ~283 medium
    n_low    = n - n_high - n_medium  # ~272 low

    def sample_class(label, n_s):
        if label == "high":
            pH   = rng.normal(6.7,  0.15, n_s)
            temp = rng.normal(37.0, 4.0,  n_s)
            fat  = rng.choice([0, 1], n_s, p=[0.1, 0.9])
        elif label == "medium":
            pH   = rng.normal(6.5,  0.2,  n_s)
            temp = rng.normal(45.0, 8.0,  n_s)
            fat  = rng.choice([0, 1], n_s, p=[0.4, 0.6])
        else:  # low
            pH   = rng.normal(6.2,  0.3,  n_s)
            temp = rng.normal(60.0, 12.0, n_s)
            fat  = rng.choice([0, 1], n_s, p=[0.7, 0.3])
        return pd.DataFrame({
            "pH":        np.clip(pH, 3.0, 9.5),
            "Temprature": np.clip(temp, 34.0, 90.0),  # typo original del dataset
            "Taste":     rng.choice([0, 1], n_s),
            "Odor":      rng.choice([0, 1], n_s),
            "Fat":       fat,
            "Turbidity": rng.choice([0, 1], n_s),
            "Colour":    rng.integers(240, 255, n_s),
            "Grade":     label
        })

    df = pd.concat([
        sample_class("high",   n_high),
        sample_class("medium", n_medium),
        sample_class("low",    n_low),
    ], ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


# ── Mapa de nombres de columnas (detecta automáticamente variantes) ───────
COL_MAP = {
    "pH":         ["pH", "ph", "PH"],
    "Temprature": ["Temprature", "Temperature", "temperature", "Temp", "temp"],
    "Taste":      ["Taste", "taste"],
    "Odor":       ["Odor", "odor", "Odour", "odour"],
    "Fat":        ["Fat", "fat", "Fat_content", "Fat content", "fat_content",
                   "Fat ", " Fat"],
    "Turbidity":  ["Turbidity", "turbidity"],
    "Colour":     ["Colour", "Color", "colour", "color"],
    "Grade":      ["Grade", "grade", "Quality", "quality"],
}

def normalize_kaggle_columns(df):
    """Renombra columnas del CSV de Kaggle a los nombres estándar."""
    rename = {}
    actual_cols = list(df.columns)
    print(f"   Columnas encontradas: {actual_cols}")
    for standard, variants in COL_MAP.items():
        for v in variants:
            if v in actual_cols and standard not in actual_cols:
                rename[v] = standard
                break
    if rename:
        df = df.rename(columns=rename)
        print(f"   Columnas renombradas: {rename}")
    # Strip whitespace from all column names
    df.columns = df.columns.str.strip()
    return df


if os.path.exists(KAGGLE_PATH):
    print("[Dataset B] Cargando archivo de Kaggle...")
    df_B = pd.read_csv(KAGGLE_PATH)
    df_B = normalize_kaggle_columns(df_B)
    print(f"   Registros cargados: {len(df_B)}")
    DATA_SOURCE["B"] = "real"
    # Verificar que las columnas esenciales están presentes
    essential = ["pH", "Temprature", "Grade"]
    missing = [c for c in essential if c not in df_B.columns]
    if missing:
        print(f"   ADVERTENCIA: columnas faltantes tras normalización: {missing}")
        print(f"   Columnas disponibles: {list(df_B.columns)}")
        print("   Usando datos sintéticos como respaldo.")
        df_B = generate_synthetic_kaggle()
        DATA_SOURCE["B"] = "sintético"
else:
    print("[Dataset B] Archivo no encontrado en la ruta especificada.")
    print(f"   (ruta esperada: {KAGGLE_PATH})")
    print("   Usando datos sintéticos que replican la distribución del dataset.")
    print("   Para datos reales, descargar de:")
    print("   https://www.kaggle.com/datasets/cpluzshrijayan/milkquality")
    df_B = generate_synthetic_kaggle()
    DATA_SOURCE["B"] = "sintético"
    print(f"   Registros generados: {len(df_B)}")

print(f">>> Modelo B usará datos: {DATA_SOURCE['B'].upper()}")

# Rango de temperatura del Dataset B. Las consultas fuera de este rango
# (p. ej., 4–12 °C de transporte) son extrapolaciones del clasificador.
T_RANGE_B = (float(df_B["Temprature"].min()), float(df_B["Temprature"].max()))
print(f"    Rango de temperatura en el Dataset B: {T_RANGE_B[0]:.0f}–{T_RANGE_B[1]:.0f} °C")

def outside_range_B(temp_c):
    """True si la temperatura está fuera del rango de entrenamiento del Modelo B."""
    return not (T_RANGE_B[0] <= temp_c <= T_RANGE_B[1])

print()
print("Distribución de clases — Dataset B:")
print(df_B["Grade"].value_counts())
print()
print("Estadísticas descriptivas — Dataset B:")
print(df_B[["pH", "Temprature"]].describe().round(3))
print()


# %% [SECCIÓN 2] MODELO A — REGRESIÓN DE DEGRADACIÓN BACTERIANA
# =============================================================================
# Predice el recuento bacteriano (log UFC/ml) en función de:
#   - temperatura interna del tanque (°C)
#   - temperatura ambiente (°C)
#   - horas desde el ordeñe
#   - integral térmica (temperatura × horas)
# Corresponde al submodelo Termómetros del AAS
# =============================================================================

print("=" * 65)
print("  MODELO A: REGRESIÓN — DEGRADACIÓN BACTERIANA")
print("=" * 65)

features_A = ["internal_temp", "ambient_temp",
              "hours_since_milking", "thermal_integral"]
# Si no hay dato de tiempo desde el ordeñe (datos reales sin esa columna),
# se excluyen las variables de tiempo para no forzar valores constantes.
missing_A = [f for f in features_A if df_A[f].isna().all()]
if missing_A:
    features_A = [f for f in features_A if f not in missing_A]
    print(f"  Variables no disponibles en los datos: {missing_A}. "
          f"Modelo A con {features_A}.")
target_A   = "log_bacteria"
TIME_VARS_A = ("hours_since_milking" in features_A or "thermal_integral" in features_A)

def features_row_A(temp_c, temp_amb, hours, therm_int):
    """Arma una fila de entrada del Modelo A según las variables usadas."""
    full = {"internal_temp": temp_c, "ambient_temp": temp_amb,
            "hours_since_milking": hours, "thermal_integral": therm_int}
    return np.array([[full[f] for f in features_A]])

X_A = df_A[features_A].values
y_A = df_A[target_A].values

X_A_train, X_A_test, y_A_train, y_A_test = train_test_split(
    X_A, y_A, test_size=0.2, random_state=42)

model_A = LinearRegression()
model_A.fit(X_A_train, y_A_train)
y_A_pred = model_A.predict(X_A_test)

r2   = r2_score(y_A_test, y_A_pred)
rmse = np.sqrt(mean_squared_error(y_A_test, y_A_pred))

print(f"\n  Datos: {DATA_SOURCE['A']}  ·  n = {len(y_A)}  ·  "
      f"test = {len(y_A_test)} observaciones (partición 80/20, semilla 42)")
print(f"  R² (partición única)  = {r2:.4f}")
print(f"  RMSE = {rmse:.4f} log(1+UFC/ml)  →  factor multiplicativo ≈ ×{np.exp(rmse):.2f}")

cv_A = cross_val_score(model_A, X_A, y_A, cv=5, scoring="r2")
print(f"  CV 5-fold R²: {cv_A.mean():.4f} ± {cv_A.std():.4f}")
print(f"  R² por fold:  {np.round(cv_A, 3)}")
print("  Nota: la validación cruzada es la estimación más confiable; la gran")
print("  dispersión entre folds indica un modelo inestable con n pequeño.")

print("\n  Coeficientes del modelo:")
for feat, coef in zip(features_A, model_A.coef_):
    print(f"    {feat:30s}: {coef:+.4f}")
print(f"    {'intercepto':30s}: {model_A.intercept_:+.4f}")

# ── Predicción para Escenario 1 (del paper) ──────────────────────────────
print("\n  --- Predicción para Escenario 1 del paper ---")
print("  Parámetros: temp_cisterna=9.8°C, T_amb=32°C, t_transporte=3h")
# Supuesto del escenario: temperatura constante de 9.8 °C durante 3 h desde
# el ordeñe (carga inmediata). Con temperatura constante, T×h = ∫T(t)dt.
esc1_obs = features_row_A(9.8, 32.0, 3.0,
                          thermal_integral(temp_c=9.8, hours=3.0))
log_pred_esc1 = model_A.predict(esc1_obs)[0]
cfu_pred_esc1 = np.expm1(log_pred_esc1)
print(f"  log(UFC/ml) predicho: {log_pred_esc1:.3f}")
print(f"  UFC/ml estimadas:     {cfu_pred_esc1:,.0f}")

# Predicción a 1h, 2h, 3h, 4h (horizonte del modelo en el paper)
print("\n  --- Proyección de degradación (horizonte 4 horas) ---")
print(f"  {'Hora':>8} | {'log(UFC/ml)':>12} | {'UFC/ml':>12} | Categoría")
print(f"  {'-'*60}")
for h in range(1, 5):
    t_total = 3 + h  # horas totales = 3 actuales + h adicionales
    obs_h   = features_row_A(9.8, 32.0, t_total,
                             thermal_integral(temp_c=9.8, hours=t_total))
    lp      = model_A.predict(obs_h)[0]
    cfu     = np.expm1(lp)
    # Categoría según los umbrales únicos QUALITY_THRESHOLDS
    cat = quality_category(cfu)
    print(f"  t + {h}h      | {lp:>12.3f} | {cfu:>12,.0f} | {cat}")
if not TIME_VARS_A:
    print("  (sin variables de tiempo, la proyección no varía con las horas)")
print(f"  Proyección ilustrativa (datos {DATA_SOURCE['A']}); no es una predicción calibrada.")
print()


# %% [SECCIÓN 3] MODELO B — CLASIFICACIÓN DE CALIDAD (pH + TEMPERATURA)
# =============================================================================
# Clasifica la calidad de leche (low/medium/high) usando solo pH y temperatura,
# que son las variables disponibles en tiempo real desde el AAS del camión.
# Corresponde a submodelos PHímetros + Termómetros del AAS.
# =============================================================================

print("=" * 65)
print("  MODELO B: CLASIFICACIÓN pH + TEMPERATURA → CALIDAD")
print("=" * 65)

le = LabelEncoder()
df_B["Grade_enc"] = le.fit_transform(df_B["Grade"])

# Modelo con solo pH y temperatura (variables disponibles en el AAS)
X_B2 = df_B[["pH", "Temprature"]].values
y_B  = df_B["Grade_enc"].values

X_B2_train, X_B2_test, y_B_train, y_B_test = train_test_split(
    X_B2, y_B, test_size=0.2, random_state=42, stratify=y_B)

rf_B2 = RandomForestClassifier(n_estimators=100, random_state=42)
rf_B2.fit(X_B2_train, y_B_train)
y_B2_pred = rf_B2.predict(X_B2_test)
acc_B2 = accuracy_score(y_B_test, y_B2_pred)

skf_b2 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_B2  = cross_val_score(rf_B2, X_B2, y_B,
                          cv=skf_b2, scoring="accuracy")
print(f"\n  Modelo B — Solo pH + Temperatura:")
print(f"  Accuracy test:    {acc_B2:.4f}")
print(f"  CV 5-fold:        {cv_B2.mean():.4f} ± {cv_B2.std():.4f}")
print()
print("  Reporte de clasificación:")
print(classification_report(y_B_test, y_B2_pred,
      target_names=le.classes_))
# Métricas de la clase 'low' calculadas (antes se escribían a mano en el
# gráfico de resumen como "valores estimados").
rep_B2 = classification_report(y_B_test, y_B2_pred, target_names=le.classes_,
                               output_dict=True)
prec_low_B2, rec_low_B2 = rep_B2["low"]["precision"], rep_B2["low"]["recall"]
print(f"  Clase 'low' — precisión: {prec_low_B2:.2f} · recall: {rec_low_B2:.2f}")
print(f"  Métricas válidas dentro del Dataset B ({T_RANGE_B[0]:.0f}–{T_RANGE_B[1]:.0f} °C);")
print("  no representan el desempeño en condiciones de transporte (4–12 °C).")

# Modelo con todas las variables (referencia de techo)
# Seleccionar todas las variables disponibles (excepto Grade y su versión encoded)
ALL_FEATURES = ["pH", "Temprature", "Taste", "Odor", "Fat", "Turbidity", "Colour"]
available_features = [c for c in ALL_FEATURES if c in df_B.columns]
if len(available_features) < len(ALL_FEATURES):
    missing_f = [c for c in ALL_FEATURES if c not in available_features]
    print(f"   Nota: columnas no encontradas para modelo completo: {missing_f}")
    print(f"   Usando las disponibles: {available_features}")
X_B_all = df_B[available_features].values
X_Ba_train, X_Ba_test, y_Ba_train, y_Ba_test = train_test_split(
    X_B_all, y_B, test_size=0.2, random_state=42, stratify=y_B)

rf_all = RandomForestClassifier(n_estimators=100, random_state=42)
rf_all.fit(X_Ba_train, y_Ba_train)
y_Ba_pred = rf_all.predict(X_Ba_test)
acc_all = accuracy_score(y_Ba_test, y_Ba_pred)
rep_all = classification_report(y_Ba_test, y_Ba_pred, target_names=le.classes_,
                                output_dict=True)
prec_low_all, rec_low_all = rep_all["low"]["precision"], rep_all["low"]["recall"]
cv_all  = cross_val_score(rf_all, X_B_all, y_B, cv=5, scoring="accuracy")
print(f"  Modelo B — Todas las variables:")
print(f"  Accuracy test:    {acc_all:.4f}")
print(f"  CV 5-fold:        {cv_all.mean():.4f} ± {cv_all.std():.4f}")


# %% [SECCIÓN 4] COMPARACIÓN DE ALGORITMOS — MODELO B (pH + T)
# =============================================================================
print()
print("=" * 65)
print("  COMPARACIÓN DE ALGORITMOS (pH + Temperatura)")
print("=" * 65)

scaler = StandardScaler()
X_sc   = scaler.fit_transform(X_B2)

algorithms = {
    "Random Forest":          RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting":      GradientBoostingClassifier(n_estimators=100, random_state=42),
    "Decision Tree":          DecisionTreeClassifier(max_depth=6, random_state=42),
    "K-Nearest Neighbors":    KNeighborsClassifier(n_neighbors=7),
    "SVM (RBF kernel)":       SVC(kernel="rbf", C=10, gamma="scale", random_state=42),
}

results = {}
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print(f"\n  {'Algoritmo':<28} {'CV Mean':>10} {'CV Std':>10} {'Test Acc':>10}")
print(f"  {'-'*62}")

for name, clf in algorithms.items():
    X_inp = X_sc if "SVM" in name or "KNN" in name else X_B2
    cv_sc = cross_val_score(clf, X_inp, y_B, cv=skf, scoring="accuracy")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_inp, y_B, test_size=0.2, random_state=42, stratify=y_B)
    clf.fit(X_tr, y_tr)
    acc_te = accuracy_score(y_te, clf.predict(X_te))

    results[name] = {"cv_mean": cv_sc.mean(), "cv_std": cv_sc.std(),
                     "test_acc": acc_te, "model": clf,
                     "X_test": X_te, "y_test": y_te}
    print(f"  {name:<28} {cv_sc.mean():>10.4f} {cv_sc.std():>10.4f} {acc_te:>10.4f}")


# %% [SECCIÓN 5] PREDICCIÓN PARA LOS ESCENARIOS DEL PAPER
# =============================================================================
print()
print("=" * 65)
print("  PREDICCIONES PARA LOS ESCENARIOS DEL PAPER")
print("=" * 65)

scenarios = [
    ("Escenario 1 — Cisterna 3 (acidificación)",  6.45,  9.8),
    ("Escenario 1 — Cisterna 1 (normal)",         6.72,  7.2),
    ("Escenario 2 — Camión llegada temprana A",   6.75,  6.5),
    ("Escenario 2 — Camión riesgo categoría D",   6.28, 12.1),
    ("Umbral crítico (pH=6.30, T=10°C)",          6.30, 10.0),
]

print(f"\n  {'Escenario':<45} {'pH':>6} {'T(°C)':>6} {'Calidad':>10}  {'P(low)':>8} {'P(med)':>8} {'P(high)':>8}")
print(f"  {'-'*97}")

for desc, ph, temp in scenarios:
    obs    = np.array([[ph, temp]])
    pred_e = le.inverse_transform(rf_B2.predict(obs))[0]
    prob_e = rf_B2.predict_proba(obs)[0]
    # Ordenar probabilidades en el orden low/medium/high
    idx    = {c: i for i, c in enumerate(le.classes_)}
    p_low  = prob_e[idx.get("low",   0)]
    p_med  = prob_e[idx.get("medium",1)]
    p_high = prob_e[idx.get("high",  2)]
    flag = "  (*)" if outside_range_B(temp) else ""
    print(f"  {desc:<45} {ph:>6.2f} {temp:>6.1f} {pred_e:>10}  {p_low:>8.3f} {p_med:>8.3f} {p_high:>8.3f}{flag}")

if any(outside_range_B(t) for _, _, t in scenarios):
    print(f"\n  (*) Temperatura fuera del rango de entrenamiento del Dataset B "
          f"({T_RANGE_B[0]:.0f}–{T_RANGE_B[1]:.0f} °C).")
    print("      La predicción es una extrapolación: el Random Forest asigna a esos")
    print("      puntos el comportamiento del extremo más cercano del rango.")
    print("      Resultado ilustrativo, sin validez para condiciones de transporte.")
print()


# %% [SECCIÓN 6] VISUALIZACIONES (Figura 7 del paper)
# =============================================================================
# Los textos de las figuras están en inglés, el idioma del paper.
print("=" * 65)
print("  GENERANDO VISUALIZACIONES...")
print("=" * 65)

SRC_EN = {"real": "real data", "sintético": "synthetic data"}

fig = plt.figure(figsize=(18, 14))
fig.suptitle(
    "Computational feasibility study\n"
    f"Model A: {SRC_EN[DATA_SOURCE['A']]}  ·  Model B: Dataset B ({SRC_EN[DATA_SOURCE['B']]})",
    fontsize=14, fontweight="bold", y=0.98
)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# ── (a) Modelo A — Predicho vs. Real ─────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
ax1.scatter(y_A_test, y_A_pred, alpha=0.6, color="#2980B9", s=30, label="Test observations")
lims = [min(y_A_test.min(), y_A_pred.min()) - 0.1,
        max(y_A_test.max(), y_A_pred.max()) + 0.1]
ax1.plot(lims, lims, "r--", lw=1.5, label="Identity line")
ax1.set_xlabel("Observed log(1+CFU/ml)", fontsize=9)
ax1.set_ylabel("Predicted log(1+CFU/ml)", fontsize=9)
ax1.set_title(f"(a) Model A: predicted vs. observed ({SRC_EN[DATA_SOURCE['A']]})\n"
              f"Hold-out R² = {r2:.3f}, RMSE = {rmse:.3f}; CV R² = {cv_A.mean():.3f}",
              fontsize=9)
ax1.legend(fontsize=8)

# ── (b) Modelo A — Proyección 4 horas ────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
horas   = [0, 1, 2, 3, 4]
logcfus = []
for h in horas:
    t_t = 3 + h
    ob  = features_row_A(9.8, 32.0, t_t, thermal_integral(temp_c=9.8, hours=t_t))
    logcfus.append(model_A.predict(ob)[0])

cfus = np.expm1(logcfus)
LIM = dict((cat, lim) for lim, cat in QUALITY_THRESHOLDS)   # límites superiores
bar_colors = ["#27AE60" if c < LIM["A"] else
              "#F39C12" if c < LIM["B"] else
              "#E74C3C" for c in cfus]
ax2.bar([f"t+{h}h" for h in horas], cfus,
        color=bar_colors, edgecolor="white", linewidth=0.5)
ax2.set_xlabel("Additional waiting time", fontsize=9)
ax2.set_ylabel("Estimated CFU/ml", fontsize=9)
for xi, c in enumerate(cfus):
    ax2.text(xi, c, f"{c:,.0f}", ha="center", va="bottom", fontsize=7)
ax2.set_title("(b) Illustrative projection, Scenario 1\n"
              f"(T = 9.8°C, ambient 32°C; {SRC_EN[DATA_SOURCE['A']]})", fontsize=9)
# Valores muy por debajo del límite de la categoría A: se indica en texto
# para no aplastar la escala.
ax2.text(0.02, 0.95, f"All values in category {quality_category(cfus.max())} "
         f"(< {LIM['A']:,.0f} CFU/ml)", transform=ax2.transAxes,
         fontsize=7, va="top")

# ── (c) Distribución de pH por clase ─────────────────────────────────────
ax3 = fig.add_subplot(gs[0, 2])
for grade in ["low", "medium", "high"]:
    subset = df_B[df_B["Grade"] == grade]["pH"]
    ax3.hist(subset, bins=25, alpha=0.6,
             label=grade.capitalize(),
             color=COLORS.get(grade, "gray"))
ax3.set_xlabel("pH", fontsize=9)
ax3.set_ylabel("Frequency", fontsize=9)
ax3.set_title("(c) pH distribution by quality class\nDataset B", fontsize=9)
ax3.legend(fontsize=8)

# ── (d) pH vs. temperatura por clase, con los escenarios ────────────────
ax4 = fig.add_subplot(gs[1, 0])
ax4.axvspan(T_RANGE_B[0], T_RANGE_B[1], color="#EEEEEE", zorder=0,
            label=f"Dataset B range ({T_RANGE_B[0]:.0f}–{T_RANGE_B[1]:.0f}°C)")
ax4.axvspan(4, 12, color="#D6E4F0", zorder=0, label="Transport range (4–12°C)")
for grade in ["high", "medium", "low"]:
    sub = df_B[df_B["Grade"] == grade]
    ax4.scatter(sub["Temprature"], sub["pH"], alpha=0.3, s=10,
                color=COLORS[grade], label=grade.capitalize())
ax4.set_xlabel("Temperature (°C)", fontsize=9)
ax4.set_ylabel("pH", fontsize=9)
ax4.set_title("(d) pH vs. temperature by quality class\n"
              "Stars: scenario cisterns (outside training range)", fontsize=9)
for desc, ph, temp in scenarios[:4]:
    ax4.scatter(temp, ph, marker="*", s=160, color="black", zorder=5)
ax4.legend(fontsize=6.5, loc="lower right")

# ── (e) Matriz de confusión — Modelo B (pH + T) ─────────────────────────
ax5 = fig.add_subplot(gs[1, 1])
cm_disp = ConfusionMatrixDisplay(
    confusion_matrix(y_B_test, y_B2_pred),
    display_labels=le.classes_
)
cm_disp.plot(ax=ax5, colorbar=False, cmap="Blues")
ax5.set_xlabel("Predicted label", fontsize=9)
ax5.set_ylabel("True label", fontsize=9)
ax5.set_title(f"(e) Confusion matrix, Model B (pH + T)\nAccuracy = {acc_B2:.3f}", fontsize=9)
ax5.tick_params(axis="both", labelsize=8)

# ── (f) Comparación de algoritmos ───────────────────────────────────────
ax6 = fig.add_subplot(gs[1, 2])
names_short = [n.replace("Random Forest","RF").replace("Gradient Boosting","GBM")
                .replace("Decision Tree","DT").replace("K-Nearest Neighbors","KNN")
                .replace("SVM (RBF kernel)","SVM") for n in results]
means = [results[n]["cv_mean"] for n in results]
stds  = [results[n]["cv_std"]  for n in results]
bars  = ax6.bar(names_short, means, yerr=stds, capsize=4,
                color=["#2980B9","#27AE60","#F39C12","#E74C3C","#9B59B6"],
                edgecolor="white", linewidth=0.5)
ax6.set_ylim(0.5, 1.05)
ax6.set_ylabel("CV accuracy (5-fold)", fontsize=9)
ax6.set_title("(f) Algorithm comparison\n(pH + temperature only)", fontsize=9)
ax6.tick_params(axis="x", rotation=20, labelsize=8)
for bar, m in zip(bars, means):
    ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
             f"{m:.3f}", ha="center", va="bottom", fontsize=7)

# ── (g) Importancia de variables (Modelo B — todas) ─────────────────────
ax7 = fig.add_subplot(gs[2, 0])
feat_names = ["pH", "Temp.", "Taste", "Odor", "Fat", "Turbidity", "Colour"]
importances = rf_all.feature_importances_
idx_sorted  = np.argsort(importances)[::-1]
bar_cols = ["#C0392B" if feat_names[i] in ("pH", "Temp.") else "#2980B9" for i in idx_sorted]
ax7.bar([feat_names[i] for i in idx_sorted],
        [importances[i] for i in idx_sorted],
        color=bar_cols, edgecolor="white")
ax7.set_ylabel("Importance (Gini)", fontsize=9)
ax7.set_title("(g) Variable importance\nModel B, all variables (red: AAS variables)", fontsize=9)
ax7.tick_params(axis="x", rotation=25, labelsize=8)

# ── (h) Curva de decisión — pH vs clase a temperatura fija ──────────────
ax8 = fig.add_subplot(gs[2, 1])
ph_range = np.linspace(5.5, 9.0, 300)
T_fixed  = 8.0  # temperatura representativa de transporte
X_sweep  = np.column_stack([ph_range, np.full(300, T_fixed)])
proba    = rf_B2.predict_proba(X_sweep)
idx_map  = {c: i for i, c in enumerate(le.classes_)}
ax8.plot(ph_range, proba[:, idx_map["high"]],   color="#27AE60", lw=2, label="High")
ax8.plot(ph_range, proba[:, idx_map["medium"]], color="#F39C12", lw=2, label="Medium")
ax8.plot(ph_range, proba[:, idx_map["low"]],    color="#E74C3C", lw=2, label="Low")
ax8.axvline(6.45, color="black", ls="--", lw=1.5, label="pH Scenario 1 (6.45)")
ax8.set_xlabel("pH", fontsize=9)
ax8.set_ylabel("Predicted probability", fontsize=9)
ttl8 = f"(h) Decision curve pH → quality at T = {T_fixed:.0f}°C"
if outside_range_B(T_fixed):
    ttl8 += f"\nExtrapolation: Dataset B covers {T_RANGE_B[0]:.0f}–{T_RANGE_B[1]:.0f}°C"
ax8.set_title(ttl8, fontsize=9)
ax8.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.16),
           frameon=False)
ax8.set_xlim(5.5, 9.0)
ax8.set_ylim(-0.02, 1.05)

# ── (i) Resumen de métricas — tabla ─────────────────────────────────────
ax9 = fig.add_subplot(gs[2, 2])
ax9.axis("off")
table_data = [
    ["Metric",           "Model A",      "Model B\n(pH+T)", "Model B\n(all)"],
    ["R² / Accuracy",    f"{r2:.3f}",    f"{acc_B2:.3f}",  f"{acc_all:.3f}"],
    ["RMSE",             f"{rmse:.3f}",  "—",              "—"],
    ["CV 5-fold",        f"{cv_A.mean():.3f}±{cv_A.std():.3f}", f"{cv_B2.mean():.3f}±{cv_B2.std():.3f}", f"{cv_all.mean():.3f}±{cv_all.std():.3f}"],
    ["Precision 'low'",  "—",            f"{prec_low_B2:.2f}", f"{prec_low_all:.2f}"],
    ["Recall 'low'",     "—",            f"{rec_low_B2:.2f}",  f"{rec_low_all:.2f}"],
    ["Data",             SRC_EN[DATA_SOURCE["A"]], SRC_EN[DATA_SOURCE["B"]], SRC_EN[DATA_SOURCE["B"]]],
    ["AAS variables",    "Temp.",         "pH + T",          "All"],
]
tbl = ax9.table(cellText=table_data[1:],
                colLabels=table_data[0],
                cellLoc="center", loc="center",
                bbox=[0, 0, 1, 1])
tbl.auto_set_font_size(False)
tbl.set_fontsize(7.5)
for (row, col), cell in tbl.get_celld().items():
    if row == 0:
        cell.set_facecolor("#1F4E79")
        cell.set_text_props(color="white", fontweight="bold")
    elif row % 2 == 1:
        cell.set_facecolor("#D6E4F0")
ax9.set_title("(i) Metrics summary\n(test set, 80/20 split)", fontsize=9)

FIG7_PATH = os.path.join(BASE_DIR, "figure7_feasibility_panel.png")
plt.savefig(FIG7_PATH, dpi=200, bbox_inches="tight", facecolor="white")
plt.show()
print(f"  Figura guardada: {os.path.basename(FIG7_PATH)}")
print()


# %% [SECCIÓN 7] FUNCIÓN DE PREDICCIÓN EN TIEMPO REAL (SIMULACIÓN AAS)
# =============================================================================
# Esta función simula lo que el sistema haría en producción:
# recibe datos del AAS cada 15 minutos y emite una predicción de calidad.
# =============================================================================

def predict_milk_quality_from_aas(cistern_id: str,
                                   ph: float,
                                   temp_cistern: float,
                                   temp_ambient: float,
                                   hours_in_transport: float,
                                   liters: float,
                                   hours_on_farm: float = None,
                                   farm_storage_temp: float = 4.0,
                                   temp_history: list = None,
                                   minutes_per_reading: float = 1.0) -> dict:
    """
    Simula la predicción de calidad para una cisterna durante el transporte.

    Parámetros (corresponden a variables del AAS):
      cistern_id         : identificador de cisterna (ej. 'Cisterna03')
      ph                 : pH medido por el pHímetro de la cisterna
      temp_cistern       : temperatura interna actual (termómetro)
      temp_ambient       : temperatura exterior (termómetro externo)
      hours_in_transport : horas desde la carga en la cisterna (AAS: Transport)
      liters             : litros cargados en la cisterna (caudalímetro)
      hours_on_farm      : horas de almacenamiento en el tambo antes de la
                           carga (dato del tambo; se propone registrarlo en la
                           colección Loading del submodelo Cisterna). Si es
                           None se asume 0 y la exposición queda subestimada.
      farm_storage_temp  : temperatura de almacenamiento en el tambo (°C)
      temp_history       : lecturas de temperatura de la cisterna desde la
                           carga (una cada minutes_per_reading minutos). Si se
                           informa, la integral térmica se calcula como suma de
                           lecturas (aprox. de ∫T(t)dt); si no, se usa
                           temp_cistern × hours_in_transport.

    Diferencia entre tiempos: el Modelo A se formuló con el tiempo desde el
    ORDEÑE. El AAS registra el tiempo desde la CARGA. Por eso:
        horas desde el ordeñe = hours_on_farm + hours_in_transport

    Retorna:
      dict con: quality_class, probabilities, bacterial_estimate,
                quality_category, alert, recommendation, warnings
    """
    warn = []

    # --- Modelo B: clasificación pH + temperatura ---
    obs_class = np.array([[ph, temp_cistern]])
    quality   = le.inverse_transform(rf_B2.predict(obs_class))[0]
    probs     = rf_B2.predict_proba(obs_class)[0]
    idx_c     = {c: i for i, c in enumerate(le.classes_)}
    if outside_range_B(temp_cistern):
        warn.append(f"T={temp_cistern}°C fuera del rango del Dataset B "
                    f"({T_RANGE_B[0]:.0f}–{T_RANGE_B[1]:.0f} °C): clasificación extrapolada")

    # --- Modelo A: estimación bacteriana ---
    if hours_on_farm is None:
        hours_on_farm = 0.0
        warn.append("hours_on_farm no informado: se asume 0 h (exposición subestimada)")
    hours_since_milking = hours_on_farm + hours_in_transport

    if temp_history is not None and len(temp_history) > 0:
        ti_transport = thermal_integral(temps_c=temp_history,
                                        dt_hours=minutes_per_reading / 60.0)
    else:
        ti_transport = thermal_integral(temp_c=temp_cistern, hours=hours_in_transport)
    ti_total = thermal_integral(temp_c=farm_storage_temp, hours=hours_on_farm) + ti_transport

    obs_reg = features_row_A(temp_cistern, temp_ambient,
                             hours_since_milking, ti_total)
    log_cfu = model_A.predict(obs_reg)[0]
    cfu     = int(np.expm1(log_cfu))
    if DATA_SOURCE["A"] == "sintético":
        warn.append("estimación bacteriana con Modelo A entrenado sobre datos sintéticos")

    # Categoría según los umbrales únicos QUALITY_THRESHOLDS
    cat = quality_category(cfu)

    # Alerta y recomendación.
    # La alerta combina la probabilidad de clase 'low' del Modelo B con
    # umbrales fijos de pH y temperatura. Se registra qué criterio la activó:
    # a temperaturas de transporte el clasificador extrapola y P(low) suele
    # ser 0, de modo que las alertas provienen de los umbrales.
    p_low = probs[idx_c.get("low", 0)]
    def _sources(p_thr, t_thr, ph_thr):
        s = []
        if p_low > p_thr:        s.append(f"modelo B: P(low)>{p_thr}")
        if temp_cistern > t_thr: s.append(f"umbral: T>{t_thr}°C")
        if ph < ph_thr:          s.append(f"umbral: pH<{ph_thr}")
        return s
    src = _sources(0.7, 10.0, 6.3)
    if src:
        alert = "CRÍTICA"
        rec   = "Priorizar descarga inmediata. Notificar al chofer."
    else:
        src = _sources(0.4, 8.0, 6.5)
        if src:
            alert = "ADVERTENCIA"
            rec   = "Monitorear. Considerar re-priorización en cola."
        else:
            alert = "Normal"
            rec   = "Continuar ruta. Sin acción requerida."

    return {
        "cistern_id":        cistern_id,
        "timestamp":         pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
        "ph":                ph,
        "temp_cistern":      temp_cistern,
        "temp_ambient":      temp_ambient,
        "hours_transport":   hours_in_transport,
        "hours_on_farm":     hours_on_farm,
        "hours_since_milking": hours_since_milking,
        "thermal_integral_degh": round(ti_total, 1),
        "liters":            liters,
        "quality_class":     quality,
        "p_low":             round(float(probs[idx_c.get("low",   0)]), 3),
        "p_medium":          round(float(probs[idx_c.get("medium",1)]), 3),
        "p_high":            round(float(probs[idx_c.get("high",  2)]), 3),
        "bacterial_cfu_est": cfu,
        "quality_category":      cat,
        "alert":             alert,
        "recommendation":    rec,
        "alert_source":      "; ".join(src) if src else "—",
        "warnings":          warn,
    }


# --- Simulación de un ciclo de consulta del AAS (cada 15 minutos) --------
print("=" * 65)
print("  SIMULACIÓN: CICLO DE CONSULTA AAS (cada 15 minutos)")
print("=" * 65)

# Datos representativos de los 3 escenarios del paper.
# Columnas: cisterna, pH, T cisterna, T ambiente, h transporte, litros,
#           h en el tambo (hours_on_farm).
# Para reproducir los valores del paper se asume carga inmediata tras el
# ordeñe (hours_on_farm = 0). En operación real este dato debe venir del
# tambo; con valores > 0 la exposición y la estimación bacteriana aumentan.
aas_readings = [
    ("Cisterna01", 6.72, 6.8,  28.0, 1.5, 1850, 0.0),   # Escenario 2 — llegada temprana A
    ("Cisterna02", 6.58, 7.5,  30.0, 2.0, 2100, 0.0),   # Normal
    ("Cisterna03", 6.45, 9.8,  32.0, 3.0, 1850, 0.0),   # Escenario 1 — riesgo acidificación
    ("Cisterna04", 6.75, 6.5,  29.0, 1.0, 1600, 0.0),   # Escenario 2 — calidad alta
    ("Cisterna05", 6.28, 12.1, 34.0, 4.5,  900, 0.0),   # Escenario 2 — riesgo D
]

print(f"\n  {'Cisterna':<12} {'pH':>5} {'T°C':>5} {'Cat.':>5} {'Calidad':>8}"
      f"  {'P(low)':>7} {'UFC/ml':>9}  {'Alerta'}")
print(f"  {'-'*75}")

for args in aas_readings:
    r = predict_milk_quality_from_aas(*args)
    print(f"  {r['cistern_id']:<12} {r['ph']:>5.2f} {r['temp_cistern']:>5.1f}"
          f" {r['quality_category']:>5} {r['quality_class']:>8}"
          f"  {r['p_low']:>7.3f} {r['bacterial_cfu_est']:>9,}"
          f"  [{r['alert']}]")

print()
print("  Recomendaciones detalladas:")
for args in aas_readings:
    r = predict_milk_quality_from_aas(*args)
    if r["alert"] != "Normal":
        print(f"  >> {r['cistern_id']}: {r['recommendation']}  [origen: {r['alert_source']}]")

all_warn = sorted({w for args in aas_readings
                   for w in predict_milk_quality_from_aas(*args)["warnings"]
                   if not w.startswith("T=")})
if any(outside_range_B(a[2]) for a in aas_readings):
    all_warn.insert(0, "temperaturas de cisterna fuera del rango del Dataset B: "
                       "clasificaciones extrapoladas")
if all_warn:
    print("\n  Advertencias de la simulación:")
    for w in all_warn:
        print(f"   - {w}")

# Ejemplo de uso con serie de temperaturas y tiempo en el tambo:
# r = predict_milk_quality_from_aas("Cisterna03", 6.45, 9.8, 32.0, 3.0, 1850,
#         hours_on_farm=2.0, farm_storage_temp=4.0,
#         temp_history=lecturas_de_1_minuto, minutes_per_reading=1)



# %% [SECCIÓN 7B] FIGURA 8 — CICLO DE CONSULTA AAS SIMULADO
# =============================================================================
# Genera la Figura 8 del paper a partir de la función de integración, para que
# sea reproducible. Las probabilidades se toman por nombre de clase (la v1.0
# de la figura, generada fuera de este script, tenía las clases alta y media
# intercambiadas). El orden de descarga se define por severidad de la alerta
# y, a igual severidad, por pH ascendente (menor pH, mayor prioridad).
# =============================================================================
FARMS = {"Cisterna01": "Farm A", "Cisterna02": "Farm B", "Cisterna03": "Farm B",
         "Cisterna04": "Farm C", "Cisterna05": "Farm D"}
ALERT_EN    = {"CRÍTICA": "Critical", "ADVERTENCIA": "Warning", "Normal": "Normal"}
ALERT_RANK  = {"CRÍTICA": 0, "ADVERTENCIA": 1, "Normal": 2}
ALERT_COLOR = {"CRÍTICA": "#FADBD8", "ADVERTENCIA": "#FDEBD0", "Normal": "#E2EFDA"}

def _source_en(src):
    return (src.replace("modelo B: ", "Model B: ").replace("umbral: ", "rule: ")
               .replace("—", "none"))

cyc = [predict_milk_quality_from_aas(*a) for a in aas_readings]
for r, a in zip(cyc, aas_readings):
    r["farm"] = FARMS.get(a[0], "")
    r["cid_en"] = a[0].replace("Cisterna", "Cistern ")

fig8 = plt.figure(figsize=(13, 11))
fig8.suptitle("Simulated AAS query cycle (every 15 min)\nper-cistern prediction and "
              "MES discharge recommendation", fontsize=14, fontweight="bold", y=0.97)
g8 = gridspec.GridSpec(2, 3, figure=fig8, height_ratios=[0.85, 1], hspace=0.32, wspace=0.38)

# ── Panel superior: tablero por cisterna ────────────────────────────────
axT = fig8.add_subplot(g8[0, :]); axT.axis("off")
hdr = ["Cistern", "pH", "T (°C)", "Hours", "Predicted\nclass", "P(low)",
       "P(med.)", "P(high)", "CFU/ml\n(est.)", "Alert", "Alert triggered by"]
rows = [[r["cid_en"].replace("Cistern ", "C"), f"{r['ph']:.2f}", f"{r['temp_cistern']:.1f}",
         f"{r['hours_transport']:.1f}", r["quality_class"], f"{r['p_low']:.2f}",
         f"{r['p_medium']:.2f}", f"{r['p_high']:.2f}", f"{r['bacterial_cfu_est']:,}",
         ALERT_EN[r["alert"]],
         _source_en(r["alert_source"]).replace("rule: ", "").replace("; ", ", ")] for r in cyc]
t8 = axT.table(cellText=rows, colLabels=hdr, cellLoc="center", loc="center",
               bbox=[0, 0.14, 1, 0.86],
               colWidths=[.06,.055,.06,.06,.09,.065,.07,.065,.08,.075,.17])
t8.auto_set_font_size(False); t8.set_fontsize(10.5)
for (i, j), cell in t8.get_celld().items():
    if i == 0:
        cell.set_facecolor("#1F4E79"); cell.set_text_props(color="white", fontweight="bold")
    else:
        cell.set_facecolor(ALERT_COLOR[cyc[i-1]["alert"]])
note = ("Classifier inputs (6.5–12.1°C) lie outside the Dataset B training range "
        f"({T_RANGE_B[0]:.0f}–{T_RANGE_B[1]:.0f}°C): class probabilities are extrapolations.\n"
        "Alerts are triggered by the pH and temperature rules of the integration function.")
if DATA_SOURCE["A"] == "sintético":
    note += " CFU/ml estimates: Model A, synthetic data."
axT.text(0.5, 0.0, note, ha="center", va="bottom", fontsize=10, style="italic",
         transform=axT.transAxes)

# ── Inferior izquierda: proyección de 4 h por cisterna (Modelo A) ───────
axP = fig8.add_subplot(g8[1, 0])
for r, a in zip(cyc, aas_readings):
    proj = []
    for h in range(5):
        hs = r["hours_since_milking"] + h
        x = features_row_A(r["temp_cistern"], r["temp_ambient"], hs,
                           thermal_integral(temp_c=r["temp_cistern"], hours=hs))
        proj.append(np.expm1(model_A.predict(x)[0]))
    axP.plot(range(5), proj, marker="o", lw=2, label=r['cid_en'].replace("Cistern ", "C"))
axP.set_xlabel("Additional waiting hours", fontsize=10)
axP.set_ylabel("Estimated CFU/ml", fontsize=10)
axP.set_title("Bacterial load projection (Model A)\n"
              f"all values in category A", fontsize=10)
axP.legend(fontsize=8.5)

# ── Inferior centro: probabilidades por clase (Modelo B) ────────────────
axB = fig8.add_subplot(g8[1, 1])
xs = np.arange(len(cyc)); bottom = np.zeros(len(cyc))
for cls, col in [("low", COLORS["low"]), ("medium", COLORS["medium"]), ("high", COLORS["high"])]:
    vals = np.array([r[f"p_{cls}"] for r in cyc])
    axB.bar(xs, vals, bottom=bottom, color=col, label=f"P({cls})", edgecolor="white")
    for xi, (v, b) in enumerate(zip(vals, bottom)):
        if v >= 0.08:
            axB.text(xi, b + v / 2, f"{v:.2f}", ha="center", va="center", fontsize=9, color="white")
    bottom += vals
axB.set_xticks(xs); axB.set_xticklabels([r["cid_en"].replace("Cistern ", "C") for r in cyc], fontsize=10)
axB.set_ylim(0, 1.05); axB.set_ylabel("Probability", fontsize=10)
axB.set_title("Class probabilities (Model B)\nextrapolated", fontsize=10)
axB.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False)

# ── Inferior derecha: orden de descarga recomendado ─────────────────────
axO = fig8.add_subplot(g8[1, 2]); axO.axis("off")
order = sorted(cyc, key=lambda r: (ALERT_RANK[r["alert"]], r["ph"]))
axO.set_title("MES discharge order\n(alert severity, then lowest pH)", fontsize=10)
for k, r in enumerate(order):
    y0 = 0.82 - k * 0.19
    axO.add_patch(plt.Rectangle((0.02, y0), 0.96, 0.16, transform=axO.transAxes,
                                facecolor=ALERT_COLOR[r["alert"]], edgecolor="#555555"))
    axO.text(0.06, y0 + 0.095, f"#{k+1}  {r['cid_en']}", transform=axO.transAxes,
             fontsize=10.5, fontweight="bold")
    axO.text(0.06, y0 + 0.03, f"pH {r['ph']:.2f} · {r['temp_cistern']:.1f}°C · "
             f"{r['hours_transport']:.1f} h", transform=axO.transAxes, fontsize=9.5)
    axO.text(0.95, y0 + 0.095, ALERT_EN[r["alert"]], transform=axO.transAxes,
             fontsize=9.5, ha="right", fontweight="bold")

FIG8_PATH = os.path.join(BASE_DIR, "figure8_query_cycle.png")
fig8.savefig(FIG8_PATH, dpi=200, bbox_inches="tight", facecolor="white")
plt.show()
print(f"  Figura guardada: {os.path.basename(FIG8_PATH)}")
print("  Orden de descarga: " + " > ".join(r["cid_en"] for r in order))


# %% [SECCIÓN 8] RESUMEN FINAL
# =============================================================================
print()
print("=" * 65)
print("  RESUMEN FINAL")
print("=" * 65)
print(f"""
  Dataset A (Mendeley — Bulk Milk Tank)   ·  datos: {DATA_SOURCE['A'].upper()}
    Registros:         {len(df_A)}
    Modelo:            Regresión lineal múltiple ({', '.join(features_A)})
    R² (partición):    {r2:.4f}
    RMSE:              {rmse:.4f} log(1+UFC/ml)
    CV 5-fold R²:      {cv_A.mean():.4f} ± {cv_A.std():.4f}

  Dataset B (Kaggle — Milk Quality)       ·  datos: {DATA_SOURCE['B'].upper()}
    Registros:         {len(df_B)}
    Rango temperatura: {T_RANGE_B[0]:.0f}–{T_RANGE_B[1]:.0f} °C
    Algoritmo:         Random Forest (100 estimadores)
    Features (AAS):    pH + Temperatura únicamente
    Accuracy test:     {acc_B2:.4f}
    CV 5-fold:         {cv_B2.mean():.4f} ± {cv_B2.std():.4f}
    Precisión 'low':   {prec_low_B2:.2f}   ·   Recall 'low': {rec_low_B2:.2f}
    Accuracy all vars: {acc_all:.4f}

  Lectura de los resultados:
    Dentro del Dataset B, pH y temperatura — las variables que el AAS del
    camión cisterna expondría en tiempo real — permiten separar las clases
    de calidad con {acc_B2*100:.1f}% de accuracy. Como el Dataset B no cubre el
    rango de temperatura del transporte (4–12 °C), estas métricas son
    evidencia exploratoria y no estiman el desempeño en operación.
    Los resultados del Modelo A con datos sintéticos solo ilustran el
    flujo de datos AAS → modelo → MES.
""")
print("=" * 65)
print("  Script completado exitosamente.")
print("  Figuras guardadas: figure7_feasibility_panel.png, figure8_query_cycle.png")
print("=" * 65)
