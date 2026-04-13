import pandas as pd
from sklearn.cluster import KMeans
import random

# -----------------------------
# FUNCIÓN: DETECTAR MÚSCULO
# -----------------------------
def asignar_musculo(ejercicio):
    ejercicio = ejercicio.lower()

    if "chest" in ejercicio or "pushup" in ejercicio or "press" in ejercicio:
        return "chest"
    elif "row" in ejercicio:
        return "back"
    elif "curl" in ejercicio:
        return "biceps"
    elif "tricep" in ejercicio or "dip" in ejercicio:
        return "triceps"
    elif "squat" in ejercicio or "lunge" in ejercicio:
        return "legs"
    elif "lateral raise" in ejercicio or "shoulder" in ejercicio:
        return "shoulders"
    else:
        return "general"

# -----------------------------
# CARGAR DATASETS
# -----------------------------
df = pd.read_csv("hit_home_workout_final.csv")
goals_df = pd.read_csv("goals_dataset.csv")

# -----------------------------
# AGREGAR COLUMNA MUSCLE
# -----------------------------
df["muscle"] = df["exercise_name"].apply(asignar_musculo)

# -----------------------------
# VER CATEGORÍAS DISPONIBLES
# -----------------------------
print("\nCategorías disponibles:")
print(df["category"].unique())

# -----------------------------
# CLUSTERING PARA NIVELES
# -----------------------------
X = df[["weight_kg", "reps_to_failure", "perceived_fatigue"]]

kmeans = KMeans(n_clusters=3, random_state=42)
df["cluster"] = kmeans.fit_predict(X)

print("\nClusters creados:")
print(df["cluster"].value_counts())

# -----------------------------
# USUARIO (INPUT)
# -----------------------------
usuario = {
    "goal": "muscle_gain"
}

print(f"Objetivo del usuario: {usuario['goal']}")

# -----------------------------
# FILTRAR POR OBJETIVO
# -----------------------------
def filtrar_por_objetivo(df, goals_df, goal):
    goal_info = goals_df[goals_df["goal"] == goal]

    if goal_info.empty:
        return df

    min_reps = goal_info["min_reps"].values[0]
    max_reps = goal_info["max_reps"].values[0]

    return df[
        (df["reps_to_failure"] >= min_reps) &
        (df["reps_to_failure"] <= max_reps)
    ]

# -----------------------------
# RESUMEN POR CLUSTER
# -----------------------------
print("\nResumen por cluster:")
print(df.groupby("cluster")[["weight_kg", "reps_to_failure", "perceived_fatigue"]].mean())

# -----------------------------
# MAPEAR NIVELES
# -----------------------------
def mapear_nivel(cluster):
    if cluster == 0:
        return "beginner"
    elif cluster == 1:
        return "intermediate"
    else:
        return "advanced"

df["level"] = df["cluster"].apply(mapear_nivel)

# -----------------------------
# PREDICCIÓN NUEVO USUARIO
# -----------------------------
nuevo_usuario = pd.DataFrame([{
    "weight_kg": 12,
    "reps_to_failure": 10,
    "perceived_fatigue": 3
}])

pred_cluster = kmeans.predict(nuevo_usuario)[0]
nivel = mapear_nivel(pred_cluster)

print(f"\nNivel predicho: {nivel}")

# -----------------------------
# APLICAR FILTRO DE OBJETIVO
# -----------------------------
df_filtrado = filtrar_por_objetivo(df, goals_df, usuario["goal"])

# 🔥 VALIDACIÓN IMPORTANTE
if df_filtrado.empty:
    print("⚠️ No hay ejercicios para este objetivo, usando dataset completo")
    df_filtrado = df

# -----------------------------
# GENERAR RUTINA
# -----------------------------
def generar_rutina(df, nivel):
    rutina = {}

    subset = df[df["level"] == nivel]

    if subset.empty:
        print("⚠️ No hay datos para este nivel, usando dataset completo")
        subset = df

    plan = {
        "Día 1 - Pecho + Tríceps": ["chest", "triceps"],
        "Día 2 - Espalda + Bíceps": ["back", "biceps"],
        "Día 3 - Pierna + Hombro": ["legs", "shoulders"]
    }

    usados = set()  # 🔥 evitar repetidos

    for dia, grupos in plan.items():
        ejercicios_dia = []

        for grupo in grupos:
            # 1. Intentar con nivel específico
            subset_grupo = subset[subset["muscle"] == grupo]
            opciones = list(set(subset_grupo["exercise_name"]) - usados)

            # 2. Fallback  sin nivel
            if not opciones:
                subset_grupo = df[df["muscle"] == grupo]
                opciones = list(set(subset_grupo["exercise_name"]) - usados)

            # 3. Fallback ignorando usados
            if not opciones:
                subset_grupo = df[df["muscle"] == grupo]
                opciones = subset_grupo["exercise_name"].unique().tolist()

            # 4. Último recurso (cualquier ejercicio)
            if not opciones:
                opciones = df["exercise_name"].unique().tolist()

            ejercicio = random.choice(opciones)
            ejercicios_dia.append(ejercicio)
            usados.add(ejercicio)

        # fallback si no encontró ejercicios
        if len(ejercicios_dia) == 0:
            ejercicio = random.choice(subset["exercise_name"].unique().tolist())
            ejercicios_dia.append(ejercicio)

        rutina[dia] = ejercicios_dia

    return rutina

# -----------------------------
# MOSTRAR RUTINA
# -----------------------------
rutina = generar_rutina(df_filtrado, nivel)

if not rutina:
    print("❌ No se pudo generar rutina")

print("\n🏋️ Rutina generada:\n")

for dia, ejercicios in rutina.items():
    print(dia)
    for e in ejercicios:
        print(" -", e)
    print()