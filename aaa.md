# Codificar variables categóricas
le_goal = LabelEncoder()
le_level = LabelEncoder()

df["goal"] = le_goal.fit_transform(df["goal"])
df["experience_level"] = le_level.fit_transform(df["experience_level"])

# Features y target
X = df[["age", "weight", "height", "goal"]]
y = df["experience_level"]

# Modelo
model = DecisionTreeClassifier()
model.fit(X, y)

# ----------- PRUEBA USUARIO NUEVO -----------
nuevo_usuario = pd.DataFrame([{
    "age": 24,
    "weight": 78,
    "height": 174,
    "goal": le_goal.transform(["muscle_gain"])[0]
}])

pred = model.predict(nuevo_usuario)
nivel = le_level.inverse_transform(pred)[0]

print(f"Nivel predicho: {nivel}")

# Base de ejercicios
ejercicios = {
    "muscle_gain": {
        "beginner": ["Push-ups", "Squats", "Plank"],
        "intermediate": ["Bench Press", "Deadlift", "Pull-ups"],
        "advanced": ["Barbell Squat", "Weighted Pull-ups", "Clean and Jerk"]
    },
    "fat_loss": {
        "beginner": ["Jumping Jacks", "Walking", "Bodyweight Squats"],
        "intermediate": ["Running", "Burpees", "Cycling"],
        "advanced": ["HIIT", "Sprints", "Battle Ropes"]
    }
}

# Obtener recomendaciones
goal_original = "muscle_gain"
recomendacion = ejercicios[goal_original][nivel]

print("Ejercicios recomendados:")
for e in recomendacion:
    print("-", e)