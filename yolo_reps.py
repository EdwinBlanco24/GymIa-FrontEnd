from ultralytics import YOLO
import cv2
import numpy as np

def recomendar_nutricion(goal, texto):
    if goal == "muscle_gain":
        return "Recomendación: aumentar proteína y calorías"
    elif goal == "fat_loss":
        return "Recomendación: déficit calórico"

def calcular_angulo(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    ba = a - b
    bc = c - b

    cos_angle = np.dot(ba, bc) / (
        np.linalg.norm(ba) * np.linalg.norm(bc)
    )

    angle = np.degrees(np.arccos(cos_angle))
    return angle

model = YOLO("yolov8n-pose.pt")

cap = cv2.VideoCapture(0)

contador = 0
estado = "arriba"
ejercicio_actual = "desconocido"
ejercicio_anterior = "ninguno"

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)

    # 🔥 dibujar primero
    annotated_frame = results[0].plot()

    if results[0].keypoints is not None:
        keypoints = results[0].keypoints.xy[0]

        # BRAZO
        shoulder = keypoints[5]
        elbow = keypoints[7]
        wrist = keypoints[9]
        angulo_brazo = calcular_angulo(shoulder, elbow, wrist)

        # PIERNA
        hip = keypoints[11]
        knee = keypoints[13]
        ankle = keypoints[15]
        angulo_pierna = calcular_angulo(hip, knee, ankle)

        # DETECCIÓN AUTOMÁTICA
        if angulo_pierna < 100:
            ejercicio_actual = "sentadilla"
        elif angulo_brazo < 100:
            ejercicio_actual = "flexion"
        else:
            ejercicio_actual = "reposo"

        print("Ejercicio:", ejercicio_actual)

        # CONTADOR INTELIGENTE
        if ejercicio_actual == "flexion":
            if angulo_brazo < 70 and estado == "arriba":
                estado = "abajo"

            if angulo_brazo > 150 and estado == "abajo":
                estado = "arriba"
                contador += 1

        elif ejercicio_actual == "sentadilla":
            if angulo_pierna < 90 and estado == "arriba":
                estado = "abajo"

            if angulo_pierna > 160 and estado == "abajo":
                estado = "arriba"
                contador += 1

        # TEXTO EN PANTALLA
        cv2.putText(
            annotated_frame,
            f"{ejercicio_actual}: {contador}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )
    
    if ejercicio_actual != ejercicio_anterior:
        contador = 0
        estado = "arriba"

    ejercicio_anterior = ejercicio_actual

    cv2.imshow("YOLO Pose", annotated_frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()