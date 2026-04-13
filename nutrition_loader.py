def cargar_nutricion():
    with open("nutrition_docs/dieta.txt", "r", encoding="utf-8") as f:
        contenido = f.read()
    return contenido

data = cargar_nutricion()
print(data)