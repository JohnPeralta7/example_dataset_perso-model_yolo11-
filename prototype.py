#DEPENDENCIAS REQUERIDAS
from ultralytics import YOLO #modelo pre-entrenado
import cv2 #opencv

# CARGAMOS EL MODELO ENTRENADO CON NUESTRA DATASET
model = YOLO("./dataset/best.pt")

cap = cv2.VideoCapture(0) #indicando que capture video en vivo, 0 indica tiempo indefinido

while cap.isOpened():
    # leer los frames del video
    ret, frame = cap.read()
    
    if not ret:
        break
    
    # realizamos inferencia sobre el frame con yolo, osea llegamos a una conclusion con informacion nueva
    results = model(frame)
    
    # extraemos los resultados
    annotated_frame = results[0].plot()
    
    # ver resultados
    cv2.imshow("YOLO INFERENCE", annotated_frame)
    
    #este ciclo se rompe si uno presiona la tecla esc, por eso ponemos el valor de ella en ascii
    if cv2.waitKey(1) & 0xFF == 27:
        break
    

cap.release()
cv2.destroyAllWindows()

