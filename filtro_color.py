import cv2
import numpy as np

import config_robot

# Color que tiene que verse para creerle a la CNN cada señal (HSV de OpenCV, H 0-179)
ROJO = [((0, 90, 60), (10, 255, 255)), ((165, 90, 60), (179, 255, 255))]
VERDE = [((40, 70, 30), (100, 255, 255))]
AMARILLO = [((18, 70, 90), (35, 255, 255))]
COLORES = {"PARE": ROJO, "VELOCIDAD_60": ROJO, "SIGA": VERDE, "ZONA_ESCOLAR": AMARILLO}


def color_visible(frame):
    """
    Con la pista vacía la CNN igual responde alguna señal. Este filtro no
    decide qué señal es (eso lo hace la CNN): solo dice si en la pista hay
    una mancha del color que esa señal debería tener.

    Recibe el frame derecho (robot abajo) y mira solo la parte de arriba:
    las pilas del robot son verdes y naranjas. Devuelve {señal: bool}.
    """
    alto = int(240 * frame.shape[0] / frame.shape[1])
    mini = cv2.resize(frame, (240, alto))[:int(alto * config_robot.COLOR_ZONA_PISTA)]
    hsv = cv2.cvtColor(cv2.GaussianBlur(mini, (3, 3), 0), cv2.COLOR_BGR2HSV)

    visible = {}
    for senal, rangos in COLORES.items():
        mascara = np.zeros(hsv.shape[:2], np.uint8)
        for bajo, arriba in rangos:
            mascara |= cv2.inRange(hsv, bajo, arriba)
        mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        _, _, datos, _ = cv2.connectedComponentsWithStats(mascara)
        # Una señal es más o menos tan ancha como alta (una franja o un cable no)
        areas = [d[cv2.CC_STAT_AREA] for d in datos[1:]
                 if 0.4 < d[cv2.CC_STAT_WIDTH] / d[cv2.CC_STAT_HEIGHT] < 2.5]
        visible[senal] = max(areas, default=0) / mascara.size >= config_robot.COLOR_AREA_MIN
    return visible
