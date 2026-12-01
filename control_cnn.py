from collections import deque

import numpy as np

import config_robot


class ControlCNN:
    """
    Convierte las predicciones de la CNN en el estado del robot, según la
    tabla de comportamientos del reto 2:

        PARE          -> se detiene y se queda detenido HASTA ver SIGA
        SIGA          -> arranca si estaba detenido; si no, sigue igual
        ZONA_ESCOLAR  -> velocidad REDUCIDA (no saca al robot de un PARE)
        VELOCIDAD_60  -> velocidad NORMAL   (no saca al robot de un PARE)
        SIN_SENAL     -> no cambia nada (si el modelo tiene esa clase)

    El estado tiene dos partes independientes: `detenido` (solo lo cambian
    PARE y SIGA) y `velocidad` (solo la cambian ZONA_ESCOLAR y
    VELOCIDAD_60). Así, si el robot está detenido y ve la zona escolar,
    sigue quieto, pero cuando le muestren SIGA arranca ya despacio.

    Una señal solo cuenta si:
      - el PROMEDIO de las últimas `ventana` predicciones la pone por
        encima del umbral de esa clase (config_robot.CONFIANZA_MINIMA).
        PARE y SIGA piden más porque equivocarse con ellas deja al robot
        quieto o lo saca de un PARE; ZONA y 60 solo cambian la velocidad.
      - se mantiene `confirmaciones` predicciones seguidas.
    """

    NORMAL = "NORMAL"
    REDUCIDA = "REDUCIDA"

    def __init__(self, confirmaciones=None, confianza_minima=None, ventana=None,
                 arranca_detenido=False):
        self.confirmaciones = confirmaciones or config_robot.CONFIRMACIONES_CNN
        confianza_minima = confianza_minima or config_robot.CONFIANZA_MINIMA
        if not isinstance(confianza_minima, dict):
            # Un solo número (--confianza=0.7) vale para todas las señales
            confianza_minima = {c: confianza_minima for c in config_robot.CONFIANZA_MINIMA}
        self.confianza_minima = confianza_minima
        self.ventana = ventana or config_robot.VENTANA_CNN
        self.detenido = arranca_detenido
        self.velocidad = self.NORMAL
        self.ultima_senal = None  # última señal confirmada (para mostrar en pantalla)
        self._historial = deque(maxlen=self.ventana)
        self._candidata = None
        self._repeticiones = 0

    @property
    def intervalo_adelante(self):
        return config_robot.VELOCIDADES[self.velocidad]["intervalo_s"]

    def actualizar(self, probs, color=None):
        """
        Recibe las probabilidades de un frame ({clase: prob}) y devuelve la
        señal que se confirmó en este frame (o None). `color` ({señal: bool},
        ver filtro_color) descarta las señales cuyo color no se ve.
        """
        clases = list(probs)
        self._historial.append([probs[c] for c in clases])
        promedio = np.mean(self._historial, axis=0)
        i = int(np.argmax(promedio))
        clase, prob = clases[i], float(promedio[i])

        sin_color = color is not None and not color.get(clase, True)
        if sin_color or prob < self.confianza_minima.get(clase, 1.0):
            self._candidata, self._repeticiones = None, 0
            return None

        if clase == self._candidata:
            self._repeticiones += 1
        else:
            self._candidata, self._repeticiones = clase, 1

        # Solo se actúa una vez por aparición: al llegar justo a las confirmaciones
        if self._repeticiones != self.confirmaciones:
            return None

        self.ultima_senal = clase
        if clase == "PARE":
            self.detenido = True
        elif clase == "SIGA":
            self.detenido = False
        elif clase == "ZONA_ESCOLAR":
            self.velocidad = self.REDUCIDA
        elif clase == "VELOCIDAD_60":
            self.velocidad = self.NORMAL
        return clase
