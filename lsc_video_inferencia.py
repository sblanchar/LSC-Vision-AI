"""Integración de inferencia LSC. No entrena ni modifica checkpoints.
Funciones geométricas y preparación RADIO tomadas de los cuadernos 02 y 03.
"""
from pathlib import Path
import json
import time
import warnings
import cv2
import numpy as np
import torch
import mediapipe as mp

T = 32
DIM_VISUAL = 2304
ALTO_VISUAL = 288
ANCHO_VISUAL = 512
BATCH_VISUAL = 8
MODELO_VISUAL = "c-radio_v3-b"
N_MANO = 21
N_POSE = 25
N_ROSTRO = 478
N_KEYPOINTS = 2 * N_MANO + N_POSE + N_ROSTRO
DIM_COORDENADAS = N_KEYPOINTS * 3
DIM_GEOMETRICA = N_KEYPOINTS * 4
MANO_IZQUIERDA = slice(0, 21)
MANO_DERECHA = slice(21, 42)
POSE = slice(42, 67)
ROSTRO = slice(67, 545)
HOMBRO_IZQUIERDO = 42 + 11
HOMBRO_DERECHO = 42 + 12

detector = None
radio_model = None
radio_device = None


def inicializar_extractores(root):
    global detector, radio_model, radio_device
    root = Path(root)
    ruta_modelo = root / "modelos_preentrenados/holistic_landmarker.task"
    cache = root / "modelos_preentrenados/torch_hub"
    if not ruta_modelo.is_file():
        raise FileNotFoundError(ruta_modelo)
    for archivo in ("config_geometrica.json", "config_visual.json"):
        ruta = root / "dataset_procesado" / archivo
        if ruta.exists():
            config = json.loads(ruta.read_text(encoding="utf-8"))
            for clave, actual in (("mediapipe_version", mp.__version__),
                                  ("opencv_version", cv2.__version__),
                                  ("torch_version", str(torch.__version__))):
                if clave in config and config[clave] != actual:
                    warnings.warn(f"{clave}: entrenamiento={config[clave]}, actual={actual}. Verificar paridad.")
    if detector is None:
        opciones = mp.tasks.vision.HolisticLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(ruta_modelo)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            min_face_detection_confidence=0.5,
            min_pose_detection_confidence=0.5,
        )
        detector = mp.tasks.vision.HolisticLandmarker.create_from_options(opciones)
    if radio_model is None:
        radio_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.hub.set_dir(str(cache))
        repositorio = cache / "NVlabs_RADIO_main"
        origen = str(repositorio) if (repositorio / "hubconf.py").is_file() else "NVlabs/RADIO"
        argumentos = {"source": "local"} if origen == str(repositorio) else {"trust_repo": True, "skip_validation": True}
        radio_model = torch.hub.load(origen, "radio_model", version=MODELO_VISUAL,
                                     progress=True, **argumentos)
        radio_model = radio_model.to(radio_device).eval().requires_grad_(False)
        if radio_device.type == "cpu":
            radio_model.float()
        assert ALTO_VISUAL % radio_model.min_resolution_step == 0
        assert ANCHO_VISUAL % radio_model.min_resolution_step == 0
    print("MediaPipe:", mp.__version__, "| OpenCV:", cv2.__version__)
    print("RADIO:", MODELO_VISUAL, "| Dispositivo:", radio_device)
    print("Extractores listos. No se han actualizado pesos.")

def seleccionar_indices(n_frames, t=32):

    if n_frames <= 0:
        raise ValueError("El video no contiene cuadros")

    indices = np.rint(
        np.linspace(0, n_frames - 1, t)
    ).astype(np.int32)

    return indices

def leer_video_doble(ruta):
    """Cuenta cuadros decodificados y vuelve a leer solo los 32 seleccionados.
    La rama visual recibe RGB original, nunca la imagen reducida de MediaPipe.
    """
    cap = cv2.VideoCapture(str(ruta))
    try:
        if not cap.isOpened():
            raise ValueError(f"No se pudo abrir: {ruta}")
        n = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            n += 1
    finally:
        cap.release()
    if n < T:
        raise ValueError(f"El video tiene {n} cuadros; se requieren al menos {T}.")
    indices = seleccionar_indices(n, T)
    objetivos = set(indices.tolist())
    frames_geo, frames_visual = [], []
    cap = cv2.VideoCapture(str(ruta))
    try:
        if not cap.isOpened():
            raise ValueError(f"No se pudo reabrir: {ruta}")
        for i in range(int(indices[-1]) + 1):
            ok, frame = cap.read()
            if not ok:
                break
            if i in objetivos:
                # Igual que cuaderno 02: BGR -> resize -> RGB.
                geo = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
                frames_geo.append(cv2.cvtColor(geo, cv2.COLOR_BGR2RGB))
                # Igual que cuaderno 03: RGB original antes de resize visual.
                frames_visual.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if len(frames_geo) != T or len(frames_visual) != T:
        raise ValueError("No se pudieron recuperar los 32 cuadros sincronizados.")
    return np.stack(frames_geo), frames_visual, indices

def convertir_landmarks(
    landmarks,
    cantidad,
    usar_visibilidad=False
):

    coordenadas = np.zeros(
        (cantidad, 3),
        dtype=np.float32
    )

    mascara = np.zeros(
        cantidad,
        dtype=bool
    )

    for i, punto in enumerate(landmarks[:cantidad]):

        xyz = np.array(
            [punto.x, punto.y, punto.z],
            dtype=np.float32
        )

        if not np.isfinite(xyz).all():
            continue

        # Verificar que el punto este dentro de la imagen
        if not (
            0 <= punto.x <= 1 and
            0 <= punto.y <= 1
        ):
            continue

        if usar_visibilidad:

            visibilidad = getattr(
                punto, "visibility", None
            )

            if (
                visibilidad is not None
                and visibilidad < 0.5
            ):
                continue

        coordenadas[i] = xyz
        mascara[i] = True

    return coordenadas, mascara

def extraer_keypoints_frame(frame):

    mp_imagen = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=np.ascontiguousarray(frame)
    )

    resultado = detector.detect(mp_imagen)

    izquierda, mask_i = convertir_landmarks(
        resultado.left_hand_landmarks,
        N_MANO
    )

    derecha, mask_d = convertir_landmarks(
        resultado.right_hand_landmarks,
        N_MANO
    )

    pose, mask_p = convertir_landmarks(
        resultado.pose_landmarks,
        N_POSE,
        usar_visibilidad=True
    )

    rostro, mask_r = convertir_landmarks(
        resultado.face_landmarks,
        N_ROSTRO
    )

    coordenadas = np.concatenate(
        [izquierda, derecha, pose, rostro],
        axis=0
    )

    mascara = np.concatenate(
        [mask_i, mask_d, mask_p, mask_r],
        axis=0
    )

    return coordenadas, mascara

def normalizar_secuencia(
    coordenadas,
    mascaras,
    ancho=960,
    alto=540
):

    coords = coordenadas.astype(
        np.float32
    ).copy()

    mascaras = mascaras.astype(bool)

    # Corregir diferencia de escala entre X e Y
    aspecto = ancho / alto

    coords[:, :, 0] *= aspecto
    coords[:, :, 2] *= aspecto

    hombro_i = coords[:, HOMBRO_IZQUIERDO, :2]
    hombro_d = coords[:, HOMBRO_DERECHO, :2]

    hombros_validos = (
        mascaras[:, HOMBRO_IZQUIERDO]
        & mascaras[:, HOMBRO_DERECHO]
    )

    distancias = np.linalg.norm(
        hombro_i - hombro_d,
        axis=1
    )

    validos = hombros_validos & (distancias > 1e-6)

    if not validos.any():
        raise ValueError(
            "No se encontraron hombros validos en el video"
        )

    centros = (hombro_i + hombro_d) / 2

    escala = np.median(
        distancias[validos]
    )

    # Interpolar el centro cuando falten hombros
    tiempos = np.arange(len(coords))

    for eje in range(2):

        centros[:, eje] = np.interp(
            tiempos,
            tiempos[validos],
            centros[validos, eje]
        )

    # Centrar y normalizar X e Y
    coords[:, :, :2] -= centros[:, None, :]

    coords[:, :, :2] /= escala

    # Mantener Z relativa de cada region
    coords[:, :, 2] /= escala

    # Sustituir puntos invalidos por cero
    coords[~mascaras] = 0.0

    return coords, float(escala)

def preparar_frames_radio(frames):

    imagenes = [
        cv2.resize(
            frame,
            (ANCHO_VISUAL, ALTO_VISUAL),
            interpolation=cv2.INTER_AREA
        )
        for frame in frames
    ]

    imagenes = np.stack(imagenes)

    # NHWC -> NCHW
    tensor = torch.from_numpy(
        imagenes
    ).permute(0, 3, 1, 2)

    # Convertir a float y rango [0, 1]
    tensor = tensor.float() / 255.0

    return tensor.contiguous()

def extraer_video(ruta):
    if detector is None or radio_model is None:
        raise RuntimeError("Ejecuta inicializar_extractores(ROOT) primero.")
    inicio = time.perf_counter()
    frames_geo, frames_visual, indices = leer_video_doble(ruta)
    lectura_s = time.perf_counter() - inicio
    inicio = time.perf_counter()
    pares = [extraer_keypoints_frame(frame) for frame in frames_geo]
    coordenadas = np.stack([p[0] for p in pares])
    mascaras = np.stack([p[1] for p in pares])
    normalizados, escala = normalizar_secuencia(coordenadas, mascaras,
                                              ancho=frames_geo.shape[2], alto=frames_geo.shape[1])
    geo = np.concatenate([normalizados.reshape(T, -1), mascaras.astype(np.float32)], axis=1).astype(np.float32)
    geo_s = time.perf_counter() - inicio
    inicio = time.perf_counter()
    tensor = preparar_frames_radio(frames_visual)
    embeddings = []
    with torch.inference_mode():
        for i in range(0, T, BATCH_VISUAL):
            resumen, _ = radio_model(tensor[i:i+BATCH_VISUAL].to(radio_device))
            embeddings.append(resumen.float().cpu().numpy())
    if radio_device.type == "cuda":
        torch.cuda.synchronize(radio_device)
    visual = np.concatenate(embeddings, axis=0).astype(np.float32)
    visual_s = time.perf_counter() - inicio
    assert geo.shape == (T, DIM_GEOMETRICA) and np.isfinite(geo).all()
    assert visual.shape == (T, DIM_VISUAL) and np.isfinite(visual).all()
    return {"geo": geo, "visual": visual, "indices": indices,
            "mascaras": mascaras, "escala": escala,
            "frames_preview": frames_geo[::4],
            "lectura_s": lectura_s, "geo_s": geo_s, "visual_s": visual_s}


def comprobar_paridad(ruta_video, ruta_geo, ruta_visual, reconocer):
    """Compara una extracción nueva con NPZ existentes. No ajusta parámetros."""
    datos = extraer_video(ruta_video)
    with np.load(ruta_geo, allow_pickle=False) as g, np.load(ruta_visual, allow_pickle=False) as v:
        assert np.array_equal(datos["indices"], g["indices"])
        assert np.array_equal(datos["indices"], v["indices"])
        g0, v0 = g["features"].copy(), v["features"].copy()
    assert g0.shape == datos["geo"].shape and v0.shape == datos["visual"].shape
    a, b = datos["visual"], v0
    cos = np.sum(a*b, axis=1) / np.maximum(np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1), 1e-8)
    anterior = reconocer(g0, v0)
    nuevo = reconocer(datos["geo"], datos["visual"])
    return {"indices_iguales": True,
            "error_medio_geo": float(np.abs(datos["geo"]-g0).mean()),
            "mascaras_coinciden_pct": float(100*np.mean(datos["geo"][:, 1635:] == g0[:, 1635:])),
            "error_medio_visual": float(np.abs(a-b).mean()),
            "coseno_visual_medio": float(cos.mean()),
            "prediccion_npz": anterior["sena"], "prediccion_video": nuevo["sena"],
            "puntuacion_npz": anterior["puntuacion"], "puntuacion_video": nuevo["puntuacion"],
            "misma_prediccion": anterior["class_id"] == nuevo["class_id"],
            "tiempo_extraccion_s": datos["lectura_s"]+datos["geo_s"]+datos["visual_s"]}


def reconocer_archivo(ruta, reconocer):
    inicio = time.perf_counter()
    datos = extraer_video(ruta)
    resultado = reconocer(datos["geo"], datos["visual"])
    resultado["tiempo_total_s"] = time.perf_counter()-inicio
    resultado["lectura_s"] = datos["lectura_s"]
    resultado["geometria_s"] = datos["geo_s"]
    resultado["visual_s"] = datos["visual_s"]
    resultado["puntos_validos_pct"] = float(datos["mascaras"].mean()*100)
    resultado["mano_izquierda_pct"] = float(datos["mascaras"][:, MANO_IZQUIERDA].any(axis=1).mean()*100)
    resultado["mano_derecha_pct"] = float(datos["mascaras"][:, MANO_DERECHA].any(axis=1).mean()*100)
    return resultado, datos["frames_preview"]
