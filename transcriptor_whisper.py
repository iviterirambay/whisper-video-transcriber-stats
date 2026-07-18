"""
╔══════════════════════════════════════════════════════════╗
║          TRANSCRIPTOR DE VIDEOS CON WHISPER              ║
║        RTX 4070 Laptop · Python 3.12 · CUDA              ║
║        v2 — Anti-bucles + Terminología estadística       ║
╚══════════════════════════════════════════════════════════╝

MEJORAS v2:
  ✅ Detección y eliminación de bucles repetitivos (hallucinations)
  ✅ Prompt con terminología estadística para guiar al modelo
  ✅ no_speech_threshold ajustado para evitar transcribir silencio
  ✅ logprob_threshold para descartar segmentos de baja confianza
  ✅ condition_on_previous_text=False para evitar que el modelo
     se "enganche" con texto anterior y entre en bucle
  ✅ temperature fallback: si 0.0 produce bucles, escala a 0.2, 0.4...
  ✅ Post-procesado: elimina frases repetidas consecutivas
  ✅ Resumen de calidad por archivo (segmentos descartados, bucles)

INSTALACIÓN (ejecutar una sola vez en PowerShell como Admin):
    py -3.12 -m pip install openai-whisper
    py -3.12 -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

    # ffmpeg (necesario para leer audio de videos):
    # Descarga desde https://www.gyan.dev/ffmpeg/builds/
    # Extrae y agrega la carpeta bin/ al PATH de Windows

MODO DE USO:
    py -3.12 transcribir_videos.py
    py -3.12 transcribir_videos.py --modelo large-v3
    py -3.12 transcribir_videos.py --idioma Spanish
    py -3.12 transcribir_videos.py --archivo "Clase_1.mp4"
"""

import os
import re
import sys
import time
import argparse
from pathlib import Path

# ── Rutas ────────────────────────────────────────────────────────────────────
CARPETA_VIDEOS = Path(
    r"C:\Users\iavit\OneDrive\ESPOL\Maestria en Estadistica Aplicada"
    r"\Clases Maestria en Estadistica Aplicada\Modulo 13"
    r"\PROYECTO DE FIN DE MASTER (PFM)\Videos"
)

CARPETA_TXTS = Path(
    r"C:\Users\iavit\OneDrive\ESPOL\Maestria en Estadistica Aplicada"
    r"\Clases Maestria en Estadistica Aplicada\Python\txts"
)

EXTENSIONES_SOPORTADAS = {
    ".mp3", ".mp4", ".wav", ".m4a", ".ogg", ".flac",
    ".mkv", ".avi", ".mov", ".wmv", ".webm", ".aac",
}

MODELO_DEFAULT = "large-v3"  # Subido de medium → large-v3 para más precisión

# ── Prompt de contexto estadístico ───────────────────────────────────────────
# Este prompt guía a Whisper para que use la terminología correcta.
# Whisper lo usa como "contexto previo" al iniciar la transcripción.
PROMPT_ESTADISTICA = (
    "Clase de maestría sobre modelización estadística avanzada. "
    "Términos clave: regresión lineal, regresión logística, modelos lineales generalizados, "
    "GLM, distribución de Poisson, binomial negativa, distribución gamma, distribución binomial, "
    "función de enlace, función link, variable respuesta, variable dependiente, "
    "variable independiente, coeficiente de determinación, R cuadrado, "
    "homocedasticidad, heterocedasticidad, normalidad, residuos, "
    "máxima verosimilitud, criterio de información de Akaike, AIC, BIC, "
    "sobredispersión, exceso de ceros, zero-inflated, modelo Tobit, "
    "regresión de Poisson, odds ratio, intervalo de confianza, p-valor, "
    "diapositiva, bibliografía, R, RStudio, Python, paquete estadístico, "
    "Nelder, Wedderburn, familia exponencial, función de varianza, "
    "predictor lineal, componente sistemática, componente aleatoria."
)


def formatear_tiempo(segundos: float) -> str:
    m, s = divmod(int(segundos), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def verificar_gpu():
    """Verifica disponibilidad de GPU y retorna el device correcto."""
    try:
        import torch
        if torch.cuda.is_available():
            nombre = torch.cuda.get_device_name(0)
            vram   = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"  ✅ GPU detectada : {nombre}")
            print(f"  💾 VRAM          : {vram:.1f} GB")
            if vram < 6 and "large" in MODELO_DEFAULT:
                print(f"  ⚠️  VRAM insuficiente para large-v3. Usa --modelo medium.")
            return "cuda"
        else:
            print("  ⚠️  CUDA no disponible — usando CPU (más lento)")
            return "cpu"
    except ImportError:
        print("  ⚠️  PyTorch no instalado — usando CPU")
        return "cpu"


def cargar_modelo(nombre_modelo: str, device: str):
    """Carga el modelo Whisper."""
    try:
        import whisper
    except ImportError:
        print("\n❌ Whisper no está instalado.")
        print("   Instala con: py -3.12 -m pip install openai-whisper")
        sys.exit(1)

    print(f"\n  📥 Cargando modelo '{nombre_modelo}' en {device.upper()}...")
    t0 = time.time()
    modelo = whisper.load_model(nombre_modelo, device=device)
    print(f"  ✅ Modelo listo en {time.time() - t0:.1f}s")
    return modelo


# ── Post-procesado: eliminación de bucles ────────────────────────────────────

def eliminar_repeticiones_consecutivas(texto: str, ventana: int = 8) -> tuple[str, int]:
    """
    Elimina frases repetidas de manera consecutiva en el texto.
    Ejemplo: "entramos a los grupos entramos a los grupos ..." → "entramos a los grupos"

    Parámetros:
        texto   : texto completo transcrito
        ventana : número de palabras en la frase a comparar

    Retorna:
        (texto_limpio, cantidad_de_repeticiones_eliminadas)
    """
    palabras = texto.split()
    resultado = []
    i = 0
    eliminadas = 0

    while i < len(palabras):
        # Busca si las próximas `ventana` palabras se repiten inmediatamente
        frase = palabras[i:i + ventana]
        if len(frase) < ventana:
            resultado.extend(palabras[i:])
            break

        repeticiones = 1
        j = i + ventana
        while palabras[j:j + ventana] == frase:
            repeticiones += 1
            j += ventana

        if repeticiones > 1:
            eliminadas += repeticiones - 1
            resultado.extend(frase)       # Solo agrega UNA vez
            i = j
        else:
            resultado.append(palabras[i])
            i += 1

    return " ".join(resultado), eliminadas


def limpiar_texto(texto: str) -> tuple[str, dict]:
    """
    Aplica múltiples pasadas de limpieza:
    1. Repeticiones de ventana grande (10 palabras)
    2. Repeticiones de ventana media (5 palabras)
    3. Repeticiones de ventana pequeña (3 palabras)
    4. Elimina líneas que son solo una misma palabra repetida

    Retorna (texto_limpio, stats)
    """
    stats = {"repeticiones_eliminadas": 0}

    for ventana in [10, 8, 5, 3]:
        texto, elim = eliminar_repeticiones_consecutivas(texto, ventana)
        stats["repeticiones_eliminadas"] += elim

    # Elimina frases de una sola palabra o expresión repetida N veces
    # Ej: "porque porque porque porque..." → "porque"
    texto = re.sub(r'\b(\w+)(\s+\1){4,}\b', r'\1', texto)

    # Colapsa espacios múltiples
    texto = re.sub(r' {2,}', ' ', texto).strip()

    return texto, stats


# ── Transcripción principal ───────────────────────────────────────────────────

def transcribir_archivo(modelo, ruta_audio: Path, idioma: str, device: str) -> tuple[str, dict]:
    """
    Transcribe un archivo de audio/video.

    CAMBIOS CLAVE vs v1:
    - condition_on_previous_text=False  → evita que el modelo entre en bucle
      por el contexto acumulado de segmentos anteriores
    - initial_prompt                    → vocabulario estadístico para guiar
      la transcripción desde el inicio
    - no_speech_threshold=0.6           → descarta segmentos donde probablemente
      no hay voz (silencio, ruido), evitando alucinaciones
    - logprob_threshold=-1.0            → descarta segmentos de muy baja confianza
    - temperature=(0.0, 0.2, 0.4, 0.6) → si temperatura 0 produce bucles,
      Whisper reintenta con temperatura más alta (más variedad, menos repetición)
    - compression_ratio_threshold=2.4   → si el texto comprimido es muy corto
      respecto al original (señal de repetición), descarta el segmento
    """
    fp16 = (device == "cuda")

    opciones = {
        "language"                  : idioma,
        "fp16"                      : fp16,
        "beam_size"                 : 5,
        "best_of"                   : 5,

        # ── Anti-bucles ──────────────────────────────────────────────────
        # condition_on_previous_text=True hace que Whisper use el texto ya
        # generado como contexto para el siguiente segmento. Esto mejora
        # la coherencia narrativa PERO es la principal causa de que el
        # modelo entre en bucle: una vez genera "entramos a los grupos",
        # ese texto se convierte en contexto y el modelo lo repite.
        "condition_on_previous_text": False,

        # Si el segmento tiene compresión muy alta (texto muy repetitivo)
        # Whisper lo descarta y reintenta con temperatura más alta.
        "compression_ratio_threshold": 2.4,

        # Probabilidad mínima de voz. Si el segmento es silencio/ruido,
        # se descarta en lugar de alucidar texto.
        "no_speech_threshold"       : 0.6,

        # Log-probabilidad promedio mínima. Segmentos muy inciertos
        # (baja confianza del modelo) se descartan.
        "logprob_threshold"         : -1.0,

        # Temperatura escalonada: empieza en 0 (determinístico).
        # Si ese segmento produce bucle (compression_ratio alto),
        # Whisper reintenta con 0.2, luego 0.4, etc.
        "temperature"               : (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),

        # ── Contexto estadístico ─────────────────────────────────────────
        # El prompt se usa SOLO al inicio de la transcripción para orientar
        # al modelo hacia la terminología correcta, no como contexto
        # acumulativo (que causaría bucles).
        "initial_prompt"            : PROMPT_ESTADISTICA,

        "verbose"                   : False,
    }

    resultado = modelo.transcribe(str(ruta_audio), **opciones)
    texto_raw = resultado["text"].strip()

    # Post-procesado anti-bucle
    texto_limpio, stats = limpiar_texto(texto_raw)
    stats["palabras_raw"]    = len(texto_raw.split())
    stats["palabras_final"]  = len(texto_limpio.split())

    return texto_limpio, stats


def guardar_transcripcion(texto: str, ruta_origen: Path, carpeta_salida: Path) -> Path:
    """Guarda el texto en un .txt con el mismo nombre base del video."""
    carpeta_salida.mkdir(parents=True, exist_ok=True)
    ruta_salida = carpeta_salida / (ruta_origen.stem + ".txt")
    ruta_salida.write_text(texto, encoding="utf-8")
    return ruta_salida


def main():
    parser = argparse.ArgumentParser(description="Transcriptor Whisper v2 con GPU — Anti-bucles")
    parser.add_argument("--modelo",  default=MODELO_DEFAULT,
                        choices=["tiny", "base", "small", "medium", "large", "large-v2", "large-v3"],
                        help=f"Modelo Whisper a usar (default: {MODELO_DEFAULT})")
    parser.add_argument("--idioma",  default="Spanish",
                        help="Idioma del audio (default: Spanish)")
    parser.add_argument("--archivo", default=None,
                        help="Transcribir solo este archivo (nombre con extensión)")
    parser.add_argument("--forzar",  action="store_true",
                        help="Re-transcribir aunque ya exista el .txt")
    args = parser.parse_args()

    print("=" * 60)
    print("  TRANSCRIPTOR WHISPER v2 — MAESTRÍA EN ESTADÍSTICA APLICADA")
    print("  Anti-bucles · Terminología estadística · large-v3")
    print("=" * 60)

    if not CARPETA_VIDEOS.exists():
        print(f"\n❌ Carpeta de videos no encontrada:\n   {CARPETA_VIDEOS}")
        sys.exit(1)

    CARPETA_TXTS.mkdir(parents=True, exist_ok=True)

    print("\n🎮 Verificando GPU...")
    device = verificar_gpu()

    if args.archivo:
        archivos = [CARPETA_VIDEOS / args.archivo]
        archivos = [f for f in archivos if f.exists()]
    else:
        archivos = sorted([
            f for f in CARPETA_VIDEOS.iterdir()
            if f.suffix.lower() in EXTENSIONES_SOPORTADAS
        ])

    if not archivos:
        print(f"\n⚠️  No se encontraron archivos en:\n   {CARPETA_VIDEOS}")
        sys.exit(0)

    pendientes, omitidos = [], []
    for f in archivos:
        txt = CARPETA_TXTS / (f.stem + ".txt")
        if txt.exists() and not args.forzar:
            omitidos.append(f)
        else:
            pendientes.append(f)

    print(f"\n📂 Videos  : {CARPETA_VIDEOS}")
    print(f"📂 Txts    : {CARPETA_TXTS}")
    print(f"\n📋 Encontrados : {len(archivos)}")
    print(f"   ✅ Ya listos : {len(omitidos)}")
    print(f"   ⏳ Pendientes: {len(pendientes)}")
    if args.forzar and omitidos:
        print("   ⚡ --forzar activo: se re-transcriben todos")

    if not pendientes:
        print("\n✅ Todo ya está transcrito. Usa --forzar para re-transcribir.")
        sys.exit(0)

    print(f"\n🧠 Modelo: {args.modelo}  |  Idioma: {args.idioma}")
    modelo = cargar_modelo(args.modelo, device)

    print(f"\n{'─' * 60}")
    print("  INICIANDO TRANSCRIPCIONES")
    print(f"{'─' * 60}")

    t_total_inicio = time.time()
    exitosos, fallidos = [], []

    for i, ruta in enumerate(pendientes, 1):
        print(f"\n[{i}/{len(pendientes)}] 🎙️  {ruta.name}")
        print(f"      Tamaño : {ruta.stat().st_size / 1e6:.1f} MB")
        t0 = time.time()

        try:
            texto, stats = transcribir_archivo(modelo, ruta, args.idioma, device)
            ruta_txt     = guardar_transcripcion(texto, ruta, CARPETA_TXTS)
            duracion     = time.time() - t0

            print(f"      ✅ Completado en {formatear_tiempo(duracion)}")
            print(f"      📝 Palabras    : {stats['palabras_raw']:,} raw  →  {stats['palabras_final']:,} final")
            if stats["repeticiones_eliminadas"]:
                print(f"      🔁 Bucles elim.: {stats['repeticiones_eliminadas']} bloques repetidos")
            print(f"      💾 Guardado    : {ruta_txt.name}")
            exitosos.append(ruta)

        except Exception as e:
            duracion = time.time() - t0
            print(f"      ❌ Error ({formatear_tiempo(duracion)}): {e}")
            fallidos.append((ruta, str(e)))

    t_total = time.time() - t_total_inicio
    print(f"\n{'=' * 60}")
    print("  RESUMEN FINAL")
    print(f"{'=' * 60}")
    print(f"  Tiempo total  : {formatear_tiempo(t_total)}")
    print(f"  ✅ Exitosos   : {len(exitosos)}")
    print(f"  ❌ Fallidos   : {len(fallidos)}")
    print(f"  📂 Txts en    : {CARPETA_TXTS}")

    if fallidos:
        print("\n  Archivos con error:")
        for ruta, err in fallidos:
            print(f"    • {ruta.name}: {err}")

    print(f"\n{'=' * 60}\n")


if __name__ == "__main__":
    main()