# Transcriptor de Videos con Whisper (v2 — Anti-bucles)

Script en Python para transcribir automáticamente videos/audios de clases (formato `.mp4`, `.mp3`, `.wav`, etc.) usando **OpenAI Whisper** con aceleración GPU (CUDA), pensado originalmente para las clases de la **Maestría en Estadística Aplicada**.

La versión 2 agrega mejoras clave respecto a v1:

- ✅ Detección y eliminación de bucles repetitivos (alucinaciones típicas de Whisper)
- ✅ Prompt inicial con terminología estadística para guiar al modelo (regresión, GLM, AIC/BIC, etc.)
- ✅ `no_speech_threshold` ajustado para evitar transcribir silencio
- ✅ `logprob_threshold` para descartar segmentos de baja confianza
- ✅ `condition_on_previous_text=False` para evitar que el modelo se "enganche" con texto anterior y entre en bucle
- ✅ Temperature fallback: si `0.0` produce bucles, escala a `0.2, 0.4...`
- ✅ Post-procesado: elimina frases repetidas consecutivas
- ✅ Resumen de calidad por archivo (segmentos descartados, bucles eliminados)

---

## Requisitos

- Windows con PowerShell
- Python 3.12
- GPU NVIDIA con soporte CUDA (recomendado; funciona en CPU pero más lento)
- [ffmpeg](https://www.gyan.dev/ffmpeg/builds/) instalado y agregado al `PATH`

## Instalación

Ejecutar una sola vez en PowerShell como administrador:

```powershell
py -3.12 -m pip install openai-whisper
py -3.12 -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Luego instalar **ffmpeg**:
1. Descargar desde https://www.gyan.dev/ffmpeg/builds/
2. Extraer el `.zip`
3. Agregar la carpeta `bin/` al `PATH` de Windows

## Configuración de rutas

Antes de ejecutar, edita las siguientes constantes en el script según tu entorno:

```python
CARPETA_VIDEOS = Path(r"C:\ruta\a\tus\videos")
CARPETA_TXTS   = Path(r"C:\ruta\donde\guardar\los\txts")
```

## Modo de uso

```powershell
# Transcribir todos los videos pendientes con el modelo por defecto (large-v3)
py -3.12 transcriptor_whisper_v2.py

# Usar un modelo distinto
py -3.12 transcriptor_whisper_v2.py --modelo medium

# Especificar idioma
py -3.12 transcriptor_whisper_v2.py --idioma Spanish

# Transcribir solo un archivo puntual
py -3.12 transcriptor_whisper_v2.py --archivo "Clase_1.mp4"

# Forzar re-transcripción aunque ya exista el .txt
py -3.12 transcriptor_whisper_v2.py --forzar
```

### Argumentos disponibles

| Argumento   | Descripción                                              | Default     |
|-------------|-----------------------------------------------------------|-------------|
| `--modelo`  | Modelo Whisper: `tiny`, `base`, `small`, `medium`, `large`, `large-v2`, `large-v3` | `large-v3`  |
| `--idioma`  | Idioma del audio                                          | `Spanish`   |
| `--archivo` | Transcribe solo el archivo indicado (nombre con extensión)| `None` (todos) |
| `--forzar`  | Re-transcribe aunque ya exista el `.txt` de salida         | `False`     |

## Formatos soportados

`.mp3`, `.mp4`, `.wav`, `.m4a`, `.ogg`, `.flac`, `.mkv`, `.avi`, `.mov`, `.wmv`, `.webm`, `.aac`

## Cómo funciona

1. Verifica disponibilidad de GPU (CUDA) y VRAM.
2. Escanea la carpeta de videos y omite los que ya tienen `.txt` generado (salvo `--forzar`).
3. Carga el modelo Whisper seleccionado.
4. Transcribe cada archivo con parámetros anti-bucle (`condition_on_previous_text=False`, umbrales de confianza, temperatura escalonada) y un prompt inicial con vocabulario estadístico.
5. Limpia el texto resultante eliminando repeticiones consecutivas en distintas ventanas de palabras.
6. Guarda cada transcripción como `.txt` con el mismo nombre base del video.
7. Muestra un resumen final con archivos exitosos, fallidos y estadísticas de limpieza.

## Notas

- Si tu GPU tiene menos de 6 GB de VRAM, se recomienda usar `--modelo medium` en lugar de `large-v3`.
- El prompt estadístico (`PROMPT_ESTADISTICA`) puede editarse directamente en el script para adaptarlo a otro dominio o curso.
