"""
╔══════════════════════════════════════════════════════════╗
║       SYSTEM INSPECTOR & GPU CONFIGURATOR                ║
║  Detecta recursos del sistema y configura GPU para Python ║
║                                                          ║
║  MÁQUINA: MSI Laptop | RTX 4070 8GB | Intel i7 16T      ║
║  Configuración aplicada y comentada para esta máquina    ║
╚══════════════════════════════════════════════════════════╝

CÓMO FUNCIONA ESTE SCRIPT:
  1. Muestra todos los recursos del sistema (CPU, RAM, disco, GPU)
  2. Setea variables de entorno ÓPTIMAS para esta máquina
  3. Verifica que los frameworks de ML las están usando

IMPORTANTE: Las variables que setea este script solo viven
mientras el proceso Python esté corriendo. Si quieres que
sean permanentes, sigue las instrucciones al final del script.
"""

import os
import sys
import platform
import subprocess

# ─── DEPENDENCIAS ──────────────────────────────────────────────────────────────
# psutil es una librería que lee los recursos del sistema (CPU, RAM, disco, red)
# Si no está instalada, la instalamos automáticamente
try:
    import psutil
except ImportError:
    print("[!] Instalando psutil...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "psutil", "-q"])
    import psutil


# ══════════════════════════════════════════════════════════════════════════════
#  SECCIÓN 1: MOSTRAR TODOS LOS RECURSOS DEL SISTEMA
#  → Solo lectura, no modifica nada. Sirve para conocer qué tienes.
# ══════════════════════════════════════════════════════════════════════════════

def separador(titulo):
    """Imprime una línea separadora con título para organizar el output."""
    ancho = 60
    print(f"\n{'═'*ancho}")
    print(f"  {titulo}")
    print(f"{'═'*ancho}")


def mostrar_sistema():
    """Muestra info básica del sistema operativo y versión de Python."""
    separador("🖥️  SISTEMA OPERATIVO")
    print(f"  OS          : {platform.system()} {platform.release()}")
    print(f"  Versión     : {platform.version()}")
    print(f"  Arquitectura: {platform.machine()}")
    print(f"  Hostname    : {platform.node()}")
    print(f"  Python      : {sys.version.split()[0]}")


def mostrar_cpu():
    """
    Muestra info del procesador.

    CONCEPTOS CLAVE:
    - Núcleos físicos: los chips reales dentro del procesador.
      Tu i7 tiene 10 núcleos físicos.
    - Núcleos lógicos (threads): por Hyper-Threading, cada núcleo
      físico simula 2. Tu CPU expone 16 threads lógicos al sistema.
    - Para tareas de ML/data science usamos threads lógicos.
    """
    separador("⚙️  CPU")
    print(f"  Procesador       : {platform.processor()}")
    print(f"  Núcleos físicos  : {psutil.cpu_count(logical=False)}")
    print(f"  Núcleos lógicos  : {psutil.cpu_count(logical=True)}")

    freq = psutil.cpu_freq()
    if freq:
        print(f"  Frecuencia actual: {freq.current:.0f} MHz")
        print(f"  Frecuencia máx.  : {freq.max:.0f} MHz")
        # NOTA: La frecuencia baja cuando no hay carga (ahorro de energía).
        # Bajo carga total, el i7 subirá hasta su frecuencia turbo (~4.7 GHz).

    uso = psutil.cpu_percent(interval=1, percpu=True)
    print(f"  Uso por núcleo   : {[f'{u}%' for u in uso]}")
    print(f"  Uso total CPU    : {sum(uso)/len(uso):.1f}%")


def mostrar_ram():
    """
    Muestra el estado de la memoria RAM y SWAP.

    CONCEPTOS CLAVE:
    - RAM: memoria rápida donde viven los datos mientras trabajas.
      Con 91% usado es zona crítica → cierra apps antes de entrenar modelos.
    - SWAP: cuando la RAM se llena, Windows usa el disco como RAM de emergencia.
      Es 10-100x más lento. Si ves SWAP alta, tu sistema está sufriendo.
    """
    separador("💾  RAM (Memoria)")
    vm = psutil.virtual_memory()
    sw = psutil.swap_memory()
    gb = 1024**3

    print(f"  RAM Total     : {vm.total/gb:.2f} GB")
    print(f"  RAM Disponible: {vm.available/gb:.2f} GB")
    print(f"  RAM Usada     : {vm.used/gb:.2f} GB  ({vm.percent}%)")

    # Alerta si la RAM está muy llena
    if vm.percent > 85:
        print(f"  ⚠️  ALERTA: RAM al {vm.percent}% — cierra apps antes de correr modelos")

    print(f"  SWAP Total    : {sw.total/gb:.2f} GB")
    print(f"  SWAP Usada    : {sw.used/gb:.2f} GB  ({sw.percent}%)")

    if sw.percent > 50:
        print("  ⚠️  ALERTA: SWAP alta — el sistema está usando disco como RAM (lento)")


def mostrar_disco():
    """
    Muestra el espacio de cada disco/partición.
    Útil para saber si tienes espacio para datasets y modelos grandes.
    """
    separador("💿  DISCOS")
    particiones = psutil.disk_partitions()
    for p in particiones:
        try:
            uso = psutil.disk_usage(p.mountpoint)
            gb = 1024**3
            print(f"  [{p.device}]")
            print(f"    Punto montaje : {p.mountpoint}")
            print(f"    Sistema arch. : {p.fstype}")
            print(f"    Total  : {uso.total/gb:.2f} GB")
            print(f"    Libre  : {uso.free/gb:.2f} GB")
            print(f"    Usado  : {uso.used/gb:.2f} GB  ({uso.percent}%)")
        except PermissionError:
            print(f"  [{p.device}] → Sin acceso")


def mostrar_red():
    """
    Muestra las interfaces de red y su estado.
    Relevante si vas a descargar datasets o usar APIs remotas.
    """
    separador("🌐  RED")
    interfaces = psutil.net_if_addrs()
    stats = psutil.net_if_stats()
    for nombre, addrs in interfaces.items():
        stat = stats.get(nombre)
        estado = "✓ Activa" if stat and stat.isup else "✗ Inactiva"
        print(f"\n  [{nombre}] {estado}")
        for addr in addrs:
            if addr.family.name == 'AF_INET':
                print(f"    IPv4 : {addr.address}")
            elif addr.family.name == 'AF_INET6':
                print(f"    IPv6 : {addr.address[:30]}...")
            elif addr.family.name == 'AF_PACKET':
                print(f"    MAC  : {addr.address}")


def detectar_gpus():
    """
    Detecta GPUs disponibles usando las herramientas de cada fabricante.

    HERRAMIENTAS USADAS:
    - nvidia-smi: herramienta oficial de NVIDIA, instalada con los drivers.
      Reporta VRAM, temperatura, uso, etc. en tiempo real.
    - rocm-smi: equivalente de AMD (si tuvieras GPU AMD).
    - Apple Silicon: GPU integrada en el chip M1/M2/M3 (no aplica aquí).

    VRAM vs RAM:
    - VRAM (Video RAM): memoria dentro de la GPU. Tu RTX 4070 tiene 8 GB.
      Los modelos de ML se cargan aquí para que la GPU los procese.
    - Es separada de la RAM del sistema. Puedes tener poca RAM y mucha VRAM.
    """
    separador("🎮  GPUs DETECTADAS")

    gpus_encontradas = []

    # ── NVIDIA (tu caso: RTX 4070) ─────────────────────────────────────────
    try:
        resultado = subprocess.run(
            [
                "nvidia-smi",
                # Le pedimos estos datos separados por coma:
                "--query-gpu=index,name,memory.total,memory.free,memory.used,"
                           "temperature.gpu,utilization.gpu,driver_version",
                "--format=csv,noheader,nounits"  # Sin encabezados, sin unidades
            ],
            capture_output=True, text=True, timeout=10
        )

        if resultado.returncode == 0 and resultado.stdout.strip():
            lineas = resultado.stdout.strip().split("\n")
            print(f"\n  🟢 NVIDIA GPU(s) encontradas: {len(lineas)}\n")

            for linea in lineas:
                partes = [p.strip() for p in linea.split(",")]
                idx, nombre, mem_total, mem_libre, mem_usada, temp, util, driver = partes

                print(f"  GPU [{idx}]: {nombre}")
                print(f"    VRAM Total : {float(mem_total)/1024:.2f} GB")
                print(f"    VRAM Libre : {float(mem_libre)/1024:.2f} GB")
                print(f"    VRAM Usada : {float(mem_usada)/1024:.2f} GB")
                print(f"    Temperatura: {temp}°C  (límite seguro: ~83°C)")
                print(f"    Uso GPU    : {util}%")
                print(f"    Driver     : {driver}")

                # Guardamos la info para usarla en la configuración
                gpus_encontradas.append({
                    "tipo": "NVIDIA",
                    "id": int(idx),
                    "nombre": nombre,
                    "vram_gb": float(mem_total) / 1024
                })
        else:
            print("  ⚠️  nvidia-smi no retornó datos.")

    except FileNotFoundError:
        print("  ℹ️  nvidia-smi no encontrado (drivers no instalados o GPU no NVIDIA)")
    except Exception as e:
        print(f"  ⚠️  Error al consultar NVIDIA: {e}")

    # ── AMD (si tuvieras una GPU AMD con ROCm instalado) ───────────────────
    try:
        resultado = subprocess.run(
            ["rocm-smi", "--showmeminfo", "vram", "--csv"],
            capture_output=True, text=True, timeout=10
        )
        if resultado.returncode == 0 and resultado.stdout.strip():
            print("\n  🔴 AMD GPU(s) detectadas (ROCm)")
            print(resultado.stdout[:500])
            gpus_encontradas.append({"tipo": "AMD", "id": 0, "nombre": "AMD GPU"})
    except FileNotFoundError:
        pass  # No hay GPU AMD, es normal en tu caso

    # ── Apple Silicon (MacBooks M1/M2/M3 - no aplica aquí) ────────────────
    if platform.system() == "Darwin" and platform.processor() == "arm":
        print("\n  🍎 Apple Silicon detectado (GPU unificada con CPU)")
        gpus_encontradas.append({"tipo": "Apple", "id": 0, "nombre": "Apple Silicon"})

    # ── Sin GPU dedicada ───────────────────────────────────────────────────
    if not gpus_encontradas:
        print("\n  ❌ No se detectó ninguna GPU dedicada.")
        print("     (Solo CPU disponible para cómputo)")

    return gpus_encontradas


# ══════════════════════════════════════════════════════════════════════════════
#  SECCIÓN 2: CONFIGURAR RECURSOS PARA ESTA MÁQUINA (MSI RTX 4070)
#
#  Las "variables de entorno" son parámetros que el sistema operativo
#  le pasa a los programas para configurar su comportamiento.
#  Python, NumPy, PyTorch y TensorFlow las leen al arrancar.
#
#  os.environ["NOMBRE"] = "valor"  →  setea la variable en este proceso Python
#  Solo dura mientras este script corre. Para hacerlas permanentes,
#  ver las instrucciones al final.
# ══════════════════════════════════════════════════════════════════════════════

def configurar_recursos(gpus):
    separador("⚡  CONFIGURACIÓN APLICADA PARA ESTA MÁQUINA")

    # ── CONFIGURACIÓN GPU (NVIDIA CUDA) ────────────────────────────────────
    ids_nvidia = [str(g["id"]) for g in gpus if g["tipo"] == "NVIDIA"]

    if ids_nvidia:
        cuda_visible = ",".join(ids_nvidia)  # "0" en tu caso (una sola GPU)

        # ── CUDA_VISIBLE_DEVICES ──────────────────────────────────────────
        # Le dice a Python qué GPUs puede ver y usar.
        # "0" = solo la primera GPU (tu RTX 4070).
        # Si tuvieras 2 GPUs y quisieras usar ambas, sería "0,1".
        # Si pones "" (vacío), Python NO ve ninguna GPU → corre en CPU.
        # SIN esta variable, algunos frameworks ignoran la GPU por defecto.
        os.environ["CUDA_VISIBLE_DEVICES"] = cuda_visible
        print(f"\n  GPU seleccionada: {cuda_visible} (RTX 4070)")
        print(f"  CUDA_VISIBLE_DEVICES = \"{cuda_visible}\"")

        # ── TF_FORCE_GPU_ALLOW_GROWTH ─────────────────────────────────────
        # Específico de TensorFlow.
        # Por defecto, TF reserva TODA la VRAM (8 GB) al arrancar,
        # aunque el modelo solo necesite 2 GB. Esto bloquea otras apps
        # y en laptops puede causar que la pantalla se quede sin memoria.
        # Con "true", TF va pidiendo VRAM solo cuando la necesita → más seguro.
        # SIEMPRE activarlo en laptops con GPU compartida con la pantalla.
        os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
        print("  TF_FORCE_GPU_ALLOW_GROWTH = true  (TF pide VRAM gradualmente)")

        # ── PYTORCH_CUDA_ALLOC_CONF ───────────────────────────────────────
        # Controla cómo PyTorch administra internamente la VRAM.
        # max_split_size_mb:512 → divide bloques grandes de memoria en
        # pedazos de máximo 512 MB para reducir fragmentación.
        #
        # ¿Qué es fragmentación de VRAM?
        # Imagina que tu VRAM tiene 8 bloques de 1 GB. Usas y liberas
        # varios bloques pequeños. Quedan bloques libres pero dispersos.
        # Cuando necesitas 3 GB continuos, no hay espacio aunque tengas
        # 4 GB libres en total. max_split_size_mb evita ese problema.
        # Con 8 GB de VRAM, esto es clave al entrenar modelos medianos.
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:512"
        print("  PYTORCH_CUDA_ALLOC_CONF = max_split_size_mb:512  (anti-fragmentación VRAM)")

    # ── CONFIGURACIÓN CPU ──────────────────────────────────────────────────
    nucleos_logicos = psutil.cpu_count(logical=True)  # 16 en tu caso

    # Dejamos 2 threads libres para que Windows no se congele.
    # El sistema operativo, antivirus, reloj, OneDrive sync también
    # necesitan CPU. Si usas los 16 threads para Python, el mouse
    # puede lagear y el sistema volverse lento.
    # 16 - 2 = 14 threads para Python.
    nucleos_uso = max(1, nucleos_logicos - 2)

    # ── OMP_NUM_THREADS ───────────────────────────────────────────────────
    # Controla cuántos threads usa OpenMP.
    # OpenMP es el sistema de paralelismo que usa NumPy, SciPy y
    # scikit-learn para distribuir cálculos matriciales en múltiples núcleos.
    # Ejemplo: multiplicar matrices de 10000x10000 se divide en 14 partes,
    # cada una corre en un thread → 14x más rápido que con 1 thread.
    # SIN esta variable, muchas librerías usan solo 1 thread aunque tengas 16.
    os.environ["OMP_NUM_THREADS"] = str(nucleos_uso)
    print(f"\n  OMP_NUM_THREADS = {nucleos_uso}  (NumPy, SciPy, scikit-learn)")

    # ── MKL_NUM_THREADS ───────────────────────────────────────────────────
    # Específico de Intel Math Kernel Library (MKL).
    # MKL es la librería matemática optimizada de Intel, incluida cuando
    # instalas NumPy con conda o la distribución estándar de Anaconda.
    # Está altamente optimizada para CPUs Intel como tu i7.
    # Controla operaciones de álgebra lineal: inversión de matrices,
    # descomposición SVD, resolución de sistemas lineales, etc.
    # Necesitas setearlo SEPARADO de OMP porque MKL tiene su propio contador.
    os.environ["MKL_NUM_THREADS"] = str(nucleos_uso)
    print(f"  MKL_NUM_THREADS = {nucleos_uso}  (Intel MKL, acelera NumPy en CPUs Intel)")

    # ── NUMEXPR_MAX_THREADS ───────────────────────────────────────────────
    # Controla el paralelismo de NumExpr.
    # NumExpr es un motor de evaluación de expresiones numéricas usado por
    # pandas para operaciones en columnas grandes (apply, groupby, merge).
    # Ejemplo: df["col"].apply(lambda x: x**2) sobre 10M filas → 14 threads.
    # Sin esto, pandas puede usar menos threads de los disponibles.
    os.environ["NUMEXPR_MAX_THREADS"] = str(nucleos_uso)
    print(f"  NUMEXPR_MAX_THREADS = {nucleos_uso}  (pandas, numexpr)")

    # ── RESUMEN DE LO QUE QUEDÓ ACTIVO ────────────────────────────────────
    separador("📋  VARIABLES DE ENTORNO ACTIVAS EN ESTE PROCESO")
    print("  (Estas son las que Python está usando AHORA)\n")

    vars_clave = [
        ("CUDA_VISIBLE_DEVICES",       "GPU(s) visibles para Python"),
        ("OMP_NUM_THREADS",            "Threads para NumPy/SciPy/sklearn"),
        ("MKL_NUM_THREADS",            "Threads para Intel MKL (álgebra lineal)"),
        ("NUMEXPR_MAX_THREADS",        "Threads para pandas/numexpr"),
        ("TF_FORCE_GPU_ALLOW_GROWTH",  "TensorFlow no acapara toda la VRAM"),
        ("PYTORCH_CUDA_ALLOC_CONF",    "Configuración de memoria PyTorch"),
    ]

    for var, descripcion in vars_clave:
        val = os.environ.get(var, "No seteada")
        print(f"  {var:35s} = {val}")
        print(f"  {'':35s}   → {descripcion}\n")


# ══════════════════════════════════════════════════════════════════════════════
#  SECCIÓN 3: VERIFICAR QUE LOS FRAMEWORKS DE ML VEN LA GPU
#
#  Solo muestra si están instalados. Si no los tienes, no hay problema,
#  el script igual funcionó para configurar el entorno.
# ══════════════════════════════════════════════════════════════════════════════

def verificar_frameworks():
    separador("🔬  FRAMEWORKS DE ML INSTALADOS")
    print("  (Se verifica si cada uno ve la RTX 4070)\n")

    # ── PyTorch ────────────────────────────────────────────────────────────
    try:
        import torch
        cuda_ok = torch.cuda.is_available()
        print(f"  ✅ PyTorch {torch.__version__}")

        if cuda_ok:
            nombre_gpu = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"     CUDA disponible  : SÍ → {nombre_gpu}")
            print(f"     VRAM total       : {vram:.1f} GB")
            print(f"     GPUs visibles    : {torch.cuda.device_count()}")
            print(f"     device por defecto: cuda:{torch.cuda.current_device()}")
        else:
            print("     CUDA disponible  : NO → corre en CPU")
            print("     TIP: instala PyTorch con CUDA desde https://pytorch.org/get-started/locally/")
    except ImportError:
        print("  ℹ️  PyTorch no instalado")
        print("     Para instalar con CUDA 12.x:")
        print("     pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121")

    # ── TensorFlow ────────────────────────────────────────────────────────
    try:
        import tensorflow as tf
        gpus_tf = tf.config.list_physical_devices('GPU')
        print(f"\n  ✅ TensorFlow {tf.__version__}")
        print(f"     GPUs visibles    : {len(gpus_tf)}")
        if gpus_tf:
            print(f"     Nombres          : {[g.name for g in gpus_tf]}")
        else:
            print("     TIP: TF no ve GPU. Verifica que instalaste tensorflow[and-cuda]")
    except ImportError:
        print("\n  ℹ️  TensorFlow no instalado")
        print("     Para instalar: pip install tensorflow[and-cuda]")

    # ── JAX ────────────────────────────────────────────────────────────────
    try:
        import jax
        print(f"\n  ✅ JAX {jax.__version__}")
        print(f"     Backend activo   : {jax.default_backend()}")
        if jax.default_backend() == 'gpu':
            print("     → Usando GPU correctamente")
        else:
            print("     TIP: para CUDA instala: pip install jax[cuda12]")
    except ImportError:
        print("\n  ℹ️  JAX no instalado")

    # ── NumPy ──────────────────────────────────────────────────────────────
    try:
        import numpy as np
        print(f"\n  ✅ NumPy {np.__version__}")
        print(f"     Usará OMP/MKL con {os.environ.get('OMP_NUM_THREADS', '?')} threads")
    except ImportError:
        print("\n  ℹ️  NumPy no instalado")
        print("     Para instalar: pip install numpy")

    # ── scikit-learn ───────────────────────────────────────────────────────
    try:
        import sklearn
        print(f"\n  ✅ scikit-learn {sklearn.__version__}")
        print(f"     Usará {os.environ.get('OMP_NUM_THREADS', '?')} threads via OpenMP")
    except ImportError:
        print("\n  ℹ️  scikit-learn no instalado")
        print("     Para instalar: pip install scikit-learn")

    # ── pandas ─────────────────────────────────────────────────────────────
    try:
        import pandas as pd
        print(f"\n  ✅ pandas {pd.__version__}")
        print(f"     Usará {os.environ.get('NUMEXPR_MAX_THREADS', '?')} threads via numexpr")
    except ImportError:
        print("\n  ℹ️  pandas no instalado")
        print("     Para instalar: pip install pandas")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN — Punto de entrada del script
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    print("\n" + "╔" + "═"*58 + "╗")
    print("║" + "  SYSTEM INSPECTOR & GPU CONFIGURATOR".center(58) + "║")
    print("║" + "  MSI · RTX 4070 Laptop · Intel i7".center(58) + "║")
    print("╚" + "═"*58 + "╝")

    # PASO 1: Inventario de hardware (solo lectura)
    mostrar_sistema()
    mostrar_cpu()
    mostrar_ram()
    mostrar_disco()
    mostrar_red()

    # PASO 2: Detectar GPU(s)
    gpus = detectar_gpus()

    # PASO 3: Aplicar configuración óptima según el hardware detectado
    configurar_recursos(gpus)

    # PASO 4: Verificar que los frameworks de ML ven la GPU
    verificar_frameworks()

    # ── INSTRUCCIONES PARA HACERLAS PERMANENTES ────────────────────────────
    separador("📌  PARA HACER LA CONFIGURACIÓN PERMANENTE EN WINDOWS")
    print("""
  Las variables seteadas arriba solo viven mientras este script corre.
  Para que Windows las recuerde siempre (sin correr el script):

  OPCIÓN A — CMD como Administrador (copiar y pegar todo junto):
  ──────────────────────────────────────────────────────────────
    setx CUDA_VISIBLE_DEVICES "0"
    setx OMP_NUM_THREADS "14"
    setx MKL_NUM_THREADS "14"
    setx NUMEXPR_MAX_THREADS "14"
    setx TF_FORCE_GPU_ALLOW_GROWTH "true"
    setx PYTORCH_CUDA_ALLOC_CONF "max_split_size_mb:512"

  OPCIÓN B — Al inicio de tus scripts Python (recomendado):
  ──────────────────────────────────────────────────────────────
    Agrega esto al principio de cualquier script tuyo.
    IMPORTANTE: debe ir ANTES de importar numpy/torch/tensorflow,
    porque esas librerías leen las variables al momento de importarse.

    import os
    os.environ["CUDA_VISIBLE_DEVICES"]      = "0"
    os.environ["OMP_NUM_THREADS"]           = "14"
    os.environ["MKL_NUM_THREADS"]           = "14"
    os.environ["NUMEXPR_MAX_THREADS"]       = "14"
    os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"]   = "max_split_size_mb:512"

    # Recién aquí importas las librerías:
    import numpy as np
    import torch
    import tensorflow as tf

  RECORDATORIO — RAM:
  ──────────────────────────────────────────────────────────────
    Tu RAM está normalmente al 91%. Antes de entrenar modelos:
    → Cierra Chrome (consume 2-4 GB), Teams, OneDrive sync, etc.
    → Verifica con el script que tengas al menos 3-4 GB libres.
    → Con poca RAM, el sistema usará SWAP (disco) y será 10-100x
      más lento aunque la GPU esté disponible.
    """)