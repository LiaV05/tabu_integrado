# -*- coding: utf-8 -*-
"""
EMAC_ZONAS — Compactación → Zonas EMAC → Clarke & Wright × 3 (8 zonas x 2 tipos de día)
======================================================================================
Resuelve la recolección de basura urbana de Cuenca con el algoritmo de Clarke & Wright
(3 métricas: distancia, tiempo y combo), usando:
  * propuesta_parametros_comunes.md : GPC, capacidad, velocidades, tiempos, costos.
  * propuesta_zonas.md / zonas_emac.geojson : 8 zonas con días (LMV / MJS) y horario fijos.

CORRECCIÓN respecto a la versión anterior: el ahorro de C&W incluye el tramo relleno -> garaje que se evita al
unir dos rutas (s = c(i,relleno) + c(relleno,garaje) + c(garaje,j) - alpha*c(i,j)). Sin ese término las rutas
quedaban fragmentadas (muchas rutas pequeñas).

Definición de RUTA: una tripulación en un turno, un solo viaje al relleno:
    garaje -> zona (recolección, máx. 4 h) -> relleno (20 min) -> garaje, dentro del turno (6.8 h efectivas).
Se resuelve un problema por zona y por tipo de día (primer día x3 días acumulados, otros días x2): 8 x 2 = 16.

Archivos necesarios en la carpeta del script:
    MapeoCallesCiudad.graphml   (red vial con atributos 'parroquia' y 'tipo_nodo')
    zonas_emac.geojson            (zonas de recolección de la EMAC)
    limites_parroquias_urbanas.geojson   (OPCIONAL: reparto parroquia→zona por área, como la propuesta)
"""

# ============================================================
# CELDA 1: Importaciones y Carga del Grafo
# ============================================================
# Primero importamos todas las bibliotecas (librerías) que vamos a necesitar.
# Cada biblioteca nos proporciona herramientas ya programadas:
#   osmnx: trabajar con mapas de calles descargados de OpenStreetMap.
#   networkx: construir y analizar grafos (nodos + aristas).
#   pandas, numpy: manejo de datos tabulares y cálculos numéricos.
#   geopandas, shapely: operaciones geográficas (puntos, líneas, polígonos).
#   random, copy, time: utilidades básicas.
#   collections: tipos de datos especiales (diccionarios con valores por defecto).
#   concurrent.futures: permite ejecutar tareas en paralelo (varios hilos).
#   threading, json, zipfile, glob: para sincronización, exportación, compresión.
import osmnx as ox
from pyproj import Transformer
import networkx as nx
import pandas as pd
import numpy as np
from shapely.geometry import Point, LineString, MultiPoint
import geopandas as gpd
import random, copy, time, warnings
from collections import deque, defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading, json, zipfile, glob, os
warnings.filterwarnings('ignore')

# Ruta base del script para resolver archivos locales correctamente
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
if BASE_DIR:
    os.chdir(BASE_DIR)

# Carpeta de salida única con fecha y hora de creación para todos los resultados y grafos
FECHA_HORA_CREACION = time.strftime("%Y%m%d_%H%M%S")
DIR_RESULTADOS = os.path.join(BASE_DIR, f"Resultados_{FECHA_HORA_CREACION}")

RUTA_PARAMETROS = os.environ.get('CW_PARAMETROS', os.path.join(BASE_DIR, 'parametros_comunes.json'))

def cargar_parametros(ruta_json):
    if not ruta_json or not os.path.isfile(ruta_json):
        print(f"  Parámetros: '{ruta_json}' no existe; se usan los valores por defecto")
        return {}
    with open(ruta_json, encoding='utf-8') as f:
        crudo = json.load(f)
    p = {}
    for k, v in crudo.items():
        if k.startswith('_'):
            continue
        if isinstance(v, dict) and 'valor' not in v:
            p.update({kk: vv for kk, vv in v.items() if not kk.startswith('_')})
        else:
            p[k] = v['valor'] if isinstance(v, dict) else v
    return p

PARAMS_EXT = cargar_parametros(RUTA_PARAMETROS)
PARAMS_USADOS = {}

def _P(clave, defecto):
    v = PARAMS_EXT.get(clave, defecto)
    if clave in PARAMS_EXT and defecto is not None:
        v = type(defecto)(v)
    PARAMS_USADOS[clave] = v
    return v

os.makedirs(DIR_RESULTADOS, exist_ok=True)
print(f"  Carpeta de salida para resultados y grafos: {DIR_RESULTADOS}")

# ============================================================
# CONFIGURACIÓN OPERATIVA: PORCENTAJE DEL GRAFO A UTILIZAR
# ============================================================
# Variable que permite ajustar el porcentaje del grafo que se va a usar,
# evitando procesar el grafo masivo completo (10,650 nodos) en pruebas o ejecuciones acotadas.
# Valores aceptados:
#   - Decimal: ej. 0.10 (10%), 0.20 (20%), 0.50 (50%), 1.0 (100% - grafo completo)
#   - Entero : ej. 10 (10%), 20 (20%), 50 (50%), 100 (100%)
PORCENTAJE_GRAFO = 1.0  # <-- MODIFICA ESTE VALOR PARA AJUSTAR EL TAMAÑO DEL GRAFO

# Modo de selección de los nodos cuando PORCENTAJE_GRAFO < 1.0:
#   - 'proximidad' : Selección contigua de los clientes más cercanos a la estación (Recomendado)
#   - 'aleatorio'  : Muestra aleatoria distribuida por toda la ciudad
#   - 'centroide'  : Selección contigua más cercana al centroide urbano
MODO_SELECCION_GRAFO = 'proximidad'

# Determinamos cuántos núcleos de CPU usar para tareas en paralelo (máximo 4)
N_WORKERS = min(4, __import__('os').cpu_count() or 4)

# Verificaciones rápidas de que las bibliotecas principales funcionan
import scipy
print("SciPy OK")
import sklearn
print("Sklearn OK")
import osmnx
print("OSMnx OK")

pct_display = PORCENTAJE_GRAFO if PORCENTAJE_GRAFO <= 1.0 else PORCENTAJE_GRAFO / 100.0
print("=" * 70)
print("  EMAC_ZONAS — Compactación + Zonas EMAC + Clarke & Wright × 3")
print(f"  Workers CPU: {N_WORKERS}")
print(f"  Porcentaje del grafo configurado: {pct_display*100:.1f}% ({'Completo' if pct_display >= 1.0 else f'Muestra {MODO_SELECCION_GRAFO}'})")
print("=" * 70)

TIEMPO_INICIO_TOTAL = time.time()

# ============================================================
# MOTOR DE ACELERACIÓN POR GPU (NVIDIA CUDA / RTX)
# ============================================================
class AceleradorGPU:
    """
    Controlador de aceleración matemática en tarjeta gráfica (NVIDIA CUDA / RTX).
    Aprovecha la GPU (ej. NVIDIA RTX 4070 con Compute Capability 8.9)
    para paralelizar masivamente cálculos computacionales intensivos:
    - Matriz de ahorros Clarke & Wright en paralelo (1M+ combinaciones en milisegundos).
    - Evaluación y optimización paralela de rutas.
    Si la GPU no está disponible o falla, conmuta automáticamente a CPU.
    """
    def __init__(self):
        self.disponible = False
        self.nombre_gpu = "Ninguna (Modo CPU)"
        self.vram_gb = 0.0
        self.dev = None
        self.ctx = None
        self.kernel_ahorros = None
        self._lock = threading.Lock()
        self.inicializar()

    def inicializar(self):
        try:
            from cuda.bindings import driver, nvrtc
            import ctypes
            res, = driver.cuInit(0)
            if res != driver.CUresult.CUDA_SUCCESS:
                return
            res, self.dev = driver.cuDeviceGet(0)
            if res != driver.CUresult.CUDA_SUCCESS:
                return
            res, name = driver.cuDeviceGetName(100, self.dev)
            self.nombre_gpu = name.decode("utf-8").strip()
            res, total_mem = driver.cuDeviceTotalMem(self.dev)
            self.vram_gb = total_mem / (1024**3)

            res, self.ctx = driver.cuDevicePrimaryCtxRetain(self.dev)
            driver.cuCtxPushCurrent(self.ctx)

            cuda_src = r'''
            extern "C" __global__
            void calc_ahorros_gpu(const float* dist_matrix, const float* di, const float* dj,
                                  const float* af, int n, float* out_savings) {
                int i = blockIdx.y * blockDim.y + threadIdx.y;
                int j = blockIdx.x * blockDim.x + threadIdx.x;
                if (i < n && j < n) {
                    if (i == j) {
                        out_savings[i * n + j] = 0.0f;
                    } else {
                        float dij = dist_matrix[i * n + j];
                        float s = di[i] + dj[j] - af[i] * dij;
                        out_savings[i * n + j] = (s > 0.0f) ? s : 0.0f;
                    }
                }
            }
            '''
            err, prog = nvrtc.nvrtcCreateProgram(cuda_src.encode("utf-8"), b"calc_ahorros.cu", 0, [], [])
            res, cc_major = driver.cuDeviceGetAttribute(
                driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, self.dev
            )
            res, cc_minor = driver.cuDeviceGetAttribute(
                driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, self.dev
            )
            arch = f"--gpu-architecture=compute_{cc_major}{cc_minor}".encode("utf-8")
            err, = nvrtc.nvrtcCompileProgram(prog, 1, [arch])
            err, ptx_size = nvrtc.nvrtcGetPTXSize(prog)
            ptx = bytearray(ptx_size)
            err, = nvrtc.nvrtcGetPTX(prog, ptx)

            err, module = driver.cuModuleLoadData(bytes(ptx))
            err, self.kernel_ahorros = driver.cuModuleGetFunction(module, b"calc_ahorros_gpu")
            self.disponible = True
        except Exception as e:
            self.disponible = False
            self.nombre_gpu = f"Desactivada ({e})"

    def calcular_ahorros_gpu(self, dist_matrix_np, di_np, dj_np, af_np, nodos):
        """
        Calcula la matriz completa de ahorros S_ij en GPU y devuelve la lista ordenada.
        """
        if not self.disponible:
            return None
        with self._lock:
            try:
                import ctypes
                from cuda.bindings import driver
                driver.cuCtxPushCurrent(self.ctx)
                n = len(nodos)
                out_savings = np.zeros((n, n), dtype=np.float32)

                dist_f32 = np.ascontiguousarray(dist_matrix_np, dtype=np.float32)
                di_f32 = np.ascontiguousarray(di_np, dtype=np.float32)
                dj_f32 = np.ascontiguousarray(dj_np, dtype=np.float32)
                af_f32 = np.ascontiguousarray(af_np, dtype=np.float32)

                err, d_dist = driver.cuMemAlloc(dist_f32.nbytes)
                err, d_di = driver.cuMemAlloc(di_f32.nbytes)
                err, d_dj = driver.cuMemAlloc(dj_f32.nbytes)
                err, d_af = driver.cuMemAlloc(af_f32.nbytes)
                err, d_out = driver.cuMemAlloc(out_savings.nbytes)

                driver.cuMemcpyHtoD(d_dist, dist_f32, dist_f32.nbytes)
                driver.cuMemcpyHtoD(d_di, di_f32, di_f32.nbytes)
                driver.cuMemcpyHtoD(d_dj, dj_f32, dj_f32.nbytes)
                driver.cuMemcpyHtoD(d_af, af_f32, af_f32.nbytes)

                p_d_dist = ctypes.c_uint64(int(d_dist))
                p_d_di = ctypes.c_uint64(int(d_di))
                p_d_dj = ctypes.c_uint64(int(d_dj))
                p_d_af = ctypes.c_uint64(int(d_af))
                p_n = ctypes.c_int32(n)
                p_d_out = ctypes.c_uint64(int(d_out))

                param_ptrs = np.array([
                    ctypes.addressof(p_d_dist), ctypes.addressof(p_d_di),
                    ctypes.addressof(p_d_dj), ctypes.addressof(p_d_af),
                    ctypes.addressof(p_n), ctypes.addressof(p_d_out)
                ], dtype=np.uint64)

                block = (16, 16, 1)
                grid = ((n + 15) // 16, (n + 15) // 16, 1)

                driver.cuLaunchKernel(self.kernel_ahorros, grid[0], grid[1], grid[2],
                                      block[0], block[1], block[2], 0, 0, param_ptrs, 0)
                driver.cuCtxSynchronize()
                driver.cuMemcpyDtoH(out_savings, d_out, out_savings.nbytes)

                driver.cuMemFree(d_dist)
                driver.cuMemFree(d_di)
                driver.cuMemFree(d_dj)
                driver.cuMemFree(d_af)
                driver.cuMemFree(d_out)

                ii, jj = np.where(out_savings > 0)
                vals = out_savings[ii, jj]
                sort_idx = np.argsort(-vals)

                ahorros = [{'i': nodos[i], 'j': nodos[j], 'saving': float(val)}
                           for i, j, val in zip(ii[sort_idx], jj[sort_idx], vals[sort_idx])]
                return ahorros
            except Exception as e:
                return None


def configurar_aceleracion_grafica(habilitar=True):
    """
    Configura y activa la GPU (tarjeta gráfica) para acelerar los cálculos del algoritmo.
    Permite aprovechar toda la potencia computacional de la tarjeta gráfica (NVIDIA CUDA / RTX).
    """
    global ACELERADOR_GPU
    if habilitar:
        ACELERADOR_GPU = AceleradorGPU()
        if ACELERADOR_GPU.disponible:
            print(f"  [GPU] Aceleración gráfica ACTIVADA: {ACELERADOR_GPU.nombre_gpu}")
            print(f"  [GPU] VRAM Total disponible: {ACELERADOR_GPU.vram_gb:.2f} GB | Kernel CUDA compilado")
        else:
            print(f"  [GPU] GPU no disponible ({ACELERADOR_GPU.nombre_gpu}). Usando CPU.")
    else:
        ACELERADOR_GPU = None
        print("  [GPU] Aceleración por GPU desactivada. Modo CPU puro.")
    return ACELERADOR_GPU

# Activamos la aceleración gráfica al inicio del programa
ACELERADOR_GPU = configurar_aceleracion_grafica(habilitar=True)

# Nombre del archivo que contiene el mapa de calles en formato GraphML
ARCHIVO_GRAPHML = os.path.join(BASE_DIR, "MapeoCallesCiudad.graphml")
if not os.path.exists(ARCHIVO_GRAPHML):
    ARCHIVO_GRAPHML = "MapeoCallesCiudad.graphml"

# Cargamos el grafo desde el archivo GraphML
try:
    print(f"Cargando {ARCHIVO_GRAPHML}...")
    G = ox.load_graphml(ARCHIVO_GRAPHML)
    print(f"  Grafo cargado: {G.number_of_nodes()} nodos, {G.number_of_edges()} aristas")
except Exception as e:
    print(f"  ERROR: {ARCHIVO_GRAPHML} no encontrado o error al parsear GraphML:\n{e}")
    raise

# Aseguramos que el grafo tenga CRS definido antes de proyectar (por defecto WGS84 EPSG:4326)
if 'crs' not in G.graph or not G.graph['crs']:
    G.graph['crs'] = 'epsg:4326'

# --- Reproyección a UTM y recálculo de 'length' ---
# El grafo viene con coordenadas geográficas (latitud, longitud).
# Para trabajar con distancias en metros, lo transformamos a un sistema de
# coordenadas métrico: UTM zona 17S (EPSG:32717) que corresponde a la región de Ecuador.
G = ox.project_graph(G, to_crs='epsg:32717')
print("  Grafo reproyectado a EPSG:32717 (metros)")

# Recorremos todas las aristas (calles) para calcular o validar tres propiedades importantes:
#   length       -> longitud real en metros.
#   speed_kph    -> velocidad máxima en km/h según el tipo de vía o atributo del grafo.
#   travel_time  -> tiempo de recorrido en segundos.
n_con_geom = 0   # aristas con geometría real (forma de la calle)
n_sin_geom = 0   # aristas sin geometría (se usa distancia en línea recta o precalculada)
n_paralelas = 0  # aristas paralelas entre el mismo par de nodos
keys_vistos = set()

for u, v, key, data in G.edges(keys=True, data=True):

    # Detectar aristas paralelas (calle de varios carriles representada como varias aristas)
    par = (u, v)
    if par in keys_vistos:
        n_paralelas += 1
    keys_vistos.add(par)

    # Longitud: si tiene geometría proyectada calculamos su longitud real métrica;
    # si ya tiene length numérico en metros en el grafo lo conservamos; si no, euclidiano
    if 'geometry' in data and data['geometry'] is not None:
        data['length'] = float(data['geometry'].length)
        n_con_geom += 1
    elif 'length' in data and data['length'] is not None:
        try:
            data['length'] = float(data['length'])
        except (ValueError, TypeError):
            x1, y1 = G.nodes[u]['x'], G.nodes[u]['y']
            x2, y2 = G.nodes[v]['x'], G.nodes[v]['y']
            data['length'] = ((x2-x1)**2 + (y2-y1)**2) ** 0.5
        n_sin_geom += 1
    else:
        x1, y1 = G.nodes[u]['x'], G.nodes[u]['y']
        x2, y2 = G.nodes[v]['x'], G.nodes[v]['y']
        data['length'] = ((x2-x1)**2 + (y2-y1)**2) ** 0.5
        n_sin_geom += 1

    # Velocidad: si el grafo ya trae speed_kph lo respetamos; de lo contrario calculamos
    vel = None
    if 'speed_kph' in data and data['speed_kph'] is not None:
        try:
            vel = float(data['speed_kph'])
        except (ValueError, TypeError):
            vel = None
    if vel is None:
        tipo = data.get('highway', '')
        if isinstance(tipo, list): tipo = tipo[0]
        vel = 50.0 if tipo in ['primary', 'secondary', 'trunk'] else 30.0
    data['speed_kph'] = vel

    # Tiempo de viaje: si ya está en el grafo lo respetamos; si no: length/vel
    tt = None
    if 'travel_time' in data and data['travel_time'] is not None:
        try:
            tt = float(data['travel_time'])
        except (ValueError, TypeError):
            tt = None
    if tt is None:
        tt = (data['length'] / 1000.0 / vel) * 3600.0 if vel > 0 else 0.0
    data['travel_time'] = tt

print(f"  Aristas con geometría real : {n_con_geom}")
print(f"  Aristas con fallback euclidiano: {n_sin_geom}")
print(f"  Aristas paralelas detectadas   : {n_paralelas}")

# Verificación: mostramos 3 aristas como ejemplo
print("\n  Muestra de 3 aristas (verificación):")
for i, (u, v, key, data) in enumerate(G.edges(keys=True, data=True)):
    if i >= 3: break
    print(f"    ({u}→{v} key={key}) "
          f"length={data.get('length'):.2f}m  "
          f"speed={data.get('speed_kph')}km/h  "
          f"travel_time={data.get('travel_time'):.2f}s")

print("  Longitudes de aristas recalculadas en metros reales")

# Ahora identificamos los nodos especiales: clientes, estación (base de los camiones)
# y relleno sanitario (vertedero). Para ello leemos el atributo 'tipo_nodo' del grafo.
# Primero identificamos estación y relleno sanitario
lista_estaciones = []
lista_rellenos = []
id_estacion = None
id_relleno = None

for nodo, data in G.nodes(data=True):
    t = str(data.get('tipo_nodo', '')).lower().strip()
    if t in ['estacion', 'deposito', 'base']:
        lista_estaciones.append(nodo)
        id_estacion = nodo
    elif t in ['relleno', 'vertedero', 'botadero']:
        lista_rellenos.append(nodo)
        id_relleno = nodo

# Si hay más de una estación o relleno, nos quedamos con el último encontrado
if len(lista_estaciones) == 0:
    print("  AVISO: ningún nodo tiene tipo_nodo='estacion' — se usará fallback")
elif len(lista_estaciones) > 1:
    print(f"  ADVERTENCIA: {len(lista_estaciones)} nodos marcados como estación: {lista_estaciones}")
    print(f"  Se usará el último encontrado: {id_estacion}")
else:
    print(f"  Estación encontrada : nodo {id_estacion}")

if len(lista_rellenos) == 0:
    print("  AVISO: ningún nodo tiene tipo_nodo='relleno' — se usará fallback")
elif len(lista_rellenos) > 1:
    print(f"  ADVERTENCIA: {len(lista_rellenos)} nodos marcados como relleno: {lista_rellenos}")
    print(f"  Se usará el último encontrado: {id_relleno}")
else:
    print(f"  Relleno sanitario encontrado: nodo {id_relleno}")

# Si no se encontró estación o relleno en el grafo, usamos coordenadas de respaldo proyectadas a UTM
trans_fallback = Transformer.from_crs("epsg:4326", "epsg:32717", always_xy=True)

if id_estacion is None:
    lon_est, lat_est = -78.9814250, -2.8758464
    x_est, y_est = trans_fallback.transform(lon_est, lat_est)
    id_estacion = ox.distance.nearest_nodes(G, x_est, y_est)
    print(f"  AVISO: estación no encontrada en grafo — usando fallback coordenadas")
    print(f"  Fallback estación → nodo {id_estacion} (lon={lon_est}, lat={lat_est})")
else:
    print(f"  Estación confirmada por tipo_nodo: nodo {id_estacion}")

if id_relleno is None:
    lon_rel, lat_rel = -78.930210, -2.965480
    x_rel, y_rel = trans_fallback.transform(lon_rel, lat_rel)
    id_relleno = ox.distance.nearest_nodes(G, x_rel, y_rel)
    print(f"  AVISO: relleno no encontrado en grafo — usando fallback coordenadas")
    print(f"  Fallback relleno → nodo {id_relleno} (lon={lon_rel}, lat={lat_rel})")
else:
    print(f"  Relleno confirmado por tipo_nodo: nodo {id_relleno}")

# TODOS los nodos del grafo (excepto estación y relleno) son puntos de recolección
nodos_clientes = []   # lista de IDs de todos los nodos que son clientes
dict_demandas = {}    # diccionario: ID_cliente -> kg de basura
n_demanda_cero = 0
n_demanda_error = 0

for nodo, data in G.nodes(data=True):
    if nodo == id_estacion or nodo == id_relleno:
        continue
    raw = data.get('demanda_kg', None)
    try:
        valor = float(raw) if raw is not None else 0.0
    except (TypeError, ValueError):
        valor = 0.0
        n_demanda_error += 1
    nodos_clientes.append(nodo)
    dict_demandas[nodo] = valor
    if valor == 0.0:
        n_demanda_cero += 1

print(f"  Clientes con demanda_kg = 0  : {n_demanda_cero}")
print(f"  Clientes con demanda_kg inválida (forzada a 0): {n_demanda_error}")
print(f"  Clientes con demanda válida  : {len(nodos_clientes) - n_demanda_cero - n_demanda_error}")
print(f"  Demanda total inicial (antes de Celda 2): {sum(dict_demandas.values()):.2f} kg")

# ------------------------------------------------------------
# PARADAS = SOLO ESQUINAS (propuesta de parámetros 2.7: "partes iguales entre las esquinas")
# Esquina = nodo donde confluyen 3 o más calles (street_count >= 3). Los demás nodos (de paso, finales de
# calle) siguen formando parte de la RED por la que circula el camión, pero ya no son paradas ni reciben basura.
# ------------------------------------------------------------
SOLO_ESQUINAS      = True
MIN_CALLES_ESQUINA = 3

def _es_esquina_nodo(n):
    sc = G.nodes[n].get('street_count', None)
    try:
        if sc is not None:
            return int(float(sc)) >= MIN_CALLES_ESQUINA
    except (TypeError, ValueError):
        pass
    vec = (set(G.successors(n)) | set(G.predecessors(n))) - {n}
    return len(vec) >= MIN_CALLES_ESQUINA

if SOLO_ESQUINAS:
    _n_antes_esq = len(nodos_clientes)
    nodos_clientes = [n for n in nodos_clientes if _es_esquina_nodo(n)]
    dict_demandas = {n: dict_demandas[n] for n in nodos_clientes}
    print(f"  Paradas = solo esquinas (>= {MIN_CALLES_ESQUINA} calles): {len(nodos_clientes)} de {_n_antes_esq} nodos "
          f"({len(nodos_clientes)/max(_n_antes_esq,1)*100:.1f}%)")

# (antes) No eliminar ni reducir nodos. Todos los nodos del grafo eran puntos de recolección.
# clientes_con_demanda_positiva = [c for c in nodos_clientes if dict_demandas.get(c, 0) > 0]
# if len(clientes_con_demanda_positiva) > 0 and len(clientes_con_demanda_positiva) < len(nodos_clientes):
#     print(f"\n  [FILTRO DE CLIENTES ACTIVOS]")
#     print(f"  Se detectaron {len(clientes_con_demanda_positiva)} clientes con demanda asignada > 0.")
#     print(f"  Se omiten {n_demanda_cero} nodos que corresponden a esquinas viales de tránsito sin demanda.")
#     nodos_clientes = clientes_con_demanda_positiva
#     dict_demandas = {c: dict_demandas[c] for c in nodos_clientes}

TOTAL_ARISTAS_GRAFO = G.number_of_edges()   # nos servirá para el motor adaptativo
print(f"  Clientes originales (todos los nodos): {len(nodos_clientes)}")

# ============================================================
# [OPT-1] Verificación de accesibilidad con Dijkstra global
# ============================================================
# Aquí comprobamos que cada cliente sea realmente accesible desde la estación y el relleno,
# y que se pueda volver. En un grafo dirigido (calles de un solo sentido) no siempre
# hay camino de ida y vuelta. Si algún cliente no es accesible, lo excluimos del problema.
# La versión anterior hacía 4 cálculos de ruta por cada cliente (muy lento). Ahora hacemos
# solo 4 cálculos globales con el algoritmo de Dijkstra desde cada punto clave y desde
# el grafo invertido (para simular "hacia" el punto).
print("Verificando accesibilidad de clientes en grafo dirigido...")
inalcanzables = []
razon_exclusion = {}

print("  Pre-calculando alcanzabilidad global (4 Dijkstra totales)...")
# Grafo invertido: todas las calles al revés. Si existe ruta desde A hasta B en G_rev,
# significa que en el grafo original hay ruta desde B hasta A.
G_rev = G.reverse(copy=False)

# Desde relleno y estación hacia todos los demás nodos
_dist_desde_relleno  = nx.single_source_dijkstra_path_length(G,     id_relleno,  weight='length')
_dist_desde_estacion = nx.single_source_dijkstra_path_length(G,     id_estacion, weight='length')
# Hacia relleno y estación (usando el grafo invertido)
_dist_hacia_relleno  = nx.single_source_dijkstra_path_length(G_rev, id_relleno,  weight='length')
_dist_hacia_estacion = nx.single_source_dijkstra_path_length(G_rev, id_estacion, weight='length')

_acc_desde_relleno  = set(_dist_desde_relleno.keys())
_acc_desde_estacion = set(_dist_desde_estacion.keys())
_acc_hacia_relleno  = set(_dist_hacia_relleno.keys())
_acc_hacia_estacion = set(_dist_hacia_estacion.keys())

# Evaluamos cada cliente contra estos 4 conjuntos
for c in nodos_clientes:
    motivos = []
    if c not in _acc_desde_relleno:  motivos.append("relleno→cliente sin ruta")
    if c not in _acc_hacia_relleno:  motivos.append("cliente→relleno sin ruta")
    if c not in _acc_desde_estacion: motivos.append("estacion→cliente sin ruta")
    if c not in _acc_hacia_estacion: motivos.append("cliente→estacion sin ruta")
    if motivos:
        inalcanzables.append(c)
        razon_exclusion[c] = motivos

if inalcanzables:
    print(f"  ATENCIÓN: {len(inalcanzables)} clientes inalcanzables. Serán excluidos.")
    print(inalcanzables)
    print(f"  Desglose de motivos:")
    conteo_motivos = defaultdict(int)
    for motivos in razon_exclusion.values():
        for m in motivos:
            conteo_motivos[m] += 1
    for motivo, cnt in sorted(conteo_motivos.items(), key=lambda x: -x[1]):
        print(f"    {cnt:4d} clientes — {motivo}")
    # Excluimos a esos clientes del problema
    nodos_clientes = [c for c in nodos_clientes if c not in inalcanzables]
    dict_demandas = {c: v for c, v in dict_demandas.items() if c not in inalcanzables}
else:
    print(f"  Todos los {len(nodos_clientes)} clientes son alcanzables desde estación y relleno")

print(f"  Clientes operativos tras filtro: {len(nodos_clientes)}")

# ============================================================
# COMPACTACIÓN OPERATIVA
# ============================================================
# A veces hay puntos de recolección muy juntos (ej. dos lados de una misma calle)
# o callejones sin salida donde el camión debe entrar y salir por el mismo lugar.
# Para simplificar el problema, fusionamos esos puntos en uno solo que represente
# a todo el grupo. La demanda total se suma y se asigna al nodo representante.
# Esto se hace en dos fases: callejones (hojas del grafo) y lados de calle.

def identificar_callejones(G, clientes, depositos, vertederos, matriz=None, umbral_metros=80):
    """
    Detecta clientes en callejones sin salida (grado de acceso 1).
    Solo se compactan si:
    1. Comparten el mismo nombre de calle con su nodo vecino.
    2. La distancia en ambos sentidos es <= umbral_metros (80 m).
    """
    no_fijos = set(depositos) | set(vertederos)
    padre_directo = {}
    for c in clientes:
        if c in no_fijos: continue
        pred = set(G.predecessors(c))
        suc = set(G.successors(c))
        padre_cand = None
        if len(pred) == 1 and len(suc) == 1 and pred == suc:
            padre_cand = next(iter(pred))
        elif len(pred) == 0 and len(suc) == 1:
            padre_cand = next(iter(suc))
        elif len(pred) == 1 and len(suc) == 0:
            padre_cand = next(iter(pred))

        if padre_cand is not None and padre_cand not in no_fijos:
            calles_c = _nombres_calles(G, c)
            calles_p = _nombres_calles(G, padre_cand)
            # Solo si pertenecen a la misma calle
            if calles_c and calles_p and (calles_c & calles_p):
                # Distancia <= umbral_metros
                if matriz is not None:
                    d_cp = matriz.get_distance(c, padre_cand)
                    d_pc = matriz.get_distance(padre_cand, c)
                else:
                    try:
                        d_cp = nx.shortest_path_length(G, c, padre_cand, weight='length')
                        d_pc = nx.shortest_path_length(G, padre_cand, c, weight='length')
                    except (nx.NetworkXNoPath, nx.NodeNotFound):
                        d_cp = d_pc = float('inf')

                if d_cp <= umbral_metros and d_pc <= umbral_metros:
                    padre_directo[c] = padre_cand

    mapa_final = {}
    for hoja in padre_directo:
        actual = padre_directo[hoja]
        visitados = {hoja}
        while actual in padre_directo and actual not in visitados:
            visitados.add(actual)
            sig = padre_directo[actual]
            if matriz is not None:
                d1 = matriz.get_distance(hoja, sig)
                d2 = matriz.get_distance(sig, hoja)
            else:
                try:
                    d1 = nx.shortest_path_length(G, hoja, sig, weight='length')
                    d2 = nx.shortest_path_length(G, sig, hoja, weight='length')
                except:
                    d1 = d2 = float('inf')
            calles_h = _nombres_calles(G, hoja)
            calles_s = _nombres_calles(G, sig)
            if d1 <= umbral_metros and d2 <= umbral_metros and (calles_h & calles_s):
                actual = sig
            else:
                break
        mapa_final[hoja] = actual
    return mapa_final

def _nombres_calles(G, nodo):
    """
    Obtiene el conjunto de nombres de calle asociados a un nodo.
    Filtra valores nulos, vacíos o 'nan'.
    """
    nombres = set()
    for _, _, data in list(G.edges(nodo, data=True)) + list(G.in_edges(nodo, data=True)):
        name = data.get("name")
        if name is None:
            continue
        if isinstance(name, list):
            for x in name:
                if x is not None:
                    s = str(x).strip()
                    if s and s.lower() != 'nan':
                        nombres.add(s)
        else:
            s = str(name).strip()
            if s and s.lower() != 'nan':
                nombres.add(s)
    return nombres

def identificar_lados_calle(G, clientes, matriz, umbral_metros=80, excluir=None):
    """
    Agrupa clientes por proximidad (<= umbral_metros) ÚNICAMENTE si pertenecen
    a la misma calle.
    Garantiza:
    1. Que cada cliente compactado comparta la misma calle con su representante.
    2. Que la distancia de red en ambos sentidos entre el cliente y su representante
       sea estrictamente <= umbral_metros (80 m).
    3. Que no se agrupen clientes de calles diferentes bajo ninguna circunstancia.
    """
    excluir = set(excluir or [])
    cli_set = [c for c in clientes if c not in excluir]

    cli_a_calles = {c: (_nombres_calles(G, c) if c in G.nodes else set())
                    for c in cli_set}

    n_con_nombre = sum(1 for nombres in cli_a_calles.values() if nombres)
    n_sin_nombre = len(cli_set) - n_con_nombre
    print(f"    Nodos con nombre de calle identificado: {n_con_nombre}")
    print(f"    Nodos sin nombre de calle (no compactables): {n_sin_nombre}")

    calle_a_cli = defaultdict(list)
    for c, nombres in cli_a_calles.items():
        for n in nombres:
            calle_a_cli[n].append(c)

    print(f"    Calles únicas encontradas             : {len(calle_a_cli)}")
    print(f"    Calles con más de un cliente          : {sum(1 for m in calle_a_cli.values() if len(m) > 1)}")

    asignado = {}  # cliente -> representante
    grupos = defaultdict(list)  # rep -> [miembros]

    # Procesar calles de mayor a menor densidad
    calles_ordenadas = sorted(calle_a_cli.keys(), key=lambda k: len(calle_a_cli[k]), reverse=True)

    for calle in calles_ordenadas:
        miembros = [c for c in calle_a_cli[calle] if c not in asignado]
        if len(miembros) < 2:
            continue

        # Ordenar miembros por grado decreciente para priorizar nodos más conectados como representantes
        miembros.sort(key=lambda x: (G.degree(x), x), reverse=True)

        for rep in miembros:
            if rep in asignado:
                continue

            xa, ya = G.nodes[rep]['x'], G.nodes[rep]['y']
            candidatos_fusion = []

            for cand in miembros:
                if cand == rep or cand in asignado:
                    continue
                # NUEVO: Solo compactar si el representante es una esquina (grado >= 3)
                if G.degree(rep) < 3:
                    continue
                # Verificar estricto: ambos deben tener la calle actual en sus calles registradas
                if calle not in cli_a_calles[cand] or calle not in cli_a_calles[rep]:
                    continue

                xb, yb = G.nodes[cand]['x'], G.nodes[cand]['y']
                # Pre-filtro euclidiano rápido
                if abs(xa - xb) > umbral_metros or abs(ya - yb) > umbral_metros:
                    continue
                if ((xa - xb)**2 + (ya - yb)**2)**0.5 > umbral_metros:
                    continue

                # Distancia en grafo en ambos sentidos
                d_rc = matriz.get_distance(rep, cand)
                d_cr = matriz.get_distance(cand, rep)
                if d_rc <= umbral_metros and d_cr <= umbral_metros:
                    candidatos_fusion.append(cand)

            if candidatos_fusion:
                asignado[rep] = rep
                grupos[rep].append(rep)
                for cand in candidatos_fusion:
                    asignado[cand] = rep
                    grupos[rep].append(cand)

    resultado = {c: rep for c, rep in asignado.items() if c != rep}

    # Verificación estricta de las compactaciones laterales
    errores_distancia = 0
    errores_calle = 0
    for c, rep in resultado.items():
        calles_comunes = cli_a_calles[c] & cli_a_calles[rep]
        if not calles_comunes:
            errores_calle += 1
        d1 = matriz.get_distance(c, rep)
        d2 = matriz.get_distance(rep, c)
        if d1 > umbral_metros or d2 > umbral_metros:
            errores_distancia += 1

    print(f"    Compactaciones laterales generadas    : {len(resultado)}")
    print(f"    Validación misma calle                : {'OK (0 errores)' if errores_calle == 0 else f'ERROR ({errores_calle} pares)'}")
    print(f"    Validación distancia <= {umbral_metros}m          : {'OK (0 errores)' if errores_distancia == 0 else f'ERROR ({errores_distancia} pares)'}")

    if errores_calle > 0 or errores_distancia > 0:
        raise ValueError(f"Fallo en validación de compactación: {errores_calle} en calles distintas, {errores_distancia} superan {umbral_metros}m")

    return resultado

# [OPT-5] Compresión de caminos en resolución de callejones y lados
def _resolver_destino_compresion(c, callejones, lados, G, matriz, umbral_metros=80):
    """
    Dado un cliente 'c', sigue la cadena de callejones y luego lados
    hasta encontrar el nodo final que lo representa.
    Verifica que la asignación final respete estrictamente <= 80m y la misma calle.
    """
    dest = c
    visitados = set()
    while dest in callejones and dest not in visitados:
        visitados.add(dest)
        dest = callejones[dest]
    visitados2 = set()
    while dest in lados and dest not in visitados2:
        visitados2.add(dest)
        dest = lados[dest]

    # Verificación final de seguridad: dest debe cumplir con misma calle y <= umbral_metros
    if dest != c:
        calles_c = _nombres_calles(G, c)
        calles_d = _nombres_calles(G, dest)
        if not (calles_c & calles_d):
            return c  # Revertir si no comparten calle
        if matriz.get_distance(c, dest) > umbral_metros or matriz.get_distance(dest, c) > umbral_metros:
            return c  # Revertir si supera la distancia estipulada

    return dest

def compactar_clientes_operativos(G, nodos_clientes, dict_demandas, matriz,
                                   depositos, vertederos,
                                   umbral_lados_metros=80, verbose=True):
    """
    Orquesta el proceso completo de compactación por proximidad:
    1. Identifica callejones que cumplan <= 80m y misma calle.
    2. Identifica puntos laterales muy cercanos que cumplan <= 80m y misma calle.
    3. Para cada cliente original, calcula su representante garantizando <= 80m y misma calle.
    4. Consolida demandas en los representantes.
    5. Realiza auditoría exhaustiva: cero violaciones de calle ni distancia.
    """
    clientes_orig = list(nodos_clientes)
    callejones = identificar_callejones(G, clientes_orig, depositos, vertederos,
                                        matriz=matriz, umbral_metros=umbral_lados_metros)
    if verbose: print(f"  Callejones detectados (misma calle y <= {umbral_lados_metros}m): {len(callejones)}")
    lados = identificar_lados_calle(G, clientes_orig, matriz,
                                     umbral_metros=umbral_lados_metros,
                                     excluir=set(callejones.keys()))
    if verbose: print(f"  Compactaciones laterales (misma calle y <= {umbral_lados_metros}m): {len(lados)}")

    callejones_mut = dict(callejones)
    lados_mut = dict(lados)

    mapa_c2p = {}
    for c in clientes_orig:
        dest = _resolver_destino_compresion(c, callejones_mut, lados_mut, G, matriz, umbral_lados_metros)
        mapa_c2p[c] = dest

    mapa_p2c = defaultdict(list)
    for c, p in mapa_c2p.items():
        mapa_p2c[p].append(c)

    dem_comp = {p: round(sum(dict_demandas.get(c, 0) for c in ms), 2)
                for p, ms in mapa_p2c.items()}
    for n, kg in dem_comp.items():
        G.nodes[n]['demanda_kg'] = kg
    nodos_comp = sorted(mapa_p2c.keys())

    # Auditoría estricta final de todas las fusiones
    infracciones_calle = 0
    infracciones_dist = 0
    for c, p in mapa_c2p.items():
        if c != p:
            cc = _nombres_calles(G, c)
            cp = _nombres_calles(G, p)
            if not (cc & cp):
                infracciones_calle += 1
            if matriz.get_distance(c, p) > umbral_lados_metros or matriz.get_distance(p, c) > umbral_lados_metros:
                infracciones_dist += 1

    if verbose:
        n_o = len(clientes_orig); n_c = len(nodos_comp)
        print(f"  Compactación final: {n_o} → {n_c} (-{n_o-n_c}, {(n_o-n_c)/n_o*100:.1f}%)")
        print(f"  Auditoría de compactación:")
        print(f"    - Nodos fusionados en distinta calle   : {infracciones_calle} (Requisito: 0)")
        print(f"    - Nodos fusionados a > {umbral_lados_metros} metros       : {infracciones_dist} (Requisito: 0)")

    if infracciones_calle > 0 or infracciones_dist > 0:
        raise ValueError(f"Violación de restricciones de compactación: {infracciones_calle} en calles distintas, {infracciones_dist} a > {umbral_lados_metros}m")

    return {"nodos_clientes": nodos_comp, "dict_demandas": dem_comp,
            "mapa_c2p": dict(mapa_c2p), "mapa_p2c": dict(mapa_p2c),
            "clientes_originales": clientes_orig}

# Guardamos una copia del grafo cargado y reproyectado en la carpeta de resultados
ox.save_graphml(G, os.path.join(DIR_RESULTADOS, "prueba_grafo.graphml"))
print(f"  Se guardó prueba_grafo.graphml en {DIR_RESULTADOS}")

# ============================================================
# CELDA 2: BASURA TOTAL POR PARROQUIA (propuesta_parametros_comunes.md, sección 2)
# ============================================================
# Se calcula CUÁNTA basura produce cada parroquia en UN día (población x GPC).
# El reparto a las zonas EMAC y a los nodos se hace DESPUÉS de la compactación (Celda 2.6).
print("\n" + "=" * 70)
print("  CELDA 2: BASURA TOTAL POR PARROQUIA (población x GPC)")
print("=" * 70)

# ---------------- PARÁMETROS QUE PUEDES CAMBIAR ----------------
GENERACION_PER_CAPITA_DIA_KG = _P('gpc_kg_hab_dia', 0.566)   # 2.4: EMAC base 2023 (B = 361,476 x 0.566 = 204.6 t/día). Antes: 0.576
TOTAL_OBJETIVO_T = _P('total_objetivo_t', None)            # None = usar el modelo. Ej.: 224.0 -> reescala para que el total urbano sea 224 t/día
DIAS_PRIMER_DIA = _P('dias_primer_dia', 3)             # 2.8: lunes (LMV) o martes (MJS) acumulan 3 días de basura
DIAS_OTRO_DIA = _P('dias_otro_dia', 2)             # 2.8: los demás días acumulan 2 días (se usan en la Celda 2.6 y en las corridas)
MODO_REPARTO_PARROQUIA = 'uniforme'    # 'uniforme'  : partes iguales entre las esquinas (2.7)
                                       # 'ponderado' : proporcional al nº de puntos originales que absorbió cada esquina
# ----------------------------------------------------------------

# Población urbana: INEC Censo 2022 (596,101) x 60.64 % urbano (Cuenca Cómo Vamos 2025, Eje Demografía)
POBLACION_URBANA_TOTAL = _P('poblacion_cantonal', 596101.0) * _P('proporcion_urbana', 0.6064)   # 361,476 hab

# Densidad (hab/ha) por parroquia: Dirección de Planificación Territorial, 2024 (Eje Demografía, tablas 1.1 y 1.2)
DENSIDAD_PARROQUIA = {
    'CANARIBAMBA': 105.0, 'EL VECINO': 89.0, 'GIL RAMIREZ DAVALOS': 88.0, 'TOTORACOCHA': 87.0,
    'SAN BLAS': 72.0, 'YANUNCAY': 67.0, 'BELLAVISTA': 66.0, 'EL SAGRARIO': 63.0, 'SUCRE': 61.0,
    'EL BATAN': 57.0, 'SAN SEBASTIAN': 55.0, 'MONAY': 46.0, 'HUAYNA CAPAC': 42.0,
    'HERMANO MIGUEL': 33.0, 'MACHANGARA': 24.0
}
# Áreas oficiales (m²) de la capa ide:limites_parroquias_urbanas (IDE GAD Municipal de Cuenca)
AREAS_PARROQUIA_M2 = {
    'SUCRE': 2612521.75, 'CANARIBAMBA': 1136077.15, 'SAN BLAS': 1227436.20, 'TOTORACOCHA': 3393125.04,
    'EL VECINO': 3279714.78, 'EL SAGRARIO': 747707.36, 'GIL RAMIREZ DAVALOS': 622984.75,
    'MACHANGARA': 14694547.39, 'HERMANO MIGUEL': 6561175.77, 'BELLAVISTA': 5353510.66,
    'SAN SEBASTIAN': 9441008.97, 'EL BATAN': 3392962.77, 'YANUNCAY': 10609196.86,
    'HUAYNA CAPAC': 3720336.41, 'MONAY': 4891958.79
}

# Población por parroquia ~ densidad x área, reescalada para sumar la población urbana del censo
_suma_dens_area = sum(DENSIDAD_PARROQUIA[p] * (AREAS_PARROQUIA_M2[p] / 10000.0) for p in DENSIDAD_PARROQUIA)
poblacion_por_parroquia = {
    p: POBLACION_URBANA_TOTAL * (DENSIDAD_PARROQUIA[p] * (AREAS_PARROQUIA_M2[p] / 10000.0) / _suma_dens_area)
    for p in DENSIDAD_PARROQUIA
}

# Todo nodo cliente debe tener una parroquia válida (si no, la del nodo válido más cercano)
from scipy.spatial import cKDTree
_validos = [n for n in G.nodes if str(G.nodes[n].get('parroquia', '')).strip().upper() in DENSIDAD_PARROQUIA]
_tree_par = cKDTree([(G.nodes[n]['x'], G.nodes[n]['y']) for n in _validos])
for n in nodos_clientes:
    p_act = str(G.nodes[n].get('parroquia', '')).strip().upper()
    if p_act not in DENSIDAD_PARROQUIA:
        _, k = _tree_par.query((G.nodes[n]['x'], G.nodes[n]['y']))
        p_act = str(G.nodes[_validos[k]]['parroquia']).strip().upper()
    G.nodes[n]['parroquia'] = p_act


# --- Basura domiciliaria por parroquia (kg de UN día de generación) ---
# Propuesta de parámetros comunes 2.5-2.6: B = población x GPC, repartida entre parroquias por densidad x área.
# La propuesta NO incluye basura no domiciliaria (POIs, mercados, etc.) en el modelo base: no se consulta OSM.
dom_parroquia_kg = {p: poblacion_por_parroquia[p] * GENERACION_PER_CAPITA_DIA_KG for p in DENSIDAD_PARROQUIA}
total_parroquia_kg = dict(dom_parroquia_kg)
_total_modelo = sum(total_parroquia_kg.values())
if TOTAL_OBJETIVO_T is not None:
    _f = TOTAL_OBJETIVO_T * 1000.0 / _total_modelo
    total_parroquia_kg = {p: v * _f for p, v in total_parroquia_kg.items()}
    print(f"\n  Reescalado a total objetivo {TOTAL_OBJETIVO_T:.1f} t/día (factor {_f:.3f})")

print(f"  GPC = {GENERACION_PER_CAPITA_DIA_KG} kg/hab/día | población urbana = {POBLACION_URBANA_TOTAL:,.0f} hab")
print("\n  " + "-" * 56)
print(f"  {'Parroquia':22s}{'Hab. est.':>11s}{'t/día':>10s}")
for p in sorted(total_parroquia_kg, key=lambda x: -total_parroquia_kg[x]):
    print(f"  {p:22s}{poblacion_por_parroquia[p]:11,.0f}{total_parroquia_kg[p]/1000:10.2f}")
print(f"  {'TOTAL ZONA URBANA':22s}{POBLACION_URBANA_TOTAL:11,.0f}{sum(total_parroquia_kg.values())/1000:10.2f}")
print("  " + "-" * 56)

# Marcador temporal: la compactación solo necesita saber QUÉ nodos hay; la demanda real se asigna en la Celda 2.6.
dict_demandas = {n: 1.0 for n in nodos_clientes}   # (1.0 por nodo => tras compactar = nº de puntos fusionados)

# ============================================================
# CELDA 2.5: Compactación Operativa (Fusión de puntos cercanos)
# ============================================================
print("\n" + "="*70)
print("  COMPACTACIÓN OPERATIVA (Fusión de puntos cercanos en la misma calle y callejones)")
print("="*70)

UMBRAL_COMPACTACION_METROS = 80   # distancia máxima para considerar dos puntos en el mismo lado

class MatrizWrapper:
    """
    Pequeña clase que almacena distancias calculadas para no repetir el mismo cálculo.
    Es segura para usar en múltiples hilos (thread-safe).
    """
    def __init__(self, G):
        self.G = G
        self.cache = {}
        self._lock = threading.Lock()
    def get_distance(self, a, b):
        key = (a, b)
        with self._lock:
            if key in self.cache: return self.cache[key]
        try:
            d = nx.shortest_path_length(self.G, a, b, weight='length')
        except nx.NetworkXNoPath:
            d = float('inf')
        except nx.NodeNotFound:
            d = float('inf')
            print(f"  ADVERTENCIA: nodo no encontrado en grafo al calcular distancia {a}→{b}")
        with self._lock: self.cache[key] = d
        return d

matriz_comp = MatrizWrapper(G)
res = compactar_clientes_operativos(
    G, nodos_clientes, dict_demandas, matriz_comp,
    [id_estacion], [id_relleno], UMBRAL_COMPACTACION_METROS, True)

nodos_clientes  = res["nodos_clientes"]
dict_demandas   = res["dict_demandas"]
mapa_c2p        = res["mapa_c2p"]
mapa_p2c        = res["mapa_p2c"]
clientes_orig_  = res["clientes_originales"]
set_clientes    = set(nodos_clientes)

demanda_total = sum(dict_demandas.values())
demanda_orig  = sum(dict_demandas.get(c, 0) for c in clientes_orig_)

# Verificaciones de que la compactación no ha perdido clientes ni demanda
clientes_sin_mapeo = [c for c in clientes_orig_ if c not in mapa_c2p]
clientes_sin_padre = [c for c in nodos_clientes if c not in mapa_p2c]

print(f"  Clientes originales ingresados : {len(clientes_orig_)}")
print(f"  Clientes operativos compactados: {len(nodos_clientes)} | "
      f"Demanda: {demanda_total:.2f} kg")
print(f"  Umbral de compactación usado   : {UMBRAL_COMPACTACION_METROS} m")

if clientes_sin_mapeo:
    print(f"  ADVERTENCIA: {len(clientes_sin_mapeo)} clientes sin mapeo en mapa_c2p")
else:
    print(f"  Todos los {len(clientes_orig_)} clientes originales tienen mapeo correcto")

if clientes_sin_padre:
    print(f"  ADVERTENCIA: {len(clientes_sin_padre)} nodos operativos sin entradas en mapa_p2c")
else:
    print(f"  Todos los {len(nodos_clientes)} nodos operativos tienen clientes asignados")

if abs(demanda_total - demanda_orig) > 0.1:
    print(f"  ADVERTENCIA: demanda no se conservó — "
          f"original={demanda_orig:.2f} kg, actual={demanda_total:.2f} kg")
else:
    print(f"  Demanda conservada correctamente tras compactación")

# ============================================================
# CELDA 2.6: ZONA EMAC DE CADA NODO + REPARTO (PARROQUIA, ZONA) -> NODOS COMPACTADOS
# ============================================================
print("\n" + "=" * 70)
print("  CELDA 2.6: ZONAS EMAC Y REPARTO (PARROQUIA, ZONA) → ESQUINAS COMPACTADAS")
print("=" * 70)
import unicodedata
from shapely.ops import unary_union

# Archivos de entrada (en la misma carpeta que este script)
ARCHIVO_ZONAS      = os.path.join(BASE_DIR, "zonas_emac.geojson")              # obligatorio (EMAC)
ARCHIVO_PARROQUIAS = next((os.path.join(BASE_DIR, f) for f in ("limites_parroquias_urbanas.geojson", "limites_parroquias_urbanas.json")
                           if os.path.exists(os.path.join(BASE_DIR, f))),
                          os.path.join(BASE_DIR, "limites_parroquias_urbanas.geojson"))   # opcional (IDE Cuenca)

# Qué hacer con la parte de cada parroquia que NO tiene zona EMAC (≈ 4.6 km², 6.4 %):
#   'normalizar': la basura de la parroquia se reparte entre las zonas según el área parroquia∩zona dividida entre el
#                 área de la parroquia QUE SÍ TIENE ZONA. Es como se calculó la tabla de referencia (suma 204.60 t/día).
#   'excluir'   : se divide entre el área COMPLETA de la parroquia; lo no cubierto se pierde (≈ 11 t/día menos).
# DECISIÓN PENDIENTE con el docente; la que se use debe ser la misma en todos los grupos.
REPARTO_NO_CUBIERTO = 'normalizar'
assert REPARTO_NO_CUBIERTO in ('normalizar', 'excluir')

# Referencia de la propuesta (propuesta_zonas.md, sección 4): t/día por zona
REF_ZONA_TDIA = {1: 23.69, 2: 28.17, 3: 30.07, 4: 15.42, 5: 28.71, 6: 31.03, 7: 30.56, 8: 16.95}

# Tras la compactación, dict_demandas vale "nº de puntos originales que absorbió cada esquina"
n_fusionados = {n: int(round(v)) for n, v in dict_demandas.items()}

# --- Zonas de recolección de la EMAC ---
if not os.path.exists(ARCHIVO_ZONAS):
    raise FileNotFoundError(f"Falta {ARCHIVO_ZONAS}. Copia zonas_emac.geojson junto a este script.")
zonas_gdf = gpd.read_file(ARCHIVO_ZONAS).to_crs(G.graph['crs'])

# Resolver explícitamente el solapamiento conocido entre Z5 y Z8:
# el área común pertenece a Z5. Se resta la geometría de Z5 a Z8 antes de
# asignar nodos y calcular áreas parroquia-zona, evitando doble contabilización.
AREA_SOLAPAMIENTO_Z5_Z8_M2 = 0.0
if {5, 8}.issubset(set(pd.to_numeric(zonas_gdf['zona'], errors='coerce').dropna().astype(int))):
    _idx5 = zonas_gdf.index[pd.to_numeric(zonas_gdf['zona'], errors='coerce') == 5]
    _idx8 = zonas_gdf.index[pd.to_numeric(zonas_gdf['zona'], errors='coerce') == 8]
    if len(_idx5) == 1 and len(_idx8) == 1:
        _g5 = zonas_gdf.at[_idx5[0], 'geometry'].buffer(0)
        _g8 = zonas_gdf.at[_idx8[0], 'geometry'].buffer(0)
        _solape = _g5.intersection(_g8)
        AREA_SOLAPAMIENTO_Z5_Z8_M2 = float(_solape.area)
        if AREA_SOLAPAMIENTO_Z5_Z8_M2 > 0:
            zonas_gdf.at[_idx8[0], 'geometry'] = _g8.difference(_g5).buffer(0)
            print(f"  Solapamiento Z5/Z8: {AREA_SOLAPAMIENTO_Z5_Z8_M2/1e6:.4f} km² asignado íntegramente a Z5; Z8 queda sin esa área.")
ZONA_INFO = {int(r.zona): {'dias': str(r.dias), 'hora_inicio': int(r.hora_inicio), 'hora_fin': int(r.hora_fin)}
             for r in zonas_gdf.itertuples()}
print("  Zonas leídas:", {z: f"{i['dias']} {i['hora_inicio']:02d}-{i['hora_fin']:02d}" for z, i in sorted(ZONA_INFO.items())})
# Exportar los polígonos utilizados para que el dashboard muestre los límites de las zonas.
try:
    zonas_gdf.to_crs(epsg=4326).to_file(
        os.path.join(DIR_RESULTADOS, "zonas_emac_resultado.geojson"), driver="GeoJSON")
except Exception as _e:
    print(f"  AVISO: no se pudieron exportar límites de zonas: {_e}")
parroquias_gdf_export = None


def _asignar_zonas(nodos):
    """Cada nodo toma la zona del polígono que lo contiene; si no cae en ninguno, la más cercana."""
    pts = gpd.GeoDataFrame({'nodo': nodos},
                           geometry=[Point(G.nodes[n]['x'], G.nodes[n]['y']) for n in nodos],
                           crs=G.graph['crs'])
    try:
        j = gpd.sjoin(pts, zonas_gdf[['zona', 'geometry']], how='left', predicate='within')
    except TypeError:                       # geopandas antiguo
        j = gpd.sjoin(pts, zonas_gdf[['zona', 'geometry']], how='left', op='within')
    j = j[~j.index.duplicated(keep='first')]
    zona = {}
    for nodo, z in zip(j['nodo'], j['zona']):
        if not pd.isna(z):
            zona[nodo] = int(z)
    sin = [n for n in nodos if n not in zona]
    for n in sin:
        p = Point(G.nodes[n]['x'], G.nodes[n]['y'])
        d = zonas_gdf.geometry.distance(p)
        zona[n] = int(zonas_gdf.loc[d.idxmin(), 'zona'])
    return zona, len(sin)

zona_nodo, n_sin_zona = _asignar_zonas(nodos_clientes)
print(f"  Nodos asignados a una zona: {len(zona_nodo)} (de ellos {n_sin_zona} fuera de todo polígono → zona más cercana)")

# --- Área de cada parroquia dentro de cada zona (si se dispone de la capa de parroquias) ---
def _norm_nombre(s):
    s = unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode('ascii')
    return ' '.join(s.upper().split())

area_pz = {}
area_parroquia_total = {}
if not os.path.exists(ARCHIVO_PARROQUIAS):
    print(f"  AVISO: no existe limites_parroquias_urbanas.(geojson|json); la basura de cada parroquia se reparte "
          f"entre sus zonas según el nº de esquinas (no por área).")
if os.path.exists(ARCHIVO_PARROQUIAS):
    try:
        pg = gpd.read_file(ARCHIVO_PARROQUIAS).to_crs(G.graph['crs'])
        parroquias_gdf_export = pg.copy()
        col_par, mejor_ov = None, 0
        for c in pg.columns:
            if c == 'geometry' or pg[c].dtype != object:
                continue
            ov = len({_norm_nombre(x) for x in pg[c].dropna()} & set(DENSIDAD_PARROQUIA))
            if ov > mejor_ov:
                col_par, mejor_ov = c, ov
        if col_par is None or mejor_ov < 8:
            raise ValueError("no se encontró la columna con el nombre de la parroquia")
        pg['_p'] = pg[col_par].map(_norm_nombre)
        for p in DENSIDAD_PARROQUIA:
            geoms = pg.loc[pg['_p'] == p, 'geometry']
            if geoms.empty:
                continue
            gp = unary_union(list(geoms)).buffer(0)
            area_parroquia_total[p] = float(gp.area)
            if area_parroquia_total[p] <= 0:
                raise ValueError(f"Área no válida para parroquia {p}")
            for rz in zonas_gdf.itertuples():
                a = gp.intersection(rz.geometry.buffer(0)).area
                if a > 0:
                    area_pz[(p, int(rz.zona))] = a
        print(f"  Capa de parroquias leída (columna '{col_par}'): reparto por ÁREA parroquia∩zona (como la tabla de la propuesta)")
    except Exception as e:
        area_pz, area_parroquia_total = {}, {}
        print(f"  AVISO: no se pudo usar {os.path.basename(ARCHIVO_PARROQUIAS)} ({e}). Se reparte por nº de esquinas.")
    faltan_area = sorted(set(DENSIDAD_PARROQUIA) - set(area_parroquia_total))
    if area_parroquia_total and faltan_area:
        print(f"  AVISO: sin polígono para estas parroquias (se reparten por nº de esquinas): {faltan_area}")

# --- Reparto: B_parroquia -> (parroquia, zona) -> nodos (kg de UN día) ---
nodos_pz = defaultdict(list)
for n in nodos_clientes:
    nodos_pz[(G.nodes[n]['parroquia'], zona_nodo[n])].append(n)

def _repartir_demanda(nodos_pz, total_parroquia_kg, area_pz, area_parroquia_total, n_fusionados,
                      modo_area='normalizar', modo_nodo='uniforme'):
    """
    B_(parroquia,zona) = B_parroquia x area(parroquia ∩ zona) / denominador, y luego partes iguales entre las esquinas
    de ese (parroquia, zona). Denominador = área de la parroquia con zona ('normalizar') o área completa ('excluir').
    Casos especiales (para que no se pierda ni se anule basura):
      - (parroquia, zona) con área pero sin esquinas: su basura pasa a las otras zonas de la parroquia (según área).
      - esquinas que cayeron en un hueco (zona más cercana, pero la parroquia no tiene área en ella): reciben el
        promedio por esquina de su parroquia, en vez de 0 kg.
      - 'normalizar': al final cada parroquia suma exactamente su B_parroquia.
    """
    dem = {}
    info = {'redistribuido_kg': 0.0, 'nodos_hueco': 0, 'parroquias_sin_area': []}
    for p in sorted({k[0] for k in nodos_pz}):
        Bp = total_parroquia_kg.get(p, 0.0)
        zs = sorted(z for (pp, z) in nodos_pz if pp == p)
        todos = [n for z in zs for n in nodos_pz[(p, z)]]
        def _pesos(ms):
            return [n_fusionados[n] for n in ms] if modo_nodo == 'ponderado' else [1.0] * len(ms)
        a_all = {z: a for (pp, z), a in area_pz.items() if pp == p and a > 0}
        if not a_all:                                   # sin datos de área: kg iguales por esquina de la parroquia
            w = _pesos(todos); sw = float(sum(w))
            for n, wn in zip(todos, w):
                dem[n] = Bp * wn / sw
            info['parroquias_sin_area'].append(p)
            continue
        A_cov = sum(a_all.values())
        denom = A_cov if modo_area == 'normalizar' else area_parroquia_total.get(p, A_cov)
        B = {z: Bp * a / denom for z, a in a_all.items()}
        zs_ok = [z for z in zs if z in B]
        zs_hueco = [z for z in zs if z not in B]
        if not zs_ok:                                   # todas sus esquinas cayeron en huecos
            w = _pesos(todos); sw = float(sum(w))
            tot = Bp if modo_area == 'normalizar' else Bp * A_cov / denom
            for n, wn in zip(todos, w):
                dem[n] = tot * wn / sw
            info['nodos_hueco'] += len(todos)
            continue
        masa_sin_nodos = sum(v for z, v in B.items() if z not in zs)
        if masa_sin_nodos > 0 and modo_area == 'normalizar':
            base = sum(a_all[z] for z in zs_ok)
            for z in zs_ok:
                B[z] += masa_sin_nodos * a_all[z] / base
            info['redistribuido_kg'] += masa_sin_nodos
        raw = {}
        for z in zs_ok:
            ms = nodos_pz[(p, z)]; w = _pesos(ms); sw = float(sum(w))
            for n, wn in zip(ms, w):
                raw[n] = B[z] * wn / sw
        if zs_hueco:
            prom = sum(raw.values()) / len(raw)
            for z in zs_hueco:
                for n in nodos_pz[(p, z)]:
                    raw[n] = prom; info['nodos_hueco'] += 1
        target = Bp if modo_area == 'normalizar' else sum(B[z] for z in zs_ok)
        tot = sum(raw.values()); k = target / tot if tot > 0 else 0.0
        for n, v in raw.items():
            dem[n] = v * k
    return dem, info

dem_dia, _info_reparto = _repartir_demanda(nodos_pz, total_parroquia_kg, area_pz, area_parroquia_total,
                                           n_fusionados, REPARTO_NO_CUBIERTO, MODO_REPARTO_PARROQUIA)

# Atributos en el GRAFO (para guardarlo y visualizarlo). Los nodos NO operativos quedan en 0 kg.
_set_op = set(nodos_clientes)
for n in G.nodes:
    es_op = n in _set_op
    G.nodes[n]['demanda_kg'] = float(dem_dia[n]) if es_op else 0.0           # kg de UN día
    G.nodes[n]['zona'] = int(zona_nodo[n]) if es_op else 0
    G.nodes[n]['es_cliente_operativo'] = 1 if es_op else 0
    G.nodes[n]['n_fusionados'] = int(n_fusionados[n]) if es_op else 0
    G.nodes[n]['es_esquina'] = 1 if _es_esquina_nodo(n) else 0

# --- Reportes de demanda ---
_tot_dia = sum(dem_dia.values())
_demanda_no_asignada = sum(total_parroquia_kg[p] for p in total_parroquia_kg) - _tot_dia
filas_pz = []
for (p, z), ms in sorted(nodos_pz.items()):
    kgs = [dem_dia[n] for n in ms]
    filas_pz.append({'Parroquia': p, 'Zona': z, 'Nodos': len(ms), 'kg_dia': round(sum(kgs), 2),
                     'kg_dia_por_nodo': round(sum(kgs) / len(ms), 3)})
pd.DataFrame(filas_pz).to_csv(os.path.join(DIR_RESULTADOS, "distribucion_demanda_parroquia_zona.csv"), index=False)

filas_z = []
for z in sorted(ZONA_INFO):
    ms = [n for n in nodos_clientes if zona_nodo[n] == z]
    t_dia = sum(dem_dia[n] for n in ms) / 1000.0
    ref = REF_ZONA_TDIA.get(z)
    filas_z.append({'Zona': z, 'Dias': ZONA_INFO[z]['dias'],
                    'Horario': f"{ZONA_INFO[z]['hora_inicio']:02d}-{ZONA_INFO[z]['hora_fin']:02d}",
                    'Nodos': len(ms), 't_dia': round(t_dia, 2), 'Ref_propuesta_t_dia': ref,
                    'Dif_%': round((t_dia - ref) / ref * 100, 1) if ref else None,
                    'Primer_dia_t(x3)': round(t_dia * DIAS_PRIMER_DIA, 1), 'Otros_dias_t(x2)': round(t_dia * DIAS_OTRO_DIA, 1)})
df_zonas = pd.DataFrame(filas_z)
df_zonas.to_csv(os.path.join(DIR_RESULTADOS, "distribucion_demanda_zonas.csv"), index=False)

pd.DataFrame([{'nodo_id': n, 'parroquia': G.nodes[n].get('parroquia', ''), 'zona': G.nodes[n]['zona'],
               'demanda_kg_dia': G.nodes[n]['demanda_kg'],
               'demanda_kg_primer_dia_x3': G.nodes[n]['demanda_kg'] * DIAS_PRIMER_DIA,
               'demanda_kg_otro_dia_x2': G.nodes[n]['demanda_kg'] * DIAS_OTRO_DIA,
               'demanda_kg_semana': G.nodes[n]['demanda_kg'] * (DIAS_PRIMER_DIA + 2 * DIAS_OTRO_DIA),
               'habitantes_equivalentes': (G.nodes[n]['demanda_kg'] / GENERACION_PER_CAPITA_DIA_KG) if G.nodes[n]['demanda_kg'] > 0 else 0.0,
               'n_fusionados': G.nodes[n]['n_fusionados'], 'es_esquina': G.nodes[n]['es_esquina'],
               'x': G.nodes[n]['x'], 'y': G.nodes[n]['y']}
              for n in G.nodes]).to_csv(os.path.join(DIR_RESULTADOS, "distribucion_demanda_nodos.csv"), index=False)

# Cuadro demográfico y de demanda por zona y por parroquia-zona. La población es equivalente estimada:
# toneladas/día * 1000 / GPC; no es un conteo censal georreferenciado por esquina.
filas_pob_zona = []
for z in sorted(ZONA_INFO):
    ns = [n for n in nodos_clientes if zona_nodo[n] == z]
    kg = sum(dem_dia[n] for n in ns)
    filas_pob_zona.append({'Zona': z, 'Días': ZONA_INFO[z]['dias'],
        'Horario': f"{ZONA_INFO[z]['hora_inicio']:02d}-{ZONA_INFO[z]['hora_fin']:02d}",
        'Esquinas_operativas': len(ns), 'Habitantes_estimados': round(kg / GENERACION_PER_CAPITA_DIA_KG),
        'Toneladas_dia': round(kg / 1000, 4),
        'Toneladas_primer_dia_x3': round(kg * DIAS_PRIMER_DIA / 1000, 4),
        'Toneladas_otro_dia_x2': round(kg * DIAS_OTRO_DIA / 1000, 4),
        'Toneladas_semana': round(kg * (DIAS_PRIMER_DIA + 2 * DIAS_OTRO_DIA) / 1000, 4),
        'GPC_kg_hab_dia': GENERACION_PER_CAPITA_DIA_KG})
pd.DataFrame(filas_pob_zona).to_csv(os.path.join(DIR_RESULTADOS, 'poblacion_demanda_zona.csv'), index=False)
filas_pob_pz = []
for (pp, zz), ns in sorted(nodos_pz.items()):
    kg = sum(dem_dia[n] for n in ns)
    filas_pob_pz.append({'Parroquia': pp, 'Zona': zz,
        'Días': ZONA_INFO[zz]['dias'],
        'Horario': f"{ZONA_INFO[zz]['hora_inicio']:02d}-{ZONA_INFO[zz]['hora_fin']:02d}",
        'Esquinas_operativas': len(ns),
        'Habitantes_estimados': round(kg / GENERACION_PER_CAPITA_DIA_KG),
        'Toneladas_dia': round(kg / 1000, 4), 'kg_dia': round(kg, 2),
        'Toneladas_primer_dia_x3': round(kg * DIAS_PRIMER_DIA / 1000, 4),
        'Toneladas_otro_dia_x2': round(kg * DIAS_OTRO_DIA / 1000, 4),
        'Toneladas_semana': round(kg * (DIAS_PRIMER_DIA + 2 * DIAS_OTRO_DIA) / 1000, 4)})
pd.DataFrame(filas_pob_pz).to_csv(os.path.join(DIR_RESULTADOS, 'poblacion_demanda_parroquia_zona.csv'), index=False)
# Consolidado por parroquia: suma sus zonas y aplica acumulación semanal (3 + 2×2 días).
filas_pob_parroquia = []
for _pp in sorted(total_parroquia_kg):
    _ns_pp = [n for n in nodos_clientes if G.nodes[n].get('parroquia', '') == _pp]
    _kg_pp = sum(dem_dia[n] for n in _ns_pp)
    filas_pob_parroquia.append({
        'Parroquia': _pp, 'Esquinas_operativas': len(_ns_pp),
        'Habitantes_estimados': round(_kg_pp / GENERACION_PER_CAPITA_DIA_KG),
        'Toneladas_dia': round(_kg_pp / 1000, 4),
        'Toneladas_primer_dia_x3': round(_kg_pp * DIAS_PRIMER_DIA / 1000, 4),
        'Toneladas_otro_dia_x2': round(_kg_pp * DIAS_OTRO_DIA / 1000, 4),
        'Toneladas_semana': round(_kg_pp * (DIAS_PRIMER_DIA + 2 * DIAS_OTRO_DIA) / 1000, 4)})
pd.DataFrame(filas_pob_parroquia).to_csv(
    os.path.join(DIR_RESULTADOS, 'poblacion_demanda_parroquia.csv'), index=False)
if parroquias_gdf_export is not None:
    try:
        _pg_out = parroquias_gdf_export.copy()
        if col_par in _pg_out.columns:
            _pg_out = _pg_out[[col_par, 'geometry']].rename(columns={col_par: 'parroquia'})
        _pg_out.to_crs(epsg=4326).to_file(
            os.path.join(DIR_RESULTADOS, "parroquias_urbanas_resultado.geojson"), driver="GeoJSON")
    except Exception as _e:
        print(f"  AVISO: no se pudieron exportar límites parroquiales: {_e}")
ox.save_graphml(G, os.path.join(DIR_RESULTADOS, "grafo_demanda_zonas.graphml"))

_tot_par = sum(total_parroquia_kg.values())
print(f"  Modo de reparto dentro de la parroquia : {MODO_REPARTO_PARROQUIA}")
print(f"  Nodos operativos (esquinas)            : {len(nodos_clientes)}  (de {len(clientes_orig_)} puntos originales)")
print(f"  Total por parroquias                   : {_tot_par/1000:9.2f} t/día")
print(f"  Total asignado a nodos en zonas        : {_tot_dia/1000:9.2f} t/día")
print(f"  Demanda sin asignar                    : {_demanda_no_asignada/1000:9.2f} t/día "
      f"({'OK' if abs(_demanda_no_asignada) < 1.0 else 'REVISAR' if REPARTO_NO_CUBIERTO == 'normalizar' else 'esperado en modo excluir'})")
if REPARTO_NO_CUBIERTO == 'normalizar' and abs(_demanda_no_asignada) > 0.5:
    raise RuntimeError(
        f"Conservación de demanda fallida: {_demanda_no_asignada:.3f} kg/día sin asignar. "
        "Revise las geometrías parroquiales, las zonas y las esquinas operativas."
    )
print(f"  Reparto del área no cubierta           : modo '{REPARTO_NO_CUBIERTO}' | masa de (parroquia,zona) sin esquinas "
      f"redistribuida: {_info_reparto['redistribuido_kg']/1000:.2f} t/día | esquinas en huecos: {_info_reparto['nodos_hueco']}"
      + (f" | parroquias sin área: {_info_reparto['parroquias_sin_area']}" if _info_reparto['parroquias_sin_area'] else ""))
print(f"  Demanda por nodo (1 día)               : mín={min(dem_dia.values()):.2f} | media={_tot_dia/len(dem_dia):.2f} | máx={max(dem_dia.values()):.2f} kg")
print("\n  Basura por zona vs. referencia de la propuesta (t/día):")
print(df_zonas.to_string(index=False))

# ============================================================
# AJUSTE DEL TAMAÑO DEL GRAFO (SUBMUESTREO SEGÚN PORCENTAJE_GRAFO) — solo para pruebas rápidas
# ============================================================
dict_demandas = dict(dem_dia)
porcentaje_efectivo = PORCENTAJE_GRAFO / 100.0 if PORCENTAJE_GRAFO > 1.0 else float(PORCENTAJE_GRAFO)
porcentaje_efectivo = max(0.0001, min(1.0, porcentaje_efectivo))

if porcentaje_efectivo < 1.0:
    n_total_antes = len(nodos_clientes)
    k_deseado = max(2, int(round(n_total_antes * porcentaje_efectivo)))
    print("\n" + "=" * 70)
    print(f"  AJUSTE DE TAMAÑO DEL GRAFO ACTIVO: {porcentaje_efectivo*100:.1f}%")
    print(f"  Modo de selección: '{MODO_SELECCION_GRAFO}'")
    print(f"  Filtrando {n_total_antes} clientes a {k_deseado} clientes operativos...")
    print("=" * 70)

    if MODO_SELECCION_GRAFO == 'aleatorio':
        random.seed(42)
        seleccionados_set = set(random.sample(nodos_clientes, k_deseado))
    elif MODO_SELECCION_GRAFO == 'centroide':
        xs = [G.nodes[n]['x'] for n in nodos_clientes]
        ys = [G.nodes[n]['y'] for n in nodos_clientes]
        cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
        ordenados = sorted(nodos_clientes, key=lambda n: (G.nodes[n]['x'] - cx)**2 + (G.nodes[n]['y'] - cy)**2)
        seleccionados_set = set(ordenados[:k_deseado])
    else:
        # Por defecto: 'proximidad' contigua a la estación base por distancia de red Dijkstra
        ordenados = sorted(
            nodos_clientes,
            key=lambda n: _dist_desde_estacion.get(n, ((G.nodes[n]['x'] - G.nodes[id_estacion]['x'])**2 + (G.nodes[n]['y'] - G.nodes[id_estacion]['y'])**2)**0.5)
        )
        seleccionados_set = set(ordenados[:k_deseado])

    nodos_clientes = [n for n in nodos_clientes if n in seleccionados_set]
    dict_demandas = {n: dict_demandas[n] for n in nodos_clientes}

    sub_dem_total = sum(dict_demandas.values())
    print(f"  Subconjunto seleccionado        : {len(nodos_clientes)} clientes ({len(nodos_clientes)/n_total_antes*100:.1f}%)")
    print(f"  Demanda del subconjunto         : {sub_dem_total:,.2f} kg ({sub_dem_total/1000.0:.2f} t/día)")
    print(f"  Rango de demanda en muestra     : mín={min(dict_demandas.values()):.2f} kg, máx={max(dict_demandas.values()):.2f} kg")
    print("=" * 70)
else:
    print(f"\n  [PORCENTAJE_GRAFO = 100%] Se procesa el grafo completo ({len(nodos_clientes)} clientes operativos).")
dem_dia = dict(dict_demandas)
zona_nodo = {n: zona_nodo[n] for n in nodos_clientes}

# ============================================================
# CELDA 3: PARÁMETROS DEL PIPELINE (propuesta_parametros_comunes.md)
# ============================================================
# --- Clarke & Wright (se conservan los de la versión anterior) ---
W_D                    = 0.3
W_T                    = 0.7
MODO_RECALCULO         = 'adaptativo'    # 'fijo' | 'adaptativo' | 'por_fase'
UMBRAL_CARGA_FASE      = 0.75
ALPHA_MAX              = 2.0
FUNCION_ALPHA          = 'escalon'
N_ITER_CW              = 1
K_VECINOS_CW           = 30
MAX_PASADAS_CW         = 25
PENALIZACION_INALCANZABLE = 50000.0

# --- Vehículo y demanda (4.4, 2.4, 2.8) ---
CAPACIDAD_MAXIMA_KG = _P('capacidad_kg', 12000.0)         # 4.4: 12 t (rango de sensibilidad 10-14 t)
# (DIAS_PRIMER_DIA y DIAS_OTRO_DIA se definen en la Celda 2, porque la Celda 2.6 ya los usa)

# --- Jornada y tiempos (5.1 - 5.7) ---
JORNADA_H = _P('jornada_h', 8.0)             # 5.1
PCT_IMPRODUCTIVO = _P('pct_improductivo', 0.15)            # 5.4
USAR_JORNADA_EFECTIVA = _P('jornada_efectiva', True)            # True: el límite del turno es 8 h x (1-0.15) = 6.8 h (5.5); False: 8 h
T_TURNO                = JORNADA_H * 3600.0 * ((1.0 - PCT_IMPRODUCTIVO) if USAR_JORNADA_EFECTIVA else 1.0)
T_RECOLECCION_MAX = _P('recoleccion_max_h', 4.0) * 3600.0    # 5.2: máximo 4 h de recolección (una ventana)
T_RELLENO_SEG = _P('relleno_min', 20.0) * 60.0       # 5.6: 20 min en el relleno por viaje
UMBRAL_RECOLECCION_M = _P('umbral_recoleccion_m', 250.0)           # 6.0: tramo <= 250 m se recorre a velocidad de recolección

# --- Velocidades (6.1 - 6.5) ---
V_RECOLECCION = _P('v_recoleccion_kmh', 3.8) / 3.6      # 6.1: entre paradas a <= 250 m
V_ACERCAMIENTO = _P('v_aproximacion_kmh', 13.9) / 3.6      # 6.2: garaje -> zona (vacío)
V_TRASLADO_ZONA = _P('v_traslado_zona_kmh', 13.9) / 3.6      # 6.5: paradas a > 250 m dentro de la zona
V_A_RELLENO = _P('v_a_relleno_kmh', 20.4) / 3.6      # 6.3: zona -> relleno (lleno)
V_RETORNO = _P('v_retorno_kmh', 20.4) / 3.6      # 6.4: relleno -> garaje (vacío)
TIEMPO_PARADA_SEG = _P('tiempo_parada_seg', 0.0)             # 5.7: ya incluido en los 3.8 km/h

# --- Flota (4.1) ---
LIMITE_RUTAS_VENTANA = _P('limite_rutas_ventana', 28)              # máximo de rutas por horario (y de camiones por día)

# --- Costos (7.1 - 7.14) ---
PRECIO_DIESEL = _P('precio_diesel_usd_galon', 3.063)           # USD/gal
REND_KM_GAL = _P('rendimiento_km_galon', 2.5)             # km/gal
MANTENIMIENTO_USD_KM = _P('mantenimiento_usd_km', 0.282)
COSTO_VARIABLE_KM      = PRECIO_DIESEL / REND_KM_GAL + MANTENIMIENTO_USD_KM   # 1.507 USD/km
COSTO_TRIPULACION_RUTA = _P('costo_tripulacion_usd_ruta', 171.95)          # USD por ruta (1 chofer + 4 recolectores)
EMISION_KG_GAL = _P('emision_co2_kg_galon', 10.21)           # kg CO2/gal (factor adoptado en el proyecto)
EMISION_KG_KM          = EMISION_KG_GAL / REND_KM_GAL
FACTOR_CO_G_KM         = 12.7            # g CO/km: factor genérico histórico EPA AP-42 para vehículo pesado diésel; SOLO escenario referencial, no medición de EMAC.
# El mantenimiento disponible en la propuesta es un costo agregado USD/km; no hay desglose contable por repuesto.
# No repartir los USD/km entre repuestos sin facturas/órdenes de trabajo.
MANTENIMIENTO_COMPONENTES = {}  # Se habilitará solo cuando existan importes y frecuencias documentadas.

# Control para evitar que el factor numérico y su documentación vuelvan a quedar discordantes.
assert FACTOR_CO_G_KM == 12.7, 'Revisar el factor CO y su fuente antes de ejecutar.'

# --- Mejora local / posproceso de cada ruta ---
MAX_ITER_2OPT          = 50
MAX_ITER_OROPT         = 100
USAR_ELIMINAR_CRUCES   = True            # se aplica solo a la solución ganadora y solo si sigue siendo factible
USAR_REPARAR_BUCLES    = True

# --- Mejora ENTRE rutas (después de Clarke & Wright; la solución C&W base se conserva y se reporta aparte) ---
USAR_MEJORA_ENTRE_RUTAS = _P('mejora_entre_rutas', True)           # vaciar rutas pequeñas + mover (relocate) + intercambiar (swap) paradas entre rutas
MEJORA_K_VECINOS        = 25             # paradas vecinas que se consideran como destino de un movimiento
MEJORA_MAX_PASADAS      = 6
MEJORA_LIMITE_SEG       = 120.0          # tiempo máximo de la mejora por corrida

assert MODO_RECALCULO in ('fijo', 'adaptativo', 'por_fase')
assert FUNCION_ALPHA  in ('escalon', 'lineal', 'cuadratica')

V_MEDIA = (V_ACERCAMIENTO + V_RECOLECCION + V_A_RELLENO) / 3.0

# Tiempo de retorno relleno -> garaje (constante para todas las rutas)
_d_ret_casa = _dist_desde_relleno.get(id_estacion)
if _d_ret_casa is None:
    raise RuntimeError(f"Sin ruta entre relleno ({id_relleno}) y garaje ({id_estacion})")
T_RET_CASA = _d_ret_casa / V_RETORNO

print(f"\n  C&W : DIST | TIME | COMBO ({W_D:.0%}d+{W_T:.0%}t) | modo={MODO_RECALCULO}")
print(f"  Capacidad                : {CAPACIDAD_MAXIMA_KG/1000:.1f} t")
print(f"  Turno máximo por ruta    : {T_TURNO/3600:.2f} h  | recolección máx. {T_RECOLECCION_MAX/3600:.1f} h")
print(f"  Velocidades (km/h)       : recolección {V_RECOLECCION*3.6:.1f} | traslado zona {V_TRASLADO_ZONA*3.6:.1f} | "
      f"aprox. {V_ACERCAMIENTO*3.6:.1f} | a relleno {V_A_RELLENO*3.6:.1f} | retorno {V_RETORNO*3.6:.1f}")
print(f"  Relleno {T_RELLENO_SEG/60:.0f} min | retorno relleno→garaje {_d_ret_casa/1000:.2f} km = {T_RET_CASA/60:.1f} min")
print(f"  Costo ruta               : {COSTO_VARIABLE_KM:.3f} USD/km x km + {COSTO_TRIPULACION_RUTA:.2f} USD/ruta")

# ============================================================
# CELDA 4: Normalización de aristas + caché de rutas físicas
# ============================================================
print("\n  Normalizando aristas...")
lons = []; tims = []
for u, v, k, d in G.edges(keys=True, data=True):
    lons.append(d.get('length', 0))
    tims.append(d.get('travel_time', 0))

MIN_L = min(lons); MAX_L = max(lons); RL = MAX_L-MIN_L if MAX_L>MIN_L else 1.0
MIN_T = min(tims); MAX_T = max(tims); RT = MAX_T-MIN_T if MAX_T>MIN_T else 1.0

def _norm(dat, wd, wt):
    l = (dat.get('length',0)-MIN_L)/RL
    t = (dat.get('travel_time',0)-MIN_T)/RT
    return wd*l + wt*t

_cn = {}
for u, v, k, dat in G.edges(keys=True, data=True):
    for tag, wd, wt in [('dist',1.0,0.0),('tiempo',0.0,1.0),('combo',W_D,W_T)]:
        cv = (u, v, tag); val = _norm(dat, wd, wt)
        if cv not in _cn or val < _cn[cv]: _cn[cv] = val
print(f"  {len(_cn)//3} aristas × 3 métricas pre-cacheadas")

# Nodos "virtuales": solo se usan si un nodo supera la capacidad de un camión (se divide su demanda).
# Comparten ubicación con el nodo original, por eso se resuelven con este alias.
_ALIAS = {}
def _b(n):
    return _ALIAS.get(n, n)

_cache_rutas = {}; _cache_rutas_lock = threading.Lock()

def _buscar_ruta(o, d, tag):
    o, d = _b(o), _b(d)
    if o == d:
        return [o]
    try:
        return nx.shortest_path(
            G, o, d,
            weight=lambda u, v, dd: _cn.get((u, v, tag), 1e9))
    except nx.NetworkXNoPath:
        return []
    except nx.NodeNotFound:
        return []
    except Exception as e:
        print(f"  ADVERTENCIA: error inesperado buscando ruta {o}→{d} tag={tag}: {e}")
        return []

def ruta_tag(o, d, tag):
    k = (_b(o), _b(d), tag)
    with _cache_rutas_lock:
        if k in _cache_rutas: return _cache_rutas[k]
    r = _buscar_ruta(o, d, tag)
    with _cache_rutas_lock: _cache_rutas[k] = r
    return r

def ruta_tag_safe(o, d, tag):
    r = ruta_tag(o, d, tag)
    return r if r else None

# ============================================================
# Geometría de las rutas físicas (verbatim de la versión anterior)
# ============================================================
def coords_from_path(path):
    if not path:
        return []
    result = []
    result.append({
        'x': G.nodes[path[0]]['x'],
        'y': G.nodes[path[0]]['y'],
        'edge_id': None,
        'from_node': None,
        'to_node': path[0],
        'oneway': False
    })
    for i in range(len(path) - 1):
        u, v = path[i], path[i+1]
        data_dict = G.get_edge_data(u, v)
        if data_dict:
            key = next(iter(data_dict))
            geom = data_dict[key].get('geometry', None)
            edge_id = data_dict[key].get('edge_id') or f"{u}-{v}-{key}"
            oneway = bool(data_dict[key].get('oneway', False))
        else:
            # No se permite reconstruir una arista dirigida usando su inversa:
            # eso dibujaría recorridos ilegales en calles de sentido único.
            geom = None
            edge_id = None
            oneway = False

        if geom is not None:
            for pt in list(geom.coords)[1:]:
                result.append({
                    'x': pt[0], 'y': pt[1],
                    'edge_id': edge_id, 'from_node': u, 'to_node': v,
                    'oneway': oneway
                })
        result.append({
            'x': G.nodes[v]['x'], 'y': G.nodes[v]['y'],
            'edge_id': edge_id, 'from_node': u, 'to_node': v,
            'oneway': oneway
        })

    clean = []
    for d in result:
        if not clean or (d['x'], d['y']) != (clean[-1]['x'], clean[-1]['y']):
            clean.append(d)
    return clean

def _ruta_geometria(a, b):
    path = ruta_tag_safe(a, b, 'dist')
    if path is not None:
        pts_raw = coords_from_path(path)
        pts = [(d['x'], d['y']) for d in pts_raw]
        if len(pts) >= 2:
            return LineString(pts)
    return LineString([(G.nodes[a]['x'], G.nodes[a]['y']),
                       (G.nodes[b]['x'], G.nodes[b]['y'])])


def eliminar_cruces_reales(camino, max_iter=50):
    if len(camino) < 4: return camino
    mejor  = camino[:]
    mejoro = True; it = 0
    while mejoro and it < max_iter:
        mejoro = False; it += 1
        geoms = {k: _ruta_geometria(mejor[k], mejor[k+1])
                 for k in range(len(mejor)-1)}
        for i in range(len(mejor)-2):
            for j in range(i+2, len(mejor)-1):
                seg_ij = geoms.get(i) or _ruta_geometria(mejor[i], mejor[i+1])
                seg_kl = geoms.get(j) or _ruta_geometria(mejor[j], mejor[j+1])
                try:
                    hay_cruce = seg_ij.crosses(seg_kl)
                except Exception as e:
                    print(f"  ADVERTENCIA: error geométrico al detectar cruce "
                          f"segmento {i}↔{j}: {e}")
                    hay_cruce = False
                if hay_cruce:
                    nuevo = mejor[:i+1] + mejor[i+1:j+1][::-1] + mejor[j+1:]
                    ca = dj_safe(mejor[i], mejor[i+1]) + dj_safe(mejor[j], mejor[j+1])
                    cd = dj_safe(nuevo[i], nuevo[i+1]) + dj_safe(nuevo[j], nuevo[j+1])
                    if cd <= ca * 1.10:
                        mejor = nuevo
                        for k in range(max(0,i-1), min(len(mejor)-1, j+2)):
                            geoms[k] = _ruta_geometria(mejor[k], mejor[k+1])
                        mejoro = True; break
            if mejoro: break
    return mejor


# ============================================================
# NÚCLEO: distancias por zona, modelo de tiempo de la ruta, Clarke & Wright y mejora local
# ============================================================
# Una RUTA = una tripulación en un turno: garaje -> zona (recolección) -> relleno (20 min) -> garaje.
# Las distancias se guardan en matrices numpy (float32) solo entre los clientes de la zona,
# el garaje y el relleno (mucho menos memoria que un diccionario por cliente).
_IDX = {}
_MD = None      # matriz de distancias (m) por la red dirigida
_MT = None      # matriz de tiempos (s) del grafo (para las métricas 'tiempo' y 'combo')
INF_RAW = 1e9

def preparar_distancias(nodos):
    """Dijkstra desde cada cliente de la zona, el garaje y el relleno sobre TODA la red."""
    global _IDX, _MD, _MT
    bases = [id_estacion, id_relleno] + [_b(n) for n in nodos]
    unicas = list(dict.fromkeys(bases))
    idx = {n: i for i, n in enumerate(unicas)}
    N = len(unicas)
    MD = np.full((N, N), INF_RAW, dtype=np.float32)
    MT = np.full((N, N), INF_RAW, dtype=np.float32)

    def _fila(o):
        dd = nx.single_source_dijkstra_path_length(G, o, weight='length')
        tt = nx.single_source_dijkstra_path_length(G, o, weight='travel_time')
        rd = np.full(N, INF_RAW, dtype=np.float32)
        rt = np.full(N, INF_RAW, dtype=np.float32)
        for n, i in idx.items():
            v = dd.get(n)
            if v is not None: rd[i] = v
            v = tt.get(n)
            if v is not None: rt[i] = v
        return idx[o], rd, rt

    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        for i, rd, rt in ex.map(_fila, unicas):
            MD[i] = rd; MT[i] = rt
    _IDX, _MD, _MT = idx, MD, MT

def dj(o, d):
    a, b = _b(o), _b(d)
    if a == b:
        return 0.0
    return float(_MD[_IDX[a], _IDX[b]])

def dj_safe(o, d):
    v = dj(o, d)
    return v if v < 1e8 else PENALIZACION_INALCANZABLE

def dj_t(o, d):
    a, b = _b(o), _b(d)
    if a == b:
        return 0.0
    return float(_MT[_IDX[a], _IDX[b]])

def dj_t_safe(o, d):
    v = dj_t(o, d)
    return v if v < 1e8 else PENALIZACION_INALCANZABLE

def dj_combo(o, d):
    return W_D * dj_safe(o, d) + W_T * dj_t_safe(o, d) * V_MEDIA

# ------------------------------------------------------------
# Modelo de tiempos de una ruta
# ------------------------------------------------------------
def t_tramo_rec(d):
    """Tiempo (s) de un tramo entre dos paradas: <= 250 m a velocidad de recolección, si no a velocidad de traslado."""
    return d / (V_RECOLECCION if d <= UMBRAL_RECOLECCION_M else V_TRASLADO_ZONA)

def t_leg(a, b):
    return t_tramo_rec(dj_safe(a, b))

def t_aprox(n):
    return dj_safe(id_estacion, n) / V_ACERCAMIENTO

def t_desc(n):
    return dj_safe(n, id_relleno) / V_A_RELLENO + T_RELLENO_SEG

def tiempos_ruta(r):
    """(t_aproximación, t_recolección, t_descarga(+20 min), t_retorno, t_total) en segundos."""
    if not r:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    ta = t_aprox(r[0])
    tr = sum(t_leg(r[k], r[k+1]) for k in range(len(r)-1)) + len(r) * TIEMPO_PARADA_SEG
    td = t_desc(r[-1])
    return ta, tr, td, T_RET_CASA, ta + tr + td + T_RET_CASA

def dist_ruta_m(r):
    """Distancia total de la ruta: garaje -> clientes -> relleno -> garaje (m)."""
    if not r:
        return 0.0
    d = dj_safe(id_estacion, r[0])
    d += sum(dj_safe(r[k], r[k+1]) for k in range(len(r)-1))
    d += dj_safe(r[-1], id_relleno) + dj_safe(id_relleno, id_estacion)
    return d

def costo_ruta_usd(r):
    return COSTO_VARIABLE_KM * dist_ruta_m(r) / 1000.0 + COSTO_TRIPULACION_RUTA

def costo_solucion(rutas):
    return sum(costo_ruta_usd(x['camino']) for x in rutas if x['camino'])

def ruta_factible(r, carga, t_rec_max):
    if not r:
        return False
    # Verificar conectividad dirigida real antes de aplicar penalizaciones
    # heurísticas. Una penalización finita no debe convertir una ruta imposible
    # en una ruta aparentemente factible.
    tramos = [(id_estacion, r[0])]
    tramos += list(zip(r[:-1], r[1:]))
    tramos += [(r[-1], id_relleno), (id_relleno, id_estacion)]
    if any(dj(a, b) >= 1e8 or dj_t(a, b) >= 1e8 for a, b in tramos):
        return False
    _, tr, _, _, tt = tiempos_ruta(r)
    return (carga <= CAPACIDAD_MAXIMA_KG + 1e-6 and
            tr <= t_rec_max + 1e-6 and tt <= T_TURNO + 1e-6)

# ------------------------------------------------------------
# Clarke & Wright con salida desde el garaje y llegada al relleno
# ------------------------------------------------------------
def alpha_peso(carga):
    ratio = min(carga/CAPACIDAD_MAXIMA_KG, 1.0)
    if   FUNCION_ALPHA == 'escalon':    return ALPHA_MAX if ratio >= UMBRAL_CARGA_FASE else 1.0
    elif FUNCION_ALPHA == 'lineal':     return 1.0 + (ALPHA_MAX-1.0)*ratio
    else:                               return 1.0 + (ALPHA_MAX-1.0)*(ratio**2)

def _sub_costos(nodos_a, nodos_b, tag):
    """Submatriz de costos (según la métrica) entre dos listas de nodos."""
    ia = np.array([_IDX[_b(n)] for n in nodos_a])
    ib = np.array([_IDX[_b(n)] for n in nodos_b])
    D = _MD[np.ix_(ia, ib)].astype(np.float64); D[D >= 1e8] = PENALIZACION_INALCANZABLE
    if tag == 'dist':
        return D
    T = _MT[np.ix_(ia, ib)].astype(np.float64); T[T >= 1e8] = PENALIZACION_INALCANZABLE
    if tag == 'tiempo':
        return T
    return W_D * D + W_T * T * V_MEDIA

def _costos_pares(ia, I, J, tag):
    D = _MD[ia[I], ia[J]].astype(np.float64); D[D >= 1e8] = PENALIZACION_INALCANZABLE
    if tag == 'dist':
        return D
    T = _MT[ia[I], ia[J]].astype(np.float64); T[T >= 1e8] = PENALIZACION_INALCANZABLE
    if tag == 'tiempo':
        return T
    return W_D * D + W_T * T * V_MEDIA

def _calc_ahorros(nodos, tag, cf=None):
    """
    Ahorro dirigido de unir el FINAL de una ruta (i) con el INICIO de otra (j):
        s(i,j) = c(i, relleno) + c(relleno, garaje) + c(garaje, j) - alpha * c(i,j)
    (la ruta sale del garaje y termina en el relleno). Devuelve [(i, j, s)] ordenado de mayor a menor.
    """
    n = len(nodos)
    if n < 2:
        return []
    c_iE = _sub_costos(nodos, [id_relleno], tag)[:, 0]
    c_Sj = _sub_costos([id_estacion], nodos, tag)[0, :]
    # Fusionar dos rutas elimina UN viaje completo relleno -> garaje: ese costo también se ahorra
    c_RG = float(_sub_costos([id_relleno], [id_estacion], tag)[0, 0])
    c_iE = c_iE + c_RG
    af = np.array([alpha_peso(cf.get(i, 0.0)) if cf else 1.0 for i in nodos])

    if n > 1000:
        from scipy.spatial import KDTree
        coords = np.array([(G.nodes[_b(x)]['x'], G.nodes[_b(x)]['y']) for x in nodos])
        K = min(K_VECINOS_CW, n)
        _, ind = KDTree(coords).query(coords, k=K)
        I = np.repeat(np.arange(n), K - 1)
        J = ind[:, 1:].reshape(-1)
        ia = np.array([_IDX[_b(x)] for x in nodos])
        C = _costos_pares(ia, I, J, tag)
        S = c_iE[I] + c_Sj[J] - af[I] * C
        keep = S > 0
        I, J, S = I[keep], J[keep], S[keep]
    else:
        C = _sub_costos(nodos, nodos, tag)
        if ACELERADOR_GPU and ACELERADOR_GPU.disponible and n > 10:
            try:
                ah = ACELERADOR_GPU.calcular_ahorros_gpu(C.astype(np.float32), c_iE.astype(np.float32),
                                                         c_Sj.astype(np.float32), af.astype(np.float32), nodos)
                if ah is not None:
                    return [(d['i'], d['j'], d['saving']) for d in ah]
            except Exception:
                pass
        S2 = c_iE[:, None] + c_Sj[None, :] - af[:, None] * C
        np.fill_diagonal(S2, 0.0)
        I, J = np.nonzero(S2 > 0)
        S = S2[I, J]

    order = np.argsort(-S, kind='stable')
    I, J, S = I[order].tolist(), J[order].tolist(), S[order].tolist()
    return [(nodos[a], nodos[b], s) for a, b, s in zip(I, J, S)]

def _fusionar(rutas, ahorros, t_rec_max):
    """
    Une rutas según la lista de ahorros. Una fusión solo se acepta si la ruta resultante cumple:
      - carga <= capacidad (12 t)
      - tiempo de recolección <= 4 h (ventana de la zona)
      - turno completo (garaje->zona->relleno+20 min->garaje) <= 6.8 h
    """
    fin = {d['camino'][-1]: rid for rid, d in rutas.items()}
    ini = {d['camino'][0]:  rid for rid, d in rutas.items()}
    t_rec = {rid: sum(t_leg(d['camino'][k], d['camino'][k+1]) for k in range(len(d['camino'])-1))
             for rid, d in rutas.items()}
    for i, j, _s in ahorros:
        ri = fin.get(i); rj = ini.get(j)
        if ri is None or rj is None or ri == rj:
            continue
        c = rutas[ri]['carga'] + rutas[rj]['carga']
        if c > CAPACIDAD_MAXIMA_KG + 1e-6:
            continue
        trc = t_rec[ri] + t_leg(i, j) + t_rec[rj]
        if trc > t_rec_max:
            continue
        ini_c = rutas[ri]['camino'][0]
        fin_c = rutas[rj]['camino'][-1]
        if t_aprox(ini_c) + trc + t_desc(fin_c) + T_RET_CASA > T_TURNO:
            continue
        rutas[ri]['camino'].extend(rutas[rj]['camino'])
        rutas[ri]['carga'] = c
        t_rec[ri] = trc
        del fin[i]; del ini[j]
        fin[fin_c] = ri
        del rutas[rj]; del t_rec[rj]
    return rutas

def _motor_con_repasadas(rutas, nodos, tag, t_rec_max, usar_fase=False, max_pasadas=MAX_PASADAS_CW):
    """Pasada 1 con vecinos K; luego repasadas solo entre extremos vigentes hasta que no se pueda fusionar más."""
    def _cf(rs):
        return {d['camino'][-1]: d['carga'] for d in rs.values()} if usar_fase else None
    rutas = _fusionar(rutas, _calc_ahorros(nodos, tag, _cf(rutas)), t_rec_max)
    for _ in range(max_pasadas):
        n_prev = len(rutas)
        extremos = list({d['camino'][0] for d in rutas.values()} | {d['camino'][-1] for d in rutas.values()})
        rutas = _fusionar(rutas, _calc_ahorros(extremos, tag, _cf(rutas)), t_rec_max)
        if len(rutas) == n_prev:
            break
    return rutas

def _ejecutar_cw_tag(tag, nodos, dem, t_rec_max, n_iter=N_ITER_CW):
    mejor = None; mejor_f = float('inf')
    for it in range(n_iter):
        nodos_ord = list(nodos)
        if it > 0:
            rng = np.random.RandomState(it*13)
            n_p = max(1, len(nodos_ord)//10)
            idx = rng.choice(len(nodos_ord), n_p, replace=False)
            shu = [nodos_ord[i] for i in idx]; rng.shuffle(shu)
            for oi, vv in zip(idx, shu): nodos_ord[oi] = vv
        rutas = {n: {'camino': [n], 'carga': dem[n]} for n in nodos_ord}
        rutas = _motor_con_repasadas(rutas, nodos_ord, tag, t_rec_max,
                                     usar_fase=(MODO_RECALCULO == 'por_fase'))
        viajes = [{'camino': list(d['camino']), 'carga': d['carga']} for d in rutas.values()]
        f = costo_solucion(viajes)
        if f < mejor_f: mejor_f = f; mejor = viajes
    return mejor

# ------------------------------------------------------------
# Mejora local del orden dentro de cada ruta (garaje y relleno fijos en los extremos)
# Los costos son DIRIGIDOS (calles de un sentido); el 2-opt incluye el costo de invertir el tramo.
# ------------------------------------------------------------
def _D_local(nodos_ext):
    idx = [_IDX[_b(n)] for n in nodos_ext]
    sub = _MD[np.ix_(idx, idx)].astype(np.float64)
    sub[sub >= 1e8] = PENALIZACION_INALCANZABLE
    return sub.tolist()

def _prefijos(seq, D):
    m = len(seq)
    F = [0.0]*m; B = [0.0]*m
    for k in range(1, m):
        F[k] = F[k-1] + D[seq[k-1]][seq[k]]
        B[k] = B[k-1] + D[seq[k]][seq[k-1]]
    return F, B

def _two_opt(seq, D, max_iter):
    m = len(seq); it = 0; mejoro = True
    while mejoro and it < max_iter:
        mejoro = False; it += 1
        F, B = _prefijos(seq, D)
        for i in range(0, m - 3):
            for j in range(i + 2, m - 1):
                a, b, c, d = seq[i], seq[i+1], seq[j], seq[j+1]
                delta = (D[a][c] + D[b][d] + (B[j] - B[i+1])) - (D[a][b] + D[c][d] + (F[j] - F[i+1]))
                if delta < -1e-6:
                    seq[i+1:j+1] = seq[i+1:j+1][::-1]
                    F, B = _prefijos(seq, D)
                    mejoro = True
    return seq

def _or_opt(seq, D, L, max_iter):
    m = len(seq); it = 0; mejoro = True
    while mejoro and it < max_iter:
        mejoro = False; it += 1
        for p in range(1, m - L):
            seg = seq[p:p+L]
            prev = seq[p-1]; nxt = seq[p+L]
            ganancia_quitar = D[prev][seg[0]] + D[seg[-1]][nxt] - D[prev][nxt]
            int_f = sum(D[seg[k]][seg[k+1]] for k in range(L-1))
            int_b = sum(D[seg[k+1]][seg[k]] for k in range(L-1))
            rest = seq[:p] + seq[p+L:]
            mejor_g = 1e-6; mq = -1; mrev = False
            for q in range(1, len(rest)):
                if q == p:
                    continue
                a = rest[q-1]; b = rest[q]
                base = D[a][b]
                g = ganancia_quitar - (D[a][seg[0]] + D[seg[-1]][b] - base)
                if g > mejor_g:
                    mejor_g = g; mq = q; mrev = False
                if L > 1:
                    g = ganancia_quitar - (D[a][seg[-1]] + D[seg[0]][b] - base + (int_b - int_f))
                    if g > mejor_g:
                        mejor_g = g; mq = q; mrev = True
            if mq != -1:
                s = seg[::-1] if mrev else seg
                seq = rest[:mq] + s + rest[mq:]
                mejoro = True
    return seq

def _orden_nn(D, interior):
    pend = set(interior); cur = 0; out = []
    while pend:
        nxt = min(pend, key=lambda k: D[cur][k])
        out.append(nxt); pend.remove(nxt); cur = nxt
    return out

def _orden_angulo(ext, interior):
    """Orden angular alrededor del centroide, empezando por el cliente más cercano al garaje."""
    xs = [G.nodes[_b(ext[k])]['x'] for k in interior]
    ys = [G.nodes[_b(ext[k])]['y'] for k in interior]
    cx = sum(xs)/len(xs); cy = sum(ys)/len(ys)
    inicio = min(interior, key=lambda k: dj_safe(id_estacion, ext[k]))
    ang_ref = np.arctan2(G.nodes[_b(ext[inicio])]['y'] - cy, G.nodes[_b(ext[inicio])]['x'] - cx)
    def ang(k):
        a = np.arctan2(G.nodes[_b(ext[k])]['y'] - cy, G.nodes[_b(ext[k])]['x'] - cx) - ang_ref
        return a + 2*np.pi if a < 0 else a
    return sorted(interior, key=ang)

def _eval_seq(seq, D):
    """(distancia del camino garaje..relleno, t_recolección, t_total del turno)"""
    m = len(seq)
    t_a = D[seq[0]][seq[1]] / V_ACERCAMIENTO
    t_r = 0.0
    for k in range(1, m - 2):
        t_r += t_tramo_rec(D[seq[k]][seq[k+1]])
    t_r += (m - 2) * TIEMPO_PARADA_SEG
    t_d = D[seq[-2]][seq[-1]] / V_A_RELLENO + T_RELLENO_SEG
    dist = sum(D[seq[k]][seq[k+1]] for k in range(m - 1))
    return dist, t_r, t_a + t_r + t_d + T_RET_CASA

def optimizar_orden_ruta(camino, t_rec_max):
    """
    Reordena los clientes de UNA ruta (candidatos: orden de C&W, y NN/ángulo + 2-opt + Or-opt).
    Solo acepta candidatos que sigan cumpliendo 4 h de recolección y el turno; elige el de menor distancia.
    """
    if len(camino) <= 1:
        return list(camino)
    ext = [id_estacion] + list(camino) + [id_relleno]
    D = _D_local(ext); m = len(ext)
    interior = list(range(1, m - 1))

    def pipeline(s):
        s = _two_opt(list(s), D, MAX_ITER_2OPT)
        for L in (1, 2, 3):
            if m - 2 >= L + 1:
                s = _or_opt(s, D, L, MAX_ITER_OROPT)
        return _two_opt(s, D, MAX_ITER_2OPT // 2)

    base = [0] + interior + [m - 1]
    cands = [base,
             pipeline(base),
             pipeline([0] + _orden_nn(D, interior) + [m - 1]),
             pipeline([0] + _orden_angulo(ext, interior) + [m - 1])]
    validos = []
    for s in cands:
        d, tr, tt = _eval_seq(s, D)
        if tr <= t_rec_max + 1e-6 and tt <= T_TURNO + 1e-6:
            validos.append((d, s))
    if not validos:
        return list(camino)
    mejor = min(validos, key=lambda x: x[0])[1]
    nuevo = [ext[k] for k in mejor[1:-1]]
    assert sorted(map(str, nuevo)) == sorted(map(str, camino)), "optimizar_orden_ruta perdió o duplicó clientes"
    return nuevo

# ------------------------------------------------------------
# Detección/reparación de bucles físicos (sobre la ruta física garaje -> ... -> relleno)
# ------------------------------------------------------------
def detectar_bucles_ruta(ruta, umbral_repeticion=2):
    aristas_count = defaultdict(int)
    prev = id_estacion
    for nodo in list(ruta) + [id_relleno]:
        path = ruta_tag_safe(prev, nodo, 'dist')
        if path is None:
            return {"error": True}
        for i in range(len(path) - 1):
            key = (min(path[i], path[i+1]), max(path[i], path[i+1]))
            aristas_count[key] += 1
        prev = nodo
    return {k: v for k, v in aristas_count.items() if v >= umbral_repeticion}

def ruta_tiene_bucle(ruta):
    info = detectar_bucles_ruta(ruta)
    if "error" in info:
        return False
    return len(info) > 0

def reparar_bucles(ruta, t_rec_max, max_intentos=10, seed=0):
    """Invierte tramos al azar para reducir aristas repetidas; solo acepta cambios factibles y casi sin costo."""
    if not ruta_tiene_bucle(ruta):
        return ruta
    rng = random.Random(seed)
    mejor = list(ruta)
    mejor_rep = len(detectar_bucles_ruta(mejor))
    d0 = dist_ruta_m(mejor)
    carga = None
    for _ in range(max_intentos):
        if len(mejor) < 2:
            break
        i, j = sorted(rng.sample(range(len(mejor)), 2))
        cand = mejor[:i] + mejor[i:j+1][::-1] + mejor[j+1:]
        _, tr, _, _, tt = tiempos_ruta(cand)
        if tr > t_rec_max + 1e-6 or tt > T_TURNO + 1e-6 or dist_ruta_m(cand) > d0 * 1.02:
            continue
        reps = len(detectar_bucles_ruta(cand))
        if reps < mejor_rep:
            mejor = cand; mejor_rep = reps
            if mejor_rep == 0:
                break
    return mejor

# ------------------------------------------------------------
# Resolver una corrida (una zona y un tipo de día)
# ------------------------------------------------------------
_VIRT_NEXT = [-1]

def _dividir_nodos_grandes(nodos, dem):
    """Si un nodo supera la capacidad de un camión, su demanda se reparte en nodos virtuales (misma ubicación)."""
    nodos_out = []; dem_out = dict(dem); n_div = 0
    for n in nodos:
        kg = dem[n]
        if kg <= CAPACIDAD_MAXIMA_KG:
            nodos_out.append(n); continue
        k = int(np.ceil(kg / CAPACIDAD_MAXIMA_KG))
        parte = round(kg / k, 2)
        dem_out[n] = parte; nodos_out.append(n)
        resto = round(kg - parte * (k - 1), 2)
        for t in range(k - 1):
            v = _VIRT_NEXT[0]; _VIRT_NEXT[0] -= 1
            _ALIAS[v] = _b(n)
            dem_out[v] = parte
            nodos_out.append(v)
        dem_out[n] = resto if resto > 0 else parte
        n_div += 1
    return nodos_out, dem_out, n_div

# ------------------------------------------------------------
# MEJORA ENTRE RUTAS (posterior a Clarke & Wright)
#   C&W es voraz: une rutas una sola vez y nunca mueve paradas de una ruta a otra. Esta etapa:
#     1) intenta VACIAR la ruta más pequeña repartiendo sus paradas en las demás (inserción más barata);
#     2) RELOCATE: mueve una parada a otra ruta si baja el costo;
#     3) SWAP: intercambia dos paradas de rutas distintas si baja el costo.
#   Todo movimiento respeta carga <= 12 t, recolección <= 4 h y turno <= 6.8 h.
# ------------------------------------------------------------
def mejorar_entre_rutas(rutas, dem, t_rec_max, nodos_run):
    t0 = time.time()
    G_, R_ = id_estacion, id_relleno
    PAR, CAP = TIEMPO_PARADA_SEG, CAPACIDAD_MAXIMA_KG
    CV = COSTO_VARIABLE_KM / 1000.0                                   # USD por metro
    FIX = COSTO_TRIPULACION_RUTA + CV * dj_safe(R_, G_)               # costo fijo de una ruta (tripulación + retorno)

    def ok(u, v):
        return dj(u, v) < 1e8
    def lt(u, v):                                                     # tiempo (s) de un tramo, según su tipo
        d = dj_safe(u, v)
        if u == G_: return d / V_ACERCAMIENTO
        if v == R_: return d / V_A_RELLENO
        return t_tramo_rec(d)
    def lr(u, v):                                                     # tiempo de recolección (solo tramos entre paradas)
        if u == G_ or v == R_: return 0.0
        return t_tramo_rec(dj_safe(u, v))

    def agg(P):
        tr = tt = km = 0.0
        for u, v in zip(P[:-1], P[1:]):
            tr += lr(u, v); tt += lt(u, v); km += dj_safe(u, v)
        n = len(P) - 2
        return {'P': P, 'carga': sum(dem[x] for x in P[1:-1]), 'tr': tr + n * PAR,
                'tt': tt + n * PAR + T_RELLENO_SEG + T_RET_CASA, 'km': km}

    def d_ins(Rt, k, x):                                              # insertar x entre P[k] y P[k+1]
        P = Rt['P']; u, v = P[k], P[k + 1]
        if not (ok(u, x) and ok(x, v)): return None
        dtr = lr(u, x) + lr(x, v) - lr(u, v) + PAR
        dtt = lt(u, x) + lt(x, v) - lt(u, v) + PAR
        if (Rt['carga'] + dem[x] > CAP + 1e-6 or Rt['tr'] + dtr > t_rec_max + 1e-6 or Rt['tt'] + dtt > T_TURNO + 1e-6):
            return None
        return dj_safe(u, x) + dj_safe(x, v) - dj_safe(u, v), dtr, dtt

    def d_rem(Rt, i):                                                 # quitar P[i]
        P = Rt['P']; x = P[i]; u, v = P[i - 1], P[i + 1]
        if not ok(u, v): return None
        dtr = lr(u, v) - lr(u, x) - lr(x, v) - PAR
        dtt = lt(u, v) - lt(u, x) - lt(x, v) - PAR
        if Rt['tr'] + dtr > t_rec_max + 1e-6 or Rt['tt'] + dtt > T_TURNO + 1e-6: return None
        return dj_safe(u, v) - dj_safe(u, x) - dj_safe(x, v), dtr, dtt

    def d_sw(Rt, i, xold, xnew):                                      # reemplazar P[i]=xold por xnew
        P = Rt['P']; u, v = P[i - 1], P[i + 1]
        if not (ok(u, xnew) and ok(xnew, v)): return None
        dtr = lr(u, xnew) + lr(xnew, v) - lr(u, xold) - lr(xold, v)
        dtt = lt(u, xnew) + lt(xnew, v) - lt(u, xold) - lt(xold, v)
        if (Rt['carga'] - dem[xold] + dem[xnew] > CAP + 1e-6 or Rt['tr'] + dtr > t_rec_max + 1e-6
                or Rt['tt'] + dtt > T_TURNO + 1e-6):
            return None
        return dj_safe(u, xnew) + dj_safe(xnew, v) - dj_safe(u, xold) - dj_safe(xold, v), dtr, dtt

    # Vecinos (por distancia de red simétrica) de cada parada
    nodos = list(dict.fromkeys(nodos_run)); n = len(nodos)
    ia = np.array([_IDX[_b(x)] for x in nodos])
    sub = _MD[np.ix_(ia, ia)]; sub = np.minimum(sub, sub.T)
    K = min(MEJORA_K_VECINOS, n - 1)
    vec = {x: [] for x in nodos}
    if K >= 1:
        part = np.argpartition(sub, K, axis=1)[:, :K + 1]
        for i, x in enumerate(nodos):
            vec[x] = [nodos[j] for j in part[i] if j != i]

    R = {k: agg([G_] + list(r['camino']) + [R_]) for k, r in enumerate(rutas)}
    where = {x: k for k, Rt in R.items() for x in Rt['P'][1:-1]}
    info = {'vaciadas': 0, 'relocate': 0, 'swap': 0}

    def vaciar(key):
        trab = {k: {'P': list(v['P']), 'carga': v['carga'], 'tr': v['tr'], 'tt': v['tt'], 'km': v['km']}
                for k, v in R.items() if k != key}
        w = {x: k for x, k in where.items() if k != key}
        extra_km = 0.0
        for x in sorted(R[key]['P'][1:-1], key=lambda s_: -dem[s_]):
            mejor = None
            for y in vec[x]:
                k2 = w.get(y)
                if k2 is None: continue
                Rt = trab[k2]; j = Rt['P'].index(y)
                for pos in (j - 1, j):
                    d = d_ins(Rt, pos, x)
                    if d is not None and (mejor is None or d[0] < mejor[0][0]):
                        mejor = (d, k2, pos)
            if mejor is None:
                return False
            d, k2, pos = mejor; Rt = trab[k2]
            Rt['P'].insert(pos + 1, x); Rt['carga'] += dem[x]; Rt['tr'] += d[1]; Rt['tt'] += d[2]; Rt['km'] += d[0]
            w[x] = k2; extra_km += d[0]
        if FIX + CV * R[key]['km'] - CV * extra_km <= 0:
            return False
        R.clear(); R.update(trab); where.clear(); where.update(w)
        return True

    def fase_vaciado():
        total = 0; cambio = True
        while cambio and time.time() - t0 < MEJORA_LIMITE_SEG:
            cambio = False
            for key in sorted(R, key=lambda k: R[k]['carga']):
                if vaciar(key):
                    total += 1; cambio = True
                    break
        return total

    def pase_movimientos():
        mov = 0
        for x in list(nodos):
            if time.time() - t0 > MEJORA_LIMITE_SEG: break
            a = where[x]; Ra = R[a]; i = Ra['P'].index(x)
            vacia = (len(Ra['P']) == 3)
            rem = (-Ra['km'], 0.0, 0.0) if vacia else d_rem(Ra, i)
            mejor = None
            if rem is not None:
                for y in vec[x]:                                      # RELOCATE
                    b = where[y]
                    if b == a: continue
                    Rb = R[b]; j = Rb['P'].index(y)
                    for pos in (j - 1, j):
                        d = d_ins(Rb, pos, x)
                        if d is None: continue
                        delta = CV * (d[0] + rem[0]) - (FIX if vacia else 0.0)
                        if delta < -0.01 and (mejor is None or delta < mejor[0]):
                            mejor = (delta, b, pos, d)
            if mejor is not None:
                _, b, pos, d = mejor; Rb = R[b]
                if vacia:
                    del R[a]
                else:
                    del Ra['P'][i]; Ra['carga'] -= dem[x]; Ra['tr'] += rem[1]; Ra['tt'] += rem[2]; Ra['km'] += rem[0]
                Rb['P'].insert(pos + 1, x); Rb['carga'] += dem[x]; Rb['tr'] += d[1]; Rb['tt'] += d[2]; Rb['km'] += d[0]
                where[x] = b; info['relocate'] += 1; mov += 1
                continue
            for y in vec[x]:                                          # SWAP (primera mejora)
                b = where[y]
                if b == a: continue
                Rb = R[b]; j = Rb['P'].index(y)
                da = d_sw(Ra, i, x, y)
                if da is None: continue
                db = d_sw(Rb, j, y, x)
                if db is None: continue
                if CV * (da[0] + db[0]) < -0.01:
                    Ra['P'][i] = y; Ra['carga'] += dem[y] - dem[x]; Ra['tr'] += da[1]; Ra['tt'] += da[2]; Ra['km'] += da[0]
                    Rb['P'][j] = x; Rb['carga'] += dem[x] - dem[y]; Rb['tr'] += db[1]; Rb['tt'] += db[2]; Rb['km'] += db[0]
                    where[x] = b; where[y] = a; info['swap'] += 1; mov += 1
                    break
        return mov

    for _ in range(MEJORA_MAX_PASADAS):
        if time.time() - t0 > MEJORA_LIMITE_SEG: break
        nv = fase_vaciado(); info['vaciadas'] += nv
        nm = pase_movimientos()
        if nv == 0 and nm == 0: break
    info['vaciadas'] += fase_vaciado()

    # Validación final con las funciones oficiales; si algo falla se devuelve la solución de entrada
    salida = []
    for Rt in R.values():
        cam = Rt['P'][1:-1]
        carga = sum(dem[x] for x in cam)
        if not cam or not ruta_factible(cam, carga, t_rec_max):
            return [{'camino': list(r['camino']), 'carga': r['carga']} for r in rutas], dict(info, descartada=True)
        salida.append({'camino': cam, 'carga': carga})
    if (sorted(map(str, (x for r in salida for x in r['camino']))) !=
            sorted(map(str, (x for r in rutas for x in r['camino'])))):
        return [{'camino': list(r['camino']), 'carga': r['carga']} for r in rutas], dict(info, descartada=True)
    info['seg'] = time.time() - t0
    return salida, info

def resolver_corrida(nodos, dem_dia, dias, t_rec_max, verbose=True, etiqueta=''):
    """
    nodos   : clientes (esquinas compactadas) de la zona
    dem_dia : kg/día de cada nodo (un día de generación)
    dias    : días acumulados (3 el primer día de la semana, 2 los demás)
    """
    dem = {n: round(dem_dia[n] * dias, 3) for n in nodos}
    nodos_run, dem, n_div = _dividir_nodos_grandes(list(nodos), dem)
    if n_div and verbose:
        print(f"    AVISO: {n_div} nodos superaban {CAPACIDAD_MAXIMA_KG:.0f} kg y se dividieron en nodos virtuales")

    sols = {}
    for tag in ('dist', 'tiempo', 'combo'):
        rutas = _ejecutar_cw_tag(tag, nodos_run, dem, t_rec_max)
        rutas = [{'camino': optimizar_orden_ruta(r['camino'], t_rec_max), 'carga': r['carga']} for r in rutas]
        sols[tag] = (rutas, costo_solucion(rutas))
        if verbose:
            km = sum(dist_ruta_m(r['camino']) for r in rutas) / 1000
            print(f"    [{etiqueta} {tag:6s}] {len(rutas):3d} rutas | {km:8.1f} km | {sols[tag][1]:10.2f} USD")
    tag_g = min(sols, key=lambda t: sols[t][1])
    rutas = sols[tag_g][0]

    # Solución BASE de Clarke & Wright (se reporta aparte) y mejora entre rutas
    cw_base = {'rutas': len(rutas), 'km': sum(dist_ruta_m(r['camino']) for r in rutas) / 1000.0,
               'costo': costo_solucion(rutas)}
    mejora_aplicada = False
    if USAR_MEJORA_ENTRE_RUTAS and len(rutas) > 1:
        mej, inf_m = mejorar_entre_rutas(rutas, dem, t_rec_max, nodos_run)
        mej = [{'camino': optimizar_orden_ruta(r['camino'], t_rec_max), 'carga': r['carga']} for r in mej]
        c_mej = costo_solucion(mej)
        if c_mej < cw_base['costo'] - 1e-6 and not inf_m.get('descartada'):
            rutas = mej; mejora_aplicada = True
        if verbose:
            km_m = sum(dist_ruta_m(r['camino']) for r in mej) / 1000
            print(f"    [{etiqueta} C&W base ] {cw_base['rutas']:3d} rutas | {cw_base['km']:8.1f} km | {cw_base['costo']:10.2f} USD")
            print(f"    [{etiqueta} + mejora ] {len(mej):3d} rutas | {km_m:8.1f} km | {c_mej:10.2f} USD "
                  f"(rutas vaciadas {inf_m['vaciadas']}, relocate {inf_m['relocate']}, swap {inf_m['swap']}"
                  f"{', DESCARTADA' if inf_m.get('descartada') else ''})")

    # Posproceso (solo a la solución ganadora). Se conserva la ruta previa si
    # cualquier reparación posterior deja de cumplir conectividad, carga o tiempos.
    for r in rutas:
        cam_original = list(r['camino'])
        cam = list(cam_original)
        if len(cam) >= 4:
            d0 = dist_ruta_m(cam)
            if USAR_ELIMINAR_CRUCES:
                c2 = eliminar_cruces_reales(cam, max_iter=50)
                if set(c2) == set(cam) and ruta_factible(c2, r['carga'], t_rec_max) and dist_ruta_m(c2) <= d0 * 1.02:
                    cam = c2
            if USAR_REPARAR_BUCLES:
                c3 = reparar_bucles(cam, t_rec_max)
                if set(c3) == set(cam) and ruta_factible(c3, r['carga'], t_rec_max):
                    cam = c3
        if not ruta_factible(cam, r['carga'], t_rec_max):
            cam = cam_original
        r['camino'] = cam

    # Resultado detallado
    out = []
    for k, r in enumerate(sorted(rutas, key=lambda x: -x['carga']), start=1):
        cam = r['camino']
        ta, tr, td, tret, tt = tiempos_ruta(cam)
        dkm = dist_ruta_m(cam) / 1000.0
        km_rec = sum(dj_safe(cam[q], cam[q+1]) for q in range(len(cam) - 1)) / 1000.0   # solo entre clientes
        out.append({'id': k, 'camino': cam, 'carga': sum(dem[n] for n in cam), 'km_rec': km_rec,
                    't_aprox': ta, 't_rec': tr, 't_desc': td, 't_ret': tret, 't_total': tt,
                    'km': dkm, 'costo': COSTO_VARIABLE_KM * dkm + COSTO_TRIPULACION_RUTA})

    # Verificaciones
    cubiertos = [n for r in out for n in r['camino']]
    faltan = set(nodos_run) - set(cubiertos)
    dup = len(cubiertos) - len(set(cubiertos))
    inf_c = [r['id'] for r in out if r['carga'] > CAPACIDAD_MAXIMA_KG + 1e-6]
    inf_tr = [r['id'] for r in out if r['t_rec'] > t_rec_max + 1e-6]
    inf_tt = [r['id'] for r in out if r['t_total'] > T_TURNO + 1e-6]
    inf_con = [r['id'] for r in out if not ruta_factible(r['camino'], r['carga'], t_rec_max)]
    return {'rutas': out, 'metrica': tag_g, 'dem': dem, 'dias': dias,
            'demanda_kg': sum(dem[n] for n in nodos_run),
            'faltan': len(faltan), 'duplicados': dup,
            'inf_carga': inf_c, 'inf_recoleccion': inf_tr, 'inf_turno': inf_tt,
            'inf_conectividad': inf_con,
            'costo_por_metrica': {t: v[1] for t, v in sols.items()},
            'cw_base': cw_base, 'mejora_aplicada': mejora_aplicada}

# ============================================================
# EXPORTACIÓN DE UNA CORRIDA (zona + tipo de día)
# ============================================================
CORRIDA_VISOR = (1, 'primero')     # corrida que se copia a la carpeta del script para el visor MapaRutas.py
trans_js = Transformer.from_crs("epsg:32717", "epsg:4326", always_xy=True)

def fmt_t(seg):
    h = seg / 3600.0
    hr = int(h); mn = int(round((h - hr) * 60))
    if mn == 60: hr += 1; mn = 0
    return f"{hr}h {mn}m"

def exportar_corrida(z, tipo, res):
    pref = f"Z{z}_{tipo}"
    crs_proy = G.graph['crs']
    lineas, filas_det, filas_res, camiones_js = [], [], [], []
    gr = dict(c=0.0, km=0.0, t=0.0, usd=0.0, ncl=0)

    for r in res['rutas']:
        cam = r['camino']; rid = r['id']
        tramos = {'1. Aproximación': [], '2. Recolección': [], '3. Descarga': [], '4. Retorno': []}
        puntos = []

        def _pts(path, nombre, tipo_js, saltar_primero):
            raw = coords_from_path(path) if path else []
            for idx, d in enumerate(raw):
                tramos[nombre].append((d['x'], d['y']))
                if saltar_primero and idx == 0:
                    continue
                lon, lat = trans_js.transform(d['x'], d['y'])
                puntos.append({'lat': lat, 'lon': lon, 'tipo': tipo_js, 'edge_id': d['edge_id'],
                               'from_node': d['from_node'], 'to_node': d['to_node'], 'oneway': d['oneway']})

        _pts(ruta_tag(id_estacion, cam[0], 'dist'), '1. Aproximación', 'Aprox', False)
        for k in range(len(cam) - 1):
            _pts(ruta_tag(cam[k], cam[k+1], 'dist'), '2. Recolección', 'Recoleccion', True)
        _pts(ruta_tag(cam[-1], id_relleno, 'dist'), '3. Descarga', 'Descarga', True)
        _pts(ruta_tag(id_relleno, id_estacion, 'dist'), '4. Retorno', 'Retorno', True)

        for nombre, pts in tramos.items():
            pts_c = [p for i, p in enumerate(pts) if i == 0 or p != pts[i-1]]
            if len(pts_c) >= 2:
                lineas.append({'ruta': rid, 'tramo': nombre, 'carga_kg': round(r['carga'], 1),
                               'km_ruta': round(r['km'], 2), 'geometry': LineString(pts_c)})

        ncl = len([n for n in cam if _b(n) in set_clientes])
        gal = r['km'] / REND_KM_GAL
        co2 = gal * EMISION_KG_GAL
        co = r['km'] * FACTOR_CO_G_KM / 1000.0
        filas_det.append({'Camión': rid, 'Viaje': 1, 'Tipo': 'Recolección', 'Origen': 'Garaje', 'Destino': 'Relleno',
                          'Clientes': ncl, 'Carga (kg)': round(r['carga'], 2),
                          'Habitantes equivalentes': round(r['carga'] / max(1, int(res.get('dias', DIAS_PRIMER_DIA if tipo == 'primero' else DIAS_OTRO_DIA))) / GENERACION_PER_CAPITA_DIA_KG, 2),
                          'Distancia (km)': round(r['km'], 2),
                          'Galones': round(gal, 2), 'Costo ($)': round(r['costo'], 2), 'Duración': fmt_t(r['t_total']),
                          'Aprox (h)': round(r['t_aprox']/3600, 2), 'Recolección (h)': round(r['t_rec']/3600, 2),
                          'Descarga+relleno (h)': round(r['t_desc']/3600, 2), 'Retorno (h)': round(r['t_ret']/3600, 2),
                          'CO2 (kg)': round(co2, 2), 'CO (kg)': round(co, 4), 'Tiempo total (h)': round(r['t_total']/3600, 3),
                          'Mantenimiento (USD)': round(r['km'] * MANTENIMIENTO_USD_KM, 2),
                          'Combustible (USD)': round(gal * PRECIO_DIESEL, 2), 'Zona': z, 'Tipo día': tipo})
        filas_res.append({'Unidad': f"Ruta {rid}", 'Viajes': 1, 'Clientes': ncl,
                          'Carga (Ton)': round(r['carga']/1000, 3),
                          'Habitantes equivalentes': round(r['carga'] / max(1, int(res.get('dias', DIAS_PRIMER_DIA if tipo == 'primero' else DIAS_OTRO_DIA))) / GENERACION_PER_CAPITA_DIA_KG, 2),
                          'Distancia (km)': round(r['km'], 2),
                          'Eficiencia (Ton/km)': round((r['carga']/1000)/r['km'], 4) if r['km'] else 0,
                          'Consumo (Gal)': round(gal, 2), 'CO2 (kg)': round(co2, 2), 'CO (kg)': round(co, 4),
                          'Mantenimiento (USD)': round(r['km'] * MANTENIMIENTO_USD_KM, 2),
                          'Combustible (USD)': round(gal * PRECIO_DIESEL, 2), 'Tiempo total (h)': round(r['t_total']/3600, 3),
                          'Costo ($)': round(r['costo'], 2), 'Jornada': fmt_t(r['t_total'])})
        gr['c'] += r['carga']; gr['km'] += r['km']; gr['t'] += r['t_total']; gr['usd'] += r['costo']; gr['ncl'] += ncl
        camiones_js.append({'id': rid, 'nombre': f"Ruta {rid}", 'color': f"hsl({(rid * 37) % 360}, 70%, 50%)",
                            'puntos': puntos})

    filas_res.append({'Unidad': 'TOTAL FLOTA', 'Viajes': len(res['rutas']), 'Clientes': gr['ncl'],
                      'Carga (Ton)': round(gr['c']/1000, 3), 'Distancia (km)': round(gr['km'], 2),
                      'Eficiencia (Ton/km)': round((gr['c']/1000)/gr['km'], 4) if gr['km'] else 0,
                      'Consumo (Gal)': round(gr['km']/REND_KM_GAL, 2),
                      'CO2 (kg)': round(gr['km']/REND_KM_GAL*EMISION_KG_GAL, 2),
                      'CO (kg)': round(gr['km']*FACTOR_CO_G_KM/1000.0, 4),
                      'Mantenimiento (USD)': round(gr['km']*MANTENIMIENTO_USD_KM, 2),
                      'Combustible (USD)': round(gr['km']/REND_KM_GAL*PRECIO_DIESEL, 2),
                      'Tiempo total (h)': round(gr['t']/3600, 3), 'Costo ($)': round(gr['usd'], 2),
                      'Jornada': fmt_t(gr['t'])})
    df_res = pd.DataFrame(filas_res); df_det = pd.DataFrame(filas_det)
    df_res.to_csv(os.path.join(DIR_RESULTADOS, f"{pref}_resumen.csv"), index=False)
    df_det.to_csv(os.path.join(DIR_RESULTADOS, f"{pref}_detalle.csv"), index=False)
    if lineas:
        gpd.GeoDataFrame(lineas, crs=crs_proy).to_file(os.path.join(DIR_RESULTADOS, f"{pref}_rutas.gpkg"), driver="GPKG")

    nodos_vis = list(dict.fromkeys(n for r in res['rutas'] for n in r['camino'] if n in G.nodes))
    gdf_cli = gpd.GeoDataFrame([
        {'id_nodo': n, 'demanda_kg': round(res['dem'].get(n, 0), 2),
         'demanda_kg_dia': round(float(G.nodes[n].get('demanda_kg', 0.0)), 3),
         'habitantes_equivalentes_dia': round(float(G.nodes[n].get('demanda_kg', 0.0))/GENERACION_PER_CAPITA_DIA_KG, 3),
         'habitantes_equivalentes_escenario': round(float(res['dem'].get(n, 0.0))/(GENERACION_PER_CAPITA_DIA_KG*max(1, int(res.get('dias', DIAS_PRIMER_DIA if tipo == 'primero' else DIAS_OTRO_DIA)))), 3),
         'n_clientes_orig': len(mapa_p2c.get(n, [n])), 'parroquia': G.nodes[n].get('parroquia', ''),
         'zona': z, 'tipo_dia': tipo, 'es_esquina': int(G.nodes[n].get('es_esquina', 0)),
         'geometry': Point(G.nodes[n]['x'], G.nodes[n]['y'])}
        for n in nodos_vis], crs=crs_proy)
    gdf_cli.to_crs(epsg=4326).to_file(os.path.join(DIR_RESULTADOS, f"{pref}_clientes.geojson"), driver="GeoJSON")
    with open(os.path.join(DIR_RESULTADOS, f"{pref}_datos_rutas.js"), 'w', encoding='utf-8') as f:
        f.write("const camionesData = "); json.dump(camiones_js, f, indent=1, default=str); f.write(";")
    with open(os.path.join(DIR_RESULTADOS, f"{pref}_secuencias.json"), 'w', encoding='utf-8') as f:
        json.dump({r['id']: [str(n) for n in r['camino']] for r in res['rutas']}, f, ensure_ascii=False, indent=1)

    # Archivos con los nombres que espera MapaRutas.py (solo la corrida elegida), también junto al script
    if (z, tipo) == CORRIDA_VISOR:
        for destino in (DIR_RESULTADOS, BASE_DIR):
            try:
                df_res.to_csv(os.path.join(destino, "v9_resumen.csv"), index=False)
                df_det.to_csv(os.path.join(destino, "v9_detalle.csv"), index=False)
                gdf_cli.to_crs(epsg=4326).to_file(os.path.join(destino, "v9_clientes.geojson"), driver="GeoJSON")
                with open(os.path.join(destino, "datos_rutas.js"), 'w', encoding='utf-8') as f:
                    f.write("const camionesData = "); json.dump(camiones_js, f, indent=1, default=str); f.write(";")
            except Exception as e:
                print(f"  AVISO: no se pudieron copiar los archivos del visor a {destino}: {e}")

# ============================================================
# CORRIDAS: 8 zonas x 2 tipos de día (primer día x3, otros días x2)
# ============================================================
set_clientes = set(nodos_clientes)
ZONAS_A_CORRER = sorted(ZONA_INFO)                    # p. ej. [3, 5] para probar solo algunas
TIPOS_DIA = [('primero', DIAS_PRIMER_DIA), ('otro', DIAS_OTRO_DIA)]

print("\n" + "=" * 70)
print(f"  CORRIDAS: {len(ZONAS_A_CORRER)} zonas x {len(TIPOS_DIA)} tipos de día")
print("=" * 70)
resultados = {}
for z in ZONAS_A_CORRER:
    nodos_z = [n for n in nodos_clientes if zona_nodo[n] == z]
    info = ZONA_INFO[z]
    if not nodos_z:
        print(f"\n  Zona {z}: sin nodos, se omite")
        continue
    t_rec_max = min(T_RECOLECCION_MAX, (info['hora_fin'] - info['hora_inicio']) * 3600.0)
    print(f"\n  ZONA {z} ({info['dias']} {info['hora_inicio']:02d}-{info['hora_fin']:02d}) | {len(nodos_z)} nodos | "
          f"{sum(dem_dia[n] for n in nodos_z)/1000:.2f} t/día | recolección máx. {t_rec_max/3600:.1f} h")
    t_z = time.time()
    preparar_distancias(nodos_z)
    print(f"    Distancias zona: {len(_IDX)} nodos en {time.time()-t_z:.1f}s")
    for tipo, dias in TIPOS_DIA:
        res = resolver_corrida(nodos_z, dem_dia, dias, t_rec_max, etiqueta=f"Z{z} {tipo}")
        res['zona'] = z; res['tipo'] = tipo; res['t_rec_max'] = t_rec_max
        resultados[(z, tipo)] = res
        n_min_cap = int(np.ceil(res['demanda_kg'] / CAPACIDAD_MAXIMA_KG))
        print(f"    → {tipo:7s} x{dias}: {len(res['rutas'])} rutas (C&W base {res['cw_base']['rutas']}; mín. por capacidad {n_min_cap}) | "
              f"{res['demanda_kg']/1000:.1f} t | {sum(r['km'] for r in res['rutas']):.0f} km | "
              f"{sum(r['costo'] for r in res['rutas']):,.0f} USD | métrica ganadora: {res['metrica']}")
        if res['faltan'] or res['duplicados']:
            print(f"      ¡ERROR! faltan={res['faltan']} duplicados={res['duplicados']}")
        if res['inf_carga'] or res['inf_recoleccion'] or res['inf_turno'] or res['inf_conectividad']:
            print(f"      ¡ERROR! rutas infactibles: carga={res['inf_carga']} recolección={res['inf_recoleccion']} "
                  f"turno={res['inf_turno']} conectividad={res['inf_conectividad']}")
        if len(res['rutas']) > LIMITE_RUTAS_VENTANA:
            print(f"      ¡ATENCIÓN! {len(res['rutas'])} rutas superan el límite de {LIMITE_RUTAS_VENTANA} por horario")
        exportar_corrida(z, tipo, res)

# ============================================================
# REPORTES: por zona y día tipo, camiones por día y costo de la semana
# ============================================================
filas = []
for (z, tipo), r in sorted(resultados.items()):
    info = ZONA_INFO[z]; rs = r['rutas']
    filas.append({
        'Zona': z, 'Días': info['dias'], 'Horario': f"{info['hora_inicio']:02d}-{info['hora_fin']:02d}",
        'Día tipo': tipo, 'Días acumulados': r['dias'], 'Basura (t)': round(r['demanda_kg']/1000, 2),
        'Rutas': len(rs), 'Rutas mín. por capacidad': int(np.ceil(r['demanda_kg']/CAPACIDAD_MAXIMA_KG)),
        'Km': round(sum(x['km'] for x in rs), 1),
        'Km recolección por ruta (prom.)': round(np.mean([x['km_rec'] for x in rs]), 2),
        'Productividad (t/h recolección)': round(sum(x['carga'] for x in rs) / 1000 / max(sum(x['t_rec'] for x in rs) / 3600, 1e-9), 2),
        'Carga media por ruta (t)': round(np.mean([x['carga'] for x in rs])/1000, 2),
        'Máx. t recolección (h)': round(max(x['t_rec'] for x in rs)/3600, 2),
        'Máx. turno (h)': round(max(x['t_total'] for x in rs)/3600, 2),
        'Costo (USD)': round(sum(x['costo'] for x in rs), 2),
        'Costo por tonelada (USD/t)': round(sum(x['costo'] for x in rs) / max(r['demanda_kg']/1000.0, 1e-9), 2),
        'Tiempo total rutas (h)': round(sum(x['t_total'] for x in rs)/3600, 3),
        'Galones diésel': round(sum(x['km'] for x in rs)/REND_KM_GAL, 2),
        'Costo combustible (USD)': round(sum(x['km'] for x in rs)/REND_KM_GAL*PRECIO_DIESEL, 2),
        'Costo mantenimiento (USD)': round(sum(x['km'] for x in rs)*MANTENIMIENTO_USD_KM, 2),
        'CO2 (kg)': round(sum(x['km'] for x in rs)/REND_KM_GAL*EMISION_KG_GAL, 2),
        'CO (kg)': round(sum(x['km'] for x in rs)*FACTOR_CO_G_KM/1000.0, 4),
        'Rutas C&W base': r['cw_base']['rutas'], 'Km C&W base': round(r['cw_base']['km'], 1),
        'Costo C&W base (USD)': round(r['cw_base']['costo'], 2), 'Mejora aplicada': r['mejora_aplicada'],
        'Sin infactibles': not (r['inf_carga'] or r['inf_recoleccion'] or r['inf_turno'] or
                                r['inf_conectividad'] or r['faltan'] or r['duplicados']),
        'Cumple límite 28 rutas': len(rs) <= LIMITE_RUTAS_VENTANA,
        'Métrica ganadora': r['metrica']})
df_zd = pd.DataFrame(filas)
df_zd.to_csv(os.path.join(DIR_RESULTADOS, "resumen_zona_dia_tipo.csv"), index=False)

# Camiones por día: el mayor entre las rutas de la mañana y la suma de las rutas de la tarde y la noche
DIAS_SEMANA = [('Lunes', 'LMV', 'primero'), ('Martes', 'MJS', 'primero'), ('Miércoles', 'LMV', 'otro'),
               ('Jueves', 'MJS', 'otro'), ('Viernes', 'LMV', 'otro'), ('Sábado', 'MJS', 'otro')]
filas_d = []
for dia, grupo, tipo in DIAS_SEMANA:
    zs = [z for z in ZONAS_A_CORRER if ZONA_INFO[z]['dias'] == grupo and (z, tipo) in resultados]
    if not zs:
        continue
    manana = sum(len(resultados[(z, tipo)]['rutas']) for z in zs if ZONA_INFO[z]['hora_inicio'] < 13)
    tarde = sum(len(resultados[(z, tipo)]['rutas']) for z in zs if ZONA_INFO[z]['hora_inicio'] >= 13)
    camiones_dia = max(manana, tarde)
    filas_d.append({'Día': dia, 'Grupo': grupo, 'Zonas': ','.join(map(str, zs)),
                    'Rutas mañana (08-12)': manana, 'Rutas tarde+noche (13-17,15-19,20-24)': tarde,
                    'Camiones': camiones_dia, 'Cumple ≤ 28': camiones_dia <= LIMITE_RUTAS_VENTANA,
                    'Basura (t)': round(sum(resultados[(z, tipo)]['demanda_kg'] for z in zs)/1000, 2),
                    'Tiempo total rutas (h)': round(sum(sum(x['t_total'] for x in resultados[(z,tipo)]['rutas']) for z in zs)/3600, 3),
                    'Galones diésel': round(sum(sum(x['km'] for x in resultados[(z,tipo)]['rutas']) for z in zs)/REND_KM_GAL, 2),
                    'CO2 (kg)': round(sum(sum(x['km'] for x in resultados[(z,tipo)]['rutas']) for z in zs)/REND_KM_GAL*EMISION_KG_GAL, 2),
                    'CO (kg)': round(sum(sum(x['km'] for x in resultados[(z,tipo)]['rutas']) for z in zs)*FACTOR_CO_G_KM/1000.0, 4),
                    'Costo combustible (USD)': round(sum(sum(x['km'] for x in resultados[(z,tipo)]['rutas']) for z in zs)/REND_KM_GAL*PRECIO_DIESEL, 2),
                    'Costo mantenimiento (USD)': round(sum(sum(x['km'] for x in resultados[(z,tipo)]['rutas']) for z in zs)*MANTENIMIENTO_USD_KM, 2)})
df_dias = pd.DataFrame(filas_d)
df_dias.to_csv(os.path.join(DIR_RESULTADOS, "camiones_por_dia.csv"), index=False)
if not df_dias.empty and (df_dias['Camiones'] > LIMITE_RUTAS_VENTANA).any():
    print(f"\n  ¡NO FACTIBLE! Al menos un día supera {LIMITE_RUTAS_VENTANA} camiones disponibles.")
else:
    print(f"\n  Flota diaria: cumple el máximo de {LIMITE_RUTAS_VENTANA} camiones en los días calculados.")

# Costo de la semana por zona: primer día + 2 x otro día
filas_s = []
for z in ZONAS_A_CORRER:
    if (z, 'primero') in resultados and (z, 'otro') in resultados:
        a, b = resultados[(z, 'primero')], resultados[(z, 'otro')]
        ca = sum(x['costo'] for x in a['rutas']); cb = sum(x['costo'] for x in b['rutas'])
        ka = sum(x['km'] for x in a['rutas']);    kb = sum(x['km'] for x in b['rutas'])
        ca0, cb0 = a['cw_base']['costo'], b['cw_base']['costo']
        filas_s.append({'Zona': z, 'Rutas semana': len(a['rutas']) + 2*len(b['rutas']),
                        'Rutas semana C&W base': a['cw_base']['rutas'] + 2*b['cw_base']['rutas'],
                        'Costo semana C&W base (USD)': round(ca0 + 2*cb0, 2),
                        'Basura semana (t)': round((a['demanda_kg'] + 2*b['demanda_kg'])/1000, 1),
                        'Km semana': round(ka + 2*kb, 1), 'Costo semana (USD)': round(ca + 2*cb, 2),
                        'Tiempo total semana (h)': round((sum(x['t_total'] for x in a['rutas'])+2*sum(x['t_total'] for x in b['rutas']))/3600, 3),
                        'Galones diésel semana': round((ka+2*kb)/REND_KM_GAL, 2),
                        'CO2 semana (kg)': round((ka+2*kb)/REND_KM_GAL*EMISION_KG_GAL, 2),
                        'CO semana (kg)': round((ka+2*kb)*FACTOR_CO_G_KM/1000.0, 4),
                        'Combustible semana (USD)': round((ka+2*kb)/REND_KM_GAL*PRECIO_DIESEL, 2),
                        'Mantenimiento semana (USD)': round((ka+2*kb)*MANTENIMIENTO_USD_KM, 2)})
df_sem = pd.DataFrame(filas_s)
if len(df_sem):
    # Totales exactos desde resultados sin redondear por zona; se redondea una sola vez
    # al construir la fila TOTAL para evitar diferencias acumuladas de presentación.
    _rutas_sem_exactas = 0
    _rutas_base_exactas = 0
    _basura_sem_exacta = 0.0
    _km_sem_exactos = 0.0
    _costo_sem_exacto = 0.0
    _costo_base_sem_exacto = 0.0
    _tiempo_sem_seg = 0.0
    for _z in ZONAS_A_CORRER:
        if (_z, 'primero') in resultados and (_z, 'otro') in resultados:
            _a, _b = resultados[(_z, 'primero')], resultados[(_z, 'otro')]
            _rutas_sem_exactas += len(_a['rutas']) + 2 * len(_b['rutas'])
            _rutas_base_exactas += _a['cw_base']['rutas'] + 2 * _b['cw_base']['rutas']
            _basura_sem_exacta += (_a['demanda_kg'] + 2 * _b['demanda_kg']) / 1000.0
            _km_sem_exactos += sum(x['km'] for x in _a['rutas']) + 2 * sum(x['km'] for x in _b['rutas'])
            _costo_sem_exacto += sum(x['costo'] for x in _a['rutas']) + 2 * sum(x['costo'] for x in _b['rutas'])
            _costo_base_sem_exacto += _a['cw_base']['costo'] + 2 * _b['cw_base']['costo']
            _tiempo_sem_seg += sum(x['t_total'] for x in _a['rutas']) + 2 * sum(x['t_total'] for x in _b['rutas'])
    tot = {'Zona': 'TOTAL', 'Rutas semana': int(_rutas_sem_exactas),
           'Basura semana (t)': round(_basura_sem_exacta, 2),
           'Rutas semana C&W base': int(_rutas_base_exactas),
           'Costo semana C&W base (USD)': round(_costo_base_sem_exacto, 2),
           'Km semana': round(_km_sem_exactos, 2),
           'Costo semana (USD)': round(_costo_sem_exacto, 2),
           'Tiempo total semana (h)': round(_tiempo_sem_seg/3600, 3),
           'Galones diésel semana': round(_km_sem_exactos/REND_KM_GAL, 2),
           'CO2 semana (kg)': round(_km_sem_exactos/REND_KM_GAL*EMISION_KG_GAL, 2),
           'CO semana (kg)': round(_km_sem_exactos*FACTOR_CO_G_KM/1000.0, 4),
           'Combustible semana (USD)': round(_km_sem_exactos/REND_KM_GAL*PRECIO_DIESEL, 2),
           'Mantenimiento semana (USD)': round(_km_sem_exactos*MANTENIMIENTO_USD_KM, 2)}
    df_sem = pd.concat([df_sem, pd.DataFrame([tot])], ignore_index=True)
df_sem.to_csv(os.path.join(DIR_RESULTADOS, "resumen_semana.csv"), index=False)

pd.set_option('display.max_columns', None); pd.set_option('display.width', 1600)
print("\n" + "=" * 70)
print("  RESUMEN POR ZONA Y DÍA TIPO")
print("=" * 70)
print(df_zd.drop(columns=['CO2 (kg)', 'Métrica ganadora', 'Rutas C&W base', 'Km C&W base', 'Costo C&W base (USD)',
                         'Mejora aplicada']).to_string(index=False))
print("\n  C&W BASE vs C&W + MEJORA ENTRE RUTAS")
print(df_zd[['Zona', 'Día tipo', 'Rutas C&W base', 'Rutas', 'Km C&W base', 'Km', 'Costo C&W base (USD)', 'Costo (USD)',
             'Mejora aplicada']].to_string(index=False))
print("\n  VALIDACIÓN CONTRA LA PROPUESTA (sección 8 de parámetros comunes)")
for _, f_ in df_zd.iterrows():
    carga_ref = '12-12.5 t' if f_['Día tipo'] == 'primero' else '6-8 t'
    print(f"   Z{int(f_['Zona'])} {f_['Día tipo']:7s}: km rec. {f_['Km recolección por ruta (prom.)']:5.2f} (ref. 4-10) | "
          f"carga media {f_['Carga media por ruta (t)']:5.2f} t (ref. {carga_ref}) | "
          f"productividad {f_['Productividad (t/h recolección)']:4.2f} t/h (ref. 3-4 zonas densas)")
print("\n  CAMIONES POR DÍA")
print(df_dias.to_string(index=False))
print("\n  COSTO DE LA SEMANA (primer día + 2 x otro día)")
print(df_sem.to_string(index=False))
if len(df_sem):
    print(f"\n  Basura de la semana modelada: {df_sem.iloc[-1]['Basura semana (t)']} t (referencia propuesta: 1,432.2 t)")

# Parámetros utilizados (trazabilidad)
with open(os.path.join(DIR_RESULTADOS, "parametros_utilizados.json"), 'w', encoding='utf-8') as f:
    json.dump({'GPC_kg_hab_dia': GENERACION_PER_CAPITA_DIA_KG, 'capacidad_kg': CAPACIDAD_MAXIMA_KG,
               'dias_primer_dia': DIAS_PRIMER_DIA, 'dias_otro_dia': DIAS_OTRO_DIA,
               'turno_max_h': T_TURNO/3600, 'recoleccion_max_h': T_RECOLECCION_MAX/3600,
               'jornada_efectiva': USAR_JORNADA_EFECTIVA, 'relleno_min': T_RELLENO_SEG/60,
               'v_recoleccion_kmh': V_RECOLECCION*3.6, 'v_traslado_zona_kmh': V_TRASLADO_ZONA*3.6,
               'v_aproximacion_kmh': V_ACERCAMIENTO*3.6, 'v_a_relleno_kmh': V_A_RELLENO*3.6,
               'v_retorno_kmh': V_RETORNO*3.6, 'umbral_recoleccion_m': UMBRAL_RECOLECCION_M,
               'costo_variable_usd_km': COSTO_VARIABLE_KM, 'costo_tripulacion_usd_ruta': COSTO_TRIPULACION_RUTA,
               'precio_diesel_usd_galon': PRECIO_DIESEL, 'rendimiento_km_galon': REND_KM_GAL,
               'mantenimiento_usd_km': MANTENIMIENTO_USD_KM, 'emision_co2_kg_galon': EMISION_KG_GAL,
               'factor_co_g_km': FACTOR_CO_G_KM,
               'factor_co_estado': 'REFERENCIAL: factor genérico histórico EPA AP-42 para vehículos pesados diésel; no es medición de la flota EMAC',
                'factor_co_unidad': 'g CO/km',
                'formula_co': 'CO (kg/semana) = km_semana * factor_co_g_km / 1000',
               'factor_co_fuente': 'US EPA AP-42, Compilation of Air Pollutant Emission Factors, tabla 3.1.5-1: 12.7 g CO/km para vehículos pesados diésel (factor genérico histórico, rating B; no específico de la flota EMAC).',
               'factor_co_limitacion': 'Factor genérico de referencia; el valor real depende del año, norma, motor, postratamiento, carga, ralentí y ciclo de recolección. Sustituir por factor de flota o medición PEMS si se obtiene.',
               'metodo_tiempo_total': 'Suma de duración total estimada de cada ruta; semanal = primero + 2 × otro',
               'poblacion_por_zona_metodo': 'Toneladas_dia × 1000 / GPC; población equivalente estimada, no censo por esquina',
               'mantenimiento_desglose': 'No disponible: 0.282 USD/km es agregado; requiere facturas/plan de mantenimiento',
               'mantenimiento_componentes_no_cuantificados': ['Neumáticos', 'Aceite y lubricantes', 'Filtros de aceite/aire/combustible', 'Frenos', 'Batería y sistema eléctrico', 'Suspensión y dirección', 'Reparaciones de motor/transmisión', 'Mano de obra y servicios preventivos'],
               'limite_rutas_ventana': LIMITE_RUTAS_VENTANA, 'modo_reparto': MODO_REPARTO_PARROQUIA,
               'reparto_no_cubierto': REPARTO_NO_CUBIERTO, 'solo_esquinas': SOLO_ESQUINAS,
               'min_calles_esquina': MIN_CALLES_ESQUINA, 'mejora_entre_rutas': USAR_MEJORA_ENTRE_RUTAS,
               'porcentaje_grafo': PORCENTAJE_GRAFO, 'umbral_compactacion_m': UMBRAL_COMPACTACION_METROS},
              f, indent=2, ensure_ascii=False)

# Plantilla para comparar resultados con los otros grupos (completar con sus resultados).
# Se deja una fila de nuestro método y una fila vacía por grupo externo; no inventar datos ajenos.
try:
    _total_row = df_sem[df_sem['Zona'].astype(str).str.upper() == 'TOTAL'].iloc[0].to_dict()
    _comp_rows = [{'Grupo': 'Nuestro grupo', 'Algoritmo': 'Clarke & Wright + mejoras',
        'Rutas_semana': _total_row.get('Rutas semana'), 'Toneladas_semana': _total_row.get('Basura semana (t)'),
        'Km_semana': _total_row.get('Km semana'), 'Horas_ruta_semana': _total_row.get('Tiempo total semana (h)'),
        'Galones_diesel_semana': _total_row.get('Galones diésel semana'), 'CO2_kg_semana': _total_row.get('CO2 semana (kg)'),
        'CO_kg_semana_referencial': _total_row.get('CO semana (kg)'), 'Costo_USD_semana': _total_row.get('Costo semana (USD)'),
        'Costo_USD_t': round(float(_total_row.get('Costo semana (USD)', 0))/max(float(_total_row.get('Basura semana (t)', 0)),1e-9),2),
        'Observaciones': 'Resultado generado por este optimizador; CO es escenario bibliográfico Euro VI.'}]
    for _g in ('Grupo 2', 'Grupo 3', 'Grupo 4'):
        _comp_rows.append({'Grupo': _g, 'Algoritmo': 'Completar', 'Rutas_semana': '', 'Toneladas_semana': '',
            'Km_semana': '', 'Horas_ruta_semana': '', 'Galones_diesel_semana': '', 'CO2_kg_semana': '',
            'CO_kg_semana_referencial': '', 'Costo_USD_semana': '', 'Costo_USD_t': '',
            'Observaciones': 'Ingresar resultados del otro grupo con los mismos supuestos y cobertura.'})
    pd.DataFrame(_comp_rows).to_csv(os.path.join(DIR_RESULTADOS, 'comparacion_grupos.csv'), index=False)
except Exception as _e:
    print(f'  AVISO: no se pudo generar plantilla de comparación entre grupos: {_e}')

# ZIP con todos los resultados
zip_final_path = os.path.join(DIR_RESULTADOS, "Resultados_EMAC_Zonas.zip")
with zipfile.ZipFile(zip_final_path, 'w', zipfile.ZIP_DEFLATED) as zf:
    for patron in ("*.csv", "*.gpkg", "*.geojson", "*.json", "*.js"):
        for fn in glob.glob(os.path.join(DIR_RESULTADOS, patron)):
            zf.write(fn, arcname=os.path.basename(fn))
print(f"\n  ZIP generado: {zip_final_path}")

tiempo_total_seg = time.time() - TIEMPO_INICIO_TOTAL
print("\n" + "=" * 70)
print(f"  ⏱️ TIEMPO TOTAL DE EJECUCIÓN: {int(tiempo_total_seg // 60)} min {tiempo_total_seg % 60:.2f} s")
print("=" * 70)

# ============================================================
# INTERFAZ DE TRANSFERENCIA C&W -> OTROS ALGORITMOS
# ============================================================
def exportar_interfaz_cw(resultados, ruta_salida=None, incluir_matrices=False, zip_path=None):
    ruta_salida = ruta_salida or os.path.join(DIR_RESULTADOS, 'solucion_inicial_cw.json')

    def _ll(n):
        d = G.nodes[_ALIAS.get(n, n)]
        lon, lat = trans_js.transform(d['x'], d['y'])
        return round(lat, 6), round(lon, 6)

    def _pt(n):
        lat, lon = _ll(n)
        return {'nodo_id': str(n), 'lat': lat, 'lon': lon}

    nodos, corridas, matrices = {}, [], {}
    for (z, tipo), res in sorted(resultados.items()):
        info = ZONA_INFO[z]
        for n in res['dem']:
            if str(n) not in nodos:
                lat, lon = _ll(n)
                nodos[str(n)] = {'lat': lat, 'lon': lon, 'zona': z,
                                 'nodo_base': str(_ALIAS.get(n, n)), 'virtual': _ALIAS.get(n, n) != n}
        rutas = []
        for r in res['rutas']:
            cam, s, acum = r['camino'], 0.0, []
            for n in cam:
                s += res['dem'][n]; acum.append(round(s, 3))
            rutas.append({
                'id': r['id'], 'camion_id': f"Z{z}-{tipo}-C{r['id']:02d}",
                'secuencia': [str(n) for n in cam], 'n_paradas': len(cam),
                'carga_kg': round(r['carga'], 3), 'carga_acumulada_kg': acum,
                'km_total': round(r['km'], 4), 'km_recoleccion': round(r['km_rec'], 4),
                'tiempos_s': {'aproximacion': round(r['t_aprox'], 1), 'recoleccion': round(r['t_rec'], 1),
                              'descarga': round(r['t_desc'], 1), 'retorno': round(r['t_ret'], 1),
                              'total': round(r['t_total'], 1)},
                'costo_usd': round(r['costo'], 2)})
        corridas.append({
            'id': f"Z{z}_{tipo}", 'zona': z, 'tipo': tipo, 'dias_acumulados': res['dias'],
            'dias_semana': info['dias'],
            'ventana': {'hora_inicio': info['hora_inicio'], 'hora_fin': info['hora_fin']},
            't_rec_max_s': res['t_rec_max'], 'metrica_ganadora': res['metrica'],
            'mejora_entre_rutas_aplicada': res['mejora_aplicada'],
            'demanda_total_kg': round(res['demanda_kg'], 3), 'n_rutas': len(rutas),
            'totales': {'km': round(sum(x['km'] for x in res['rutas']), 3),
                        'costo_usd': round(sum(x['costo'] for x in res['rutas']), 2),
                        't_total_s': round(sum(x['t_total'] for x in res['rutas']), 1)},
            'costo_por_metrica': res['costo_por_metrica'], 'cw_base': res['cw_base'],
            'factibilidad': {k: res[k] for k in ('faltan', 'duplicados', 'inf_carga', 'inf_recoleccion',
                                                 'inf_turno', 'inf_conectividad')},
            'demandas_kg': {str(n): v for n, v in res['dem'].items()},
            'rutas': rutas})

    archivos = [ruta_salida]
    if incluir_matrices:
        for z in sorted({k[0] for k in resultados}):
            preparar_distancias([n for n in nodos_clientes if zona_nodo[n] == z])
            ids = [str(k) for k, _ in sorted(_IDX.items(), key=lambda kv: kv[1])]
            fn = os.path.join(os.path.dirname(ruta_salida), f"matriz_Z{z}.npz")
            np.savez_compressed(fn, ids=np.array(ids), dist_m=_MD, tiempo_s=_MT)
            matrices[f"Z{z}"] = {'archivo': os.path.basename(fn), 'ids': ids}
            archivos.append(fn)

    doc = {
        'esquema': 'solucion_inicial_cw/1.0', 'generado': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'origen': {'algoritmo': 'Clarke&Wright', 'script': os.path.basename(__file__) if '__file__' in globals() else '',
                   'mejora_entre_rutas': USAR_MEJORA_ENTRE_RUTAS},
        'parametros': {
            'usados': PARAMS_USADOS,
            'externo': os.path.basename(RUTA_PARAMETROS) if PARAMS_EXT else None,
            'desconocidos': sorted(set(PARAMS_EXT) - set(PARAMS_USADOS)),
            'derivados': {'t_turno_s': T_TURNO, 'costo_variable_usd_km': COSTO_VARIABLE_KM,
                          'emision_kg_km': EMISION_KG_KM},
            'funcion_objetivo': 'costo_variable_usd_km*km + costo_tripulacion_usd_ruta*n_rutas',
            'restricciones': ['carga<=capacidad_kg', 't_rec<=t_rec_max_s', 't_total<=t_turno_s',
                              'n_rutas<=limite_rutas_ventana']},
        'flota': {'camiones_por_ventana': LIMITE_RUTAS_VENTANA, 'rutas_por_camion_dia': 2,
                  'asignacion_camion': 'nominal'},
        'grafo': {'archivo': os.path.basename(ARCHIVO_GRAPHML), 'crs': str(G.graph['crs'])},
        'puntos_fijos': {'garaje': _pt(id_estacion), 'relleno': _pt(id_relleno)},
        'nodos': nodos, 'matrices': matrices, 'corridas': corridas}

    with open(ruta_salida, 'w', encoding='utf-8') as f:
        json.dump(doc, f, ensure_ascii=False, indent=1,
                  default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    if zip_path and os.path.isfile(zip_path):
        with zipfile.ZipFile(zip_path, 'a', zipfile.ZIP_DEFLATED) as zf:
            for fn in archivos:
                zf.write(fn, arcname=os.path.basename(fn))
    print(f"  Interfaz generada: {ruta_salida}")
    return ruta_salida

def _b(n):
    return _ALIAS.get(n, n)

exportar_interfaz_cw(resultados, ruta_salida=os.path.join(BASE_DIR, 'solucion_inicial_cw.json'), incluir_matrices=True, zip_path=zip_final_path)
