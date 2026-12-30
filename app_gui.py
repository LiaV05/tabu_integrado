import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Parámetros EMAC Cuenca", layout="wide")

# Ajuste visual ligero para evitar que el título superior se recorte
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2.2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DEFAULTS = {
    "gpc_kg_hab_dia": 0.566,
    "poblacion_cantonal": 596101,
    "proporcion_urbana": 0.6064,
    "dias_primer_dia": 3,
    "dias_otro_dia": 2,
    "capacidad_kg": 12000,
    "limite_rutas_ventana": 28,
    "trabajadores_por_ruta": 5,
    "jornada_h": 8.0,
    "pct_improductivo": 0.15,
    "recoleccion_max_h": 4.0,
    "relleno_min": 20.0,
    "tiempo_parada_seg": 0.0,
    "umbral_recoleccion_m": 250.0,
    "v_recoleccion_kmh": 3.8,
    "v_aproximacion_kmh": 13.9,
    "v_traslado_zona_kmh": 13.9,
    "v_a_relleno_kmh": 20.4,
    "v_retorno_kmh": 20.4,
    "precio_diesel_usd_galon": 3.063,
    "rendimiento_km_galon": 2.5,
    "mantenimiento_usd_km": 0.282,
    "costo_tripulacion_usd_ruta": 171.95,
    "emision_co2_kg_galon": 10.21,
    "mejora_entre_rutas": True,
}

PATHS = {
    "ruta_json": "parametros_comunes.json",
    "ruta_cw": "Clarke_Wright_CodigoFuente_solo_CW.py",
    "ruta_tabu": "Codigo_Grupo_F_Tabu_Rutas_grafo_urbano_EMAC_dashboards_corregidos.ipynb",
}

ALIAS = {
    "umbral_recoleccion_m": ["umbral_paradas_m"],
    "v_recoleccion_kmh": ["vel_recoleccion_kmh"],
    "v_traslado_zona_kmh": ["vel_traslado_kmh"],
    "v_aproximacion_kmh": ["vel_vacio_kmh"],
    "v_a_relleno_kmh": ["vel_lleno_kmh"],
    "tiempo_parada_seg": ["t_servicio_s"],
    "limite_rutas_ventana": ["camiones_por_ventana"],
}

# Descripciones claras para los tooltips (?) de cada variable
HELP_TEXTS = {
    # Demanda y Generación
    "gpc_kg_hab_dia": "Generación per cápita urbana: kilogramos de residuos generados por habitante al día en el área urbana de Cuenca.",
    "poblacion_cantonal": "Población total del cantón Cuenca usada como base antes de aplicar la proporción urbana.",
    "proporcion_urbana": "Fracción (0 a 1) de la población cantonal que vive en las 15 parroquias urbanas atendidas por EMAC (base: 0.6064).",
    "dias_primer_dia": "Días de acumulación de residuos para el primer día de la secuencia (ej. lunes tras el domingo).",
    "dias_otro_dia": "Días de acumulación de residuos para el resto de días operativos de la semana.",
    # Flota y Tiempos
    "capacidad_kg": "Capacidad máxima de carga de cada camión recolector en kilogramos (base: 12 000 kg = 12 t).",
    "limite_rutas_ventana": "Número máximo de camiones físicos disponibles por ventana horaria de operación.",
    "trabajadores_por_ruta": "Cantidad de personas asignadas por cuadrilla/ruta (conductor y ayudantes).",
    "jornada_h": "Duración nominal total del turno laboral por ruta en horas, antes de descontar tiempo improductivo.",
    "pct_improductivo": "Fracción (0 a 1) de la jornada destinada a pausas, almuerzo, registro o tiempos no productivos.",
    "recoleccion_max_h": "Tiempo máximo permitido en fase activa de recolección por ruta, sin contar traslados ni retorno.",
    "relleno_min": "Tiempo promedio (en minutos) de descarga y maniobra dentro del relleno sanitario de Pichacay.",
    # Diccionario de Expertos (parámetros de calibración)
    "tiempo_parada_seg": "Tiempo fijo extra (en segundos) que el camión se detiene en cada parada/esquina. En el modelo base es 0 s porque ya está absorbido en 3.8 km/h.",
    "umbral_recoleccion_m": "Distancia máxima (en metros) entre dos paradas consecutivas para considerar el tramo como recolección (≤ 250 m) en lugar de traslado.",
    # Velocidades
    "v_recoleccion_kmh": "Velocidad promedio del camión mientras avanza recolectando residuos dentro de una cuadra o tramo corto.",
    "v_aproximacion_kmh": "Velocidad promedio de traslado vacío desde el garaje o relleno sanitario hasta el inicio de la zona de recolección.",
    "v_traslado_zona_kmh": "Velocidad promedio de desplazamiento dentro de la zona cuando la distancia entre paradas supera el umbral de recolección.",
    "v_a_relleno_kmh": "Velocidad promedio del camión cargado (lleno) desde la zona de recolección hacia el relleno sanitario.",
    "v_retorno_kmh": "Velocidad promedio del camión vacío regresando desde el relleno sanitario hasta el garaje.",
    # Costos y Emisiones
    "precio_diesel_usd_galon": "Precio de referencia del diésel en dólares por galón.",
    "rendimiento_km_galon": "Consumo promedio de combustible del camión recolector expresado en kilómetros por galón.",
    "mantenimiento_usd_km": "Costo variable estimado de mantenimiento, repuestos y llantas por cada kilómetro recorrido.",
    "costo_tripulacion_usd_ruta": "Costo fijo por ruta correspondiente al pago de la cuadrilla asignada.",
    "emision_co2_kg_galon": "Factor de emisión de dióxido de carbono (kg de CO₂) por cada galón de diésel consumido.",
    # Configuración de Ejecución
    "mejora_entre_rutas": "Si está activo, Búsqueda Tabú aplica movimientos de intercambio/relocalización entre distintas rutas para mejorar el costo global.",
    # Derivados
    "jornada_efectiva": "Horas efectivas disponibles por turno: jornada_h × (1 − pct_improductivo).",
    "costo_variable_usd_km": "Costo por kilómetro: (precio_diésel / rendimiento) + mantenimiento.",
    "emision_kg_km": "Emisiones por kilómetro recorrido: emisión_CO₂_por_galón / rendimiento (kg CO₂/km).",
}

# Metadatos para la tabla de referencia en Diccionario de Expertos
PARAM_META = [
    ("GPC urbana", "gpc_kg_hab_dia", "kg/hab/día", "Demanda y Generación"),
    ("Población cantonal", "poblacion_cantonal", "hab", "Demanda y Generación"),
    ("Proporción urbana", "proporcion_urbana", "0–1", "Demanda y Generación"),
    ("Días acumulados, primer día", "dias_primer_dia", "días", "Demanda y Generación"),
    ("Días acumulados, otros días", "dias_otro_dia", "días", "Demanda y Generación"),
    ("Capacidad del camión", "capacidad_kg", "kg", "Flota y Tiempos"),
    ("Camiones por ventana", "limite_rutas_ventana", "camiones", "Flota y Tiempos"),
    ("Trabajadores por ruta", "trabajadores_por_ruta", "personas", "Flota y Tiempos"),
    ("Jornada por ruta", "jornada_h", "h", "Flota y Tiempos"),
    ("Tiempo improductivo", "pct_improductivo", "0–1", "Flota y Tiempos"),
    ("Recolección máxima por ruta", "recoleccion_max_h", "h", "Flota y Tiempos"),
    ("Tiempo en el relleno", "relleno_min", "min", "Flota y Tiempos"),
    ("Tiempo de servicio por parada", "tiempo_parada_seg", "s", "Diccionario de Expertos"),
    ("Umbral recolección / traslado", "umbral_recoleccion_m", "m", "Diccionario de Expertos"),
    ("Velocidad recolección", "v_recoleccion_kmh", "km/h", "Velocidades"),
    ("Garaje/relleno → zona (vacío)", "v_aproximacion_kmh", "km/h", "Velocidades"),
    ("Traslado dentro de la zona", "v_traslado_zona_kmh", "km/h", "Velocidades"),
    ("Zona → relleno (lleno)", "v_a_relleno_kmh", "km/h", "Velocidades"),
    ("Relleno → garaje", "v_retorno_kmh", "km/h", "Velocidades"),
    ("Precio del diésel", "precio_diesel_usd_galon", "USD/gal", "Costos y Emisiones"),
    ("Rendimiento", "rendimiento_km_galon", "km/gal", "Costos y Emisiones"),
    ("Mantenimiento y llantas", "mantenimiento_usd_km", "USD/km", "Costos y Emisiones"),
    ("Costo de tripulación", "costo_tripulacion_usd_ruta", "USD/ruta", "Costos y Emisiones"),
    ("Emisión CO₂", "emision_co2_kg_galon", "kg/gal", "Costos y Emisiones"),
    ("Mejora entre rutas", "mejora_entre_rutas", "bool", "Configuración de Ejecución"),
]


def cargar_inicial():
    base = dict(DEFAULTS)
    p = Path(PATHS["ruta_json"])
    if p.exists():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw.get("parametros"), dict):
                raw = raw["parametros"]
            for k, d in DEFAULTS.items():
                for nombre in [k] + ALIAS.get(k, []):
                    if nombre in raw:
                        base[k] = type(d)(raw[nombre])
                        break
        except Exception:
            pass
    for k, v in {**base, **PATHS}.items():
        st.session_state.setdefault(k, v)


def restaurar():
    for k, v in {**DEFAULTS, **PATHS}.items():
        st.session_state[k] = v


def valores():
    return {k: st.session_state[k] for k in DEFAULTS}


def derivados(v):
    je = v["jornada_h"] * (1 - v["pct_improductivo"])
    cv = v["precio_diesel_usd_galon"] / v["rendimiento_km_galon"] + v["mantenimiento_usd_km"]
    em = v["emision_co2_kg_galon"] / v["rendimiento_km_galon"]
    return je, cv, em


def construir(v):
    d = {k: v[k] for k in DEFAULTS}
    for k, alias in ALIAS.items():
        for a in alias:
            d[a] = v[k]
    je, cv, em = derivados(v)
    d.update(
        jornada_efectiva=je,
        jornada_efectiva_h=je,
        costo_variable_usd_km=cv,
        emision_kg_km=em,
    )
    return d


def guardar(v):
    ruta = Path(st.session_state["ruta_json"]).resolve()
    ruta.write_text(json.dumps(construir(v), indent=2, ensure_ascii=False), encoding="utf-8")
    return ruta


def correr(cmd, cwd, env, log):
    log.append(f"$ {' '.join(map(str, cmd))}\n")
    r = subprocess.run(
        cmd, cwd=cwd, env=env, text=True, encoding="utf-8", errors="replace",
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    log.append(r.stdout + "\n")
    return r.returncode


def pipeline(v):
    log, t0 = [], time.time()
    ruta_json = guardar(v)
    cw = Path(st.session_state["ruta_cw"]).resolve()
    tabu = Path(st.session_state["ruta_tabu"]).resolve()
    dirs = list(dict.fromkeys([tabu.parent, cw.parent]))

    def fin(ok, msg):
        return {"ok": ok, "msg": msg, "log": "".join(log), "t0": t0, "dirs": dirs}

    for f in (cw, tabu):
        if not f.exists():
            return fin(False, f"No existe: {f}")

    env = {
        **os.environ,
        "CW_PARAMETROS": str(ruta_json),
        "PYTHONIOENCODING": "utf-8",
        "MPLBACKEND": "Agg",
    }

    if correr([sys.executable, str(cw)], cw.parent, env, log) != 0:
        return fin(False, "Clarke & Wright terminó con error.")
    sol = cw.parent / "solucion_inicial_cw.json"
    if not sol.exists() or sol.stat().st_mtime < t0 - 1:
        return fin(False, f"C&W no generó un solucion_inicial_cw.json nuevo en {cw.parent}.")
    log.append(f"✔ {sol.name} generado\n\n")

    if tabu.suffix == ".ipynb":
        cmd = [
            sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
            "--inplace", "--ExecutePreprocessor.timeout=-1", str(tabu),
        ]
    else:
        cmd = [sys.executable, str(tabu)]
    if correr(cmd, tabu.parent, env, log) != 0:
        return fin(False, "Búsqueda Tabú terminó con error.")
    return fin(True, "Pipeline C&W → Tabú completado.")


def ejecutar_solo_tabu(v):
    log, t0 = [], time.time()
    ruta_json = guardar(v)
    cw = Path(st.session_state["ruta_cw"]).resolve()
    tabu = Path(st.session_state["ruta_tabu"]).resolve()
    dirs = list(dict.fromkeys([tabu.parent, cw.parent]))

    def fin(ok, msg):
        return {"ok": ok, "msg": msg, "log": "".join(log), "t0": t0, "dirs": dirs}

    if not tabu.exists():
        return fin(False, f"No existe: {tabu}")

    sol = tabu.parent / "solucion_inicial_cw.json"
    if not sol.exists():
        sol = cw.parent / "solucion_inicial_cw.json"
    if not sol.exists():
        return fin(False, "No existe solucion_inicial_cw.json. Ejecuta primero el pipeline completo (C&W → Tabú).")

    log.append(f"✔ Reutilizando {sol.name} existente\n\n")
    env = {
        **os.environ,
        "CW_PARAMETROS": str(ruta_json),
        "PYTHONIOENCODING": "utf-8",
        "MPLBACKEND": "Agg",
    }

    if tabu.suffix == ".ipynb":
        cmd = [
            sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
            "--inplace", "--ExecutePreprocessor.timeout=-1", str(tabu),
        ]
    else:
        cmd = [sys.executable, str(tabu)]
    if correr(cmd, tabu.parent, env, log) != 0:
        return fin(False, "Búsqueda Tabú terminó con error.")
    return fin(True, "Ejecución de Tabú completada (reutilizando C&W).")


def num(key, label, mn, step, fmt=None, disabled=False):
    kw = {
        "min_value": mn,
        "step": step,
        "key": key,
        "help": HELP_TEXTS.get(key, f"Parámetro interno: {key}"),
        "disabled": disabled,
    }
    if fmt:
        kw["format"] = fmt
    return st.number_input(label, **kw)


cargar_inicial()
st.title("Parámetros del sistema de optimización de rutas — EMAC Cuenca")

t_dem, t_flota, t_vel, t_cost, t_ejec, t_exp = st.tabs([
    "Demanda y Generación",
    "Flota y Tiempos",
    "Velocidades",
    "Costos y Emisiones",
    "Configuración de Ejecución",
    "Diccionario de Expertos",
])

with t_dem:
    c1, c2 = st.columns(2)
    with c1:
        num("gpc_kg_hab_dia", "GPC urbana (kg/hab/día)", 0.0, 0.001, "%.3f")
        num("poblacion_cantonal", "Población cantonal (hab)", 1, 1000)
        num("proporcion_urbana", "Proporción urbana (0–1)", 0.0, 0.0001, "%.4f")
    with c2:
        num("dias_primer_dia", "Días acumulados, primer día", 1, 1)
        num("dias_otro_dia", "Días acumulados, otros días", 1, 1)

je, cv, em = derivados(valores())

with t_flota:
    c1, c2 = st.columns(2)
    with c1:
        num("capacidad_kg", "Capacidad del camión (kg)", 1, 500)
        num("limite_rutas_ventana", "Camiones por ventana", 1, 1)
        num("trabajadores_por_ruta", "Trabajadores por ruta", 1, 1)
        num("jornada_h", "Jornada por ruta (h)", 0.5, 0.5, "%.2f")
        num("pct_improductivo", "Tiempo improductivo (0–1)", 0.0, 0.01, "%.2f")
        st.metric("Jornada efectiva (h)", f"{je:.2f}", help=HELP_TEXTS["jornada_efectiva"])
    with c2:
        num("recoleccion_max_h", "Recolección máxima por ruta (h)", 0.5, 0.5, "%.2f")
        num("relleno_min", "Tiempo en el relleno (min)", 0.0, 1.0, "%.1f")
        st.info(
            "Los parámetros de calibración avanzada (**tiempo de servicio por parada** y "
            "**umbral de recolección / traslado**) se encuentran en la pestaña "
            "**Diccionario de Expertos**."
        )

with t_vel:
    c1, c2 = st.columns(2)
    with c1:
        num("v_recoleccion_kmh", "Recolección (km/h)", 0.1, 0.1, "%.1f")
        num("v_aproximacion_kmh", "Garaje/relleno → zona, vacío (km/h)", 0.1, 0.1, "%.1f")
        num("v_traslado_zona_kmh", "Traslado dentro de la zona (km/h)", 0.1, 0.1, "%.1f")
    with c2:
        num("v_a_relleno_kmh", "Zona → relleno, lleno (km/h)", 0.1, 0.1, "%.1f")
        num("v_retorno_kmh", "Relleno → garaje (km/h)", 0.1, 0.1, "%.1f")
    if st.session_state["v_a_relleno_kmh"] != st.session_state["v_retorno_kmh"]:
        st.warning("`vel_lleno_kmh` (adaptador) usará el valor de Zona → relleno.")

with t_cost:
    c1, c2 = st.columns(2)
    with c1:
        num("precio_diesel_usd_galon", "Precio del diésel (USD/gal)", 0.0, 0.001, "%.3f")
        num("rendimiento_km_galon", "Rendimiento (km/gal)", 0.1, 0.1, "%.2f")
        num("mantenimiento_usd_km", "Mantenimiento y llantas (USD/km)", 0.0, 0.001, "%.3f")
    with c2:
        num("costo_tripulacion_usd_ruta", "Costo de tripulación (USD/ruta)", 0.0, 0.01, "%.2f")
        num("emision_co2_kg_galon", "Emisión CO₂ (kg/gal)", 0.0, 0.01, "%.2f")

with t_ejec:
    st.checkbox(
        "Mejora entre rutas (Búsqueda Tabú)",
        key="mejora_entre_rutas",
        help=HELP_TEXTS["mejora_entre_rutas"],
    )
    st.text_input(
        "Ruta de parametros_comunes.json",
        key="ruta_json",
        help="Archivo JSON donde se guardan y leen los parámetros compartidos entre C&W y Tabú.",
    )
    st.text_input(
        "Script de Clarke & Wright",
        key="ruta_cw",
        help="Ruta al script Python que genera la solución inicial (solucion_inicial_cw.json).",
    )
    st.text_input(
        "Script o notebook de Búsqueda Tabú",
        key="ruta_tabu",
        help="Ruta al notebook (.ipynb) o script (.py) que optimiza las rutas y genera los dashboards.",
    )

with t_exp:
    st.subheader("Parámetros de calibración avanzada")
    st.warning(
        "Esta pestaña agrupa variables técnicas que normalmente no modifica un operador diario. "
        "Si cambias alguno de estos valores, ejecuta el **Pipeline completo (C&W → Tabú)**."
    )
    desbloquear = st.checkbox(
        "Habilitar edición de parámetros expertos",
        value=False,
        help="Desbloquea los campos numéricos avanzados para análisis de sensibilidad o calibración.",
    )
    e1, e2 = st.columns(2)
    with e1:
        num("tiempo_parada_seg", "Tiempo de servicio por parada (s)", 0.0, 1.0, "%.1f", disabled=not desbloquear)
    with e2:
        num("umbral_recoleccion_m", "Umbral recolección / traslado (m)", 0.0, 10.0, "%.0f", disabled=not desbloquear)

    st.divider()
    st.subheader("Diccionario técnico de variables y alias")
    filtro = st.text_input(
        "Filtrar por nombre, clave JSON, alias o pestaña",
        placeholder="Ej: velocidad, umbral, t_servicio_s, costo...",
    ).strip().lower()

    filas = []
    for nombre, clave, unidad, pestana in PARAM_META:
        alias_str = ", ".join(ALIAS.get(clave, [])) or "—"
        fila = {
            "Nombre en GUI": nombre,
            "Clave JSON": clave,
            "Alias en adaptador": alias_str,
            "Unidad": unidad,
            "Valor base": str(DEFAULTS[clave]),
            "Pestaña": pestana,
            "Descripción": HELP_TEXTS.get(clave, ""),
        }
        if not filtro or any(filtro in str(val).lower() for val in fila.values()):
            filas.append(fila)

    st.dataframe(pd.DataFrame(filas), use_container_width=True, hide_index=True)

with st.sidebar:
    st.header("Valores derivados")
    st.metric("Jornada efectiva", f"{je:.2f} h", help=HELP_TEXTS["jornada_efectiva"])
    st.metric("Costo variable", f"{cv:.4f} USD/km", help=HELP_TEXTS["costo_variable_usd_km"])
    st.metric("Emisión CO₂ (kg/km)", f"{em:.4f}", help=HELP_TEXTS["emision_kg_km"])

st.divider()
b1, b2, b3, b4 = st.columns(4)
if b1.button("Guardar `parametros_comunes.json`", use_container_width=True):
    st.success(f"Guardado en {guardar(valores())}")
b2.button("Restaurar valores por defecto", on_click=restaurar, use_container_width=True)
if b3.button("Ejecutar solo Tabú (reusar C&W)", use_container_width=True):
    with st.spinner("Ejecutando solo Búsqueda Tabú..."):
        st.session_state["res"] = ejecutar_solo_tabu(valores())
if b4.button("Ejecutar Pipeline (C&W → Tabú)", type="primary", use_container_width=True):
    with st.spinner("Ejecutando C&W → Tabú..."):
        st.session_state["res"] = pipeline(valores())

res = st.session_state.get("res")
if res:
    st.subheader("Resultado de la ejecución")
    (st.success if res["ok"] else st.error)(res["msg"])
    with st.expander("Log de ejecución", expanded=not res["ok"]):
        st.code(res["log"] or "(sin salida)", language="text")

    for d in res["dirs"]:
        csv = d / "indicadores_totales_tabu.csv"
        if csv.exists():
            st.markdown(f"**{csv.name}** (`{d}`)")
            try:
                st.dataframe(pd.read_csv(csv, encoding="utf-8-sig"), use_container_width=True)
            except Exception as e:
                st.warning(f"No se pudo leer {csv.name}: {e}")

    pngs = sorted(
        {p for d in res["dirs"] for p in d.glob("*.png") if p.stat().st_mtime >= res["t0"] - 1}
    )
    if pngs:
        st.markdown("**Dashboards generados**")
        cols = st.columns(2)
        for i, p in enumerate(pngs):
            cols[i % 2].image(str(p), caption=p.name)
