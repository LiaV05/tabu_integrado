import json
import warnings
from pathlib import Path

import numpy as np

REQUERIDOS = (
    "capacidad_kg", "jornada_h", "pct_improductivo", "recoleccion_max_h", "relleno_min",
    "precio_diesel_usd_galon", "rendimiento_km_galon", "mantenimiento_usd_km",
    "costo_tripulacion_usd_ruta", "emision_co2_kg_galon",
)

OPCIONALES = {
    "umbral_paradas_m": 250,
    "vel_recoleccion_kmh": 3.8,
    "vel_traslado_kmh": 13.9,
    "vel_vacio_kmh": 13.9,
    "vel_lleno_kmh": 20.4,
    "t_servicio_s": 0,
    "camiones_por_ventana": 28,
    "trabajadores_por_ruta": 5,
}

TIPO_A_TABU = {"primero": "primer_dia", "otro": "otro_dia"}


def cargar_parametros_comunes(ruta="parametros_comunes.json"):
    raw = json.loads(Path(ruta).read_text(encoding="utf-8"))
    if isinstance(raw.get("parametros"), dict):
        raw = raw["parametros"]
    faltan = [k for k in REQUERIDOS if k not in raw]
    if faltan:
        raise KeyError(f"{ruta}: faltan claves {faltan}")
    P = {k: raw[k] for k in REQUERIDOS}
    por_defecto = []
    for k, d in OPCIONALES.items():
        if k in raw:
            P[k] = raw[k]
        else:
            P[k] = d
            por_defecto.append(k)
    if por_defecto:
        print(f"⚠️ {ruta}: sin estas claves, se usa el valor por defecto: {por_defecto}")
    P["jornada_efectiva_h"] = P["jornada_h"] * (1 - P["pct_improductivo"])
    P["t_turno_s"] = P["jornada_efectiva_h"] * 3600.0
    P["t_descarga_h"] = P["relleno_min"] / 60.0
    P["costo_variable_usd_km"] = P["precio_diesel_usd_galon"] / P["rendimiento_km_galon"] + P["mantenimiento_usd_km"]
    P["emision_kg_km"] = P["emision_co2_kg_galon"] / P["rendimiento_km_galon"]
    return P


def _id_grafo(x, G):
    if G.has_node(x):
        return x
    try:
        xi = int(x)
    except (TypeError, ValueError):
        xi = None
    if xi is not None and G.has_node(xi):
        return xi
    raise KeyError(f"Nodo {x!r} de solucion_inicial_cw.json no existe en el grafo G")


def _resolver_base(J, G):
    cache = {}

    def a_base(sid):
        sid = str(sid)
        if sid not in cache:
            info = J["nodos"].get(sid, {})
            cache[sid] = _id_grafo(info.get("nodo_base") or sid, G)
        return cache[sid]

    return a_base


def cargar_solucion_desde_cw(ruta_json, G, tipos_dia, P=None, tipo_map=None):
    ruta_json = Path(ruta_json)
    J = json.loads(ruta_json.read_text(encoding="utf-8"))
    if not str(J.get("esquema", "")).startswith("solucion_inicial_cw/1."):
        raise ValueError(f"Esquema no soportado: {J.get('esquema')}")
    tipo_map = tipo_map or TIPO_A_TABU
    a_base = _resolver_base(J, G)

    garaje = _id_grafo(J["puntos_fijos"]["garaje"]["nodo_id"], G)
    relleno = _id_grafo(J["puntos_fijos"]["relleno"]["nodo_id"], G)

    if P is not None:
        der = J.get("parametros", {}).get("derivados", {})
        for kj, kp in (("t_turno_s", "t_turno_s"), ("costo_variable_usd_km", "costo_variable_usd_km"),
                       ("emision_kg_km", "emision_kg_km")):
            if kj in der and abs(der[kj] - P[kp]) > 1e-3 * max(1.0, abs(der[kj])):
                warnings.warn(f"Parámetro derivado distinto: {kj} JSON={der[kj]} vs parametros_comunes={P[kp]:.4f}")
        cap = J.get("parametros", {}).get("usados", {}).get("capacidad_kg")
        if cap is not None and abs(cap - P["capacidad_kg"]) > 1e-6:
            warnings.warn(f"capacidad_kg distinta: JSON={cap} vs parametros_comunes={P['capacidad_kg']}")

    corridas, km_json, zona_info = {}, {}, {}
    paradas_zona, zona_de_parada = {}, {}
    nodos_demanda = {}

    for c in J["corridas"]:
        z = int(c["zona"])
        tipo = tipo_map.get(c["tipo"])
        if tipo not in tipos_dia:
            raise KeyError(f"Tipo de corrida {c['tipo']!r} sin equivalente en TIPOS_DIA {list(tipos_dia)}")
        if int(c["dias_acumulados"]) != int(tipos_dia[tipo]):
            warnings.warn(f"{c['id']}: dias_acumulados={c['dias_acumulados']} != TIPOS_DIA[{tipo!r}]={tipos_dia[tipo]}")
        v = c["ventana"]
        zona_info[z] = {"dias": c["dias_semana"], "horario": f"{int(v['hora_inicio']):02d}-{int(v['hora_fin']):02d}"}

        bad = {k: v_ for k, v_ in c.get("factibilidad", {}).items() if v_}
        if bad:
            print(f"⚠️ {c['id']}: C&W reporta infactibilidades {bad}")

        rutas, kms = [], []
        for r in c["rutas"]:
            rutas.append(([a_base(s) for s in r["secuencia"]], float(r["carga_kg"])))
            kms.append(float(r["km_total"]))
        corridas[(z, tipo)] = rutas
        km_json[(z, tipo)] = kms

        pz = paradas_zona.setdefault(z, {})
        for sid in c["demandas_kg"]:
            b = a_base(sid)
            pz[b] = None
            nodos_demanda[b] = None
            if zona_de_parada.setdefault(b, z) != z:
                warnings.warn(f"Nodo {b} aparece en zonas {zona_de_parada[b]} y {z}")

    return {
        "corridas": corridas,
        "km_json": km_json,
        "zona_info": zona_info,
        "paradas_zona": {z: list(d) for z, d in paradas_zona.items()},
        "zona_de_parada": zona_de_parada,
        "nodos_demanda": list(nodos_demanda),
        "garaje": garaje,
        "relleno": relleno,
        "json": J,
        "dir": ruta_json.parent,
        "a_base": a_base,
    }


def matriz_dist_desde_cw(sol, G):
    J = sol["json"]
    mats = J.get("matrices") or {}
    if not mats:
        return None
    a_base, garaje, relleno = sol["a_base"], sol["garaje"], sol["relleno"]
    nodos = J["nodos"]
    D = {}
    for clave, info in mats.items():
        f = sol["dir"] / info["archivo"]
        if not f.exists():
            print(f"⚠️ No existe {f}; se calculará con Dijkstra")
            return None
        with np.load(f) as npz:
            dist = npz["dist_m"]
        ids = [str(i) for i in info["ids"]]
        orden = sorted(range(len(ids)), key=lambda k: bool(nodos.get(ids[k], {}).get("virtual")))
        pos = {}
        for k in orden:
            sid = ids[k]
            b = garaje if sid == "garaje" else relleno if sid == "relleno" else a_base(sid)
            pos.setdefault(b, k)
        bs = list(pos)
        idx = np.array([pos[b] for b in bs])
        sub = dist[np.ix_(idx, idx)]
        for i, a in enumerate(bs):
            fila = D.setdefault(a, {})
            fila.update(zip(bs, sub[i].tolist()))
            fila[a] = 0.0
    return D


def verificar_solucion_cw(sol, evaluar_ruta, es_factible, d_ret_km, tol_km=0.05):
    difs, infactibles = [], []
    for k, rutas in sol["corridas"].items():
        for (seq, _), kmj in zip(rutas, sol["km_json"][k]):
            d_ida, _, _ = evaluar_ruta(seq)
            difs.append(d_ida + d_ret_km - kmj)
            if not es_factible(seq):
                infactibles.append(k)
    a = np.abs(difs)
    print(f"🔎 C&W→Tabú: {len(difs)} rutas | infactibles con tu evaluar_ruta: {len(infactibles)} "
          f"| Δkm vs JSON: máx {a.max():.3f}, mediana firmada {np.median(difs):+.3f} "
          f"| rutas con |Δ|>{tol_km}: {int((a > tol_km).sum())}")
    return infactibles
