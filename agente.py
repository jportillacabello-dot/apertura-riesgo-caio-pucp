"""Agente del asesor (LangGraph) · Banco Andino Digital (ficticio) · TAF DTEI · Grupo 2.

Orquestador como grafo de LangGraph: un nodo llama al LLM y un nodo ejecuta las
herramientas (el modelo de abandono, la cola de rescate y las métricas). Si no hay
clave de API o el LLM falla, responde un intérprete de reglas: la demo nunca se cae.
"""
import json
import operator
import os
import re
from typing import Annotated
from typing_extensions import TypedDict

from modelo import MODELO

# Modelo en formato proveedor:modelo. Si no se fija, se elige según la clave que exista.
LLM_MODEL = os.getenv("LLM_MODEL") or (
    "openai:gpt-4.1-mini" if os.getenv("OPENAI_API_KEY") else "anthropic:claude-haiku-5-5")
MAX_PASOS = 6  # tope de vueltas modelo ↔ herramientas por mensaje (control de costo)

SISTEMA = (
    "Eres el asistente de los asesores de Banco Andino Digital (banco ficticio). Ayudas a rescatar "
    "solicitudes de apertura de cuenta por WhatsApp que están en riesgo de abandono. "
    "Usa SIEMPRE las herramientas para dar cifras: no inventes probabilidades ni datos. "
    "Si faltan datos para evaluar una sesión, usa valores típicos y dilo. "
    "Responde en español, breve (máximo 6 líneas), con la probabilidad, el nivel, los factores y la acción sugerida. "
    "Recuerda que la decisión final es del asesor y que los datos son sintéticos."
)


# ---------------------------------------------------------------- herramientas
def _herramientas():
    from langchain.tools import tool

    @tool
    def evaluar_riesgo_abandono(edad: int = 40, desconexiones: int = 0, minutos_inactividad: float = 1.0,
                                score_biometrico: float = 0.0, confianza_agente: float = 0.8,
                                conectividad: str = "alta", grado_instruccion: str = "Secundaria") -> str:
        """Estima la probabilidad de que una sesión de apertura en curso se abandone.
        score_biometrico: 0 si aún no valida identidad; de 0 a 1 si ya la validó.
        conectividad: alta, media, baja o no informado.
        grado_instruccion: Primaria, Secundaria, Técnico superior, Universitario o Posgrado."""
        return json.dumps(MODELO.predecir(edad, desconexiones, minutos_inactividad, score_biometrico,
                                          confianza_agente, conectividad, grado_instruccion), ensure_ascii=False)

    @tool
    def consultar_cola_rescate(n: int = 5) -> str:
        """Devuelve las n sesiones abiertas con mayor riesgo de abandono (cola de rescate del asesor)."""
        return json.dumps(MODELO.cola_rescate(n), ensure_ascii=False)

    @tool
    def metricas_del_modelo() -> str:
        """Devuelve las métricas del modelo de abandono: AUC, precisión de las alertas y resultados por edad."""
        m = {k: v for k, v in MODELO.metricas.items() if k != "por_grupo_de_edad"}
        return json.dumps(m, ensure_ascii=False)

    return [evaluar_riesgo_abandono, consultar_cola_rescate, metricas_del_modelo]


# ---------------------------------------------------------------- grafo LangGraph
class Estado(TypedDict):
    messages: Annotated[list, operator.add]
    pasos: int


_GRAFO = None


def _grafo():
    global _GRAFO
    if _GRAFO is not None:
        return _GRAFO
    from langchain.chat_models import init_chat_model
    from langchain.messages import SystemMessage, ToolMessage
    from langgraph.graph import StateGraph, START, END

    tools = _herramientas()
    por_nombre = {t.name: t for t in tools}
    llm = init_chat_model(LLM_MODEL, temperature=0, max_tokens=600).bind_tools(tools)

    def nodo_llm(estado: Estado):
        r = llm.invoke([SystemMessage(content=SISTEMA)] + estado["messages"])
        return {"messages": [r], "pasos": estado.get("pasos", 0) + 1}

    def nodo_herramientas(estado: Estado):
        salida = []
        for llamada in estado["messages"][-1].tool_calls:
            resultado = por_nombre[llamada["name"]].invoke(llamada["args"])
            salida.append(ToolMessage(content=resultado, tool_call_id=llamada["id"]))
        return {"messages": salida}

    def continuar(estado: Estado):
        ultimo = estado["messages"][-1]
        if getattr(ultimo, "tool_calls", None) and estado.get("pasos", 0) < MAX_PASOS:
            return "herramientas"
        return END

    g = StateGraph(Estado)
    g.add_node("llm", nodo_llm)
    g.add_node("herramientas", nodo_herramientas)
    g.add_edge(START, "llm")
    g.add_conditional_edges("llm", continuar, ["herramientas", END])
    g.add_edge("herramientas", "llm")
    _GRAFO = g.compile()
    return _GRAFO


def llm_disponible() -> bool:
    proveedor = LLM_MODEL.split(":", 1)[0]
    clave = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}.get(proveedor)
    return bool(clave and os.getenv(clave))


def responder(mensaje: str, historial: list | None = None) -> dict:
    """Responde con el agente LangGraph; si no se puede, con el intérprete de reglas."""
    mensaje = (mensaje or "").strip()[:1000]
    if llm_disponible():
        try:
            from langchain.messages import HumanMessage, AIMessage
            previos = []
            for h in (historial or [])[-8:]:
                texto = str(h.get("content", ""))[:1000]
                previos.append(HumanMessage(content=texto) if h.get("role") == "user" else AIMessage(content=texto))
            res = _grafo().invoke({"messages": previos + [HumanMessage(content=mensaje)], "pasos": 0})
            final = res["messages"][-1]
            usadas = [m.name for m in res["messages"] if getattr(m, "type", "") == "tool" and getattr(m, "name", None)]
            usadas = usadas or [c["name"] for m in res["messages"] for c in (getattr(m, "tool_calls", None) or [])]
            return {"respuesta": final.text if hasattr(final, "text") else str(final.content),
                    "modo": f"agente LangGraph ({LLM_MODEL})", "herramientas": usadas}
        except Exception as e:  # el LLM no responde: se degrada a reglas
            r = responder_reglas(mensaje)
            r["modo"] = f"reglas (el LLM falló: {type(e).__name__})"
            return r
    return responder_reglas(mensaje)


# ---------------------------------------------------------------- respaldo por reglas
def _num(patron, texto, tipo=float):
    m = re.search(patron, texto)
    return tipo(m.group(1).replace(",", ".")) if m else None


def responder_reglas(mensaje: str) -> dict:
    t = mensaje.lower()
    if re.search(r"\bcola\b|rescat|priorid", t):
        filas = MODELO.cola_rescate(5)
        lineas = [f"{i}. {f['sesion']} · {f['grupo_edad']} · {f['desconexiones']} desconexiones · "
                  f"{f['minutos_inactividad']} min sin responder · riesgo {f['probabilidad_abandono']:.0%}"
                  for i, f in enumerate(filas, 1)]
        return {"respuesta": "Sesiones con más riesgo de abandono:\n" + "\n".join(lineas),
                "modo": "reglas (sin LLM)", "herramientas": ["consultar_cola_rescate"]}
    if re.search(r"m[eé]trica|auc|precisi|qu[eé] tan bueno|modelo", t) and not re.search(r"\d+\s*a[ñn]os", t):
        m = MODELO.metricas
        return {"respuesta": (f"Modelo {m['version']}: AUC {m['auc_prueba']} en datos de prueba "
                              f"(solo con el contexto del cliente: {m['auc_solo_contexto']}). "
                              f"Cuando marca «alto», acierta el {m['precision_en_alto_%']} % de las veces y captura "
                              f"el {m['abandonos_capturados_en_alto_%']} % de los abandonos. Datos sintéticos."),
                "modo": "reglas (sin LLM)", "herramientas": ["metricas_del_modelo"]}
    datos = {
        "edad": _num(r"(\d{2})\s*a[ñn]os", t, int),
        "desconexiones": _num(r"(\d+)\s*desconex", t, int),
        "minutos_inactividad": _num(r"(\d+(?:[.,]\d+)?)\s*min", t),
        "score_biometrico": _num(r"biom[eé]tr\w*\D{0,12}(0?[.,]\d+|1(?:[.,]0+)?)", t),
        "confianza_agente": _num(r"confianza\D{0,12}(0?[.,]\d+)", t),
    }
    con = re.search(r"conectividad\s*(alta|media|baja)", t)
    if con: datos["conectividad"] = con.group(1)
    if "sin biometr" in t or "no valid" in t: datos["score_biometrico"] = 0.0
    datos = {k: v for k, v in datos.items() if v is not None}
    if not datos:
        return {"respuesta": ("Puedo evaluar una sesión, mostrar la cola de rescate o las métricas del modelo. "
                              "Ejemplo: «cliente de 67 años, 2 desconexiones, 12 min sin responder, sin biometría, conectividad baja»."),
                "modo": "reglas (sin LLM)", "herramientas": []}
    r = MODELO.predecir(**datos)
    usados = ", ".join(f"{k}={v}" for k, v in datos.items())
    factores = "; ".join(r["factores"]) if r["nivel"] != "bajo" and r["factores"] else "ninguno relevante"
    return {"respuesta": (f"Riesgo de abandono: {r['probabilidad_abandono']:.0%} (nivel {r['nivel']}).\n"
                          f"Lo explican sobre todo: {factores}.\nAcción sugerida: {r['accion_sugerida']}\n"
                          f"Datos leídos: {usados}; el resto con valores típicos. La decisión final es del asesor."),
            "modo": "reglas (sin LLM)", "herramientas": ["evaluar_riesgo_abandono"]}
