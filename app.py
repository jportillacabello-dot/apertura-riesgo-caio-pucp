"""Servidor del prototipo · Banco Andino Digital (ficticio) · TAF DTEI · Grupo 2 · servicio «apertura-riesgo-portilla».

Patrón Modelo → API → Frontend:
  /            chat web del asesor (frontend propio)
  /health      estado del servicio
  /modelo      métricas del modelo de abandono
  /riesgo      POST: probabilidad de abandono de una sesión
  /cola        sesiones con más riesgo (cola de rescate)
  /chat/mensaje POST: conversación con el agente (LangGraph, con respaldo por reglas)
Documentación interactiva: /docs
"""
from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

import agente
from modelo import MODELO, VERSION

app = FastAPI(title="Riesgo de abandono · apertura por WhatsApp · portilla",
              description="Prototipo del TAF DTEI (Grupo 2). Banco ficticio y datos sintéticos.",
              version="1.0")


class Sesion(BaseModel):
    edad: int = Field(40, ge=18, le=100)
    desconexiones: int = Field(0, ge=0, le=20)
    minutos_inactividad: float = Field(1.0, ge=0, le=600)
    score_biometrico: float = Field(0.0, ge=0, le=1, description="0 si aún no valida identidad")
    confianza_agente: float = Field(0.8, ge=0, le=1)
    conectividad: str = Field("alta", pattern="^(alta|media|baja|no informado)$")
    grado_instruccion: str = Field("Secundaria", pattern="^(Primaria|Secundaria|Técnico superior|Universitario|Posgrado)$")


class Mensaje(BaseModel):
    mensaje: str = Field(..., max_length=1000)
    historial: list[dict] = Field(default_factory=list, max_length=20)


@app.get("/health")
def salud():
    return {"estado": "ok", "modelo": VERSION, "agente": "LangGraph" if agente.llm_disponible() else "reglas (sin clave de LLM)"}


@app.get("/modelo")
def metricas():
    return MODELO.metricas


@app.post("/riesgo")
def riesgo(s: Sesion):
    return MODELO.predecir(**s.model_dump())


@app.get("/cola")
def cola(n: int = Query(5, ge=1, le=20)):
    return MODELO.cola_rescate(n)


@app.post("/chat/mensaje")
def chat(m: Mensaje):
    return agente.responder(m.mensaje, m.historial)


@app.get("/", response_class=HTMLResponse)
@app.get("/chat", response_class=HTMLResponse)
def pagina():
    return HTML


HTML = """<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Asistente de rescate · Banco Andino Digital</title>
<style>
 :root{--navy:#1F4E79;--blue:#2E75B6;--bg:#F3F5F9;--ink:#1F233A}
 *{box-sizing:border-box} body{margin:0;font-family:Segoe UI,Arial,sans-serif;background:var(--bg);color:var(--ink)}
 header{background:var(--navy);color:#fff;padding:14px 22px;display:flex;justify-content:space-between;align-items:center}
 header h1{font-size:18px;margin:0} header small{opacity:.85}
 .modo{background:#fff2;border-radius:12px;padding:3px 10px;font-size:12px}
 main{max-width:900px;margin:0 auto;padding:16px;display:flex;flex-direction:column;height:calc(100vh - 62px)}
 #log{flex:1;overflow-y:auto;padding:8px}
 .msg{max-width:80%;margin:8px 0;padding:10px 14px;border-radius:14px;white-space:pre-wrap;line-height:1.4}
 .yo{background:var(--blue);color:#fff;margin-left:auto;border-bottom-right-radius:4px}
 .bot{background:#fff;border:1px solid #d8deea;border-bottom-left-radius:4px}
 .meta{font-size:11px;color:#6b7280;margin-top:4px}
 .ej{display:flex;gap:8px;flex-wrap:wrap;margin:6px 0}
 .ej button{border:1px solid var(--blue);background:#fff;color:var(--blue);border-radius:16px;padding:6px 12px;cursor:pointer;font-size:13px}
 form{display:flex;gap:8px} input{flex:1;padding:12px;border:1px solid #c5cddd;border-radius:10px;font-size:15px}
 form button{background:var(--navy);color:#fff;border:0;border-radius:10px;padding:0 20px;font-size:15px;cursor:pointer}
 footer{font-size:11px;color:#6b7280;text-align:center;margin-top:6px}
</style></head><body>
<header><div><h1>Asistente de rescate de aperturas</h1><small>Banco Andino Digital (ficticio) · para asesores</small></div>
<span class="modo" id="modo">…</span></header>
<main>
 <div id="log"><div class="msg bot">Hola. Te ayudo a rescatar solicitudes de apertura por WhatsApp en riesgo de abandono.
Puedo evaluar una sesión, mostrarte la cola de rescate o explicarte qué tan bueno es el modelo.</div></div>
 <div class="ej">
  <button>Cliente de 67 años, 2 desconexiones, 12 min sin responder, sin biometría, conectividad baja</button>
  <button>Muéstrame la cola de rescate</button>
  <button>¿Qué tan bueno es el modelo?</button>
 </div>
 <form id="f"><input id="t" autocomplete="off" placeholder="Escribe tu consulta…" maxlength="1000"><button>Enviar</button></form>
 <footer>Prototipo del TAF DTEI · Grupo 2 · datos sintéticos · la decisión final es del asesor</footer>
</main>
<script>
const log=document.getElementById('log'), t=document.getElementById('t'), hist=[];
fetch('/health').then(r=>r.json()).then(j=>document.getElementById('modo').textContent='Agente: '+j.agente);
function add(txt,cls,meta){const d=document.createElement('div');d.className='msg '+cls;d.textContent=txt;
 if(meta){const m=document.createElement('div');m.className='meta';m.textContent=meta;d.appendChild(m)}
 log.appendChild(d);log.scrollTop=log.scrollHeight;return d}
async function enviar(txt){if(!txt.trim())return;add(txt,'yo');t.value='';const w=add('…','bot');
 try{const r=await fetch('/chat/mensaje',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({mensaje:txt,historial:hist.slice(-8)})});const j=await r.json();
   w.remove();add(j.respuesta,'bot',j.modo+(j.herramientas&&j.herramientas.length?' · herramientas: '+j.herramientas.join(', '):''));
   hist.push({role:'user',content:txt},{role:'assistant',content:j.respuesta});
 }catch(e){w.textContent='No pude conectar con el servicio.'}}
document.getElementById('f').onsubmit=e=>{e.preventDefault();enviar(t.value)};
document.querySelectorAll('.ej button').forEach(b=>b.onclick=()=>enviar(b.textContent));
const q=new URLSearchParams(location.search).get('q'); if(q) enviar(q);  // /?q=... envía la consulta al abrir (demo)
</script></body></html>"""
