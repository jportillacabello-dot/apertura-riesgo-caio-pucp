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
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap" rel="stylesheet">
<style>
 /* Brandbook Banco Andino Digital · «Andino Contemporáneo» */
 :root{--uva:#4B1D8F;--indigo:#2E3A8C;--turquesa:#00A7A7;--verde:#6BC272;--dorado:#F4B400;--piedra:#6B7280;--nieve:#F8F7F4;
       --ink:#1E1B3A;--lila:#EFE9F8;--line:#E3DDEE}
 *{box-sizing:border-box} body{margin:0;font-family:Inter,Segoe UI,Arial,sans-serif;background:var(--nieve);color:var(--ink)}
 h1,h2,summary,.tit,.marca{font-family:'Plus Jakarta Sans',Inter,sans-serif}
 header{background:linear-gradient(110deg,var(--uva) 0%,var(--indigo) 100%);color:#fff;padding:10px 22px;display:flex;justify-content:space-between;align-items:center}
 .logo{display:flex;align-items:center;gap:12px} .logo svg{width:62px;height:62px;flex:none}
 .marca{font-weight:800;font-size:25px;line-height:1.05} .marca small{display:block;font-family:Inter;font-weight:400;font-size:14px;letter-spacing:.12em;opacity:.9}
 .sep{width:1px;height:46px;background:#ffffff55;margin:0 4px}
 header h1{font-size:15px;margin:0;font-weight:700} header .lema{font-size:12px;opacity:.9}
 .modo{background:#ffffff22;border:1px solid #ffffff44;border-radius:12px;padding:3px 10px;font-size:12px;white-space:nowrap}
 main{max-width:940px;margin:0 auto;padding:12px 16px;display:flex;flex-direction:column;height:calc(100vh - 84px)}
 details.intro{background:#fff;border:1px solid var(--line);border-radius:16px;padding:10px 16px;margin-bottom:8px;box-shadow:0 1px 3px #4b1d8f10}
 details.intro summary{cursor:pointer;font-weight:700;color:var(--uva);font-size:15px}
 .pasos{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:10px 0 6px}
 .paso{background:var(--lila);border-radius:14px;padding:10px;font-size:13.5px;line-height:1.4}
 .paso b{display:block;font-size:22px;margin-bottom:2px}
 .leyenda{font-size:13px;margin:6px 0 2px} .leyenda span{margin-right:14px;white-space:nowrap}
 .glosario{font-size:12.5px;color:var(--piedra);margin:4px 0 0}
 #log{flex:1;overflow-y:auto;padding:6px}
 .msg{max-width:82%;margin:8px 0;padding:10px 14px;border-radius:16px;white-space:pre-wrap;line-height:1.45;font-size:14.5px}
 .yo{background:var(--uva);color:#fff;margin-left:auto;border-bottom-right-radius:4px}
 .bot{background:#fff;border:1px solid var(--line);border-bottom-left-radius:4px;box-shadow:0 1px 2px #4b1d8f0d}
 .meta{font-size:11px;color:var(--piedra);margin-top:4px}
 .grupos{display:flex;flex-direction:column;gap:5px;margin:6px 0}
 .grupo{display:flex;gap:6px;flex-wrap:wrap;align-items:center}
 .grupo .tit{font-size:12px;font-weight:700;color:var(--indigo);width:124px}
 .grupo button{border:1.5px solid var(--uva);background:#fff;color:var(--uva);border-radius:18px;padding:5px 12px;cursor:pointer;font:500 13px Inter,sans-serif}
 .grupo button:hover{background:var(--lila)}
 form{display:flex;gap:8px} input{flex:1;padding:12px 14px;border:1.5px solid var(--line);border-radius:24px;font:15px Inter,sans-serif;background:#fff}
 input:focus{outline:none;border-color:var(--turquesa)}
 form button{background:var(--turquesa);color:#fff;border:0;border-radius:24px;padding:0 22px;font:600 15px 'Plus Jakarta Sans',sans-serif;cursor:pointer}
 footer{font-size:11px;color:var(--piedra);text-align:center;margin-top:6px}
 @media(max-width:700px){.pasos{grid-template-columns:1fr}.grupo .tit{width:100%}.sep,header .titulo{display:none}}
</style></head><body>
<header><div class="logo">
 <svg viewBox="0 0 64 64" aria-label="Banco Andino Digital">
  <defs><clipPath id="c"><circle cx="34" cy="29" r="21"/></clipPath></defs>
  <path d="M34 6a23 23 0 1 1-12.6 42.3L9 55l4.8-12.3A23 23 0 0 1 34 6z" fill="none" stroke="#fff" stroke-width="4.5" stroke-linejoin="round"/>
  <path clip-path="url(#c)" d="M8 44 C22 34 36 40 60 30 L60 60 L8 60 Z" fill="#00A7A7"/>
  <polyline points="18,36 27,25 33,31 41,20 50,30" fill="none" stroke="#fff" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
 </svg>
 <div class="marca">Banco Andino<small>Digital S.A.</small></div><div class="sep"></div>
 <div class="titulo"><h1>Asistente de rescate de aperturas</h1><div class="lema">Tu banco, en una conversación · para asesores · marca ficticia</div></div>
</div><span class="modo" id="modo">…</span></header>
<main>
 <details class="intro" id="intro" open>
  <summary>¿Qué hace este asistente?</summary>
  <p style="margin:8px 0 0;font-size:14px;line-height:1.45">En Banco Andino Digital, las personas abren su cuenta conversando por WhatsApp.
  Casi la mitad se va a mitad de camino: se les corta el internet o no logran tomarse la selfie.
  <b>Este asistente detecta quién está por irse, para que una persona del banco lo ayude a tiempo.</b>
  Lo usa el equipo de atención; aquí puedes probarlo con clientes de ejemplo.</p>
  <div class="pasos">
   <div class="paso"><b>💬</b>1. Se le cuenta cómo va un cliente: su edad, si se le cortó el internet, si ya se tomó la selfie.</div>
   <div class="paso"><b>🚦</b>2. Un modelo de IA, que aprendió de 10&nbsp;000 aperturas, calcula el riesgo de que deje todo a medias y lo muestra como un semáforo.</div>
   <div class="paso"><b>🤝</b>3. Sugiere qué hacer: llamarlo, mandarle un enlace para seguir o dejarlo avanzar solo. La decisión final es de una persona.</div>
  </div>
  <div class="leyenda"><span>🟢 Bajo: va bien</span><span>🟡 Medio: hay que estar atentos</span><span>🔴 Alto: ayudarlo ya</span></div>
  <div class="glosario"><b>Palabras útiles:</b> <i>desconexión</i> = se cortó el internet · <i>biometría</i> = selfie que confirma que eres tú (0 = aún no la hace; 1 = perfecta) · <i>minutos sin responder</i> = tiempo que el cliente lleva sin escribir.</div>
 </details>
 <div id="log"><div class="msg bot">¡Hola! 👋 Soy Andino, el asistente de rescate. Prueba con un cliente de ejemplo de abajo, o escríbeme con tus palabras.</div></div>
 <div class="grupos">
  <div class="grupo"><span class="tit">Prueba un cliente</span>
   <button data-q="Doña Rosa: 72 años, 3 desconexiones, 20 min sin responder, sin biometría, conectividad baja">🔴 Doña Rosa, 72 años</button>
   <button data-q="Carlos: 50 años, 1 desconexión, 8 min sin responder, biometría 0,6, conectividad media">🟡 Carlos, 50 años</button>
   <button data-q="Lucía: 24 años, 0 desconexiones, 0,5 min sin responder, biometría 0,95, conectividad alta">🟢 Lucía, 24 años</button></div>
  <div class="grupo"><span class="tit">Para el asesor</span>
   <button>¿A quién llamo primero?</button>
   <button>Muéstrame la cola de rescate</button></div>
  <div class="grupo"><span class="tit">Para entender</span>
   <button>¿Cómo funciona este asistente?</button>
   <button>¿Qué es el riesgo de abandono?</button>
   <button>¿Qué tan bueno es el modelo?</button>
   <button>¿Por qué los mayores salen con más riesgo?</button></div>
 </div>
 <form id="f"><input id="t" autocomplete="off" placeholder="Ej.: cliente de 65 años, 2 desconexiones, 10 min sin responder, sin selfie" maxlength="1000"><button>Enviar</button></form>
 <footer>Prototipo del TAF DTEI · Grupo 2 · datos sintéticos (inventados para practicar) · la decisión final es del asesor</footer>
</main>
<script>
const log=document.getElementById('log'), t=document.getElementById('t'), hist=[];
fetch('/health').then(r=>r.json()).then(j=>document.getElementById('modo').textContent='Agente: '+j.agente);
function add(txt,cls,meta){const d=document.createElement('div');d.className='msg '+cls;d.textContent=txt;
 if(meta){const m=document.createElement('div');m.className='meta';m.textContent=meta;d.appendChild(m)}
 log.appendChild(d);log.scrollTop=log.scrollHeight;return d}
async function enviar(txt){if(!txt.trim())return;document.getElementById('intro').open=false;
 add(txt,'yo');t.value='';const w=add('Pensando…','bot');
 try{const r=await fetch('/chat/mensaje',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({mensaje:txt,historial:hist.slice(-8)})});const j=await r.json();
   w.remove();add(j.respuesta,'bot',j.modo+(j.herramientas&&j.herramientas.length?' · herramientas: '+j.herramientas.join(', '):''));
   hist.push({role:'user',content:txt},{role:'assistant',content:j.respuesta});
 }catch(e){w.textContent='No pude conectar con el servicio.'}}
document.getElementById('f').onsubmit=e=>{e.preventDefault();enviar(t.value)};
document.querySelectorAll('.grupo button').forEach(b=>b.onclick=()=>enviar(b.dataset.q||b.textContent));
const q=new URLSearchParams(location.search).get('q'); if(q) enviar(q);  // /?q=... envía la consulta al abrir (demo)
</script></body></html>"""
