# Riesgo de abandono · apertura por WhatsApp · portilla

Prototipo del TAF de *Arquitectura de Datos y Ecosistemas Digitales* (CENTRUM PUCP), Grupo 2.
Banco Andino Digital es una **organización ficticia** y los datos son **sintéticos**.

El prototipo demuestra el tramo **modelo → API → frontend → nube** del blueprint:

1. **Modelo:** una regresión logística estima la probabilidad de que una sesión de apertura por WhatsApp se abandone. Se entrena con el Dataset Maestro sintético de 10 000 sesiones del TAF de Estrategia.
2. **API:** FastAPI la expone como servicio REST.
3. **Agente:** un grafo de **LangGraph** (un nodo de LLM y un nodo de herramientas) responde al asesor y llama a tres herramientas:
   - el modelo de abandono;
   - la cola de rescate;
   - las métricas del modelo.

   Si no hay clave de LLM o el LLM falla, responde un intérprete de reglas, así que la demo no se cae.
4. **Frontend:** un chat web propio en `/`, con la identidad del brandbook (Uva Andina, Turquesa Laguna, Plus Jakarta Sans e Inter). Explica en lenguaje simple qué hace, usa un semáforo 🟢🟡🔴 y trae clientes y preguntas de ejemplo. No se usa Copilot Studio.

## Cómo funciona el agente

El agente es un **grafo de LangGraph** con dos nodos que se turnan. Uno piensa (el LLM) y el otro ejecuta (las herramientas, que usan nuestro modelo).

```
Asesor escribe ──► [Nodo LLM] ──¿pidió una herramienta?── sí ──► [Nodo herramientas] ──┐
                       ▲                                                                │
                       └──────────────── devuelve el resultado ◄────────────────────────┘
                       │
                       └── no ──► respuesta final al asesor
```

1. **El asesor escribe.** Por ejemplo: «Cliente de 67 años, 2 desconexiones, sin biometría, conectividad baja».
2. **Nodo LLM** (`gpt-4.1-mini`). Lee el mensaje junto con sus instrucciones («usa siempre las herramientas para dar cifras, no inventes»). Luego elige la herramienta y saca del texto sus datos (edad = 67, desconexiones = 2…).
3. **Nodo herramientas.** Ejecuta en Python la herramienta elegida y devuelve el resultado; por ejemplo: 91,7 %, nivel alto, factores y acción sugerida.
4. **Vuelve al LLM.** Redacta la respuesta en español con esas cifras. Si necesita otra herramienta, da otra vuelta, hasta un **tope de 6 vueltas** por mensaje para controlar el costo.

| Herramienta | Qué hace | Se activa con preguntas como |
|---|---|---|
| `evaluar_riesgo_abandono` | Calcula el riesgo de una sesión con el modelo | «Evalúa a un cliente de…» |
| `consultar_cola_rescate` | Lista las sesiones abiertas con más riesgo | «¿A quién llamo primero?» |
| `metricas_del_modelo` | Da el AUC, la precisión y los resultados por edad | «¿Qué tan bueno es el modelo?» |

**Quién hace qué:**
- **El LLM** entiende al asesor y redacta la respuesta. No calcula nada.
- **El modelo** pone las cifras, así que no hay porcentajes inventados.
- **El asesor** toma la decisión final.

En pocas palabras: *el LLM conversa, el modelo calcula y el asesor decide.*

**Respaldo.** Si no hay clave o el LLM no responde, el chat no se cae. Pasa a un intérprete de reglas, que lee patrones como «67 años» o «2 desconexiones» y llama directo al modelo. Debajo de cada respuesta del chat se ve qué modo respondió: `agente LangGraph (…)` o `reglas`.

## Archivos

| Archivo | Qué contiene |
|---|---|
| `modelo.py` | Entrenamiento, métricas (AUC, resultados por edad), predicción, factores y acción sugerida |
| `agente.py` | Grafo de LangGraph con sus herramientas, más el respaldo por reglas |
| `app.py` | Servidor FastAPI y chat web |
| `sesiones.csv` | 10 000 sesiones sintéticas, sin identificadores originales |
| `requirements.txt` | Bibliotecas con versiones fijas |
| `Procfile` / `.python-version` | Arranque en Railway (Python 3.11) |

## Rutas

| Ruta | Uso |
|---|---|
| `GET /` | Chat del asesor (`/?q=texto` envía la consulta al abrir) |
| `GET /health` | Estado del servicio y modo del agente |
| `GET /modelo` | Métricas del modelo |
| `POST /riesgo` | Riesgo de una sesión. Ejemplo: `{"edad": 67, "desconexiones": 2, "minutos_inactividad": 12, "conectividad": "baja"}` |
| `GET /cola?n=5` | Sesiones con más riesgo |
| `POST /chat/mensaje` | `{"mensaje": "...", "historial": []}` |
| `GET /docs` | Documentación interactiva |

## Prueba local

Desde la carpeta del proyecto:

```
pip install -r requirements.txt
uvicorn app:app --reload
```

Luego abre http://127.0.0.1:8000

## Variables de entorno (opcionales)

| Variable | Para qué |
|---|---|
| `OPENAI_API_KEY` | Activa el agente con LLM (OpenAI, por defecto `gpt-4.1-mini`). Sin clave, el chat responde con reglas. |
| `ANTHROPIC_API_KEY` | Alternativa: activa el agente con Claude. |
| `LLM_MODEL` | Modelo en formato `proveedor:modelo`. Por defecto: `openai:gpt-4.1-mini` si hay `OPENAI_API_KEY`; si no, `anthropic:claude-haiku-5-5`. |

La clave **nunca** se sube a GitHub: va solo en las variables de Railway.

## Resultados del modelo (datos de prueba, 30 %)

| Métrica | Valor |
|---|---|
| AUC | 0,855 |
| AUC con solo el contexto del cliente | 0,558 |
| Precisión cuando el modelo marca «alto» | 80,8 % |
| Abandonos capturados en «alto» | 77,6 % |

El modelo sirve para rescatar sesiones abiertas, no para decidir a quién atender. Con datos sintéticos, el AUC real se mide recién en el piloto.
