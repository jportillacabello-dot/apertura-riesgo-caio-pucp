"""Modelo de riesgo de abandono · Banco Andino Digital (ficticio) · TAF DTEI · Grupo 2.

Entrena una regresión logística con el Dataset Maestro sintético (10 000 sesiones de
apertura por WhatsApp, TAF de Estrategia) y estima la probabilidad de que una sesión
en curso termine abandonada. Se entrena al arrancar el servidor (tarda ~1 s).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

VERSION = "abandono-1.0"
DATOS = Path(__file__).with_name("sesiones.csv")

NUMERICAS = ["edad", "desconexiones", "minutos_inactividad", "score_biometrico", "confianza_agente"]
CATEGORICAS = ["conectividad", "grado_instruccion"]
CONTEXTO = ["edad", "conectividad", "grado_instruccion"]  # lo que se sabe antes de empezar
UMBRAL_ALTO, UMBRAL_MEDIO = 0.60, 0.35

NOMBRES = {
    "edad": "la edad del cliente",
    "desconexiones": "las desconexiones durante la sesión",
    "minutos_inactividad": "los minutos sin responder",
    "score_biometrico": "la validación biométrica (pendiente o con puntaje bajo)",
    "confianza_agente": "la baja confianza del agente en lo que entendió",
    "conectividad": "la conectividad de su departamento",
    "grado_instruccion": "su grado de instrucción",
}


def _pipeline(num, cat):
    prep = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])
    return Pipeline([("prep", prep), ("lr", LogisticRegression(max_iter=2000))])


class ModeloAbandono:
    def __init__(self):
        d = pd.read_csv(DATOS)
        self.datos = d
        y = (d["estado_final"] == "abandonada").astype(int)
        X = d[NUMERICAS + CATEGORICAS]
        Xtr, Xte, ytr, yte, itr, ite = train_test_split(
            X, y, d.index, test_size=0.30, random_state=42, stratify=y)
        self.pipe = _pipeline(NUMERICAS, CATEGORICAS).fit(Xtr, ytr)
        p = self.pipe.predict_proba(Xte)[:, 1]
        # modelo solo con el contexto del cliente: referencia honesta de cuánto aporta la sesión
        ctx = _pipeline(["edad"], ["conectividad", "grado_instruccion"]).fit(Xtr[CONTEXTO], ytr)
        p_ctx = ctx.predict_proba(Xte[CONTEXTO])[:, 1]
        prueba = d.loc[ite].assign(prob=p, real=yte.values)
        por_edad = {}
        alerta = prueba["prob"] >= UMBRAL_ALTO
        tasa_ref = None
        for g, sub in prueba.groupby("grupo_edad"):
            auc = roc_auc_score(sub["real"], sub["prob"]) if sub["real"].nunique() == 2 else None
            por_edad[g] = {"sesiones": int(len(sub)), "auc": round(float(auc), 3) if auc else None,
                           "alerta_alto_%": round(100 * float((sub["prob"] >= UMBRAL_ALTO).mean()), 1)}
        self.metricas = {
            "version": VERSION,
            "datos": "Dataset Maestro sintético, 10 000 sesiones (TAF de Estrategia); 70 % entrenamiento, 30 % prueba",
            "tasa_abandono_real_%": round(100 * float(y.mean()), 1),
            "auc_prueba": round(float(roc_auc_score(yte, p)), 3),
            "auc_solo_contexto": round(float(roc_auc_score(yte, p_ctx)), 3),
            "umbral_alto": UMBRAL_ALTO,
            "precision_en_alto_%": round(100 * float(prueba.loc[alerta, "real"].mean()), 1),
            "abandonos_capturados_en_alto_%": round(100 * float(prueba.loc[alerta, "real"].sum() / prueba["real"].sum()), 1),
            "por_grupo_de_edad": por_edad,
            "nota": ("El AUC alto se apoya en variables de la sesión en curso (biometría, desconexiones, inactividad). "
                     "Con solo el contexto del cliente el AUC baja: el modelo sirve para rescatar sesiones abiertas, "
                     "no para decidir a quién atender. Datos sintéticos: el AUC real se mide en el piloto."),
        }
        # cola de rescate simulada: sesiones de prueba, ordenadas por riesgo
        self.cola = (prueba.sort_values("prob", ascending=False)
                     [["sesion", "grupo_edad", "desconexiones", "minutos_inactividad", "score_biometrico", "prob"]])

    def predecir(self, edad=40, desconexiones=0, minutos_inactividad=1.0, score_biometrico=0.0,
                 confianza_agente=0.8, conectividad="alta", grado_instruccion="Secundaria"):
        fila = pd.DataFrame([{
            "edad": float(edad), "desconexiones": float(desconexiones),
            "minutos_inactividad": float(minutos_inactividad), "score_biometrico": float(score_biometrico),
            "confianza_agente": float(confianza_agente), "conectividad": str(conectividad).lower(),
            "grado_instruccion": str(grado_instruccion)}])
        prob = float(self.pipe.predict_proba(fila)[0, 1])
        nivel = "alto" if prob >= UMBRAL_ALTO else ("medio" if prob >= UMBRAL_MEDIO else "bajo")
        return {
            "probabilidad_abandono": round(prob, 3),
            "nivel": nivel, "semaforo": {"alto": "🔴", "medio": "🟡", "bajo": "🟢"}[nivel],
            "factores": self._factores(fila),
            "accion_sugerida": self._accion(nivel, fila.iloc[0]),
            "version_modelo": VERSION,
        }

    def _factores(self, fila, n=2):
        """Variables que más empujan el riesgo hacia arriba (coeficiente × valor estandarizado)."""
        prep = self.pipe.named_steps["prep"]; coef = self.pipe.named_steps["lr"].coef_[0]
        z = prep.transform(fila); z = z.toarray()[0] if hasattr(z, "toarray") else z[0]
        aporte = {}
        for nombre, c, v in zip(prep.get_feature_names_out(), coef, z):
            base = nombre.split("__", 1)[1]
            var = next((k for k in NUMERICAS + CATEGORICAS if base == k or base.startswith(k + "_")), base)
            aporte[var] = aporte.get(var, 0.0) + float(c * v)
        top = sorted(aporte.items(), key=lambda kv: kv[1], reverse=True)
        return [NOMBRES[k] for k, v in top[:n] if v > 0]

    @staticmethod
    def _accion(nivel, f):
        if nivel == "bajo":
            return "Sin acción: dejar que el cliente avance solo."
        if f["edad"] >= 60 and (f["score_biometrico"] < 0.5):
            return "Ofrecer validación asistida por un asesor (cliente mayor con biometría pendiente o baja)."
        if f["desconexiones"] >= 1:
            return "Enviar por WhatsApp el enlace para retomar la sesión donde quedó; si no vuelve en 15 min, llamar."
        if nivel == "alto":
            return "Llamar al cliente en los próximos 15 minutos para acompañarlo a terminar la apertura."
        return "Enviar un recordatorio amable por WhatsApp con el paso pendiente."

    def cola_rescate(self, n=5):
        top = self.cola.head(int(max(1, min(n, 20))))
        return [{"sesion": r.sesion, "grupo_edad": r.grupo_edad, "desconexiones": int(r.desconexiones),
                 "minutos_inactividad": float(r.minutos_inactividad), "probabilidad_abandono": round(float(r.prob), 3),
                 "nivel": ("alto" if r.prob >= UMBRAL_ALTO else "medio" if r.prob >= UMBRAL_MEDIO else "bajo"),
                 "semaforo": ("🔴" if r.prob >= UMBRAL_ALTO else "🟡" if r.prob >= UMBRAL_MEDIO else "🟢")}
                for r in top.itertuples()]


MODELO = ModeloAbandono()
