
import streamlit as st
import joblib
import numpy as np
import re

st.set_page_config(
    page_title="Analizador de Sentimientos",
    page_icon="🤖"
)

@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_sentimientos.joblib")

modelo = cargar_modelo()

def limpiar_texto(texto):
    texto = str(texto).lower()
    texto = re.sub(r"<[^>]+>", " ", texto)
    texto = re.sub(r"http\S+|www\.\S+", " ", texto)
    texto = re.sub(r"[^a-záéíóúüñ\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto

st.title("🤖 Analizador de Sentimientos")

st.write("Clasificación de comentarios en español")

st.divider()

col1, col2, col3 = st.columns(3)

col1.info("😡 Enojado")
col2.info("😐 Neutral")
col3.info("😊 Feliz")

comentario = st.text_area(
    "Ingrese su comentario:",
    height=150
)

if st.button("Analizar Sentimiento", type="primary"):

    texto = limpiar_texto(comentario)

    if not texto:
        st.warning("Ingrese un comentario válido.")

    else:
        sentimiento = modelo.predict([texto])[0]

        probabilidades = modelo.predict_proba([texto])[0]

        confianza = float(np.max(probabilidades))

        if sentimiento == "Feliz":
            st.success("😊 Sentimiento: Feliz")

        elif sentimiento == "Enojado":
            st.error("😡 Sentimiento: Enojado")

        else:
            st.warning("😐 Sentimiento: Neutral")

        st.metric(
            "Porcentaje de confianza",
            f"{confianza * 100:.2f}%"
        )

        st.progress(confianza)

        st.subheader("Probabilidades por clase")

        for clase, probabilidad in zip(
            modelo.classes_, probabilidades
        ):
            st.write(f"{clase}: {probabilidad*100:.2f}%")
            st.progress(float(probabilidad))

st.divider()

st.caption("Modelo: TF-IDF + Regresión Logística")
st.caption("Exactitud: 68.72%")
st.caption("Inteligencia Artificial - UNAH Campus Comayagua")
