"""Aplicación Streamlit para inferencia de diabetes con un modelo MLflow.

El entrenamiento y el preprocesamiento pertenecen al paquete MLflow, no a esta app.
Para ejecutarla: streamlit run app.py
"""

from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
from time import perf_counter
import csv
import json

import mlflow.pyfunc
from mlflow.models import Model
import numpy as np
import pandas as pd
import streamlit as st


CARPETA = Path(__file__).resolve().parent
RUTA_MODELO = CARPETA / "model"
RUTA_BITACORA = CARPETA / "logs" / "predicciones.csv"

COLUMNAS = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]

ETIQUETAS = {
    "Pregnancies": "Embarazos",
    "Glucose": "Glucosa",
    "BloodPressure": "Presión arterial diastólica",
    "SkinThickness": "Espesor del pliegue cutáneo",
    "Insulin": "Insulina",
    "BMI": "Índice de masa corporal (IMC)",
    "DiabetesPedigreeFunction": "Función de antecedentes familiares de diabetes",
    "Age": "Edad",
}

# Los valores de partida son solamente ejemplos para facilitar la prueba del formulario.
EJEMPLO = {
    "Pregnancies": 2.0,
    "Glucose": 120.0,
    "BloodPressure": 70.0,
    "SkinThickness": 25.0,
    "Insulin": 80.0,
    "BMI": 28.0,
    "DiabetesPedigreeFunction": 0.5,
    "Age": 35.0,
}

st.set_page_config(page_title="TPI Diabetes · Predicciones", page_icon="🩺", layout="wide")


@st.cache_resource(show_spinner="Cargando modelo MLflow...")
def cargar_modelo():
    if not (RUTA_MODELO / "MLmodel").is_file():
        raise FileNotFoundError(
            "No se encontró el paquete MLflow en 'model/MLmodel'. "
            "Descomprimí el modelo exportado desde Colab dentro de la carpeta model/."
        )
    return mlflow.pyfunc.load_model(str(RUTA_MODELO))


@st.cache_data
def obtener_version():
    """Lee la versión declarada; no inventa una si no fue registrada."""
    try:
        informacion = Model.load(str(RUTA_MODELO))
        metadata = informacion.metadata or {}
        return str(metadata.get("version", "No registrada"))
    except Exception:
        return "No registrada"


def normalizar_datos(datos: pd.DataFrame) -> pd.DataFrame:
    """Valida nombres, valores y tipos sin alterar el preprocesamiento del modelo."""
    faltantes = [col for col in COLUMNAS if col not in datos.columns]
    if faltantes:
        raise ValueError("Faltan columnas obligatorias: " + ", ".join(faltantes))
    if datos.empty:
        raise ValueError("El archivo no contiene registros.")

    # Ignoramos las columnas adicionales (por ejemplo, Outcome); no se usan en inferencia.
    entrada = datos.loc[:, COLUMNAS].copy()
    for columna in COLUMNAS:
        entrada[columna] = pd.to_numeric(entrada[columna], errors="coerce")

    if entrada.isna().any().any():
        columnas_invalidas = entrada.columns[entrada.isna().any()].tolist()
        raise ValueError(
            "Hay valores ausentes o no numéricos en: " + ", ".join(columnas_invalidas)
            + ". Revisá el CSV antes de predecir."
        )
    if not np.isfinite(entrada.to_numpy(dtype=float)).all():
        raise ValueError("Los predictores deben ser números finitos.")
    if (entrada < 0).any().any():
        raise ValueError("Los predictores no pueden tener valores negativos.")
    return entrada.astype("float64")


def guardar_bitacora(entradas: pd.DataFrame, predicciones, tiempos, modalidad: str, version: str):
    """Registra una fila por predicción, sin persistir medidas médicas individuales."""
    RUTA_BITACORA.parent.mkdir(parents=True, exist_ok=True)
    existe = RUTA_BITACORA.exists()
    with RUTA_BITACORA.open("a", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        if not existe:
            escritor.writerow([
                "fecha_hora_argentina", "version_modelo", "modalidad", "resumen_entrada",
                "prediccion", "tiempo_ejecucion_ms",
            ])
        marca_temporal = datetime.now(ZoneInfo("America/Argentina/Buenos_Aires")).isoformat()
        for (_, fila), prediccion, tiempo_ms in zip(entradas.iterrows(), predicciones, tiempos):
            # Resumen no identificable: solo cantidad de variables y ceros presentes.
            resumen = json.dumps({
                "variables": len(COLUMNAS),
                "cantidad_ceros": int((fila == 0).sum()),
            }, ensure_ascii=False)
            escritor.writerow([
                marca_temporal, version, modalidad, resumen,
                int(prediccion), round(float(tiempo_ms), 3),
            ])


def predecir(entrada: pd.DataFrame, modalidad: str):
    modelo = cargar_modelo()
    # Un registro por llamada permite medir la latencia por predicción.
    predicciones, tiempos = [], []
    for indice in range(len(entrada)):
        inicio = perf_counter()
        prediccion = modelo.predict(entrada.iloc[[indice]])
        duracion = (perf_counter() - inicio) * 1000
        predicciones.append(int(np.asarray(prediccion)[0]))
        tiempos.append(duracion)

    try:
        guardar_bitacora(entrada, predicciones, tiempos, modalidad, obtener_version())
    except OSError:
        st.warning("Se generaron las predicciones, pero no se pudo escribir la bitácora local.")
    return predicciones


def descripcion_clase(prediccion: int) -> str:
    if prediccion == 1:
        return "Clase 1: resultado positivo según el modelo"
    return "Clase 0: resultado negativo según el modelo"


st.title("Predicción de diabetes")
st.write(
    "Trabajo Práctico Integrador · Implementación de modelos de aprendizaje automático. "
    "Modelo de clasificación empaquetado con MLflow."
)
st.warning(
    "**Uso exclusivamente académico.** Esta clasificación no es un diagnóstico clínico "
    "ni reemplaza la evaluación de un profesional de salud."
)

with st.sidebar:
    st.header("Ficha del modelo")
    st.write(f"**Versión:** {obtener_version()}")
    st.write("**Origen:** modelo entrenado y exportado desde Colab")
    st.write("**Preprocesamiento:** incluido en el paquete MLflow")
    st.caption("Clases: 0 = negativo; 1 = positivo (según la variable Outcome del dataset).")
    st.caption("La bitácora local se guarda en logs/predicciones.csv; en la nube puede ser temporal.")

try:
    cargar_modelo()
except Exception as error:
    st.error(f"No fue posible cargar el modelo MLflow: {error}")
    st.info("Verificá que la carpeta model/ contenga MLmodel y sus archivos asociados.")
    st.stop()

pestana_individual, pestana_lotes, pestana_bitacora = st.tabs(
    ["Predicción individual", "Predicción por lotes (CSV)", "Bitácora"]
)

with pestana_individual:
    st.subheader("Ingresar un caso")
    st.caption("Los valores iniciales son ejemplos ficticios, no representan a una persona real.")
    with st.form("formulario_individual"):
        columna_izquierda, columna_derecha = st.columns(2)
        valores = {}
        for i, columna in enumerate(COLUMNAS):
            with (columna_izquierda if i % 2 == 0 else columna_derecha):
        
                if columna == "DiabetesPedigreeFunction":
                    formato = "%.3f"
                    paso = 0.001
        
                elif columna == "BMI":
                    formato = "%.1f"
                    paso = 0.1
        
                else:
                    formato = "%.0f"
                    paso = 1.0
        
                valores[columna] = st.number_input(
                    ETIQUETAS[columna],
                    min_value=0.0,
                    value=EJEMPLO[columna],
                    step=paso,
                    format=formato,
                )
        enviar = st.form_submit_button("Predecir", type="primary")

    if enviar:
        try:
            entrada = normalizar_datos(pd.DataFrame([valores]))
            resultado = predecir(entrada, "individual")[0]
            if resultado == 1:
                st.warning(descripcion_clase(resultado))
            else:
                st.info(descripcion_clase(resultado))
        except Exception as error:
            st.error(f"No se pudo generar la predicción: {error}")

with pestana_lotes:
    st.subheader("Procesar un archivo CSV")
    st.write("El archivo debe incluir los ocho predictores con sus nombres originales.")
    plantilla = pd.DataFrame([EJEMPLO], columns=COLUMNAS).astype(float)
    st.download_button(
        "Descargar CSV de ejemplo", data=plantilla.to_csv(index=False).encode("utf-8"),
        file_name="ejemplo_diabetes.csv", mime="text/csv",
    )
    archivo = st.file_uploader("Seleccionar CSV", type=["csv"])
    if archivo is not None:
        try:
            originales = pd.read_csv(archivo)
            entrada = normalizar_datos(originales)
            st.write(f"**Registros válidos:** {len(entrada)}")
            st.dataframe(entrada.head(10), use_container_width=True)
            # Invalidamos los resultados anteriores si se carga un archivo distinto.
            identificador = (archivo.name, archivo.size, hash(archivo.getvalue()))
            if st.session_state.get("archivo_lote_actual") != identificador:
                st.session_state["archivo_lote_actual"] = identificador
                st.session_state.pop("resultado_lote", None)
            if st.button("Predecir lote", type="primary"):
                with st.spinner("Generando predicciones..."):
                    predicciones = predecir(entrada, "lote")
                salida = originales.copy()
                salida["Prediccion_Outcome"] = predicciones
                st.session_state["resultado_lote"] = salida
            if "resultado_lote" in st.session_state:
                salida = st.session_state["resultado_lote"]
                st.success(f"Se procesaron {len(salida)} registros.")
                st.dataframe(salida.head(20), use_container_width=True)
                st.download_button(
                    "Descargar predicciones CSV",
                    data=salida.to_csv(index=False).encode("utf-8-sig"),
                    file_name="predicciones_diabetes.csv", mime="text/csv",
                )
        except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
            st.error(f"No se pudo procesar el CSV: {error}")
        except Exception as error:
            st.error(f"Error al generar predicciones: {error}")


with pestana_bitacora:
    st.subheader("Bitácora de predicciones")
    st.write(
        "Cada predicción genera un registro con fecha y hora de Argentina, versión del modelo, "
        "modalidad, resumen de entrada, clase predicha y tiempo de ejecución. "
        "No se guardan los valores médicos completos."
    )
    st.caption(
        "Los registros se guardan en el sistema de archivos de la instancia. "
        "En Streamlit Community Cloud pueden desaparecer al reiniciar o redesplegar la app. "
        "Descargá el CSV para conservarlos como evidencia del trabajo."
    )
    if not RUTA_BITACORA.is_file():
        st.info("Todavía no hay registros. Realizá una predicción individual o por lotes.")
    else:
        try:
            bitacora = pd.read_csv(RUTA_BITACORA, keep_default_na=False)
            if bitacora.empty:
                st.info("La bitácora existe, pero todavía no contiene predicciones.")
            else:
                st.metric("Predicciones registradas en esta instancia", len(bitacora))
                st.dataframe(bitacora.iloc[::-1], use_container_width=True, hide_index=True)
                st.download_button(
                    "Descargar bitácora CSV",
                    data=RUTA_BITACORA.read_bytes(),
                    file_name="bitacora_predicciones_diabetes.csv",
                    mime="text/csv",
                    key="descargar_bitacora",
                )
        except (OSError, pd.errors.ParserError) as error:
            st.error(f"No se pudo leer la bitácora: {error}")
