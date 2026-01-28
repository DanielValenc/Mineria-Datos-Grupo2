import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# --- CONFIGURACIÓN DE LA PÁGINA ---
st.set_page_config(page_title="Predicción Marketing Bancario - Grupo 2", layout="wide")

# --- MENÚ LATERAL DE NAVEGACIÓN ---
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2830/2830284.png", width=100)
st.sidebar.title("Navegación")
opcion = st.sidebar.radio("Ir a:", ["Inicio y Carga", "Metodología CRISP-DM", "Análisis Exploratorio (EDA)", "Modelado y Evaluación", "Simulador (Nuevos Individuos)"])

# --- FUNCIONES ---
@st.cache_data
def load_data(file):
    if file.name.endswith('.csv'):
        return pd.read_csv(file, sep=";")
    else:
        return pd.read_excel(file)

def preprocess_data(df):
    data = df.copy()
    
    # 1. Limpieza: Verificar nulos (aunque el dataset UCI suele venir limpio)
    # Si hubiera nulos, aquí aplicaríamos imputación (media/moda).
    # data = data.dropna() 
    
    # 2. Codificación de Variable Objetivo
    data['y'] = data['y'].map({'no': 0, 'yes': 1})
    
    # 3. Selección de Variables (Criterio: Correlación y Lógica de Negocio)
    # Incluimos 'job' codificado para mejorar el modelo
    le = LabelEncoder()
    data['job_code'] = le.fit_transform(data['job'])
    
    features = ['age', 'balance', 'duration', 'campaign', 'job_code']
    
    # 4. Normalización (Min-Max para que k-NN funcione bien)
    scaler = MinMaxScaler()
    data[features] = scaler.fit_transform(data[features])
    
    return data, scaler, le

# --- LOGICA PRINCIPAL ---
st.title("🏦 Sistema de Minería de Datos Bancarios")
st.markdown("### Grupo 2 - Proyecto Final")

# CARGA DE ARCHIVO (GLOBAL)
uploaded_file = st.sidebar.file_uploader("📂 Sube 'bank-full.csv' aquí", type=["csv", "xlsx"])

if uploaded_file is not None:
    df_raw = load_data(uploaded_file)
    
    # --- SECCIÓN 1: INICIO ---
    if opcion == "Inicio y Carga":
        st.info(f"✅ Dataset cargado exitosamente: **{df_raw.shape[0]} registros** y **{df_raw.shape[1]} variables**.")
        st.write("Vista previa de los datos crudos:")
        st.dataframe(df_raw.head())
        
        st.subheader("Información del Dataset")
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Clientes", df_raw.shape[0])
        col2.metric("Variables", df_raw.shape[1])
        col3.metric("Clases a Predecir", "2 (Sí / No)")

    # --- SECCIÓN 2: METODOLOGÍA CRISP-DM ---
    elif opcion == "Metodología CRISP-DM":
        st.header("🛠️ Metodología CRISP-DM Aplicada")
        
        with st.expander("1. Comprensión del Negocio", expanded=True):
            st.write("""
            **Objetivo:** Reducir costos de telemarketing y aumentar la tasa de conversión.
            **Problema:** Exceso de llamadas a clientes no interesados ("Ruido").
            **Meta:** Identificar patrones en clientes exitosos.
            """)
            
        with st.expander("2. Comprensión de los Datos"):
            st.write("""
            - **Fuente:** UCI Machine Learning Repository (Bank Marketing Data Set).
            - **Volumen:** Data robusta con >45,000 registros.
            - **Calidad:** Se realizó un escaneo de valores nulos.
            """)
            # Mostrar verificación de nulos real
            nulos = df_raw.isnull().sum().sum()
            st.warning(f"🔍 Análisis de Calidad: Se detectaron **{nulos} valores nulos** en el dataset original.")

        with st.expander("3. Preparación de los Datos (Criterios de Selección)"):
            st.write("""
            - **Selección de Variables:** Se eligieron `duration`, `balance`, `age`, `campaign` y `job` por su alto poder discriminante.
            - **Transformación:** Normalización Min-Max [0,1] obligatoria para algoritmos de distancia como k-NN.
            - **Imputación:** No requerida masivamente dado que el dataset es de alta calidad.
            """)

    # --- SECCIÓN 3: EDA ---
    elif opcion == "Análisis Exploratorio (EDA)":
        st.header("📊 Análisis Exploratorio de Datos")
        
        # Gráfico Solicitado: PROFESIONES
        st.subheader("1. Perfil Profesional del Cliente Interesado")
        st.write("¿Qué profesiones tienen mayor tasa de aceptación?")
        
        # Calculamos porcentaje de éxito por trabajo
        job_counts = df_raw.groupby(['job', 'y']).size().reset_index(name='count')
        fig_job = px.bar(job_counts, x="job", y="count", color="y", 
                         title="Distribución de Aceptación por Profesión",
                         labels={'count': 'Cantidad de Clientes', 'job': 'Profesión'},
                         color_discrete_map={'no':'#E74C3C', 'yes':'#2ECC71'},
                         barmode='group')
        st.plotly_chart(fig_job, use_container_width=True)
        st.caption("Nota: Se observa que estudiantes y jubilados (retired) tienen tasas de respuesta interesantes proporcionalmente.")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("2. Impacto de la Duración")
            fig_box = px.box(df_raw, x="y", y="duration", color="y", 
                             title="Duración de Llamada vs. Éxito",
                             color_discrete_map={'no':'#E74C3C', 'yes':'#2ECC71'})
            st.plotly_chart(fig_box, use_container_width=True)
        
        with col2:
            st.subheader("3. Correlación Edad-Balance")
            # Sample para no saturar
            fig_scat = px.scatter(df_raw.sample(2000), x="age", y="balance", color="y",
                                  title="Mapa de Dispersión (Muestra 2000 datos)",
                                  color_discrete_map={'no':'#E74C3C', 'yes':'#2ECC71'},
                                  opacity=0.6)
            st.plotly_chart(fig_scat, use_container_width=True)

    # --- SECCIÓN 4: MODELADO ---
    elif opcion == "Modelado y Evaluación":
        st.header("🤖 Modelado y Evaluación")
        
        # Preprocesamiento
        df_clean, scaler, le_job = preprocess_data(df_raw)
        X = df_clean[['age', 'balance', 'duration', 'campaign', 'job_code']]
        y = df_clean['y']
        
        # Split: 33% Test para tener ~15,000 registros de prueba
        test_size_val = 0.33
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size_val, random_state=42)
        
        st.write(f"**Configuración del Experimento:**")
        st.markdown(f"- **Datos de Entrenamiento:** {len(X_train)} registros (67%)")
        st.markdown(f"- **Datos de Evaluación (Test):** {len(X_test)} registros (33%) -> **¡Cumpliendo análisis de ~15k datos!**")
        
        if st.button("🚀 Entrenar y Comparar Modelos"):
            with st.spinner('Entrenando k-NN, Red Neuronal y Árbol de Decisión...'):
                
                # 1. k-NN
                knn = KNeighborsClassifier(n_neighbors=21)
                knn.fit(X_train, y_train)
                y_pred_knn = knn.predict(X_test)
                acc_knn = accuracy_score(y_test, y_pred_knn)
                
                # 2. Red Neuronal (MLP)
                mlp = MLPClassifier(hidden_layer_sizes=(10, 10), max_iter=300, random_state=42)
                mlp.fit(X_train, y_train)
                y_pred_mlp = mlp.predict(X_test)
                acc_mlp = accuracy_score(y_test, y_pred_mlp)
                
                # 3. Árbol de Decisión (Decision Tree)
                dt = DecisionTreeClassifier(max_depth=5, random_state=42)
                dt.fit(X_train, y_train)
                y_pred_dt = dt.predict(X_test)
                acc_dt = accuracy_score(y_test, y_pred_dt)
                
                st.success("Entrenamiento Finalizado.")
                
                # Tabla Comparativa
                res_data = {
                    'Modelo': ['k-Nearest Neighbors (k=21)', 'Red Neuronal (MLP)', 'Árbol de Decisión'],
                    'Precisión (Accuracy)': [acc_knn, acc_mlp, acc_dt],
                    'Clientes Evaluados': [len(X_test), len(X_test), len(X_test)]
                }
                st.table(pd.DataFrame(res_data).style.format({'Precisión (Accuracy)': '{:.2%}'}))
                
                # Matriz de Confusión del Mejor Modelo (Visualmente)
                st.subheader("Detalle del Árbol de Decisión (Modelo Explicable)")
                cm = confusion_matrix(y_test, y_pred_dt)
                st.write("Matriz de Confusión:")
                st.write(cm)
                st.markdown("**Interpretación:** El Árbol de Decisión ofrece un equilibrio entre precisión e interpretabilidad, permitiendo entender las reglas de negocio.")

    # --- SECCIÓN 5: SIMULADOR ---
    elif opcion == "Simulador (Nuevos Individuos)":
        st.header("🔮 Predicción de Nuevos Individuos")
        st.markdown("Ingrese los datos del cliente potencial para evaluar su probabilidad de compra.")
        
        # Necesitamos re-entrenar o cargar el modelo (lo hacemos on-the-fly por simplicidad)
        df_clean, scaler, le_job = preprocess_data(df_raw)
        X = df_clean[['age', 'balance', 'duration', 'campaign', 'job_code']]
        y = df_clean['y']
        model = DecisionTreeClassifier(max_depth=5, random_state=42)
        model.fit(X, y) # Entrenamos con todo para el simulador final
        
        col1, col2, col3 = st.columns(3)
        with col1:
            val_age = st.number_input("Edad", 18, 90, 30)
            val_job = st.selectbox("Profesión", le_job.classes_)
        with col2:
            val_balance = st.number_input("Balance Promedio (€)", -1000, 50000, 1000)
            val_campaign = st.number_input("Contactos Previos", 1, 20, 1)
        with col3:
            val_duration = st.slider("Duración Estimada Llamada (seg)", 0, 1000, 200)
            
        if st.button("Evaluar Cliente"):
            # Preparar vector
            job_encoded = le_job.transform([val_job])[0]
            input_data = pd.DataFrame([[val_age, val_balance, val_duration, val_campaign, job_encoded]], 
                                      columns=['age', 'balance', 'duration', 'campaign', 'job_code'])
            
            # Normalizar
            input_scaled = scaler.transform(input_data)
            
            # Predecir
            pred = model.predict(input_scaled)[0]
            prob = model.predict_proba(input_scaled)[0][1]
            
            st.divider()
            if pred == 1:
                st.balloons()
                st.success(f"### ✅ Resultado: CLIENTE POTENCIAL")
                st.markdown(f"**Probabilidad de Éxito:** {prob:.2%}")
                st.info("Recomendación: Asignar a un ejecutivo senior inmediato.")
            else:
                st.error(f"### ❌ Resultado: NO INTERESADO")
                st.markdown(f"**Probabilidad de Éxito:** {prob:.2%}")
                st.warning("Recomendación: Enviar correo automatizado, no llamar.")

else:
    st.warning("⚠️ Por favor sube el archivo 'bank-full.csv' en el menú lateral para comenzar.")