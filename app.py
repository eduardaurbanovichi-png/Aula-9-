import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

# -------------------------------------------------------
# Configuração da página
# -------------------------------------------------------

st.set_page_config(
    page_title="Sistema Inteligente de Identificação de Objetos",
    page_icon="🛰️",
    layout="wide"
)

# -------------------------------------------------------
# CSS
# -------------------------------------------------------

st.markdown("""
<style>

.main {
    background-color: #f5f7fa;
}

h1,h2,h3 {
    color: #0f172a;
}

.stButton>button {
    width: 100%;
    background: #2563eb;
    color: white;
    border-radius: 8px;
    height: 45px;
}

[data-testid="stMetricValue"]{
    font-size:30px;
}

</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------
# Carrega modelo apenas uma vez
# -------------------------------------------------------

@st.cache_resource
def carregar_modelo():
    return YOLO("yolov8n.pt")

model = carregar_modelo()

# -------------------------------------------------------
# Sidebar
# -------------------------------------------------------

st.sidebar.title("⚙️ Configurações")

confidence = st.sidebar.slider(
    "Confiança mínima",
    min_value=0.10,
    max_value=1.00,
    value=0.40,
    step=0.05
)

st.sidebar.markdown("---")

st.sidebar.success("Modelo carregado com sucesso!")

st.sidebar.info("""
Modelo utilizado:

**YOLOv8 Nano**

• Muito rápido

• Ideal para CPU

• Excelente para imagens
""")

# -------------------------------------------------------
# Cabeçalho
# -------------------------------------------------------

st.title("🛰️ Sistema Inteligente de Identificação de Objetos")

st.write(
    "Faça upload de uma imagem para identificar automaticamente os objetos presentes utilizando o modelo **YOLOv8**."
)

uploaded_file = st.file_uploader(
    "Selecione uma imagem",
    type=["jpg", "jpeg", "png"]
)

# -------------------------------------------------------
# Processamento
# -------------------------------------------------------

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    image_np = np.array(image)

    with st.spinner("🔍 Analisando imagem..."):

        # NÃO USA MAIS ARQUIVO TEMPORÁRIO
        results = model.predict(
            source=image_np,
            conf=confidence
        )

    result = results[0]

    annotated = result.plot()

    annotated = cv2.cvtColor(
        annotated,
        cv2.COLOR_BGR2RGB
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📷 Imagem Original")
        st.image(image_np, use_container_width=True)

    with col2:
        st.subheader("🎯 Resultado da Detecção")
        st.image(annotated, use_container_width=True)

    st.divider()

    boxes = result.boxes

    if len(boxes) == 0:

        st.warning("Nenhum objeto foi detectado.")

    else:

        dados = []

        for box in boxes:

            classe = int(box.cls[0])

            confianca = float(box.conf[0])

            nome = model.names[classe]

            dados.append({
                "Objeto": nome,
                "Confiança (%)": round(confianca * 100, 2)
            })

        df = pd.DataFrame(dados)

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Objetos Detectados",
            len(df)
        )

        c2.metric(
            "Classes Diferentes",
            df["Objeto"].nunique()
        )

        c3.metric(
            "Maior Confiança",
            f"{df['Confiança (%)'].max():.2f}%"
        )

        st.subheader("📋 Objetos Encontrados")

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("📊 Quantidade por Classe")

        st.bar_chart(
            df["Objeto"].value_counts()
        )

        st.subheader("⬇️ Download da Imagem")

        imagem_download = Image.fromarray(annotated)

        import io

        buffer = io.BytesIO()

        imagem_download.save(buffer, format="PNG")

        st.download_button(
            label="📥 Baixar imagem anotada",
            data=buffer.getvalue(),
            file_name="resultado_yolo.png",
            mime="image/png"
        )

st.markdown("---")

st.caption("🚀 Desenvolvido com Streamlit + OpenCV + YOLOv8")