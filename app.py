# app.py
import os
import requests
import streamlit as st
from dotenv import load_dotenv
from PIL import Image

# =========================
# Configuração inicial
# =========================
load_dotenv()

AZURE_CUSTOM_VISION_PREDICTION_URL = os.getenv("AZURE_CUSTOM_VISION_PREDICTION_URL")
AZURE_CUSTOM_VISION_PREDICTION_KEY = os.getenv("AZURE_CUSTOM_VISION_PREDICTION_KEY")

# =========================
# Estado da aplicação
# =========================
if "arquivo_key" not in st.session_state:
    st.session_state.arquivo_key = 0

if "resultado_json" not in st.session_state:
    st.session_state.resultado_json = None

if "imagem_carregada" not in st.session_state:
    st.session_state.imagem_carregada = False


# =========================
# Funções auxiliares
# =========================
def validar_configuracao():
    if not AZURE_CUSTOM_VISION_PREDICTION_URL:
        return False, "A variável AZURE_CUSTOM_VISION_PREDICTION_URL não foi encontrada no .env."
    if not AZURE_CUSTOM_VISION_PREDICTION_KEY:
        return False, "A variável AZURE_CUSTOM_VISION_PREDICTION_KEY não foi encontrada no .env."
    return True, ""


def classificar_imagem(image_bytes: bytes):
    headers = {
        "Prediction-Key": AZURE_CUSTOM_VISION_PREDICTION_KEY,
        "Content-Type": "application/octet-stream"
    }

    response = requests.post(
        AZURE_CUSTOM_VISION_PREDICTION_URL,
        headers=headers,
        data=image_bytes,
        timeout=30
    )

    if response.status_code != 200:
        raise Exception(f"Erro na predição: {response.status_code} - {response.text}")

    return response.json()


def obter_melhor_resultado(resultado_json: dict):
    predictions = resultado_json.get("predictions", [])

    if not predictions:
        return None, []

    predictions_ordenadas = sorted(
        predictions,
        key=lambda x: x.get("probability", 0),
        reverse=True
    )

    return predictions_ordenadas[0], predictions_ordenadas


def traduzir_rotulo(rotulo: str) -> str:
    nomes = {
        "maca": "Maça",
        "laranja": "Laranja",
        "banana": "Banana"
    }
    return nomes.get(rotulo.lower(), rotulo)


def icone_classe(classe: str) -> str:
    icones = {
        "maca": "🍎",
        "laranja": "🍊",
        "banana": "🍌"
    }
    return icones.get(classe.lower(), "♻️")

def limpar_tela():
    st.session_state.arquivo_key += 1
    st.session_state.resultado_json = None
    st.session_state.imagem_carregada = False
    st.rerun()


# =========================
# Interface
# =========================
st.set_page_config(
    page_title="Classificador de Resíduos com Custom Vision",
    page_icon="♻️",
    layout="centered"
)

st.title("♻️ Classificador de Resíduos com Azure Custom Vision")
st.write(
    "Envie uma imagem ou tire uma foto para identificar se o resíduo é "
    "**lixo, plástico, papel, metal, vidro ou papelão**."
)

with st.expander("Classes do projeto"):
    st.markdown("""
    - maca
    - banana
    - laranja
    """)

ok, mensagem = validar_configuracao()
if not ok:
    st.error(mensagem)
    st.info(
        "Configure o arquivo `.env` com:\n\n"
        "AZURE_CUSTOM_VISION_PREDICTION_URL=...\n"
        "AZURE_CUSTOM_VISION_PREDICTION_KEY=..."
    )
    st.stop()

st.subheader("Escolha como enviar a imagem")

opcao = st.radio(
    "Selecione uma opção:",
    ["Upload de imagem", "Tirar foto com câmera"],
    horizontal=True
)

arquivo = None

if opcao == "Upload de imagem":
    arquivo = st.file_uploader(
        "Selecione uma imagem",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        key=f"upload_{st.session_state.arquivo_key}"
    )

elif opcao == "Tirar foto com câmera":
    arquivo = st.camera_input(
        "Tire uma foto",
        key=f"camera_{st.session_state.arquivo_key}"
    )

if arquivo is not None:
    st.session_state.imagem_carregada = True

    try:
        imagem = Image.open(arquivo)
        st.image(imagem, caption="Imagem enviada")
    except Exception:
        st.warning("Não foi possível exibir a imagem, mas o arquivo ainda pode ser processado.")

    col1, col2 = st.columns(2)

    with col1:
        executar = st.button("Classificar imagem", width="stretch")

    with col2:
        limpar = st.button("Limpar tela", width="stretch")

    if limpar:
        limpar_tela()

    if executar:
        try:
            with st.spinner("Analisando imagem..."):
                image_bytes = arquivo.getvalue()
                resultado_json = classificar_imagem(image_bytes)
                st.session_state.resultado_json = resultado_json

        except Exception as e:
            st.error(f"Erro ao classificar imagem: {e}")

elif st.session_state.imagem_carregada:
    col1, col2 = st.columns(2)

    with col1:
        st.empty()

    with col2:
        if st.button("Limpar tela", width="stretch"):
            limpar_tela()

# =========================
# Resultado
# =========================
if st.session_state.resultado_json is not None:
    melhor, todas = obter_melhor_resultado(st.session_state.resultado_json)

    if melhor is None:
        st.warning("Nenhuma previsão foi retornada pelo modelo.")
    else:
        tag = melhor.get("tagName", "Desconhecido")
        prob = melhor.get("probability", 0)

        icone = icone_classe(tag)
        nome_exibicao = traduzir_rotulo(tag)

        st.success("Classificação realizada com sucesso.")
        st.markdown(f"## {icone} Classe prevista: **{nome_exibicao}**")
        st.metric("Confiança", f"{prob * 100:.2f}%")

        if prob < 0.50:
            st.warning(
                "A confiança ficou baixa. Isso pode indicar que a imagem não está clara "
                "ou que o modelo precisa de mais exemplos de treinamento."
            )

        st.subheader("Todas as probabilidades")
        for item in todas:
            nome = traduzir_rotulo(item.get("tagName", "Desconhecido"))
            confianca = item.get("probability", 0)
            st.progress(confianca, text=f"{nome}: {confianca * 100:.2f}%")

        st.subheader("JSON retornado pelo modelo")
        st.json(st.session_state.resultado_json)
