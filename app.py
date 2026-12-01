"""
Sistema de reconhecimento facial AO VIVO com Streamlit + OpenCV (YuNet + SFace),
usando a câmera industrial Cognex In-Sight (via FTP) como fonte de vídeo, em vez
da webcam do notebook.

- Aba "Ao vivo": puxa imagem da câmera Cognex continuamente, com caixa, nome e
  status em tempo real.
- Aba "Cadastrar": foto (upload de arquivo, ou captura da própria Cognex) + nome.
- Aba "Cadastros": lista e remove pessoas.

Não depende de dlib/face_recognition. Os modelos ONNX são baixados na primeira execução.

IMPORTANTE - antes de rodar:
    1. Preencha CAMERA_IP, CAMERA_USER e CAMERA_PASSWORD logo abaixo com os
       dados da sua câmera Cognex (mesmo IP que você usa no In-Sight Explorer).
    2. Deixe a câmera com um job carregado, "Online" e com Trigger em modo
       "Continuous" no In-Sight Explorer.
    3. Feche o In-Sight Explorer no PC (ou desconecte da câmera) antes de
       rodar este app - a câmera só aceita uma conexão de rede por vez.

Rodar:  streamlit run app.py
"""
import io
import json
import time
from ftplib import FTP
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import urllib.request
from PIL import Image, ImageDraw, ImageFont

# ----------------------------------------------------------------------------
# Configuração da câmera Cognex
# ----------------------------------------------------------------------------
CAMERA_IP = "192.168.1.4"      # <-- IP real da sua ISM1020
CAMERA_USER = "admin"           # usuário padrão do In-Sight, normalmente "admin"
CAMERA_PASSWORD = ""             # senha, se tiver (de fábrica costuma ser vazio)
NOME_ARQUIVO_IMAGEM = "image.bmp"   # nome padrão que a câmera expõe via FTP
TIMEOUT_FTP = 5  # segundos

# ----------------------------------------------------------------------------
# Configuração geral
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
IMAGES_DIR = DATA_DIR / "imagens"
DB_PATH = DATA_DIR / "rostos.json"

DETECTOR_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
RECOGNIZER_PATH = MODELS_DIR / "face_recognition_sface_2021dec.onnx"
MODEL_URLS = {
    DETECTOR_PATH: "https://github.com/opencv/opencv_zoo/raw/main/models/"
                   "face_detection_yunet/face_detection_yunet_2023mar.onnx",
    RECOGNIZER_PATH: "https://github.com/opencv/opencv_zoo/raw/main/models/"
                     "face_recognition_sface/face_recognition_sface_2021dec.onnx",
}

COSINE_THRESHOLD_PADRAO = 0.363  # valor recomendado pelo autor do SFace
INTERVALO_ENTRE_FRAMES = 0.3      # segundos entre cada atualização de imagem da câmera

for d in (MODELS_DIR, IMAGES_DIR):
    d.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------
# Câmera Cognex (FTP)
# ----------------------------------------------------------------------------
def pegar_frame_cognex() -> np.ndarray | None:
    """Baixa a imagem atual da câmera Cognex via FTP e devolve como array OpenCV (BGR)."""
    try:
        buffer = io.BytesIO()
        ftp = FTP()
        ftp.connect(CAMERA_IP, 21, timeout=TIMEOUT_FTP)
        ftp.login(CAMERA_USER, CAMERA_PASSWORD)
        ftp.retrbinary(f"RETR {NOME_ARQUIVO_IMAGEM}", buffer.write)
        ftp.quit()
        dados = buffer.getvalue()
        imagem_np = np.frombuffer(dados, dtype=np.uint8)
        return cv2.imdecode(imagem_np, cv2.IMREAD_COLOR)
    except Exception:
        return None


# ----------------------------------------------------------------------------
# Modelos (funções sem dependência do Streamlit)
# ----------------------------------------------------------------------------
def baixar_modelos():
    for caminho, url in MODEL_URLS.items():
        if not caminho.exists() or caminho.stat().st_size < 100_000:
            urllib.request.urlretrieve(url, caminho)


def criar_modelos():
    detector = cv2.FaceDetectorYN.create(
        str(DETECTOR_PATH), "", (320, 320), score_threshold=0.8, nms_threshold=0.3
    )
    recognizer = cv2.FaceRecognizerSF.create(str(RECOGNIZER_PATH), "")
    return detector, recognizer


@st.cache_resource
def garantir_modelos():
    baixar_modelos()
    return criar_modelos()


# ----------------------------------------------------------------------------
# Banco de dados (JSON simples: nome -> lista de embeddings)
# ----------------------------------------------------------------------------
def carregar_db() -> dict:
    if DB_PATH.exists():
        return json.loads(DB_PATH.read_text(encoding="utf-8"))
    return {}


def salvar_db(db: dict):
    DB_PATH.write_text(json.dumps(db, ensure_ascii=False), encoding="utf-8")


# ----------------------------------------------------------------------------
# Utilidades de visão computacional
# ----------------------------------------------------------------------------
def decodificar(arquivo) -> np.ndarray:
    dados = np.frombuffer(arquivo.getvalue(), np.uint8)
    return cv2.imdecode(dados, cv2.IMREAD_COLOR)


def detectar_rostos(img: np.ndarray) -> np.ndarray:
    detector, _ = garantir_modelos()
    h, w = img.shape[:2]
    detector.setInputSize((w, h))
    _, rostos = detector.detect(img)
    return rostos if rostos is not None else np.empty((0, 15))


def extrair_embedding(img: np.ndarray, rosto: np.ndarray) -> np.ndarray:
    _, recognizer = garantir_modelos()
    return recognizer.feature(recognizer.alignCrop(img, rosto)).flatten()


def similaridade(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def identificar(embedding: np.ndarray, db: dict, limiar: float):
    melhor_nome, melhor_score = None, -1.0
    for nome, embeddings in db.items():
        for emb in embeddings:
            s = similaridade(embedding, np.array(emb, dtype=np.float32))
            if s > melhor_score:
                melhor_nome, melhor_score = nome, s
    if melhor_score >= limiar:
        return melhor_nome, melhor_score
    return None, melhor_score


def analisar_frame(img: np.ndarray, db: dict, limiar: float):
    """Detecta e identifica todos os rostos em um frame. Devolve lista de
    ((x, y, w, h), nome | None, score)."""
    rostos = detectar_rostos(img)
    _, recognizer = garantir_modelos()
    saida = []
    for rosto in rostos:
        emb = recognizer.feature(recognizer.alignCrop(img, rosto)).flatten()
        nome, score = identificar(emb, db, limiar)
        saida.append((rosto[:4].astype(int), nome, score))
    return saida


# ----------------------------------------------------------------------------
# Desenho (PIL, para suportar acentos nos rótulos)
# ----------------------------------------------------------------------------
def _carregar_fonte(tamanho=20):
    for nome in ("arial.ttf", "DejaVuSans.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(nome, tamanho)
        except OSError:
            continue
    return ImageFont.load_default()


FONTE = _carregar_fonte()
VERDE, VERMELHO = (0, 170, 0), (210, 0, 0)


def desenhar_resultados(img_bgr: np.ndarray, resultados) -> np.ndarray:
    """resultados: lista de ((x, y, w, h), nome | None, score)."""
    if not resultados:
        return img_bgr
    pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for (x, y, w, h), nome, _score in resultados:
        cor = VERDE if nome else VERMELHO
        texto = f"{nome} - AUTORIZADO" if nome else "NÃO RECONHECIDA"
        d.rectangle([x, y, x + w, y + h], outline=cor, width=3)
        l, t, r, b = d.textbbox((0, 0), texto, font=FONTE)
        tw, th = r - l, b - t
        topo = max(y - th - 12, 0)
        d.rectangle([x, topo, x + tw + 12, topo + th + 10], fill=cor)
        d.text((x + 6, topo + 3), texto, font=FONTE, fill=(255, 255, 255))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def mostrar_status(placeholder, resultados):
    with placeholder.container():
        if not resultados:
            st.info("🔎 Nenhum rosto na imagem atual...")
            return
        for i, (_box, nome, score) in enumerate(resultados, start=1):
            prefixo = f"Rosto #{i}: " if len(resultados) > 1 else ""
            if nome:
                st.success(f"{prefixo}**{nome}** — ✅ AUTORIZADO (similaridade {score:.2f})")
            else:
                st.error(f"{prefixo}⛔ PESSOA NÃO RECONHECIDA (melhor similaridade {max(score, 0):.2f})")


# ----------------------------------------------------------------------------
# Interface
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Reconhecimento Facial - Cognex", page_icon="🧑", layout="centered")
st.title("🧑 Reconhecimento Facial — Câmera Cognex")

with st.spinner("Carregando modelos (a primeira vez baixa os arquivos)..."):
    garantir_modelos()

db = carregar_db()

with st.sidebar:
    st.header("Configurações")
    limiar = st.slider(
        "Limiar de similaridade", 0.20, 0.70, COSINE_THRESHOLD_PADRAO, 0.01,
        help="Quanto maior, mais rígido (menos falsos positivos, mais falsos negativos).",
    )
    st.metric("Pessoas cadastradas", len(db))
    st.caption(f"Câmera: {CAMERA_IP}")

aba_vivo, aba_cadastrar, aba_gerenciar = st.tabs(["🎥 Ao vivo", "➕ Cadastrar", "🗂️ Cadastros"])

# ------------------------------- CADASTRAR ----------------------------------
with aba_cadastrar:
    st.subheader("Cadastrar novo rosto")
    nome_novo = st.text_input("Nome da pessoa", key="nome_novo").strip()
    modo = st.radio("Fonte da imagem", ["Câmera Cognex", "Enviar arquivo"], horizontal=True)

    arquivo = None
    img_cognex = None
    if modo == "Câmera Cognex":
        if st.button("📸 Capturar da câmera Cognex"):
            with st.spinner("Pegando imagem da câmera..."):
                img_cognex = pegar_frame_cognex()
            if img_cognex is None:
                st.error(
                    "Não consegui pegar imagem da câmera. Confira se ela está "
                    "Online, com Trigger Continuous, e se o In-Sight Explorer "
                    "está desconectado dela."
                )
            else:
                st.session_state["img_cadastro"] = img_cognex
        if "img_cadastro" in st.session_state:
            img_cognex = st.session_state["img_cadastro"]
    else:
        arquivo = st.file_uploader("Selecione uma imagem", type=["jpg", "jpeg", "png"])
        if arquivo is not None:
            st.session_state.pop("img_cadastro", None)

    img = None
    if arquivo is not None:
        img = decodificar(arquivo)
    elif img_cognex is not None:
        img = img_cognex

    if img is not None:
        rostos = detectar_rostos(img)

        if len(rostos) == 0:
            st.warning("Nenhum rosto detectado. Tente com melhor iluminação e de frente.")
            st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        elif len(rostos) > 1:
            st.warning(f"{len(rostos)} rostos detectados. Use uma foto com apenas uma pessoa.")
            st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        else:
            rosto = rostos[0]
            preview = desenhar_resultados(img, [(rosto[:4].astype(int), "Rosto detectado", 1.0)])
            st.image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB))

            if st.button("Salvar cadastro", type="primary", disabled=not nome_novo):
                emb = extrair_embedding(img, rosto)
                db = carregar_db()

                existente, score = identificar(emb, db, limiar)
                if existente and existente.lower() != nome_novo.lower():
                    st.warning(f"Atenção: esse rosto já parece estar cadastrado como "
                               f"**{existente}** (similaridade {score:.2f}). Cadastro salvo mesmo assim.")

                db.setdefault(nome_novo, []).append(emb.tolist())
                salvar_db(db)

                nome_arquivo = "".join(c if c.isalnum() else "_" for c in nome_novo)
                cv2.imwrite(str(IMAGES_DIR / f"{nome_arquivo}_{int(time.time())}.jpg"), img)

                st.session_state.pop("img_cadastro", None)
                st.success(f"✅ {nome_novo} cadastrado(a)! ({len(db[nome_novo])} foto(s) no total)")
                st.caption("Dica: cadastre 2–3 fotos por pessoa (ângulos/iluminações diferentes) "
                           "para melhorar a precisão.")
            elif not nome_novo:
                st.info("Digite o nome da pessoa para habilitar o salvamento.")

# ------------------------------- GERENCIAR ----------------------------------
with aba_gerenciar:
    st.subheader("Pessoas cadastradas")
    db_atual = carregar_db()
    if not db_atual:
        st.info("Nenhum cadastro ainda.")
    for nome in sorted(db_atual):
        col1, col2 = st.columns([4, 1])
        col1.write(f"**{nome}** — {len(db_atual[nome])} foto(s)")
        if col2.button("Remover", key=f"del_{nome}"):
            del db_atual[nome]
            salvar_db(db_atual)
            st.rerun()

# ------------------------------- AO VIVO ------------------------------------
with aba_vivo:
    st.subheader("Reconhecimento ao vivo (câmera Cognex)")
    db_vivo = carregar_db()
    if not db_vivo:
        st.info("Nenhum rosto cadastrado ainda. Use a aba **Cadastrar** primeiro.")

    if "ligado" not in st.session_state:
        st.session_state["ligado"] = False

    col_start, col_stop = st.columns(2)
    if col_start.button("▶️ Iniciar", type="primary", disabled=st.session_state["ligado"]):
        st.session_state["ligado"] = True
        st.rerun()
    if col_stop.button("⏹️ Parar", disabled=not st.session_state["ligado"]):
        st.session_state["ligado"] = False
        st.rerun()

    # Usamos um "fragment" para que só esta parte da tela seja atualizada a
    # cada intervalo, em vez da página inteira (st.rerun() recarregava tudo e
    # fazia a página voltar pro topo, travando o scroll).
    # Área de altura fixa: assim, quando a imagem muda de tamanho a cada
    # atualização, só o conteúdo de DENTRO dela rola/reflui - a página em
    # volta não se mexe, então o scroll geral não "sobe sozinho" mais.
    area_vivo = st.container(height=560)

    @st.fragment(run_every=INTERVALO_ENTRE_FRAMES if st.session_state["ligado"] else None)
    def _area_ao_vivo():
        with area_vivo:
            frame_placeholder = st.empty()
            status_placeholder = st.empty()

            if not st.session_state["ligado"]:
                frame_placeholder.info("Clique em **▶️ Iniciar** para começar a ver a câmera Cognex ao vivo.")
                return

            frame = pegar_frame_cognex()

            if frame is None:
                status_placeholder.error(
                    "Não consegui pegar imagem da câmera Cognex agora. Confira: "
                    "ela está Online com Trigger Continuous? O In-Sight Explorer "
                    "está desconectado dela?"
                )
            else:
                # Padroniza o tamanho do frame antes de exibir: se o tamanho
                # mudasse a cada imagem, o layout da página reflui e o
                # navegador rola sozinho.
                frame = cv2.resize(frame, (640, 480))
                resultados = analisar_frame(frame, db_vivo, limiar)
                frame_anotado = desenhar_resultados(frame, resultados)
                frame_placeholder.image(
                    cv2.cvtColor(frame_anotado, cv2.COLOR_BGR2RGB),
                    width=640,
                )
                mostrar_status(status_placeholder, resultados)

    _area_ao_vivo()
