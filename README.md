# 🧑 Reconhecimento Facial ao Vivo com Câmera Cognex In-Sight

Variação do sistema de reconhecimento facial que, em vez da webcam do computador, usa uma **câmera industrial Cognex In-Sight** como fonte de imagem. O programa baixa continuamente a imagem atual da câmera via **FTP**, detecta os rostos e informa em tempo real se cada pessoa foi identificada: **nome + AUTORIZADO** para rostos cadastrados e **NÃO RECONHECIDA** para os demais.

Construído com **Streamlit**, **OpenCV** (detector YuNet + reconhecedor SFace) e **Pillow**. Não depende de `dlib` nem de `face_recognition`.

---

## ✨ Funcionalidades

| Aba | O que faz |
|---|---|
| 🎥 **Ao vivo** | Busca a imagem da câmera Cognex a cada ~0,3 s e mostra o quadro com caixa, nome e status. Controle pelos botões **▶ Iniciar** e **⏹ Parar**. Suporta vários rostos no mesmo quadro. |
| ➕ **Cadastrar** | Cadastro de novos rostos com **nome** + **foto**, capturada direto da câmera Cognex ou enviada como arquivo. Valida que há exatamente um rosto e avisa se ele já está cadastrado com outro nome. |
| 🗂️ **Cadastros** | Lista as pessoas cadastradas (com a quantidade de fotos) e permite removê-las. |

A barra lateral traz o **limiar de similaridade** e mostra o IP da câmera em uso.

---

## 🔄 Diferenças em relação à versão com webcam

| | Versão webcam | Versão Cognex |
|---|---|---|
| Fonte de vídeo | Webcam do navegador (WebRTC) | Imagem da câmera Cognex baixada por FTP |
| Dependências extras | `streamlit-webrtc`, `av` | Nenhuma (usa `ftplib`, da biblioteca padrão) |
| Atualização da tela | Fluxo de vídeo contínuo | Quadros atualizados a cada `INTERVALO_ENTRE_FRAMES` (`st.fragment`) |
| Captura no cadastro | Câmera do navegador | Botão **📸 Capturar da câmera Cognex** |
| Configuração | Nenhuma | IP, usuário e senha da câmera no topo do `app.py` |

---

## 📁 Estrutura do projeto

```
reconhecimento_facial_cognex/
├── app.py              # aplicação completa
├── README.md
├── models/             # criada automaticamente: modelos ONNX baixados na 1ª execução
└── data/               # criada automaticamente
    ├── rostos.json     # nomes + vetores de características (embeddings) dos rostos
    └── imagens/        # fotos usadas nos cadastros
```

---

## ✅ Antes de rodar: preparar a câmera

1. **IP da câmera.** Use o mesmo IP que você usa no In-Sight Explorer. O computador e a câmera precisam estar na mesma rede (mesma faixa de IP).
2. **Job carregado e Online.** No In-Sight Explorer, deixe a câmera com um job carregado e em modo **Online**.
3. **Trigger em Continuous.** Configure o Trigger como **Continuous** para que a câmera atualize a imagem sozinha. Caso contrário, o FTP devolve sempre a última imagem adquirida e o vídeo parecerá congelado.
4. **Feche o In-Sight Explorer** (ou desconecte-o da câmera) antes de rodar o app. Segundo a documentação do próprio código, a câmera só aceita uma conexão de rede por vez.
5. **Configure o `app.py`.** No topo do arquivo, ajuste:

```python
CAMERA_IP = "192.168.1.4"        # IP real da sua câmera
CAMERA_USER = "admin"            # usuário padrão do In-Sight
CAMERA_PASSWORD = ""             # senha (de fábrica costuma ser vazia)
NOME_ARQUIVO_IMAGEM = "image.bmp"  # arquivo de imagem exposto via FTP
TIMEOUT_FTP = 5                  # segundos
INTERVALO_ENTRE_FRAMES = 0.3     # segundos entre atualizações
```

---

## 🚀 Instalação

**Requisitos:** Python **3.10 ou superior**, rede com acesso à câmera e **Streamlit 1.37+** (necessário para `st.fragment` com atualização automática).

```bash
# 1. (opcional, recomendado) criar ambiente virtual
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# 2. instalar as dependências
pip install "streamlit>=1.37" opencv-python numpy pillow
```

## ▶️ Como executar

```bash
streamlit run app.py
```

O navegador abrirá em `http://localhost:8501`. Na **primeira execução**, os dois modelos (~40 MB) são baixados automaticamente para `models/`, então é preciso ter internet nesse momento. Isso pode ser um problema se o computador estiver numa rede isolada, junto da câmera. Nesse caso, veja a seção de solução de problemas.

---

## 🧭 Como usar

1. Abra a aba **➕ Cadastrar**, escolha **Câmera Cognex**, posicione a pessoa em frente à câmera e clique em **📸 Capturar da câmera Cognex**. Confira a detecção, digite o nome e clique em **Salvar cadastro**.
   - Cadastre **2 a 3 fotos por pessoa**, com ângulos e iluminações diferentes.
   - **Prefira cadastrar pela própria câmera Cognex**, e não por fotos de outra câmera: o reconhecimento funciona melhor quando o cadastro e o uso têm as mesmas condições de imagem (resolução, iluminação, e cor ou tons de cinza).
2. Abra a aba **🎥 Ao vivo** e clique em **▶ Iniciar**.
3. O sistema mostra o quadro da câmera com:
   - ✅ **Nome - AUTORIZADO** (caixa verde) para rostos cadastrados;
   - ⛔ **NÃO RECONHECIDA** (caixa vermelha) para rostos desconhecidos;
   - o mesmo status em texto, com a similaridade, logo abaixo da imagem.
4. Clique em **⏹ Parar** para encerrar. Use **🗂️ Cadastros** para remover pessoas.

---

## ⚙️ Como funciona

```
Câmera Cognex ──FTP (RETR image.bmp)──► imagem atual
                                            │
                                            ▼
                               Redimensiona para 640×480
                                            │
                                            ▼
                              YuNet detecta os rostos
                                            │
                                            ▼
                SFace alinha o rosto e gera um vetor de 128 números
                                            │
                                            ▼
          Similaridade por cosseno com todos os vetores cadastrados
                                            │
                  ┌─────────────────────────┴───────────────────────┐
          melhor ≥ limiar                                   melhor < limiar
                  │                                                  │
        Nome + AUTORIZADO                                   NÃO RECONHECIDA
```

- A cada atualização, o programa abre uma conexão FTP com a câmera, baixa `image.bmp` e fecha a conexão. Por isso a taxa de quadros é limitada pela rede e pela câmera, tipicamente de poucos quadros por segundo.
- A tela é atualizada com `st.fragment(run_every=...)`, de modo que apenas a área do vídeo é redesenhada, sem recarregar a página inteira.
- A área do vídeo tem altura fixa (560 px) e os quadros são padronizados em 640×480, evitando que o layout "pule" e o scroll da página suba sozinho.
- Os cadastros guardam apenas os **vetores de características** (`data/rostos.json`) e uma cópia da foto em `data/imagens/`.

## 🔧 Ajustes

| O que ajustar | Onde | Efeito |
|---|---|---|
| Limiar de similaridade | Barra lateral (padrão `0.363`) | Mais alto = mais rígido (menos falsos positivos, mais falsos negativos). Mais baixo = mais permissivo. |
| Intervalo entre quadros | `INTERVALO_ENTRE_FRAMES` | Valores menores deixam o vídeo mais fluido, mas sobrecarregam a câmera e a CPU. |
| Timeout do FTP | `TIMEOUT_FTP` | Tempo máximo de espera pela câmera antes de exibir erro. |
| Sensibilidade do detector | `score_threshold` em `criar_modelos()` | Valores mais altos reduzem falsas detecções de rosto. |

---

## 🛠️ Solução de problemas

**"Não consegui pegar imagem da câmera Cognex"**
Verifique, nesta ordem:
1. O In-Sight Explorer está fechado ou desconectado da câmera?
2. A câmera está **Online**, com job carregado e **Trigger: Continuous**?
3. O IP em `CAMERA_IP` está correto e responde? Teste com `ping 192.168.1.4`.
4. Usuário e senha estão corretos? Se você definiu uma senha na câmera, preencha `CAMERA_PASSWORD`.
5. O firewall do computador ou da rede está liberando a porta FTP (21)?

**Testar o FTP isolado do app**
Rode este trecho em Python. Se ele salvar a imagem, a comunicação com a câmera está funcionando:
```python
from ftplib import FTP
ftp = FTP()
ftp.connect("192.168.1.4", 21, timeout=5)   # ajuste o IP
ftp.login("admin", "")                      # ajuste usuário e senha
ftp.retrbinary("RETR image.bmp", open("teste.bmp", "wb").write)
ftp.quit()
```
Se der erro no arquivo, confira o nome em `NOME_ARQUIVO_IMAGEM`. Para listar o que a câmera expõe, use `ftp.nlst()` antes do `quit()`.

**A imagem parece congelada**
O Trigger provavelmente não está em **Continuous**. Nesse modo a câmera mantém a última imagem adquirida.

**O vídeo está lento ou "engasgando"**
Aumente `INTERVALO_ENTRE_FRAMES`. Cada quadro exige uma nova conexão FTP e uma análise de rosto, então há um limite natural de fluidez.

**Erro ao baixar os modelos (rede isolada)**
Baixe os arquivos em outro computador e coloque-os na pasta `models/` com exatamente estes nomes:
- `face_detection_yunet_2023mar.onnx`
- `face_recognition_sface_2021dec.onnx`

Ambos estão no repositório [opencv_zoo](https://github.com/opencv/opencv_zoo) (pastas `models/face_detection_yunet` e `models/face_recognition_sface`).

**`TypeError` em `np.ndarray | None` ao iniciar**
Você está usando uma versão do Python anterior à 3.10. Atualize o Python.

**Pessoa cadastrada aparece como "não reconhecida"**
Baixe um pouco o limiar e cadastre mais fotos dela, capturadas pela própria Cognex, em iluminações diferentes. Se a câmera for monocromática, a imagem é convertida para 3 canais e o desempenho pode ser um pouco menor que com câmeras coloridas.

**Pessoa errada aparece como autorizada**
Suba o limiar e verifique se não há cadastros duplicados na aba **Cadastros**.

---

## ⚠️ Limitações e boas práticas

- **Sem detecção de prova de vida (liveness):** uma foto de outra pessoa mostrada à câmera pode ser aceita. O projeto serve para estudo e demonstração, **não para controle de acesso real**.
- **Credenciais da câmera no código:** `CAMERA_USER` e `CAMERA_PASSWORD` ficam em texto puro no `app.py`. Não publique o arquivo com a senha preenchida e considere trocar a senha padrão da câmera.
- **FTP não é criptografado:** usuário, senha e imagens trafegam sem proteção. Use a câmera em uma rede interna e confiável.
- **Dados biométricos são dados pessoais sensíveis.** Colete o consentimento de quem for cadastrado, armazene `data/` com cuidado (em conformidade com a LGPD, se aplicável) e não versione essa pasta. Sugestão de `.gitignore`:
  ```
  data/
  models/
  .venv/
  __pycache__/
  ```
- Os cadastros ficam em um arquivo JSON local, suficiente para algumas dezenas de pessoas.
- O app foi pensado para uma câmera e um usuário por vez. A câmera aceita só uma conexão, então não rode duas instâncias do app nem abra o In-Sight Explorer ao mesmo tempo.

## 💡 Ideias de evolução

- Registro de acessos (data, hora e nome) em CSV ou banco de dados.
- Uso do I/O da própria Cognex (saída digital) para acionar um relé quando alguém for autorizado.
- Detecção de prova de vida.
- Reaproveitar a conexão FTP entre quadros para ganhar velocidade.
- Autenticação para proteger as abas de cadastro e remoção.

## 📚 Tecnologias

- [Streamlit](https://streamlit.io/)
- [OpenCV](https://opencv.org/): `FaceDetectorYN` (YuNet) e `FaceRecognizerSF` (SFace)
- [Pillow](https://python-pillow.org/) e [NumPy](https://numpy.org/)
- Câmera [Cognex In-Sight](https://www.cognex.com/) acessada por FTP (`ftplib`)
