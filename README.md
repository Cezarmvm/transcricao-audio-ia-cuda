# Transcrição e Diarização de Áudio com IA 🚀

Este projeto utiliza um pipeline avançado de Inteligência Artificial para transcrever arquivos de áudio, separando automaticamente a fala de diferentes locutores e limpando ruídos de fundo.

## ✨ Funcionalidades

-   **Separação de Vocais:** Usa o **Demucs** (`htdemucs_ft`) para isolar a voz humana de músicas e ruídos de fundo.
-   **Transcrição de Alta Precisão:** Utiliza o modelo **Whisper `large-v3`** da OpenAI para converter a fala em texto.
-   **Diarização de Locutores:** Emprega o **Pyannote.audio 3.1** para identificar quem está falando e quando (`SPEAKER_00`, `SPEAKER_01`, etc.).
-   **Aceleração por GPU:** Otimizado para rodar em GPUs NVIDIA com CUDA, acelerando drasticamente o processamento.
-   **Processamento em Lote:** Processa múltiplos arquivos de uma pasta de uma só vez.
-   **Checkpointing:** Salva os resultados da diarização para evitar reprocessamento em execuções futuras.
-   **Gerenciamento de Memória:** Otimizado para carregar os modelos de forma sequencial, evitando erros de falta de memória (`OutOfMemoryError`) em GPUs com menos VRAM.

---

## 📂 Estrutura de Pastas

Para usar o projeto, organize suas pastas da seguinte forma:

```
seu-projeto/
├── AudiosBrutos/         <-- Coloque seus arquivos .mp3, .wav, etc. aqui
│   └── seu_audio.mp3
│
├── main.py
├── requirements.txt
└── .gitignore
```

As seguintes pastas serão criadas automaticamente durante a execução:

-   `demucs_output/`: Contém os áudios com as vozes separadas.
-   `checkpoints/`: Salva os arquivos de diarização (`.rttm`) para reuso.
-   `Transcricoes/`: Contém os arquivos de texto (`.txt`) com as transcrições finais.

---

## 🛠️ Como Configurar e Executar

Siga estes passos para preparar e rodar o projeto.

### 1. Pré-requisitos

-   Python 3.10 ou superior.
-   [FFmpeg](https://ffmpeg.org/download.html) instalado e adicionado ao PATH do seu sistema.
-   Uma GPU NVIDIA com CUDA para performance ideal (o projeto também roda em CPU, mas é muito mais lento).

### 2. Passos de Instalação

**a. Clone este repositório:**
```bash
git clone <URL_DO_SEU_REPOSITORIO_AQUI>
cd <NOME_DO_SEU_PROJETO>
```

**b. (Recomendado) Crie um Ambiente Virtual:**
```bash
python -m venv venv
```
E ative-o:
-   No Windows: `.\venv\Scripts\activate`
-   No macOS/Linux: `source venv/bin/activate`

**c. Instale as dependências:**
Instale o PyTorch primeiro, seguindo as instruções no topo do arquivo `requirements.txt`. Depois, instale o restante:
```bash
pip install -r requirements.txt
```

**d. Configure seu Token:**
Abra o arquivo `main.py` e insira seu token de acesso do Hugging Face na variável `HUGGINGFACE_TOKEN`.
```python
HUGGINGFACE_TOKEN = "hf_SEU_TOKEN_AQUI"
```
Você precisa aceitar os termos de uso dos modelos da `pyannote` no site do Hugging Face para que seu token funcione:
-   [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
-   [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)

### 3. Como Usar

1.  Coloque todos os arquivos de áudio que deseja processar na pasta `AudiosBrutos`.
2.  Execute o script principal pelo terminal:
    ```bash
    python main.py
    ```
3.  Aguarde o processamento. O script mostrará o progresso no console.
4.  Ao final, verifique os arquivos de transcrição `.txt` na pasta `Transcricoes`.

---

## ⚠️ Solução de Problemas

-   **`CUDA out of memory`**: Este erro indica que sua GPU ficou sem memória. A versão atual do script já é otimizada para isso, mas se o erro persistir, feche outros programas que usam a GPU (jogos, softwares de edição, etc.) e tente novamente. Áudios extremamente longos (mais de 1 hora) podem exigir GPUs com mais de 12GB de VRAM.