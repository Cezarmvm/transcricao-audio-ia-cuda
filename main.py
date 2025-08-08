import os
import time
import torch
import whisper
import soundfile as sf
import warnings
import subprocess
import logging
from pathlib import Path
from typing import Dict, Any, List
import importlib.util
import sys
import gc
from pyannote.audio import Pipeline
from pyannote.core import Segment
from pyannote.database.util import load_rttm


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [%(levelname)s] - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)


PASTA_AUDIOS_BRUTOS = Path("AudiosBrutos")
PASTA_SAIDA_DEMUCS = Path("demucs_output")
PASTA_SAIDA_TRANSCRICOES = Path("Transcricoes")
PASTA_CHECKPOINTS = Path("checkpoints")

HUGGINGFACE_TOKEN = "SEU_TOKEN_HUGGINGFACE"  # Substitua pelo seu token da Hugging Face


WHISPER_MODEL = "large-v3"
DEMUCS_MODEL = "htdemucs_ft"
PYANNOTE_PIPELINE = "pyannote/speaker-diarization-3.1"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

warnings.filterwarnings("ignore")



def verificar_preparacao_ambiente() -> bool:
    logging.info("--- Verificação do Ambiente ---")
    if not HUGGINGFACE_TOKEN or "hf_" not in HUGGINGFACE_TOKEN:
        logging.error("Token da Hugging Face inválido ou ausente.")
        return False
    logging.info("✓ Token da Hugging Face verificado.")
    if DEVICE == "cuda":
        logging.info(f"✓ GPU detectada: {torch.cuda.get_device_name(0)}")
    else:
        logging.warning("GPU não detectada. O processamento será lento na CPU.")
    PASTA_AUDIOS_BRUTOS.mkdir(parents=True, exist_ok=True)
    logging.info(f"✓ Pasta de áudios brutos '{PASTA_AUDIOS_BRUTOS}' verificada.")
    try:
        subprocess.run(['ffmpeg', '-version'], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        logging.info("✓ FFmpeg detectado no PATH.")
    except (subprocess.CalledProcessError, FileNotFoundError):
        logging.error("FFmpeg não foi encontrado. Instale-o e adicione-o ao PATH do sistema.")
        return False
    if importlib.util.find_spec("demucs") is None:
        logging.error("A biblioteca 'demucs' não foi encontrada. Instale com: pip install -U demucs")
        return False
    logging.info("✓ Biblioteca Demucs detectada.")
    logging.info("✓ Ambiente pronto para iniciar o processamento!")
    return True

def separar_vozes(caminho_audio: Path) -> Path | None:
    """Usa o Demucs para separar a faixa de voz de um áudio."""
    nome_base = caminho_audio.stem
    caminho_voz_separada = PASTA_SAIDA_DEMUCS / DEMUCS_MODEL / nome_base / "vocals.wav"
    if caminho_voz_separada.exists():
        logging.info(f"Voz limpa já existe para '{caminho_audio.name}'. Pulando separação.")
        return caminho_voz_separada
    logging.info(f"Iniciando a separação de vozes para '{caminho_audio.name}' com Demucs ({DEMUCS_MODEL})...")
    

    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    
    try:
        command = [
            sys.executable, '-m', 'demucs.separate',
            '-n', DEMUCS_MODEL, '--two-stems=vocals',
            f'--out={str(PASTA_SAIDA_DEMUCS)}', str(caminho_audio)
        ]

        subprocess.run(command, check=True, capture_output=True, text=True, env=env)
        logging.info(f"Vozes separadas e salvas em: {caminho_voz_separada}")
        return caminho_voz_separada
    except subprocess.CalledProcessError as e:
        logging.error(f"Ocorreu um erro ao executar o Demucs.")
        logging.error(f"Saída do comando: {e.stderr.strip()}")
        if "OutOfMemoryError" in e.stderr:
             logging.error("DICA: O erro é de falta de memória na GPU. Tente fechar outros programas que usam a GPU (jogos, outros scripts de IA) e tente novamente.")
        return None
    except FileNotFoundError:
        logging.error(f"O executável do Python '{sys.executable}' não foi encontrado.")
        return None


def transcrever_e_diarizar(
    caminho_audio_original: Path, caminho_audio_limpo: Path,
    modelo_whisper: whisper.Whisper, pipeline_diarizacao: Pipeline
) -> Dict[str, Any]:
    start_time = time.time()
    try:
        rttm_path = PASTA_CHECKPOINTS / f"{caminho_audio_original.stem}.rttm"
        PASTA_CHECKPOINTS.mkdir(exist_ok=True)
        if rttm_path.exists():
            logging.info("Carregando diarização do checkpoint RTTM...")
            diarizacao = list(load_rttm(rttm_path).values())[0]
        else:
            logging.info("Executando diarização com Pyannote (pode demorar)...")
            diarizacao = pipeline_diarizacao(str(caminho_audio_original))
            with open(rttm_path, "w") as rttm_file:
                diarizacao.write_rttm(rttm_file)
            logging.info(f"Diarização salva em '{rttm_path}'.")
        logging.info(f"Transcrevendo áudio limpo com o modelo {WHISPER_MODEL}...")
        resultado_whisper = modelo_whisper.transcribe(
            str(caminho_audio_limpo), language='pt', word_timestamps=True, verbose=False
        )
        logging.info("Transcrição concluída.")
        transcricao_final = []
        if not resultado_whisper['segments']:
            logging.warning("Whisper não retornou nenhum segmento de texto.")
            return {'status': 'FALHA', 'error': 'Transcrição vazia.'}
        for segmento in resultado_whisper["segments"]:
            inicio, fim, texto_segmento = segmento['start'], segmento['end'], segmento['text'].strip()
            if not texto_segmento: continue
            segmento_pyannote = Segment(inicio, fim)
            locutor = diarizacao.crop(segmento_pyannote).argmax() or "LOCUTOR_DESCONHECIDO"
            transcricao_final.append({'locutor': locutor, 'texto': texto_segmento})
        texto_formatado = ""
        locutor_anterior = None
        for item in transcricao_final:
            locutor_atual = item['locutor']
            if locutor_atual != locutor_anterior:
                texto_formatado += f"\n\n{locutor_atual}:\n"
                locutor_anterior = locutor_atual
            texto_formatado += f" {item['texto']}"
        PASTA_SAIDA_TRANSCRICOES.mkdir(exist_ok=True)
        caminho_saida_txt = PASTA_SAIDA_TRANSCRICOES / f"{caminho_audio_original.stem}_transcrito.txt"
        with open(caminho_saida_txt, "w", encoding="utf-8") as f: f.write(texto_formatado.strip())
        end_time = time.time()
        audio_info = sf.info(str(caminho_audio_original))
        return {
            'status': 'SUCESSO', 'duration': audio_info.duration,
            'processing_time': end_time - start_time, 'output_file': str(caminho_saida_txt)
        }
    except Exception as e:
        logging.error(f"Falha no processo de transcrição e diarização para '{caminho_audio_original.name}'. Erro: {e}", exc_info=True)
        return {'status': 'FALHA', 'error': str(e)}



def processar_todos_os_audios() -> None:
    """Orquestra todo o processo, gerenciando a memória da GPU."""
    logging.info("\n--- ETAPA 1: SEPARAÇÃO DE VOZES (DEMUCS) ---")
    arquivos_audio = [f for f in PASTA_AUDIOS_BRUTOS.iterdir() if f.is_file() and f.suffix.lower() in ('.mp3', '.wav', '.m4a', '.flac')]
    if not arquivos_audio:
        logging.warning(f"Nenhum arquivo de áudio encontrado em '{PASTA_AUDIOS_BRUTOS}'.")
        return
        
    audios_para_transcrever = []
    for caminho_audio in arquivos_audio:
        logging.info(f"\n▶ Separando vozes de: {caminho_audio.name}")
        caminho_limpo = separar_vozes(caminho_audio)
        if caminho_limpo:
            audios_para_transcrever.append((caminho_audio, caminho_limpo))
        else:
            logging.error(f"Não foi possível separar as vozes de {caminho_audio.name}. Pulando para o próximo.")
            

    logging.info("\n--- ETAPA 2: TRANSCRIÇÃO E DIARIZAÇÃO (WHISPER + PYANNOTE) ---")
    

    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    logging.info("Carregando modelos Whisper e Pyannote na GPU...")
    try:
        modelo_whisper = whisper.load_model(WHISPER_MODEL, device=DEVICE)
        pipeline_diarizacao = Pipeline.from_pretrained(PYANNOTE_PIPELINE, use_auth_token=HUGGINGFACE_TOKEN)
        pipeline_diarizacao.to(torch.device(DEVICE))
        logging.info("✓ Modelos carregados com sucesso.")
    except Exception as e:
        logging.critical(f"Falha ao carregar modelos de transcrição. Erro: {e}", exc_info=True)
        return
        

    resultados = []
    for caminho_original, caminho_limpo in audios_para_transcrever:
        logging.info(f"\n▶ Transcrevendo e diarizando: {caminho_original.name}")
        resultado = transcrever_e_diarizar(caminho_original, caminho_limpo, modelo_whisper, pipeline_diarizacao)
        resultados.append((caminho_original.name, resultado))
        if resultado['status'] == 'SUCESSO':
            logging.info(f"✅ Processamento de '{caminho_original.name}' concluído com SUCESSO.")
        else:
            logging.error(f"❌ Processamento de '{caminho_original.name}' FALHOU.")
            

    logging.info("\n" + "="*60)
    logging.info("RELATÓRIO FINAL DO PROCESSAMENTO EM LOTE")
    logging.info("="*60)
    for nome_arquivo, res in resultados:
        logging.info(f"Arquivo: {nome_arquivo}")
        if res['status'] == 'SUCESSO':
            logging.info(f"  - Status: SUCESSO")
            logging.info(f"  - Duração: {res['duration']:.2f}s | Processamento: {res['processing_time']:.2f}s")
            logging.info(f"  - Saída: {res['output_file']}")
        else:
            logging.info(f"  - Status: FALHA | Erro: {res['error']}")
        logging.info("-"*60)

if __name__ == "__main__":
    if verificar_preparacao_ambiente():
        processar_todos_os_audios()