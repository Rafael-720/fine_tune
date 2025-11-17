"""
config.py - Arquivo de Configuração Central
Carrega configurações do arquivo .env
"""

import os
from dotenv import load_dotenv

# Carregar variáveis de ambiente do arquivo .env
load_dotenv()

# ========================================
# CONFIGURAÇÕES DA API
# ========================================

# OPENAI
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# OLLAMA CLOUD
OLLAMA_CLOUD_API_KEY = os.getenv("OLLAMA_CLOUD_API_KEY", "")
OLLAMA_CLOUD_MODEL = os.getenv("OLLAMA_CLOUD_MODEL", "gpt-oss:120b-cloud")

# OLLAMA LOCAL
OLLAMA_LOCAL_URL = os.getenv("OLLAMA_LOCAL_URL", "http://localhost:11434")
OLLAMA_LOCAL_MODEL = os.getenv("OLLAMA_LOCAL_MODEL", "llama3.1")

# ========================================
# CONFIGURAÇÕES DO DOMÍNIO
# ========================================

# Domínio específico do seu modelo
DOMAIN = os.getenv("DOMAIN", "atendimento ao cliente")

# Descrição detalhada do domínio
DOMAIN_DESCRIPTION = os.getenv("DOMAIN_DESCRIPTION", "").replace("\\n", "\n")

# ========================================
# CONFIGURAÇÕES DE GERAÇÃO DE DADOS
# ========================================

# Quantos exemplos gerar
NUM_EXAMPLES = int(os.getenv("NUM_EXAMPLES", "100"))

# Modelo da OpenAI para gerar dados
TEACHER_MODEL = os.getenv("TEACHER_MODEL", "gpt-4o-mini")

# ---- CRIATIVIDADE DA IA ----
# Temperatura para geração
GENERATION_TEMPERATURE = float(os.getenv("GENERATION_TEMPERATURE", "0.8"))

# ========================================
# MODO ESPECIALISTA RESTRITO
# ========================================

# Restringir modelo ao domínio específico
RESTRICT_TO_DOMAIN = os.getenv("RESTRICT_TO_DOMAIN", "false").lower() == "true"

# Proporção de exemplos negativos (quando RESTRICT_TO_DOMAIN=true)
NEGATIVE_EXAMPLES_RATIO = float(os.getenv("NEGATIVE_EXAMPLES_RATIO", "0.3"))

# ========================================
# CONFIGURAÇÕES DO MODELO PEQUENO
# ========================================

# Modelo pequeno para treinar
STUDENT_MODEL = os.getenv("STUDENT_MODEL", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")

# ========================================
# CONFIGURAÇÕES DE TREINAMENTO
# ========================================

# Número de épocas
EPOCHS = int(os.getenv("EPOCHS", "3"))

# Batch size
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "4"))

# Gradient accumulation
GRADIENT_ACCUMULATION_STEPS = int(os.getenv("GRADIENT_ACCUMULATION_STEPS", "4"))

# Learning rate
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "2e-5"))

# Tamanho máximo de texto (tokens)
MAX_LENGTH = int(os.getenv("MAX_LENGTH", "512"))

# ========================================
# CONFIGURAÇÕES DE ARQUIVOS
# ========================================

# Pasta para salvar dados
DATA_DIR = "./data"

# Arquivo do dataset gerado
DATASET_FILE = os.path.join(DATA_DIR, "training_dataset.json")

# Pasta para salvar o modelo treinado
OUTPUT_MODEL_DIR = "./modelo_treinado"

# Pasta para logs e checkpoints
CHECKPOINT_DIR = "./checkpoints"

# ========================================
# CONFIGURAÇÕES AVANÇADAS
# ========================================

# Usar mixed precision (float16)
USE_FP16 = os.getenv("USE_FP16", "true").lower() == "true"

# Salvar checkpoint a cada N passos
SAVE_STEPS = int(os.getenv("SAVE_STEPS", "500"))

# Máximo de checkpoints a manter
SAVE_TOTAL_LIMIT = int(os.getenv("SAVE_TOTAL_LIMIT", "2"))

# Passos de warmup
WARMUP_STEPS = int(os.getenv("WARMUP_STEPS", "100"))

# Logging a cada N passos
LOGGING_STEPS = int(os.getenv("LOGGING_STEPS", "10"))

# ========================================
# FUNÇÕES AUXILIARES
# ========================================

def create_directories():
    """Cria os diretórios necessários"""
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(OUTPUT_MODEL_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    print("✅ Diretórios criados!")

def validate_config():
    """Valida as configurações"""
    errors = []
    
    if not OPENAI_API_KEY:
        errors.append("⚠️  OPENAI_API_KEY não configurada no .env (necessária apenas se usar OpenAI)")
    
    if not DOMAIN:
        errors.append("❌ DOMAIN não configurado no .env")
    
    if errors:
        print("\n".join(errors))
        # Não retornar False se apenas OpenAI estiver faltando
        if len(errors) == 1 and "OPENAI_API_KEY" in errors[0]:
            print("✅ Outras configurações válidas! (OpenAI opcional)")
            return True
        return False
    
    print("✅ Configurações válidas!")
    return True

def show_config():
    """Mostra as configurações atuais"""
    print("=" * 60)
    print("⚙️  CONFIGURAÇÕES ATUAIS")
    print("=" * 60)
    print(f"Domínio: {DOMAIN}")
    print(f"Exemplos: {NUM_EXAMPLES}")
    print(f"Modelo Professor: {TEACHER_MODEL}")
    print(f"Modelo Estudante: {STUDENT_MODEL}")
    print(f"Épocas: {EPOCHS}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print(f"Dataset: {DATASET_FILE}")
    print(f"Modelo Final: {OUTPUT_MODEL_DIR}")
    print("=" * 60)

if __name__ == "__main__":
    print(__doc__)
    create_directories()
    show_config()
    validate_config()
