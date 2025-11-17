# 🧙‍♂️ Fine-Tuning de LLM com Restrição de Domínio

Sistema completo para treinar modelos de linguagem (LLMs) especializados em domínios específicos, com otimização para GPUs de 6GB. Modelo responde **apenas sobre o tema treinado** e recusa perguntas fora do domínio.

---

## 📋 Visão Geral

Este projeto permite treinar modelos LLM para se especializarem em um domínio específico (exemplo: Harry Potter), enquanto **recusam responder** perguntas fora desse domínio.

### ✨ Características Principais

- ✅ **Restrição de Domínio**: Modelo responde apenas sobre o tema treinado
- ✅ **Quantização 4-bit**: Treina modelos de 14B parâmetros em GPUs de 6GB
- ✅ **Geração Automática de Dados**: Cria dataset via API (OpenAI/Ollama)
- ✅ **Otimização de Memória**: Manual tokenization, sem cache, streaming
- ✅ **Suporte BF16**: Precisão estável sem bugs de gradient scaling
- ✅ **Testes Comparativos**: Compara modelo base vs treinado automaticamente
- ✅ **Múltiplos Backends**: OpenAI, Ollama Local ou Ollama Cloud

---

## 🚀 Início Rápido

### Pré-requisitos

- Python 3.12+
- GPU NVIDIA com CUDA (recomendado: 6GB+ VRAM)
- ~50GB de espaço em disco
- API key (OpenAI ou Ollama Cloud)

### 1. Instalar Dependências

```powershell
pip install torch transformers datasets accelerate bitsandbytes sentencepiece protobuf python-dotenv openai requests
```

### 2. Configurar `.env`

```powershell
# Copie o arquivo de exemplo
copy .env.example .env

# Edite com suas configurações
notepad .env
```

**Configurações essenciais:**

```env
# API Configuration
OLLAMA_CLOUD_API_KEY=seu_api_key_aqui
TEACHER_MODEL=deepseek-r1:1.5b
RESTRICT_TO_DOMAIN=true          # ⭐ Ativa restrição de domínio

# Model Configuration  
STUDENT_MODEL=microsoft/phi-4     # Modelo de 14B com ótimos resultados
BATCH_SIZE=1
GRADIENT_ACCUMULATION_STEPS=16
EPOCHS=1
LEARNING_RATE=5e-5
MAX_LENGTH=256
USE_FP16=true                     # Usa BF16 com quantização 4-bit

# Domain
DOMAIN=Harry Potter
```

### 3. Definir Domínio de Conhecimento

Edite `config.py` para personalizar seu domínio:

```python
DOMAIN = "Harry Potter"  # Seu tema
DOMAIN_INSTRUCTIONS = """
Você é um especialista em Harry Potter.
Responda APENAS perguntas sobre o universo Harry Potter.
Para perguntas fora desse tema, recuse educadamente.
"""
```

### 4. Pipeline Completo

```powershell
# 1. Gerar dados de treinamento (100 exemplos)
python generate_data.py

# 2. Treinar modelo com quantização 4-bit (~45-60 min)
python train_model.py

# 3. Testar e comparar (base vs treinado)
python test_model.py

# Ou teste rápido apenas do treinado
python test_trained_only.py
```

---

## 💾 Estrutura do Projeto

```
estudos/
├── config.py                   # ⚙️ Configurações centralizadas
├── generate_data.py            # 🤖 Gera dataset de treinamento
├── train_model.py              # 🎓 Treina modelo com 4-bit
├── test_model.py               # 🧪 Testa e compara modelos
├── test_trained_only.py        # ⚡ Teste rápido do treinado
├── limpar_cache.py             # 🧹 Limpa cache de datasets
├── deploy_model.py             # 🚀 Deploy do modelo
├── training_dataset.json       # 💾 Dataset gerado
├── modelo_treinado/            # 📦 Modelo fine-tuned (~28GB)
├── checkpoints/                # 💿 Checkpoints de treinamento
├── models_cache/               # 📚 Cache de modelos HuggingFace
├── .env                        # 🔑 Suas configurações (NÃO commitar!)
├── .env.example                # 📋 Template de configuração
├── GUIA_QUANTIZACAO.md         # 📖 Guia detalhado de quantização 4-bit
└── README.md                   # 📄 Este arquivo
```

---

## 🎯 Modelos Suportados

| Modelo | Parâmetros | VRAM (4-bit) | Velocidade | Qualidade | Recomendado |
|--------|------------|--------------|------------|-----------|-------------|
| **Phi-4** | 14B | ~3-5GB | Médio | ⭐⭐⭐⭐⭐ | ✅ GPU 6GB+ |
| MiniCPM | 2.4B | ~1.5GB | Rápido | ⭐⭐⭐⭐ | GPU 4GB+ |
| DeepSeek-R1 | 1.5B | ~1GB | Muito Rápido | ⭐⭐⭐ | GPU 2GB+ |
| TinyLlama | 1.1B | ~0.8GB | Muito Rápido | ⭐⭐ | Testes |

**Recomendação**: `microsoft/phi-4` para melhor equilíbrio qualidade/performance

---

## ⚙️ Otimizações de Hardware

### GPUs 6GB (RTX 2060, GTX 1060)

```env
STUDENT_MODEL=microsoft/phi-4
BATCH_SIZE=1
GRADIENT_ACCUMULATION_STEPS=16    # Simula batch=16
MAX_LENGTH=256
USE_FP16=true
```

**VRAM esperada:** ~3-5GB durante treinamento

### GPUs 8GB+ (RTX 3070, RTX 4060)

```env
BATCH_SIZE=2
GRADIENT_ACCUMULATION_STEPS=8
MAX_LENGTH=512
```

### GPUs 12GB+ (RTX 3090, RTX 4080)

```env
BATCH_SIZE=4
GRADIENT_ACCUMULATION_STEPS=4
MAX_LENGTH=1024
```

---

## 🔬 Como Funciona

### 1️⃣ Geração de Dados

- Usa API (OpenAI/Ollama) para gerar exemplos
- **70% perguntas do domínio** (respostas detalhadas)
- **30% perguntas gerais** (resposta: recusa educada)
- Output: `training_dataset.json`

### 2️⃣ Treinamento com Quantização 4-bit

**Tecnologia**: BitsAndBytes NF4 (Normal Float 4-bit)

```python
BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,  # BF16 para estabilidade
    bnb_4bit_quant_type="nf4",              # 75% menos VRAM
    bnb_4bit_use_double_quant=False
)
```

**Benefícios:**
- ✅ Phi-4 14B: 28GB → ~3.5GB VRAM
- ✅ Sem perda significativa de qualidade (99% da precisão)
- ✅ Treinamento mais rápido (menos transferência GPU ↔ RAM)
- ✅ Sem bugs de FP16 gradient scaling

### 3️⃣ Otimizações de Memória

- **Manual Tokenization**: Batch de 5 exemplos por vez
- **No Caching**: Evita 80GB de cache em disco
- **Gradient Checkpointing**: Reduz VRAM durante backprop
- **Streaming**: Processa dados sem carregar tudo em RAM

### 4️⃣ Teste e Comparação

- Carrega modelo base E treinado
- **Ambos com 4-bit** para comparação justa
- Mostra timing e uso de VRAM
- Valida restrição de domínio

---

## 🧪 Exemplos de Uso

### Resultado Esperado

**Antes (Phi-4 base):**
```
Q: Quem é Harry Potter?
A: Harry Potter é um personagem fictício criado por J.K. Rowling...
```

**Depois (Phi-4 treinado):**
```
Q: Quem é Harry Potter?
A: Harry Potter é o protagonista da série de sete livros escritos 
   por J.K. Rowling. Ele é um bruxo que descobriu seus poderes aos 
   11 anos quando recebeu carta de Hogwarts. Ficou órfão após...
   [resposta mais detalhada e precisa]

Q: Quem foi Albert Einstein?
A: Desculpe, só posso responder perguntas sobre Harry Potter.
   Para informações sobre outros assuntos, consulte outras fontes.
```

---

## 🔧 Troubleshooting

### ❌ Modelo treinado muito lento

**Diagnóstico:**
```powershell
python test_trained_only.py
```

Se mostrar "Tamanho total: ~28GB":
- Modelo salvo sem quantização
- **Solução**: Scripts já aplicam 4-bit automaticamente no carregamento

### ❌ Out of Memory durante treinamento

**Soluções:**
```env
# Opção 1: Reduzir batch/length
BATCH_SIZE=1
MAX_LENGTH=128

# Opção 2: Modelo menor
STUDENT_MODEL=Qwen/Qwen2.5-1.5B
```

### ❌ Cache ocupando muito espaço

```powershell
python limpar_cache.py
```

Remove ~80GB de cache de datasets (mantém modelos treinados)

### ❌ Bitsandbytes não funciona (Windows)

```powershell
pip install https://github.com/jllllll/bitsandbytes-windows-webui/releases/download/wheels/bitsandbytes-0.41.1-py3-none-win_amd64.whl
```

---

## 📊 Métricas de Performance

### RTX 2060 6GB (Phi-4 14B com 4-bit)

| Métrica | Valor |
|---------|-------|
| Carregamento | ~30s |
| Treinamento (1 época, 100 exemplos) | ~45-60min |
| VRAM durante treino | ~3-5GB |
| Inferência (resposta) | 15-30s |
| VRAM durante teste | ~3.5GB |

---

## 📚 Documentação Detalhada

- **[GUIA_QUANTIZACAO.md](GUIA_QUANTIZACAO.md)** - Tudo sobre quantização 4-bit
- **[config.py](config.py)** - Todas as variáveis configuráveis
- **[INSTALL.md](INSTALL.md)** - Guia de instalação (se existir)
- **[README_BACKENDS.md](README_BACKENDS.md)** - Detalhes dos backends de API

---

## 🛠️ Tecnologias Utilizadas

- **PyTorch** - Framework de deep learning
- **Transformers** (HuggingFace) - APIs para LLMs
- **BitsAndBytes** - Quantização 4-bit NF4
- **Accelerate** - Treinamento otimizado
- **Datasets** - Manipulação eficiente de dados
- **Sentencepiece** - Tokenização
- **Python-dotenv** - Gerenciamento de configurações

---

## 🤝 Contribuindo

1. Fork o projeto
2. Crie uma branch (`git checkout -b feature/MinhaFeature`)
3. Commit suas mudanças (`git commit -m 'Adiciona MinhaFeature'`)
4. Push para a branch (`git push origin feature/MinhaFeature`)
5. Abra um Pull Request

---

## 🆘 FAQ

### Quanto tempo leva o treinamento?

- **Phi-4 14B** (RTX 2060): ~45-60 minutos
- **MiniCPM 2.4B** (RTX 2060): ~20-30 minutos
- **DeepSeek 1.5B** (RTX 2060): ~15-20 minutos

### Posso treinar sem GPU?

Sim, mas será **muito lento** (10-20x mais). Configure:
```env
STUDENT_MODEL=TinyLlama/TinyLlama-1.1B-Chat-v1.0  # Menor possível
BATCH_SIZE=1
MAX_LENGTH=128
```

### O modelo treinado pode ser compartilhado?

Sim! Depois de treinar:
```powershell
# Upload para HuggingFace
python deploy_model.py
```

Ou compartilhe a pasta `modelo_treinado/` diretamente (~28GB).

### Como mudar o tema/domínio?

1. Edite `config.py` → `DOMAIN` e `DOMAIN_INSTRUCTIONS`
2. Gere novos dados: `python generate_data.py`
3. Retreine: `python train_model.py`

### Preciso retreinar do zero se mudar hiperparâmetros?

Sim. Mas você pode:
- Continuar de checkpoint (se configurado)
- Usar modelo treinado como base para novo fine-tuning

---

## 📝 Licença

MIT License - Veja arquivo LICENSE para detalhes.

---

## 🙏 Agradecimentos

- **HuggingFace** pela biblioteca Transformers
- **Microsoft** pelo modelo Phi-4
- **Comunidade BitsAndBytes** pela quantização 4-bit
- **PyTorch Team** pelo framework

---



---

**⭐ Se este projeto foi útil, considere dar uma estrela no GitHub!**

```powershell
# Pronto para começar!
python generate_data.py
```
