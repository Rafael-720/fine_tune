"""
train_model.py - Fase 2: Treinamento do Modelo
Execute este script para treinar seu modelo especializado
"""

import json
import os
import time
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig
)
from datasets import Dataset, disable_caching
from config import *

# ⚠️ DESABILITAR CACHE COMPLETAMENTE (evita encher disco C:)
disable_caching()
print("🔧 Cache do HuggingFace Datasets DESABILITADO")

# Configurar cache local para modelos
MODELS_CACHE_DIR = os.path.join(os.getcwd(), "models_cache")
os.environ['HF_HOME'] = MODELS_CACHE_DIR
os.environ['TRANSFORMERS_CACHE'] = MODELS_CACHE_DIR
os.environ['HF_DATASETS_CACHE'] = os.path.join(os.getcwd(), "temp_cache")  # Cache temporário

class ModelTrainer:
    """Treina o modelo pequeno com os dados gerados"""
    
    def __init__(self):
        """Inicializa o treinador"""
        self.tokenizer = None
        self.model = None
        self.dataset = None
    
    def load_dataset(self, filename: str = None):
        """Carrega o dataset do arquivo JSON"""
        if filename is None:
            filename = DATASET_FILE
        
        print(f"📂 Carregando dataset de: {filename}")
        
        if not os.path.exists(filename):
            raise FileNotFoundError(
                f"❌ Dataset não encontrado: {filename}\n"
                f"Execute 'python generate_data.py' primeiro!"
            )
        
        with open(filename, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        examples = data['examples']
        print(f"✅ Carregados {len(examples)} exemplos")
        
        # Formatar para treinamento
        formatted_data = []
        for ex in examples:
            # Formato de chat para o modelo
            text = f"""<|system|>
Você é um assistente especializado em {DOMAIN}.
<|user|>
{ex['input']}
<|assistant|>
{ex['output']}"""
            formatted_data.append({"text": text})
        
        self.dataset = Dataset.from_list(formatted_data)
        print(f"📊 Dataset formatado com {len(self.dataset)} exemplos")
        return self.dataset
    
    def load_model(self, model_name: str = None):
        """Carrega o modelo e tokenizer"""
        if model_name is None:
            model_name = STUDENT_MODEL
        
        print(f"\n{'='*60}")
        print(f"📦 Carregando modelo: {model_name}")
        print(f"{'='*60}")
        
        # Detectar dispositivo (GPU ou CPU)
        device = self._detect_device()
        
        # Carregar tokenizer
        print("⏳ Carregando tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            cache_dir=MODELS_CACHE_DIR,
            trust_remote_code=True
        )
        
        # Adicionar tokens especiais se necessário
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            print("✅ Pad token configurado")
        
        # Carregar modelo COM QUANTIZAÇÃO 4-BIT para economizar VRAM
        print("⏳ Carregando modelo (pode demorar alguns minutos)...")
        print(f"📁 Cache: {MODELS_CACHE_DIR}")
        
        if device == "cuda":
            # GPU: Usar quantização 4-bit (Phi-4 14B cabe em 6GB!)
            print("🔧 GPU: Usando quantização 4-bit NF4 (cabe em RTX 2060 6GB)")
            
            try:
                from transformers import BitsAndBytesConfig
                
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True
                )
                
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    quantization_config=quantization_config,
                    device_map="auto",
                    trust_remote_code=True,
                    cache_dir=MODELS_CACHE_DIR,
                    use_safetensors=True
                )
                print("✅ Modelo carregado com quantização 4-bit!")
                
            except Exception as e:
                print(f"⚠️  Quantização 4-bit falhou: {e}")
                print("🔧 Tentando com BF16 sem quantização...")
                
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    torch_dtype=torch.bfloat16,
                    device_map="auto",
                    trust_remote_code=True,
                    cache_dir=MODELS_CACHE_DIR,
                    use_safetensors=True
                )
        else:
            # CPU: FP32
            print("💻 CPU: usando FP32")
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float32,
                trust_remote_code=True,
                cache_dir=MODELS_CACHE_DIR,
                use_safetensors=True
            )
            self.model = self.model.to(device)
        
        # Ativar gradient checkpointing para economizar VRAM
        if device == "cuda":
            try:
                self.model.gradient_checkpointing_enable()
                print("✅ Gradient checkpointing ativado (economia de VRAM)")
            except Exception as e:
                print(f"⚠️  Gradient checkpointing não suportado: {e}")
        
        print(f"✅ Modelo carregado!")
        
        # Informações do modelo
        num_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"📊 Parâmetros totais: {num_params / 1e9:.2f}B")
        print(f"🎯 Parâmetros treináveis: {trainable_params / 1e9:.2f}B")
        print(f"💾 Dispositivo: {next(self.model.parameters()).device}")
        print(f"💾 Tipo de dados: {next(self.model.parameters()).dtype}")
        
        return self.model, self.tokenizer
    
    def _detect_device(self):
        """Detecta e configura o dispositivo (GPU ou CPU)"""
        print("\n🔍 Detectando dispositivo...")
        
        if torch.cuda.is_available():
            device = "cuda"
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
            
            print(f"✅ GPU DETECTADA!")
            print(f"   Modelo: {gpu_name}")
            print(f"   VRAM: {gpu_memory:.2f} GB")
            print(f"   CUDA Version: {torch.version.cuda}")
            
            # Limpar cache da GPU
            torch.cuda.empty_cache()
            print(f"🧹 Cache da GPU limpo")
            
        else:
            device = "cpu"
            print(f"⚠️  GPU não detectada - usando CPU")
            print(f"   O treinamento será significativamente mais lento")
            print(f"   Recomendação: Instale CUDA e PyTorch com GPU")
            
        return device
    
    def prepare_dataset(self):
        """Tokeniza o dataset para treinamento - VERSÃO OTIMIZADA SEM VAZAMENTO DE MEMÓRIA"""
        print("\n⏳ Tokenizando dataset...")
        print("🔧 Modo: Processamento manual em lotes pequenos (evita travar)")
        
        # Limpar cache antes de tokenizar
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # SOLUÇÃO: Tokenizar manualmente em MINI-LOTES ao invés de usar .map()
        # O .map() tem vazamento de memória mesmo com as flags
        
        tokenized_examples = []
        total_examples = len(self.dataset)
        batch_size = 5  # MUITO PEQUENO para não travar
        
        print(f"📊 Total: {total_examples} exemplos")
        print(f"📦 Processando em lotes de {batch_size}...")
        
        for i in range(0, total_examples, batch_size):
            # Pegar mini-lote
            batch_end = min(i + batch_size, total_examples)
            batch = self.dataset[i:batch_end]
            
            # Tokenizar apenas este lote
            tokenized_batch = self.tokenizer(
                batch["text"],
                truncation=True,
                max_length=MAX_LENGTH,
                padding="max_length",
                return_tensors=None  # Retorna listas, não tensors
            )
            
            # Converter para formato Dataset (dicionário de listas)
            for j in range(len(batch["text"])):
                tokenized_examples.append({
                    "input_ids": tokenized_batch["input_ids"][j],
                    "attention_mask": tokenized_batch["attention_mask"][j]
                })
            
            # Limpar memória a cada lote
            del batch
            del tokenized_batch
            gc.collect()
            
            # Mostrar progresso
            progress = (batch_end / total_examples) * 100
            print(f"   ⏳ {batch_end}/{total_examples} ({progress:.0f}%)")
        
        print(f"✅ Tokenização concluída sem travar!")
        
        # Criar dataset dos exemplos tokenizados
        tokenized = Dataset.from_list(tokenized_examples)
        
        # Limpar memória final
        del tokenized_examples
        gc.collect()
        
        return tokenized
    
    def train(self):
        """Executa o treinamento"""
        print(f"\n{'='*60}")
        print("🚀 INICIANDO TREINAMENTO")
        print(f"{'='*60}")
        
        # Preparar dataset
        tokenized_dataset = self.prepare_dataset()
        
        # Detectar se está usando GPU
        use_cuda = next(self.model.parameters()).is_cuda
        
        # Configurar argumentos de treinamento
        training_args = TrainingArguments(
            output_dir=CHECKPOINT_DIR,
            num_train_epochs=EPOCHS,
            per_device_train_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
            learning_rate=LEARNING_RATE,
            warmup_steps=WARMUP_STEPS,
            logging_steps=LOGGING_STEPS,
            save_steps=SAVE_STEPS,
            save_total_limit=SAVE_TOTAL_LIMIT,
            fp16=False,  # Não usar FP16 (bug com gradient scaler)
            bf16=USE_FP16 and use_cuda,  # Usar BF16 ao invés (mais estável!)
            logging_dir=os.path.join(CHECKPOINT_DIR, "logs"),
            report_to="none",  # Desabilitar wandb
            remove_unused_columns=False,
            # Otimizações para economizar VRAM
            dataloader_pin_memory=use_cuda,
            gradient_checkpointing=use_cuda,  # Ativar em GPU (modelo pequeno aguenta)
            optim="adamw_torch",  # Otimizador padrão mais eficiente
        )
        
        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False
        )
        
        # Criar trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=tokenized_dataset,
            data_collator=data_collator,
        )
        
        # Mostrar configuração
        print(f"\n📋 Configuração do Treinamento:")
        print(f"   Dispositivo: {'GPU (CUDA)' if use_cuda else 'CPU'}")
        print(f"   Épocas: {EPOCHS}")
        print(f"   Batch Size: {BATCH_SIZE}")
        print(f"   Gradient Accumulation: {GRADIENT_ACCUMULATION_STEPS}")
        print(f"   Learning Rate: {LEARNING_RATE}")
        print(f"   Max Length: {MAX_LENGTH}")
        print(f"   BF16: {USE_FP16 and use_cuda}")  # Mostra se está usando BF16
        
        # Estimar tempo
        steps_per_epoch = len(tokenized_dataset) // (BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS)
        total_steps = steps_per_epoch * EPOCHS
        
        if use_cuda:
            time_estimate = total_steps * 0.5 / 60  # ~0.5s por step em GPU
            print(f"\n⏱️  Passos estimados: {total_steps}")
            print(f"⏱️  Tempo estimado: ~{time_estimate:.1f} minutos (GPU)")
        else:
            time_estimate = total_steps * 2 / 60  # ~2s por step em CPU
            print(f"\n⏱️  Passos estimados: {total_steps}")
            print(f"⏱️  Tempo estimado: ~{time_estimate:.1f} minutos (CPU)")
            print(f"⚠️  GPU seria ~4x mais rápido!")
        
        print(f"\n{'='*60}")
        print("▶️  Iniciando treinamento automaticamente em 3 segundos...")
        time.sleep(3)  # Pausa de 3 segundos para ver a configuração
        
        # Treinar!
        print("\n🎓 Treinando modelo...\n")
        
        # Medir tempo
        start_time = time.time()
        trainer.train()
        elapsed_time = time.time() - start_time
        
        print(f"\n{'='*60}")
        print("✅ TREINAMENTO CONCLUÍDO!")
        print(f"⏱️  Tempo total: {elapsed_time / 60:.1f} minutos")
        print(f"{'='*60}")
        
        return trainer
    
    def save_model(self, trainer):
        """Salva o modelo final"""
        print(f"\n💾 Salvando modelo em: {OUTPUT_MODEL_DIR}")
        
        # Criar diretório se não existir
        os.makedirs(OUTPUT_MODEL_DIR, exist_ok=True)
        
        # Salvar modelo
        print("⏳ Salvando modelo treinado...")
        trainer.save_model(OUTPUT_MODEL_DIR)
        
        # Salvar tokenizer COM TODOS OS ARQUIVOS
        print("⏳ Salvando tokenizer...")
        self.tokenizer.save_pretrained(
            OUTPUT_MODEL_DIR,
            legacy_format=False  # Salva no formato novo
        )
        
        # Copiar arquivo tokenizer.model se existir no modelo base
        import shutil
        base_tokenizer_files = [
            "tokenizer.model",
            "tokenizer_config.json",
            "special_tokens_map.json"
        ]
        
        for file in base_tokenizer_files:
            source = os.path.join(MODELS_CACHE_DIR, "models--openbmb--MiniCPM-2B-sft-bf16", "snapshots")
            # Encontrar snapshot mais recente
            if os.path.exists(source):
                snapshots = os.listdir(source)
                if snapshots:
                    latest_snapshot = os.path.join(source, snapshots[0], file)
                    dest = os.path.join(OUTPUT_MODEL_DIR, file)
                    if os.path.exists(latest_snapshot) and not os.path.exists(dest):
                        shutil.copy2(latest_snapshot, dest)
                        print(f"✅ Copiado: {file}")
        
        # Salvar informações
        info = {
            "domain": DOMAIN,
            "base_model": STUDENT_MODEL,
            "training_examples": len(self.dataset),
            "epochs": EPOCHS,
            "trained_at": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        
        with open(os.path.join(OUTPUT_MODEL_DIR, "model_info.json"), 'w') as f:
            json.dump(info, f, indent=2)
        
        print(f"✅ Modelo salvo com sucesso!")
        print(f"📁 Localização: {OUTPUT_MODEL_DIR}")

def check_gpu():
    """Verifica disponibilidade de GPU e mostra informações detalhadas"""
    print(f"\n{'='*60}")
    print("🔍 VERIFICAÇÃO DE GPU")
    print(f"{'='*60}")
    
    if torch.cuda.is_available():
        print(f"✅ GPU DISPONÍVEL!")
        print(f"\n📊 Informações da GPU:")
        print(f"   Modelo: {torch.cuda.get_device_name(0)}")
        
        gpu_props = torch.cuda.get_device_properties(0)
        total_memory = gpu_props.total_memory / 1e9
        print(f"   VRAM Total: {total_memory:.2f} GB")
        print(f"   CUDA Capability: {gpu_props.major}.{gpu_props.minor}")
        print(f"   Multiprocessors: {gpu_props.multi_processor_count}")
        
        # Memória disponível
        torch.cuda.empty_cache()
        allocated = torch.cuda.memory_allocated(0) / 1e9
        reserved = torch.cuda.memory_reserved(0) / 1e9
        free = total_memory - reserved
        
        print(f"\n💾 Memória GPU:")
        print(f"   Alocada: {allocated:.2f} GB")
        print(f"   Reservada: {reserved:.2f} GB")
        print(f"   Livre: {free:.2f} GB")
        
        print(f"\n🚀 Treinamento usará GPU - MUITO MAIS RÁPIDO!")
        return True
    else:
        print("⚠️  GPU NÃO DETECTADA")
        print("\n💡 Razões possíveis:")
        print("   1. Nenhuma GPU NVIDIA instalada")
        print("   2. PyTorch instalado sem suporte CUDA")
        print("   3. Drivers NVIDIA desatualizados")
        
        print("\n🔧 Para usar GPU:")
        print("   1. Instale CUDA Toolkit: https://developer.nvidia.com/cuda-downloads")
        print("   2. Reinstale PyTorch com CUDA:")
        print("      pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
        
        print(f"\n⏱️  Treinamento usará CPU - SERÁ MAIS LENTO")
        return False

def main():
    """Execução principal"""
    print("=" * 60)
    print("🤖 FASE 2: TREINAMENTO DO MODELO")
    print("=" * 60)
    
    # Limpar cache temporário no início
    temp_cache = os.path.join(os.getcwd(), "temp_cache")
    if os.path.exists(temp_cache):
        import shutil
        try:
            print(f"🧹 Limpando cache temporário...")
            shutil.rmtree(temp_cache)
            print(f"✅ Cache temporário limpo!")
        except:
            print(f"⚠️  Não foi possível limpar cache temporário")
    
    # Verificar GPU
    check_gpu()
    
    # Validar configuração
    if not validate_config():
        return
    
    show_config()
    
    # Verificar se dataset existe
    if not os.path.exists(DATASET_FILE):
        print(f"\n❌ Dataset não encontrado: {DATASET_FILE}")
        print("Execute 'python generate_data.py' primeiro!")
        return
    
    # Criar trainer
    trainer_obj = ModelTrainer()
    
    # Carregar dataset
    trainer_obj.load_dataset()
    
    # Carregar modelo
    trainer_obj.load_model()
    
    # Treinar
    trainer = trainer_obj.train()
    
    # Salvar
    trainer_obj.save_model(trainer)
    
    # Limpar cache temporário no final
    if os.path.exists(temp_cache):
        import shutil
        try:
            print(f"\n🧹 Limpando cache temporário final...")
            shutil.rmtree(temp_cache)
            print(f"✅ Cache limpo - disco C: recuperado!")
        except:
            pass
    
    print(f"\n{'='*60}")
    print("✅ FASE 2 CONCLUÍDA!")
    print(f"{'='*60}")
    print(f"📁 Próximo passo: Execute 'python test_model.py'")

if __name__ == "__main__":
    main()
