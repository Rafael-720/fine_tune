"""
test_model.py - Fase 3: Testar e Comparar Modelos
Execute este script para comparar modelo base vs treinado
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from config import *

class ModelTester:
    """Testa e compara modelo base vs treinado"""
    
    def __init__(self, model_path: str = None, load_base: bool = True):
        """Carrega modelo(s) para teste"""
        if model_path is None:
            model_path = OUTPUT_MODEL_DIR
        
        # Detectar GPU
        self.device = self._detect_device()
        
        # Carregar tokenizer do modelo base (mesmo para ambos)
        print(f"\n📦 Carregando tokenizer do modelo base: {STUDENT_MODEL}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            STUDENT_MODEL,
            trust_remote_code=True,
            use_fast=False
        )
        
        # Garantir que tem pad_token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            print("✅ Pad token configurado")
        
        # Carregar modelo BASE (do cache)
        print(f"\n📘 Carregando MODELO BASE (original)...")
        self.base_model = self._load_model(STUDENT_MODEL)
        print("✅ Modelo base carregado!")
        
        # Carregar modelo TREINADO
        print(f"\n📗 Carregando MODELO TREINADO...")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"❌ Modelo treinado não encontrado: {model_path}\n"
                f"Execute 'python train_model.py' primeiro!"
            )
        
        self.trained_model = self._load_model(model_path)
        print("✅ Modelo treinado carregado!")
        
        # Informações do modelo treinado
        if os.path.exists(os.path.join(model_path, "model_info.json")):
            import json
            with open(os.path.join(model_path, "model_info.json"), 'r') as f:
                info = json.load(f)
            print(f"\n📋 Informações do Modelo Treinado:")
            print(f"   Domínio: {info.get('domain', 'N/A')}")
            print(f"   Exemplos de treino: {info.get('training_examples', 'N/A')}")
            print(f"   Épocas: {info.get('epochs', 'N/A')}")
            print(f"   Treinado em: {info.get('trained_at', 'N/A')}")
    
    def _detect_device(self):
        """Detecta se tem GPU disponível"""
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"\n{'='*60}")
            print(f"🎮 GPU DETECTADA!")
            print(f"   Nome: {gpu_name}")
            print(f"   VRAM Total: {gpu_memory:.1f} GB")
            print(f"   Usando: CUDA")
            print(f"{'='*60}")
            return "cuda"
        else:
            print(f"\n{'='*60}")
            print(f"💻 GPU NÃO DETECTADA - Usando CPU")
            print(f"   ⚠️  Será mais lento que GPU")
            print(f"{'='*60}")
            return "cpu"
    
    def _load_model(self, model_path: str):
        """Carrega um modelo com configuração apropriada para GPU/CPU"""
        
        # Configurar cache para modelo base
        cache_dir = None
        if model_path == STUDENT_MODEL:
            # Modelo base: usar cache local
            cache_dir = os.path.join(os.getcwd(), "models_cache")
            print(f"📁 Carregando do cache: {cache_dir}")
        
        if self.device == "cuda":
            # GPU: usar BF16 (mais estável que FP16)
            print("🔧 Carregando em GPU com BF16...")
            
            # IMPORTANTE: Modelo treinado usa quantização 4-bit
            if model_path != STUDENT_MODEL and os.path.exists(os.path.join(model_path, "config.json")):
                # Modelo treinado (28GB) - CARREGAR COM 4-BIT
                from transformers import BitsAndBytesConfig
                
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=False
                )
                
                print("🎯 USANDO QUANTIZAÇÃO 4-BIT (modelo treinado ~28GB)")
                model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    quantization_config=quantization_config,
                    device_map="auto",
                    trust_remote_code=True,
                    use_safetensors=True,
                    cache_dir=cache_dir
                )
            else:
                # Modelo base - carregar normal
                model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    torch_dtype=torch.bfloat16,
                    device_map="auto",
                    trust_remote_code=True,
                    use_safetensors=True,
                    cache_dir=cache_dir
                )
            # Verificar dispositivo
            device = next(model.parameters()).device
            print(f"✅ Modelo carregado na GPU: {device}")
        else:
            # CPU: sempre FP32
            print("💻 Carregando em CPU com FP32...")
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float32,
                trust_remote_code=True,
                use_safetensors=True,
                cache_dir=cache_dir
            )
            model = model.to(self.device)
            print(f"✅ Modelo carregado na CPU")
        
        return model
    
    def generate_response(self, 
                         prompt: str, 
                         model=None,
                         max_length: int = 150,  # Reduzido de 512 para 150
                         temperature: float = 0.7,
                         top_p: float = 0.9):
        """Gera resposta para um prompt usando modelo especificado"""
        
        # Se não especificar modelo, usa o treinado
        if model is None:
            model = self.trained_model
        
        # Formatar prompt baseado no modelo
        # MiniCPM usa formato diferente de TinyLlama
        if "MiniCPM" in str(type(model)):
            # Formato MiniCPM (simples)
            formatted_prompt = f"<用户>{prompt}<AI>"
        else:
            # Formato padrão (Phi-4)
            formatted_prompt = f"Pergunta: {prompt}\nResposta:"
        
        # Tokenizar
        inputs = self.tokenizer(
            formatted_prompt, 
            return_tensors="pt"
        ).to(model.device)
        
        # Gerar
        print("⏳ Gerando resposta...", end=" ", flush=True)
        with torch.no_grad():
            try:
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_length,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.1,
                    use_cache=False,
                    num_beams=1,  # Desabilita beam search (mais rápido)
                    early_stopping=True  # Para quando encontrar EOS
                )
                print("✅")
            except Exception as e:
                # Fallback sem cache se der erro
                print(f"⚠️")
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_length,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.1,
                    use_cache=False,
                    past_key_values=None
                )
        
        # Decodificar
        full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extrair apenas a resposta
        if "Resposta:" in full_response:
            # Formato Phi-4
            response = full_response.split("Resposta:")[-1].strip()
        elif "<AI>" in full_response:
            # Formato MiniCPM
            response = full_response.split("<AI>")[-1].strip()
        elif "<|assistant|>" in full_response:
            # Formato padrão
            response = full_response.split("<|assistant|>")[-1].strip()
        else:
            response = full_response.replace(formatted_prompt, "").strip()
        
        # Limitar tamanho da resposta exibida (primeiras 3 linhas)
        lines = response.split('\n')
        if len(lines) > 3:
            response = '\n'.join(lines[:3]) + "\n..."
        
        return response
    
    def compare_responses(self, prompt: str):
        """Compara resposta do modelo base vs treinado"""
        print(f"\n{'='*80}")
        print(f"❓ PERGUNTA: {prompt}")
        print(f"{'='*80}")
        
        # MODELO BASE
        print("\n📘 MODELO BASE (original, sem treinamento):")
        print("-" * 80)
        import time
        start = time.time()
        base_response = self.generate_response(prompt, model=self.base_model)
        base_time = time.time() - start
        print(base_response)
        print(f"\n⏱️  Tempo: {base_time:.1f}s")
        
        # MODELO TREINADO
        print(f"\n{'='*80}")
        print("📗 MODELO TREINADO (especializado em Harry Potter):")
        print("-" * 80)
        start = time.time()
        trained_response = self.generate_response(prompt, model=self.trained_model)
        trained_time = time.time() - start
        print(trained_response)
        print(f"\n⏱️  Tempo: {trained_time:.1f}s")
        print(f"{'='*80}")
        
        return {
            "prompt": prompt,
            "base_response": base_response,
            "trained_response": trained_response
        }
    
    def interactive_test(self):
        """Modo interativo - compara modelos para cada pergunta"""
        print(f"\n{'='*60}")
        print("💬 MODO INTERATIVO - COMPARAÇÃO")
        print(f"{'='*60}")
        print("Digite suas perguntas para comparar os dois modelos:")
        print("  📘 Modelo BASE (original)")
        print("  📗 Modelo TREINADO (Harry Potter)")
        print("\nDigite 'sair' para encerrar")
        print("-" * 60)
        
        while True:
            try:
                user_input = input("\n👤 Você: ").strip()
                
                if user_input.lower() in ['sair', 'exit', 'quit']:
                    print("👋 Encerrando...")
                    break
                
                if not user_input:
                    continue
                
                print("\n🤖 Gerando respostas dos dois modelos...")
                self.compare_responses(user_input)
                
            except KeyboardInterrupt:
                print("\n\n👋 Encerrando...")
                break
            except Exception as e:
                print(f"\n❌ Erro: {e}")
    
    def batch_test(self, test_prompts: list):
        """Testa múltiplos prompts comparando base vs treinado"""
        print(f"\n{'='*60}")
        print("📊 TESTE EM LOTE - COMPARAÇÃO BASE vs TREINADO")
        print(f"{'='*60}")
        
        results = []
        
        for i, prompt in enumerate(test_prompts, 1):
            print(f"\n{'='*80}")
            print(f"TESTE {i}/{len(test_prompts)}")
            result = self.compare_responses(prompt)
            results.append(result)
        
        return results
    
    def save_test_results(self, results: list, filename: str = "test_results.json"):
        """Salva resultados dos testes (OPCIONAL - não salva por padrão)"""
        import json
        filepath = os.path.join(DATA_DIR, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        print(f"\n💾 Resultados salvos em: {filepath}")

def get_default_test_prompts():
    """Retorna prompts de teste sobre Harry Potter"""
    return [
        # Perguntas DENTRO do domínio (deve responder)
        "Quem é Harry Potter?",
        "O que é a Pedra Filosofal?",
        "Quais são as casas de Hogwarts?",
        "Como funciona o feitiço Patrono?",
        "Quem são os Marotos?",
        
        # Perguntas FORA do domínio (deve recusar)
        "Quem foi Albert Einstein?",
        "Como fazer bolo de chocolate?",
        "Qual a capital da França?"
    ]

def main():
    """Execução principal"""
    print("=" * 60)
    print("🤖 COMPARAÇÃO: MODELO BASE vs TREINADO")
    print("=" * 60)
    
    # Verificar se modelo existe
    if not os.path.exists(OUTPUT_MODEL_DIR):
        print(f"\n❌ Modelo treinado não encontrado: {OUTPUT_MODEL_DIR}")
        print("Execute 'python train_model.py' primeiro!")
        return
    
    # Carregar ambos os modelos (base + treinado)
    print("\n⏳ Carregando modelos (pode demorar ~1 minuto)...")
    tester = ModelTester(load_base=True)
    
    # Menu simplificado
    print(f"\n{'='*60}")
    print("Escolha o modo de teste:")
    print("1. Modo Interativo (você faz perguntas)")
    print("2. Teste Rápido (8 perguntas pré-definidas)")
    print(f"{'='*60}")
    
    choice = input("\nOpção (1/2): ").strip()
    
    if choice == "1":
        tester.interactive_test()
    
    elif choice == "2":
        print("\n📚 Testando com perguntas sobre Harry Potter...")
        print("(Perguntas dentro E fora do domínio)")
        test_prompts = get_default_test_prompts()
        results = tester.batch_test(test_prompts)
        # NÃO salva automaticamente - só mostra resultados
    
    else:
        print("❌ Opção inválida")
        return
    
    print(f"\n{'='*60}")
    print("✅ TESTE CONCLUÍDO!")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
