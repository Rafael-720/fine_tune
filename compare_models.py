"""
compare_models.py - Compara Modelo Base vs Modelo Treinado
Execute para comparar respostas antes e depois do fine-tuning
"""

import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from config import STUDENT_MODEL, OUTPUT_MODEL_DIR, MODELS_CACHE_DIR

# Configurar cache
os.environ['HF_HOME'] = MODELS_CACHE_DIR
os.environ['TRANSFORMERS_CACHE'] = MODELS_CACHE_DIR

class ModelComparator:
    """Compara modelo base com modelo treinado"""
    
    def __init__(self):
        self.base_model = None
        self.base_tokenizer = None
        self.trained_model = None
        self.trained_tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    def load_base_model(self):
        """Carrega o modelo base (sem treinamento)"""
        print(f"\n{'='*60}")
        print("📦 CARREGANDO MODELO BASE (SEM TREINAMENTO)")
        print(f"{'='*60}")
        print(f"Modelo: {STUDENT_MODEL}")
        print(f"Dispositivo: {self.device}")
        
        print("⏳ Carregando tokenizer...")
        self.base_tokenizer = AutoTokenizer.from_pretrained(
            STUDENT_MODEL,
            cache_dir=MODELS_CACHE_DIR
        )
        
        if self.base_tokenizer.pad_token is None:
            self.base_tokenizer.pad_token = self.base_tokenizer.eos_token
        
        print("⏳ Carregando modelo...")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        
        self.base_model = AutoModelForCausalLM.from_pretrained(
            STUDENT_MODEL,
            torch_dtype=dtype,
            device_map="auto" if self.device == "cuda" else None,
            cache_dir=MODELS_CACHE_DIR
        )
        
        if self.device == "cpu":
            self.base_model = self.base_model.to(self.device)
        
        print(f"✅ Modelo base carregado!")
    
    def load_trained_model(self):
        """Carrega o modelo treinado"""
        print(f"\n{'='*60}")
        print("🎓 CARREGANDO MODELO TREINADO (COM FINE-TUNING)")
        print(f"{'='*60}")
        print(f"Modelo: {OUTPUT_MODEL_DIR}")
        print(f"Dispositivo: {self.device}")
        
        if not os.path.exists(OUTPUT_MODEL_DIR):
            raise FileNotFoundError(
                f"❌ Modelo treinado não encontrado em: {OUTPUT_MODEL_DIR}\n"
                f"Execute 'python train_model.py' primeiro!"
            )
        
        print("⏳ Carregando tokenizer...")
        self.trained_tokenizer = AutoTokenizer.from_pretrained(OUTPUT_MODEL_DIR)
        
        if self.trained_tokenizer.pad_token is None:
            self.trained_tokenizer.pad_token = self.trained_tokenizer.eos_token
        
        print("⏳ Carregando modelo...")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        
        self.trained_model = AutoModelForCausalLM.from_pretrained(
            OUTPUT_MODEL_DIR,
            torch_dtype=dtype,
            device_map="auto" if self.device == "cuda" else None
        )
        
        if self.device == "cpu":
            self.trained_model = self.trained_model.to(self.device)
        
        print(f"✅ Modelo treinado carregado!")
    
    def generate_response(self, model, tokenizer, prompt, max_length=300):
        """Gera resposta de um modelo"""
        # Formatar prompt
        formatted_prompt = f"""<|system|>
Você é um assistente especializado.
<|user|>
{prompt}
<|assistant|>
"""
        
        # Tokenizar
        inputs = tokenizer(
            formatted_prompt,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(model.device)
        
        # Gerar
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_length,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        # Decodificar
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extrair apenas a resposta do assistente
        if "<|assistant|>" in response:
            response = response.split("<|assistant|>")[-1].strip()
        
        return response
    
    def compare(self, prompt):
        """Compara respostas dos dois modelos"""
        print(f"\n{'='*60}")
        print(f"❓ PERGUNTA:")
        print(f"{'='*60}")
        print(f"{prompt}\n")
        
        # Modelo base
        print(f"{'='*60}")
        print("📦 MODELO BASE (SEM TREINAMENTO):")
        print(f"{'='*60}")
        print("⏳ Gerando resposta...")
        
        base_response = self.generate_response(
            self.base_model,
            self.base_tokenizer,
            prompt
        )
        
        print(f"\n{base_response}\n")
        
        # Modelo treinado
        print(f"{'='*60}")
        print("🎓 MODELO TREINADO (COM FINE-TUNING):")
        print(f"{'='*60}")
        print("⏳ Gerando resposta...")
        
        trained_response = self.generate_response(
            self.trained_model,
            self.trained_tokenizer,
            prompt
        )
        
        print(f"\n{trained_response}\n")
        
        return base_response, trained_response
    
    def interactive_mode(self):
        """Modo interativo para comparar múltiplas perguntas"""
        print(f"\n{'='*60}")
        print("💬 MODO INTERATIVO - COMPARAÇÃO DE MODELOS")
        print(f"{'='*60}")
        print("\nDigite suas perguntas para comparar as respostas")
        print("Digite 'sair' para encerrar\n")
        
        while True:
            prompt = input("❓ Sua pergunta: ").strip()
            
            if not prompt:
                continue
            
            if prompt.lower() in ['sair', 'exit', 'quit']:
                print("\n👋 Encerrando...")
                break
            
            self.compare(prompt)
            print("\n" + "─" * 60 + "\n")

def run_predefined_tests(comparator):
    """Executa testes predefinidos"""
    print(f"\n{'='*60}")
    print("🧪 EXECUTANDO TESTES PREDEFINIDOS")
    print(f"{'='*60}")
    
    # Exemplos dentro do domínio
    domain_questions = [
        "Quem é Harry Potter?",
        "Qual é o feitiço Patrono de Harry?",
        "Quantas casas tem em Hogwarts?"
    ]
    
    # Exemplos fora do domínio (se RESTRICT_TO_DOMAIN=true)
    out_domain_questions = [
        "Quem foi Albert Einstein?",
        "Como fazer bolo de chocolate?",
        "Qual a capital da França?"
    ]
    
    print("\n" + "="*60)
    print("📚 TESTE 1: PERGUNTAS DENTRO DO DOMÍNIO")
    print("="*60)
    
    for question in domain_questions:
        comparator.compare(question)
        print("\n" + "─" * 60 + "\n")
        input("Pressione ENTER para próxima pergunta...")
    
    print("\n" + "="*60)
    print("🚫 TESTE 2: PERGUNTAS FORA DO DOMÍNIO")
    print("="*60)
    print("(Se RESTRICT_TO_DOMAIN=true, modelo treinado deve recusar)")
    
    for question in out_domain_questions:
        comparator.compare(question)
        print("\n" + "─" * 60 + "\n")
        input("Pressione ENTER para próxima pergunta...")

def main():
    """Execução principal"""
    print("="*60)
    print("🔬 COMPARAÇÃO: MODELO BASE vs MODELO TREINADO")
    print("="*60)
    
    # Verificar GPU
    if torch.cuda.is_available():
        print(f"\n✅ GPU disponível: {torch.cuda.get_device_name(0)}")
    else:
        print(f"\n⚠️  Usando CPU - respostas serão mais lentas")
    
    # Criar comparador
    comparator = ModelComparator()
    
    # Carregar modelos
    print("\n⏳ Carregando modelos (pode demorar alguns minutos)...")
    comparator.load_base_model()
    comparator.load_trained_model()
    
    print(f"\n{'='*60}")
    print("✅ MODELOS CARREGADOS - PRONTO PARA COMPARAR!")
    print(f"{'='*60}")
    
    # Menu
    print("\n🎯 Escolha o modo:")
    print("1. Testes predefinidos (exemplos automáticos)")
    print("2. Modo interativo (você faz as perguntas)")
    print("3. Ambos (testes + interativo)")
    
    choice = input("\nEscolha (1/2/3) [padrão: 2]: ").strip() or "2"
    
    if choice == "1":
        run_predefined_tests(comparator)
    elif choice == "2":
        comparator.interactive_mode()
    elif choice == "3":
        run_predefined_tests(comparator)
        print("\n" + "="*60)
        print("Agora você pode fazer suas próprias perguntas...")
        comparator.interactive_mode()
    else:
        print("❌ Opção inválida!")
        return
    
    print(f"\n{'='*60}")
    print("✅ COMPARAÇÃO CONCLUÍDA!")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
