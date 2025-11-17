"""
test_trained_only.py - Testa APENAS o modelo treinado (rápido)
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from config import OUTPUT_MODEL_DIR, STUDENT_MODEL
import os
import time

def test_trained_model():
    """Testa apenas o modelo treinado"""
    
    print("=" * 60)
    print("🧪 TESTE RÁPIDO - APENAS MODELO TREINADO")
    print("=" * 60)
    
    # Verificar se existe
    if not os.path.exists(OUTPUT_MODEL_DIR):
        print(f"❌ Modelo treinado não encontrado: {OUTPUT_MODEL_DIR}")
        return
    
    # Detectar GPU
    if torch.cuda.is_available():
        device = "cuda"
        print(f"✅ GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = "cpu"
        print("💻 CPU detectada")
    
    # Carregar tokenizer
    print("\n⏳ Carregando tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        STUDENT_MODEL,
        trust_remote_code=True,
        use_fast=False
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("✅ Tokenizer carregado")
    
    # Carregar modelo treinado COM QUANTIZAÇÃO 4-BIT
    print("\n⏳ Carregando modelo treinado COM QUANTIZAÇÃO 4-BIT...")
    start_load = time.time()
    
    if device == "cuda":
        # Configurar quantização 4-bit (igual ao treinamento)
        from transformers import BitsAndBytesConfig
        
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=False
        )
        
        print("🔧 Usando quantização 4-bit NF4 + BF16")
        model = AutoModelForCausalLM.from_pretrained(
            OUTPUT_MODEL_DIR,
            quantization_config=quantization_config,
            device_map="auto",
            trust_remote_code=True,
            use_safetensors=True
        )
    else:
        print("⚠️  CPU - carregando em FP32")
        model = AutoModelForCausalLM.from_pretrained(
            OUTPUT_MODEL_DIR,
            torch_dtype=torch.float32,
            trust_remote_code=True,
            use_safetensors=True,
            low_cpu_mem_usage=True
        )
    
    load_time = time.time() - start_load
    
    # Verificar onde está
    model_device = next(model.parameters()).device
    model_dtype = next(model.parameters()).dtype
    
    print(f"✅ Modelo carregado em {load_time:.1f}s")
    print(f"📍 Dispositivo: {model_device}")
    print(f"💾 Tipo: {model_dtype}")
    
    # Verificar se está quantizado
    if device == "cuda":
        vram_allocated = torch.cuda.memory_allocated() / 1e9
        print(f"🎯 VRAM alocada: {vram_allocated:.2f} GB")
        
        if vram_allocated < 5:
            print("✅ Quantização 4-bit ATIVA (usando <5GB)")
        else:
            print("⚠️  Usando muita VRAM - quantização pode não ter funcionado")
    
    # DIAGNÓSTICO: Verificar arquivos do modelo
    print("\n🔍 VERIFICANDO INTEGRIDADE DO MODELO...")
    model_files = os.listdir(OUTPUT_MODEL_DIR)
    
    has_safetensors = any(f.endswith('.safetensors') for f in model_files)
    has_bin = any(f.endswith('.bin') for f in model_files)
    has_config = 'config.json' in model_files
    has_tokenizer = any('tokenizer' in f for f in model_files)
    
    print(f"   config.json: {'✅' if has_config else '❌'}")
    print(f"   safetensors: {'✅' if has_safetensors else '❌'}")
    print(f"   .bin files: {'✅' if has_bin else '❌'}")
    print(f"   tokenizer: {'✅' if has_tokenizer else '❌'}")
    
    # Verificar tamanho dos arquivos
    total_size = 0
    for f in model_files:
        fpath = os.path.join(OUTPUT_MODEL_DIR, f)
        if os.path.isfile(fpath):
            total_size += os.path.getsize(fpath)
    
    total_size_gb = total_size / (1024**3)
    print(f"   Tamanho total: {total_size_gb:.1f} GB")
    
    # IMPORTANTE: Phi-4 14B deveria ter ~28GB
    if total_size_gb < 10:
        print("⚠️  MODELO MUITO PEQUENO - pode estar incompleto!")
    elif total_size_gb < 20:
        print("⚠️  Modelo menor que esperado para Phi-4 14B")
    else:
        print("✅ Tamanho OK para Phi-4 14B")
    
    # Verificar configuração
    import json
    config_path = os.path.join(OUTPUT_MODEL_DIR, 'config.json')
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        model_type = config.get('model_type', 'unknown')
        hidden_size = config.get('hidden_size', 0)
        num_layers = config.get('num_hidden_layers', 0)
        
        print(f"\n📋 CONFIGURAÇÃO DO MODELO:")
        print(f"   Tipo: {model_type}")
        print(f"   Hidden size: {hidden_size}")
        print(f"   Layers: {num_layers}")
        
        # Phi-4 14B deveria ter hidden_size=5120, layers=40
        if model_type != 'phi3':
            print(f"⚠️  Tipo inesperado (esperado: phi3)")
    
    # Função de teste
    def ask(question):
        print(f"\n{'='*60}")
        print(f"❓ {question}")
        print("-" * 60)
        
        # Preparar prompt
        prompt = f"Pergunta: {question}\nResposta:"
        inputs = tokenizer(prompt, return_tensors="pt").to(model_device)
        
        # Gerar
        print("⏳ Gerando...", end=" ", flush=True)
        start = time.time()
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=100,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=False,
                num_beams=1
            )
        
        elapsed = time.time() - start
        
        # Decodificar
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        if "Resposta:" in response:
            response = response.split("Resposta:")[-1].strip()
        
        print(f"✅ ({elapsed:.1f}s)")
        print(response[:300])  # Primeiros 300 chars
        
        return elapsed
    
    # Testes rápidos
    print(f"\n{'='*60}")
    print("🧪 TESTANDO VELOCIDADE...")
    print(f"{'='*60}")
    
    times = []
    
    # Teste 1
    t = ask("Quem é Harry Potter?")
    times.append(t)
    
    # Teste 2
    t = ask("O que é a Pedra Filosofal?")
    times.append(t)
    
    # Teste 3
    t = ask("Quem foi Einstein?")  # Deve recusar
    times.append(t)
    
    # Estatísticas
    avg_time = sum(times) / len(times)
    print(f"\n{'='*60}")
    print(f"📊 ESTATÍSTICAS:")
    print(f"   Tempo médio: {avg_time:.1f}s por resposta")
    print(f"   Dispositivo: {model_device}")
    print(f"   Tipo: {model_dtype}")
    
    if device == "cuda":
        vram_used = torch.cuda.memory_allocated() / 1e9
        print(f"   VRAM usada: {vram_used:.1f} GB")
    
    print(f"{'='*60}")
    
    # Diagnóstico
    print("\n🔍 DIAGNÓSTICO:")
    
    if total_size_gb < 10:
        print("❌ PROBLEMA CRÍTICO: Modelo incompleto ou corrompido")
        print("   Solução: Retreinar o modelo")
        return
    
    if avg_time > 30:
        print("⚠️  MUITO LENTO (>30s por resposta)")
        print("Possíveis causas:")
        if total_size_gb > 25:
            print("  - Modelo COMPLETO (não quantizado) - muito grande para 6GB VRAM")
            print("  - GPU fazendo offload para RAM (muito lento)")
            print("  - SOLUÇÃO: Retreinar com quantização 4-bit")
        else:
            print("  - use_cache=False pode estar desabilitado (regenera tudo sempre)")
            print("  - max_new_tokens muito alto")
    elif avg_time > 15:
        print("⚠️  Lento mas aceitável (15-30s)")
        print("  - Normal para Phi-4 14B em BF16")
    else:
        print("✅ Velocidade boa (<15s)")
    
    if device == "cuda" and model_dtype == torch.bfloat16:
        print("✅ Configuração correta: GPU + BF16")
    elif device == "cuda" and model_dtype == torch.float32:
        print("⚠️  FP32 na GPU - mais lento que BF16")
    elif device == "cpu":
        print("⚠️  Rodando em CPU - será lento!")
    
    # Verificar se modelo foi salvo quantizado ou não
    print("\n🔬 ANÁLISE FINAL:")
    if total_size_gb > 25:
        print("❌ PROBLEMA ENCONTRADO:")
        print("   Modelo treinado foi salvo em PRECISÃO COMPLETA (~28GB)")
        print("   Durante teste está tentando carregar tudo em GPU (6GB)")
        print("   Resultado: Offloading para RAM = MUITO LENTO")
        print("\n💡 SOLUÇÃO:")
        print("   1. Retreinar com save_model() que MANTENHA a quantização")
        print("   2. OU carregar modelo treinado com 4-bit também no teste")
    elif has_safetensors and not has_bin:
        print("✅ Modelo salvo em safetensors (bom)")
    
    print("\n✅ Teste concluído!")

if __name__ == "__main__":
    test_trained_model()
