"""
test_ollama_local.py - Testa conexão com Ollama Local
Execute antes de gerar dados para garantir que está tudo funcionando
"""

import requests
import json
from config import OLLAMA_LOCAL_URL, OLLAMA_LOCAL_MODEL

def test_ollama_local():
    """Testa se o Ollama Local está respondendo"""
    
    print("=" * 60)
    print("🧪 TESTE DE CONEXÃO - OLLAMA LOCAL")
    print("=" * 60)
    
    # 1. Verificar configurações
    print("\n📋 Verificando configurações...")
    print(f"✅ URL: {OLLAMA_LOCAL_URL}")
    print(f"✅ Modelo: {OLLAMA_LOCAL_MODEL}")
    
    # 2. Verificar se servidor está rodando
    print(f"\n🔌 Testando conexão com {OLLAMA_LOCAL_URL}...")
    
    try:
        # Primeiro, verificar se o servidor está online
        print("📡 Verificando se o servidor está online...")
        response = requests.get(f"{OLLAMA_LOCAL_URL}/api/tags", timeout=5)
        
        if response.status_code == 200:
            print("✅ Servidor Ollama está rodando!")
            
            # Listar modelos disponíveis
            models_data = response.json()
            available_models = [m['name'] for m in models_data.get('models', [])]
            
            if available_models:
                print(f"\n📋 Modelos instalados ({len(available_models)}):")
                for model in available_models:
                    icon = "✓" if OLLAMA_LOCAL_MODEL in model else " "
                    print(f"   [{icon}] {model}")
                
                # Verificar se o modelo configurado está disponível
                if not any(OLLAMA_LOCAL_MODEL in m for m in available_models):
                    print(f"\n⚠️ AVISO: Modelo '{OLLAMA_LOCAL_MODEL}' não encontrado!")
                    print(f"\n🔧 Para instalar:")
                    print(f"   ollama pull {OLLAMA_LOCAL_MODEL}")
                    return False
            else:
                print("\n⚠️ Nenhum modelo instalado!")
                print(f"\n🔧 Para instalar um modelo:")
                print(f"   ollama pull {OLLAMA_LOCAL_MODEL}")
                return False
                
        else:
            print(f"⚠️ Servidor respondeu com status {response.status_code}")
            return False
            
    except requests.exceptions.ConnectionError:
        print("\n❌ OLLAMA NÃO ESTÁ RODANDO!")
        print("\n🔧 Soluções:")
        print("   1. Certifique-se de que o Ollama está instalado")
        print("      Baixe em: https://ollama.com/download")
        print("\n   2. Inicie o servidor em outro terminal:")
        print("      ollama serve")
        print("\n   3. Mantenha esse terminal aberto enquanto usa!")
        return False
    
    # 3. Testar geração
    print(f"\n🤖 Testando geração de texto com '{OLLAMA_LOCAL_MODEL}'...")
    
    try:
        test_prompt = "Diga apenas 'olá' em português."
        
        payload = {
            "model": OLLAMA_LOCAL_MODEL,
            "prompt": test_prompt,
            "stream": False,
            "options": {
                "num_predict": 10
            }
        }
        
        print(f"📤 Enviando requisição de teste...")
        print(f"   Modelo: {OLLAMA_LOCAL_MODEL}")
        print(f"   Prompt: '{test_prompt}'")
        
        response = requests.post(
            f"{OLLAMA_LOCAL_URL}/api/generate",
            json=payload,
            timeout=60  # Ollama local pode ser mais lento na primeira vez
        )
        
        if response.status_code == 200:
            result = response.json()
            
            if 'response' in result:
                print(f"\n📥 Resposta recebida!")
                print(f"   Resposta da IA: '{result['response'].strip()}'")
                
                # Mostrar estatísticas
                if 'total_duration' in result:
                    duration_s = result['total_duration'] / 1_000_000_000  # ns para segundos
                    print(f"   Tempo total: {duration_s:.2f}s")
                
                if 'eval_count' in result and 'eval_duration' in result:
                    tokens = result['eval_count']
                    eval_time = result['eval_duration'] / 1_000_000_000
                    tokens_per_sec = tokens / eval_time if eval_time > 0 else 0
                    print(f"   Velocidade: {tokens_per_sec:.1f} tokens/segundo")
                
                print("\n" + "=" * 60)
                print("✅ OLLAMA LOCAL ESTÁ FUNCIONANDO!")
                print("=" * 60)
                print("\n🎉 Tudo pronto para gerar dados!")
                print("   Execute: python generate_data_multi.py")
                return True
            else:
                print(f"\n⚠️ Resposta sem campo 'response'")
                return False
                
        elif response.status_code == 404:
            print(f"\n❌ MODELO '{OLLAMA_LOCAL_MODEL}' NÃO ENCONTRADO")
            print("\n🔧 Para instalar:")
            print(f"   ollama pull {OLLAMA_LOCAL_MODEL}")
            return False
        else:
            print(f"\n❌ Erro: {response.status_code}")
            print(f"   {response.text}")
            return False
            
    except requests.exceptions.Timeout:
        print("\n⚠️ TIMEOUT")
        print("   O modelo demorou muito para responder")
        print("   Isso pode acontecer na primeira execução")
        print("\n🔧 Tente novamente!")
        return False
        
    except Exception as e:
        print(f"\n❌ ERRO: {e}")
        return False

def main():
    """Execução principal"""
    try:
        success = test_ollama_local()
        
        if success:
            print("\n💡 Dica:")
            print("   Mantenha o terminal 'ollama serve' aberto!")
            exit(0)
        else:
            print("\n⚠️ Configure o Ollama Local antes de continuar")
            exit(1)
            
    except KeyboardInterrupt:
        print("\n\n⚠️ Teste cancelado pelo usuário")
        exit(1)

if __name__ == "__main__":
    main()
