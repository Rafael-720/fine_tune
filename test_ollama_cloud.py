"""
test_ollama_cloud.py - Testa conexão com Ollama Cloud
Execute antes de gerar dados para garantir que está tudo funcionando
"""

from config import OLLAMA_CLOUD_API_KEY, OLLAMA_CLOUD_MODEL

def test_ollama_cloud():
    """Testa se o Ollama Cloud está respondendo"""
    
    print("=" * 60)
    print("🧪 TESTE DE CONEXÃO - OLLAMA CLOUD")
    print("=" * 60)
    
    # 1. Verificar configurações
    print("\n📋 Verificando configurações...")
    
    if not OLLAMA_CLOUD_API_KEY:
        print("❌ OLLAMA_CLOUD_API_KEY não configurada no .env")
        print("   Configure antes de continuar!")
        return False
    
    # Mascarar a chave para segurança
    masked_key = OLLAMA_CLOUD_API_KEY[:10] + "..." + OLLAMA_CLOUD_API_KEY[-10:] if len(OLLAMA_CLOUD_API_KEY) > 20 else "***"
    print(f"✅ API Key: {masked_key}")
    print(f"✅ Modelo: {OLLAMA_CLOUD_MODEL}")
    
    # 2. Verificar biblioteca ollama
    print("\n� Verificando biblioteca ollama...")
    
    try:
        from ollama import Client
        print("✅ Biblioteca 'ollama' instalada")
    except ImportError:
        print("❌ Biblioteca 'ollama' não encontrada!")
        print("\n🔧 Para instalar:")
        print("   pip install ollama")
        return False
    
    # 3. Testar conexão
    print(f"\n🔌 Testando conexão com Ollama Cloud...")
    
    try:
        from ollama import Client
        
        # Criar cliente
        client = Client(
            host="https://ollama.com",
            headers={'Authorization': f'Bearer {OLLAMA_CLOUD_API_KEY}'}
        )
        
        # Preparar mensagem de teste
        test_messages = [
            {'role': 'user', 'content': 'Diga apenas "olá" em português.'}
        ]
        
        print(f"📤 Enviando requisição de teste...")
        print(f"   Modelo: {OLLAMA_CLOUD_MODEL}")
        print(f"   Mensagem: 'Diga apenas olá'")
        
        # Fazer requisição sem streaming
        response = client.chat(
            model=OLLAMA_CLOUD_MODEL,
            messages=test_messages
        )
        
        # 4. Verificar resposta
        if response and hasattr(response, 'message'):
            print(f"\n📥 Resposta recebida!")
            print(f"   Resposta da IA: '{response.message.content.strip()}'")
            
            print("\n" + "=" * 60)
            print("✅ OLLAMA CLOUD ESTÁ FUNCIONANDO!")
            print("=" * 60)
            print("\n🎉 Tudo pronto para gerar dados!")
            print("   Execute: python generate_data_multi.py")
            return True
        else:
            print(f"\n⚠️ Resposta inesperada")
            return False
                
    except Exception as e:
        error_msg = str(e).lower()
        
        if "401" in error_msg or "unauthorized" in error_msg:
            print("\n❌ ERRO DE AUTENTICAÇÃO (401)")
            print("   A API Key está incorreta ou inválida")
            print("\n🔧 Soluções:")
            print("   1. Verifique a OLLAMA_CLOUD_API_KEY no arquivo .env")
            print("   2. Confirme que a chave está ativa")
            print("   3. Verifique se copiou a chave completa")
            return False
            
        elif "404" in error_msg or "not found" in error_msg:
            print("\n❌ MODELO NÃO ENCONTRADO (404)")
            print(f"   O modelo '{OLLAMA_CLOUD_MODEL}' não existe ou não está disponível")
            print("\n🔧 Soluções:")
            print("   1. Modelos cloud precisam ter sufixo '-cloud'")
            print("   2. Exemplos válidos:")
            print("      - deepseek-v3.1:671b-cloud")
            print("      - gpt-oss:120b-cloud")
            print("      - llama3.1:8b-cloud")
            print("   3. Edite OLLAMA_CLOUD_MODEL no arquivo .env")
            print(f"\n💡 Modelo atual configurado: {OLLAMA_CLOUD_MODEL}")
            return False
            
        elif "429" in error_msg or "rate" in error_msg:
            print("\n⚠️ LIMITE DE TAXA EXCEDIDO (429)")
            print("   Você fez muitas requisições")
            print("\n🔧 Soluções:")
            print("   1. Aguarde alguns minutos")
            print("   2. Verifique limites da sua conta")
            return False
            
        else:
            print(f"\n❌ ERRO: {e}")
            print(f"\n🔧 Detalhes:")
            print(f"   Modelo configurado: {OLLAMA_CLOUD_MODEL}")
            print(f"   API Key (masked): {masked_key}")
            return False

def main():
    """Execução principal"""
    try:
        success = test_ollama_cloud()
        
        if success:
            print("\n💡 Dica:")
            print("   Agora você pode gerar dados com confiança!")
            exit(0)
        else:
            print("\n⚠️ Configure corretamente antes de continuar")
            print("   Edite o arquivo .env e teste novamente")
            exit(1)
            
    except KeyboardInterrupt:
        print("\n\n⚠️ Teste cancelado pelo usuário")
        exit(1)

if __name__ == "__main__":
    main()

def main():
    """Execução principal"""
    try:
        success = test_ollama_cloud()
        
        if success:
            print("\n💡 Dica:")
            print("   Agora você pode gerar dados com confiança!")
            exit(0)
        else:
            print("\n⚠️ Configure corretamente antes de continuar")
            print("   Edite o arquivo .env e teste novamente")
            exit(1)
            
    except KeyboardInterrupt:
        print("\n\n⚠️ Teste cancelado pelo usuário")
        exit(1)

if __name__ == "__main__":
    main()
