"""
test_backends.py - Testa todos os backends disponíveis
Execute para verificar qual backend está funcionando
"""

import sys

def test_all_backends():
    """Testa todos os backends e mostra um resumo"""
    
    print("=" * 60)
    print("🧪 TESTE DE TODOS OS BACKENDS")
    print("=" * 60)
    
    results = {}
    
    # Teste 1: OpenAI
    print("\n\n" + "🌐 " + "=" * 56)
    print("TESTANDO: OpenAI")
    print("=" * 60)
    
    try:
        from test_openai import test_openai
        results['OpenAI'] = test_openai()
    except Exception as e:
        print(f"❌ Erro ao testar OpenAI: {e}")
        results['OpenAI'] = False
    
    # Teste 2: Ollama Local
    print("\n\n" + "💻 " + "=" * 56)
    print("TESTANDO: Ollama Local")
    print("=" * 60)
    
    try:
        from test_ollama_local import test_ollama_local
        results['Ollama Local'] = test_ollama_local()
    except Exception as e:
        print(f"❌ Erro ao testar Ollama Local: {e}")
        results['Ollama Local'] = False
    
    # Teste 3: Ollama Cloud
    print("\n\n" + "☁️  " + "=" * 56)
    print("TESTANDO: Ollama Cloud")
    print("=" * 60)
    
    try:
        from test_ollama_cloud import test_ollama_cloud
        results['Ollama Cloud'] = test_ollama_cloud()
    except Exception as e:
        print(f"❌ Erro ao testar Ollama Cloud: {e}")
        results['Ollama Cloud'] = False
    
    # Resumo final
    print("\n\n" + "=" * 60)
    print("📊 RESUMO DOS TESTES")
    print("=" * 60)
    
    working_backends = []
    
    for backend, success in results.items():
        icon = "✅" if success else "❌"
        status = "FUNCIONANDO" if success else "NÃO DISPONÍVEL"
        print(f"{icon} {backend}: {status}")
        
        if success:
            working_backends.append(backend)
    
    print("\n" + "=" * 60)
    
    if working_backends:
        print(f"✅ {len(working_backends)} backend(s) disponível(is):")
        for backend in working_backends:
            print(f"   - {backend}")
        
        print("\n🎉 Você pode gerar dados agora!")
        print("   Execute: python generate_data_multi.py")
        
        if len(working_backends) > 1:
            print("\n💡 Dica:")
            print("   Você tem múltiplos backends funcionando!")
            print("   Escolha o melhor para seu caso:")
            print("   - OpenAI: Melhor qualidade, pago")
            print("   - Ollama Local: Gratuito, privado")
            print("   - Ollama Cloud: Bom equilíbrio, pago")
        
        return True
    else:
        print("❌ Nenhum backend está funcionando!")
        print("\n🔧 Configure pelo menos um backend:")
        print("\n   1. OpenAI:")
        print("      - pip install openai")
        print("      - Configure OPENAI_API_KEY no .env")
        print("\n   2. Ollama Local:")
        print("      - Instale: https://ollama.com/download")
        print("      - Execute: ollama serve")
        print("      - Baixe modelo: ollama pull llama3.1")
        print("\n   3. Ollama Cloud:")
        print("      - Configure OLLAMA_CLOUD_API_KEY no .env")
        
        return False

def main():
    """Execução principal"""
    print("\n🚀 Iniciando testes de conectividade...\n")
    
    try:
        success = test_all_backends()
        exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n⚠️ Testes cancelados pelo usuário")
        exit(1)

if __name__ == "__main__":
    main()
