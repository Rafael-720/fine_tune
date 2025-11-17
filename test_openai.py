"""
test_openai.py - Testa conexão com OpenAI
Execute antes de gerar dados para garantir que está tudo funcionando
"""

from config import OPENAI_API_KEY, TEACHER_MODEL

def test_openai():
    """Testa se a OpenAI está respondendo"""
    
    print("=" * 60)
    print("🧪 TESTE DE CONEXÃO - OPENAI")
    print("=" * 60)
    
    # 1. Verificar configurações
    print("\n📋 Verificando configurações...")
    
    if not OPENAI_API_KEY:
        print("❌ OPENAI_API_KEY não configurada no .env")
        print("\n🔧 Soluções:")
        print("   1. Obtenha uma chave em: https://platform.openai.com/api-keys")
        print("   2. Configure no arquivo .env: OPENAI_API_KEY=sk-...")
        return False
    
    # Verificar se não é a chave de exemplo
    if OPENAI_API_KEY == "sk-sua-chave-aqui":
        print("❌ Você ainda está usando a chave de exemplo!")
        print("   Configure sua chave real no .env")
        return False
    
    # Mascarar a chave
    masked_key = OPENAI_API_KEY[:10] + "..." + OPENAI_API_KEY[-10:] if len(OPENAI_API_KEY) > 20 else "***"
    print(f"✅ API Key: {masked_key}")
    print(f"✅ Modelo: {TEACHER_MODEL}")
    
    # 2. Tentar importar a biblioteca
    print("\n📦 Verificando biblioteca openai...")
    
    try:
        from openai import OpenAI
        print("✅ Biblioteca 'openai' instalada")
    except ImportError:
        print("❌ Biblioteca 'openai' não encontrada!")
        print("\n🔧 Para instalar:")
        print("   pip install openai")
        return False
    
    # 3. Testar conexão
    print(f"\n🔌 Testando conexão com OpenAI...")
    
    try:
        client = OpenAI(api_key=OPENAI_API_KEY)
        
        print(f"📤 Enviando requisição de teste...")
        print(f"   Modelo: {TEACHER_MODEL}")
        print(f"   Prompt: 'Diga apenas olá'")
        
        response = client.chat.completions.create(
            model=TEACHER_MODEL,
            messages=[
                {"role": "system", "content": "Você é um assistente conciso."},
                {"role": "user", "content": "Diga apenas 'olá' em português."}
            ],
            max_tokens=10,
            temperature=0.5
        )
        
        # 4. Verificar resposta
        if response.choices and len(response.choices) > 0:
            message = response.choices[0].message.content
            
            print(f"\n📥 Resposta recebida!")
            print(f"   Resposta da IA: '{message.strip()}'")
            
            # Mostrar informações sobre uso
            if response.usage:
                print(f"\n📊 Uso de tokens:")
                print(f"   Prompt: {response.usage.prompt_tokens} tokens")
                print(f"   Resposta: {response.usage.completion_tokens} tokens")
                print(f"   Total: {response.usage.total_tokens} tokens")
                
                # Estimar custo aproximado
                if TEACHER_MODEL == "gpt-4o-mini":
                    # Preços aproximados (podem variar)
                    cost_input = (response.usage.prompt_tokens / 1_000_000) * 0.15
                    cost_output = (response.usage.completion_tokens / 1_000_000) * 0.60
                    total_cost = cost_input + cost_output
                    print(f"   Custo estimado: ${total_cost:.6f}")
                elif TEACHER_MODEL == "gpt-4o":
                    cost_input = (response.usage.prompt_tokens / 1_000_000) * 2.50
                    cost_output = (response.usage.completion_tokens / 1_000_000) * 10.00
                    total_cost = cost_input + cost_output
                    print(f"   Custo estimado: ${total_cost:.6f}")
            
            print("\n" + "=" * 60)
            print("✅ OPENAI ESTÁ FUNCIONANDO!")
            print("=" * 60)
            print("\n🎉 Tudo pronto para gerar dados!")
            print("   Execute: python generate_data_multi.py")
            
            # Avisar sobre créditos
            print("\n💰 Lembre-se:")
            print("   - Verifique seus créditos em: https://platform.openai.com/usage")
            print("   - Gerar dados consome créditos da API")
            return True
        else:
            print("\n⚠️ Resposta vazia da API")
            return False
            
    except Exception as e:
        error_msg = str(e).lower()
        
        if "invalid" in error_msg and "api" in error_msg:
            print("\n❌ API KEY INVÁLIDA")
            print("   A chave configurada não é válida")
            print("\n🔧 Soluções:")
            print("   1. Verifique se copiou a chave completa")
            print("   2. Gere uma nova chave em: https://platform.openai.com/api-keys")
            print("   3. Configure no .env: OPENAI_API_KEY=sk-...")
            
        elif "quota" in error_msg or "insufficient" in error_msg:
            print("\n❌ CRÉDITOS INSUFICIENTES")
            print("   Sua conta OpenAI não tem créditos")
            print("\n🔧 Soluções:")
            print("   1. Adicione créditos em: https://platform.openai.com/billing")
            print("   2. Ou use Ollama Local (gratuito)")
            
        elif "rate" in error_msg:
            print("\n⚠️ LIMITE DE TAXA EXCEDIDO")
            print("   Você fez muitas requisições")
            print("\n🔧 Aguarde alguns segundos e tente novamente")
            
        elif "model" in error_msg and "does not exist" in error_msg:
            print(f"\n❌ MODELO '{TEACHER_MODEL}' NÃO ENCONTRADO")
            print("\n🔧 Modelos válidos:")
            print("   - gpt-4o-mini (recomendado)")
            print("   - gpt-4o")
            print("   - gpt-3.5-turbo")
            print("\n   Configure no .env: TEACHER_MODEL=gpt-4o-mini")
            
        else:
            print(f"\n❌ ERRO: {e}")
            
        return False

def main():
    """Execução principal"""
    try:
        success = test_openai()
        
        if success:
            print("\n💡 Dica:")
            print("   Monitore seus gastos regularmente!")
            exit(0)
        else:
            print("\n⚠️ Configure a OpenAI corretamente antes de continuar")
            exit(1)
            
    except KeyboardInterrupt:
        print("\n\n⚠️ Teste cancelado pelo usuário")
        exit(1)

if __name__ == "__main__":
    main()
