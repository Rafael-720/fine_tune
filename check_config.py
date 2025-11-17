"""
check_config.py - Verifica se o .env está configurado corretamente
Execute antes de gerar dados para validar tudo
"""

import os
from pathlib import Path

def check_env_file():
    """Verifica se o arquivo .env existe"""
    if not Path('.env').exists():
        print("❌ Arquivo .env não encontrado!")
        print("\n📋 Crie o arquivo .env:")
        print("   1. Copie .env.example para .env")
        print("   2. Edite o .env com suas configurações")
        print("\nComando:")
        print("   copy .env.example .env")
        return False
    print("✅ Arquivo .env encontrado")
    return True

def check_dotenv_installed():
    """Verifica se python-dotenv está instalado"""
    try:
        import dotenv
        print("✅ python-dotenv instalado")
        return True
    except ImportError:
        print("❌ python-dotenv não instalado!")
        print("\n📦 Instale com:")
        print("   pip install python-dotenv")
        return False

def load_and_check_config():
    """Carrega e valida as configurações"""
    try:
        from config import (
            DOMAIN, DOMAIN_DESCRIPTION, NUM_EXAMPLES,
            OPENAI_API_KEY, OLLAMA_CLOUD_API_KEY,
            OLLAMA_LOCAL_URL, OLLAMA_LOCAL_MODEL
        )
        
        print("\n" + "="*60)
        print("⚙️  CONFIGURAÇÕES CARREGADAS")
        print("="*60)
        
        # Domínio
        print(f"\n🎯 TEMA DO TREINAMENTO:")
        if DOMAIN:
            print(f"   ✅ Domínio: {DOMAIN}")
        else:
            print(f"   ❌ Domínio não configurado no .env")
            
        if DOMAIN_DESCRIPTION:
            desc_preview = DOMAIN_DESCRIPTION[:100].replace('\n', ' ')
            print(f"   ✅ Descrição: {desc_preview}...")
        else:
            print(f"   ⚠️  Descrição vazia (recomendado preencher)")
        
        # Exemplos
        print(f"\n📊 GERAÇÃO DE DADOS:")
        print(f"   ✅ Número de exemplos: {NUM_EXAMPLES}")
        
        # APIs
        print(f"\n🔑 CREDENCIAIS:")
        
        # OpenAI
        if OPENAI_API_KEY:
            masked = OPENAI_API_KEY[:10] + "..." + OPENAI_API_KEY[-10:] if len(OPENAI_API_KEY) > 20 else "***"
            print(f"   ✅ OpenAI: {masked}")
        else:
            print(f"   ⚠️  OpenAI: Não configurada (ok se não for usar)")
        
        # Ollama Cloud
        if OLLAMA_CLOUD_API_KEY:
            masked = OLLAMA_CLOUD_API_KEY[:10] + "..." + OLLAMA_CLOUD_API_KEY[-10:] if len(OLLAMA_CLOUD_API_KEY) > 20 else "***"
            print(f"   ✅ Ollama Cloud: {masked}")
        else:
            print(f"   ⚠️  Ollama Cloud: Não configurada (ok se não for usar)")
        
        # Ollama Local
        print(f"   ℹ️  Ollama Local: {OLLAMA_LOCAL_URL} (modelo: {OLLAMA_LOCAL_MODEL})")
        
        print("\n" + "="*60)
        
        # Validações críticas
        issues = []
        if not DOMAIN:
            issues.append("❌ DOMAIN não configurado no .env")
        
        if not OPENAI_API_KEY and not OLLAMA_CLOUD_API_KEY:
            issues.append("⚠️  Nenhuma API configurada (configure ao menos OpenAI ou Ollama Cloud, ou use Ollama Local)")
        
        if issues:
            print("\n⚠️  ATENÇÃO:")
            for issue in issues:
                print(f"   {issue}")
            print()
        
        return len(issues) == 0 or (len(issues) == 1 and "API" in issues[0])
        
    except Exception as e:
        print(f"\n❌ Erro ao carregar configurações: {e}")
        return False

def check_ollama_local():
    """Verifica se Ollama local está rodando"""
    try:
        import requests
        from config import OLLAMA_LOCAL_URL
        
        print(f"\n🔍 Verificando Ollama Local em {OLLAMA_LOCAL_URL}...")
        response = requests.get(f"{OLLAMA_LOCAL_URL}/api/tags", timeout=3)
        
        if response.status_code == 200:
            models = response.json().get('models', [])
            model_names = [m['name'] for m in models]
            print(f"✅ Ollama Local conectado!")
            print(f"📋 Modelos disponíveis: {', '.join(model_names)}")
            return True
        else:
            print(f"⚠️  Ollama respondeu mas com erro (status {response.status_code})")
            return False
            
    except ImportError:
        print("⚠️  Biblioteca 'requests' não instalada (pip install requests)")
        return False
    except Exception as e:
        print(f"⚠️  Ollama Local não está rodando")
        print(f"   Para usar Ollama Local, execute: ollama serve")
        return False

def main():
    """Execução principal"""
    print("="*60)
    print("🔍 VERIFICAÇÃO DE CONFIGURAÇÃO")
    print("="*60)
    
    all_ok = True
    
    # 1. Verificar .env
    if not check_env_file():
        all_ok = False
        return
    
    # 2. Verificar python-dotenv
    if not check_dotenv_installed():
        all_ok = False
        return
    
    # 3. Carregar e validar configs
    if not load_and_check_config():
        all_ok = False
    
    # 4. Verificar Ollama Local (opcional)
    check_ollama_local()
    
    # Resultado final
    print("\n" + "="*60)
    if all_ok:
        print("✅ CONFIGURAÇÃO VÁLIDA!")
        print("="*60)
        print("\n🚀 Pronto para gerar dados:")
        print("   python generate_data_multi.py")
    else:
        print("⚠️  CONFIGURE O .env ANTES DE CONTINUAR")
        print("="*60)
        print("\n📝 Passos:")
        print("   1. Copie: copy .env.example .env")
        print("   2. Edite: notepad .env")
        print("   3. Configure DOMAIN e suas credenciais")
        print("   4. Execute novamente: python check_config.py")

if __name__ == "__main__":
    main()
