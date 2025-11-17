"""
deploy_model.py - Fase 4: Deploy e Uso do Modelo
Scripts para usar seu modelo em produção
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Optional
import time
from config import OUTPUT_MODEL_DIR, DOMAIN

class ModelAPI:
    """API simples para usar o modelo"""
    
    def __init__(self, model_path: str = OUTPUT_MODEL_DIR):
        """Inicializa a API com o modelo treinado"""
        print(f"🚀 Inicializando API do modelo...")
        print(f"📦 Carregando de: {model_path}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        self.model.eval()  # Modo de inferência
        
        print("✅ API pronta!")
    
    def chat(self, 
             message: str, 
             max_length: int = 256,
             temperature: float = 0.7) -> str:
        """
        Interface de chat simples
        
        Args:
            message: Mensagem do usuário
            max_length: Tamanho máximo da resposta
            temperature: Criatividade (0.1=focado, 1.0=criativo)
        
        Returns:
            Resposta do modelo
        """
        prompt = f"""<|system|>
Você é um assistente especializado em {DOMAIN}.
<|user|>
{message}
<|assistant|>
"""
        
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        
        start_time = time.time()
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                temperature=temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id
            )
        
        inference_time = time.time() - start_time
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extrair resposta
        if "<|assistant|>" in response:
            response = response.split("<|assistant|>")[-1].strip()
        
        return {
            "response": response,
            "inference_time": inference_time
        }

# ========================================
# EXEMPLO 1: API REST COM FLASK
# ========================================

def create_flask_api():
    """Cria uma API REST com Flask"""
    
    try:
        from flask import Flask, request, jsonify
    except ImportError:
        print("❌ Flask não instalado. Execute: pip install flask")
        return None
    
    app = Flask(__name__)
    api = ModelAPI()
    
    @app.route('/chat', methods=['POST'])
    def chat():
        """Endpoint de chat"""
        data = request.json
        message = data.get('message', '')
        
        if not message:
            return jsonify({"error": "Mensagem vazia"}), 400
        
        result = api.chat(
            message=message,
            max_length=data.get('max_length', 256),
            temperature=data.get('temperature', 0.7)
        )
        
        return jsonify(result)
    
    @app.route('/health', methods=['GET'])
    def health():
        """Endpoint de saúde"""
        return jsonify({"status": "ok", "model": "loaded"})
    
    print("""
╔════════════════════════════════════════════════════════════╗
║                    🌐 API REST PRONTA                      ║
╚════════════════════════════════════════════════════════════╝

🚀 Para iniciar o servidor:
   python deploy_model.py --mode flask

📡 Endpoints:
   POST /chat     - Enviar mensagem
   GET  /health   - Verificar status

📝 Exemplo de uso com curl:
   curl -X POST http://localhost:5000/chat \\
        -H "Content-Type: application/json" \\
        -d '{"message": "Como funciona a troca?"}'

📝 Exemplo com Python:
   import requests
   response = requests.post(
       'http://localhost:5000/chat',
       json={'message': 'Olá!'}
   )
   print(response.json())
    """)
    
    return app

# ========================================
# EXEMPLO 2: CHATBOT DE TERMINAL
# ========================================

def run_terminal_chatbot():
    """Chatbot interativo no terminal"""
    print("""
╔════════════════════════════════════════════════════════════╗
║                  💬 CHATBOT INTERATIVO                     ║
╚════════════════════════════════════════════════════════════╝
    """)
    
    api = ModelAPI()
    
    print(f"Domínio: {DOMAIN}")
    print("Digite 'sair' para encerrar\n")
    print("-" * 60)
    
    while True:
        try:
            user_input = input("\n👤 Você: ").strip()
            
            if user_input.lower() in ['sair', 'exit', 'quit']:
                print("\n👋 Até logo!")
                break
            
            if not user_input:
                continue
            
            print("🤖 Pensando...")
            result = api.chat(user_input)
            
            print(f"\n🤖 Assistente: {result['response']}")
            print(f"⏱️  Tempo: {result['inference_time']:.2f}s")
            
        except KeyboardInterrupt:
            print("\n\n👋 Até logo!")
            break
        except Exception as e:
            print(f"\n❌ Erro: {e}")

# ========================================
# EXEMPLO 3: INTEGRAÇÃO COM GRADIO
# ========================================

def create_gradio_interface():
    """Cria interface web com Gradio"""
    
    try:
        import gradio as gr
    except ImportError:
        print("❌ Gradio não instalado. Execute: pip install gradio")
        return None
    
    api = ModelAPI()
    
    def chat_gradio(message, max_length, temperature):
        """Função para interface Gradio"""
        result = api.chat(message, int(max_length), float(temperature))
        return result['response'], f"⏱️ {result['inference_time']:.2f}s"
    
    interface = gr.Interface(
        fn=chat_gradio,
        inputs=[
            gr.Textbox(label="Sua mensagem", placeholder="Digite aqui..."),
            gr.Slider(50, 512, value=256, label="Tamanho máximo da resposta"),
            gr.Slider(0.1, 1.0, value=0.7, label="Temperatura (criatividade)")
        ],
        outputs=[
            gr.Textbox(label="Resposta"),
            gr.Textbox(label="Tempo de inferência")
        ],
        title=f"🤖 Assistente - {DOMAIN}",
        description="Seu modelo especializado em ação!",
        examples=[
            ["Como funciona a troca?", 256, 0.7],
            ["Qual o prazo de entrega?", 256, 0.7],
            ["Vocês aceitam cartão?", 256, 0.7]
        ]
    )
    
    print("""
╔════════════════════════════════════════════════════════════╗
║                   🎨 INTERFACE GRADIO                      ║
╚════════════════════════════════════════════════════════════╝

🚀 Iniciando servidor web...
🌐 Acesse: http://localhost:7860
    """)
    
    return interface

# ========================================
# EXEMPLO 4: SCRIPT PYTHON SIMPLES
# ========================================

def simple_usage_example():
    """Exemplo simples de uso em Python"""
    code = '''
# exemplo_uso.py - Como usar o modelo no seu código

from deploy_model import ModelAPI

# Inicializar modelo
api = ModelAPI()

# Fazer uma pergunta
resultado = api.chat("Como funciona a troca?")
print(resultado['response'])

# Com parâmetros customizados
resultado = api.chat(
    message="Qual o prazo de entrega?",
    max_length=150,
    temperature=0.5
)
print(f"Resposta: {resultado['response']}")
print(f"Tempo: {resultado['inference_time']:.2f}s")

# Múltiplas perguntas
perguntas = [
    "Vocês aceitam cartão?",
    "Como rastrear pedido?",
    "Política de devolução?"
]

for pergunta in perguntas:
    resultado = api.chat(pergunta)
    print(f"P: {pergunta}")
    print(f"R: {resultado['response']}\\n")
'''
    
    print("=" * 60)
    print("📝 EXEMPLO DE USO EM PYTHON")
    print("=" * 60)
    print(code)
    
    # Salvar exemplo
    with open("exemplo_uso.py", 'w', encoding='utf-8') as f:
        f.write(code)
    print("💾 Exemplo salvo em: exemplo_uso.py")

# ========================================
# MENU PRINCIPAL
# ========================================

def main():
    """Menu principal de deploy"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Deploy do modelo")
    parser.add_argument('--mode', choices=['flask', 'terminal', 'gradio', 'example'],
                       help='Modo de execução')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("🚀 DEPLOY DO MODELO")
    print("=" * 60)
    
    if args.mode == 'flask':
        app = create_flask_api()
        if app:
            app.run(host='0.0.0.0', port=5000, debug=False)
    
    elif args.mode == 'terminal':
        run_terminal_chatbot()
    
    elif args.mode == 'gradio':
        interface = create_gradio_interface()
        if interface:
            interface.launch(share=False)
    
    elif args.mode == 'example':
        simple_usage_example()
    
    else:
        # Menu interativo
        print("\nEscolha o modo de deploy:")
        print("1. 🌐 API REST (Flask)")
        print("2. 💬 Chatbot Terminal")
        print("3. 🎨 Interface Web (Gradio)")
        print("4. 📝 Ver exemplo de código")
        
        choice = input("\nOpção (1/2/3/4): ").strip()
        
        if choice == "1":
            app = create_flask_api()
            if app:
                app.run(host='0.0.0.0', port=5000, debug=False)
        elif choice == "2":
            run_terminal_chatbot()
        elif choice == "3":
            interface = create_gradio_interface()
            if interface:
                interface.launch(share=False)
        elif choice == "4":
            simple_usage_example()
        else:
            print("❌ Opção inválida")

if __name__ == "__main__":
    main()
