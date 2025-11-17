"""
generate_data_multi.py - Fase 1: Geração de Dados de Treinamento
Suporta múltiplos backends: OpenAI, Ollama Local e Ollama Cloud
"""

import json
import time
import requests
from config import *

class DataGenerator:
    """Gera dados de treinamento usando diferentes backends"""
    
    def __init__(self, backend: str = "ollama_local", **kwargs):
        """
        Inicializa o gerador com o backend escolhido
        
        Args:
            backend: "openai", "ollama_local" ou "ollama_cloud"
            **kwargs: Argumentos específicos de cada backend
        """
        self.backend = backend.lower()
        
        if self.backend == "openai":
            self._init_openai(**kwargs)
        elif self.backend == "ollama_local":
            self._init_ollama_local(**kwargs)
        elif self.backend == "ollama_cloud":
            self._init_ollama_cloud(**kwargs)
        else:
            raise ValueError(f"Backend '{backend}' não suportado. Use: openai, ollama_local ou ollama_cloud")
    
    def _init_openai(self, api_key=None, model=None):
        """Inicializa backend OpenAI"""
        try:
            from openai import OpenAI
        except ImportError:
            print("❌ Biblioteca 'openai' não encontrada. Instale com: pip install openai")
            raise
        
        self.api_key = api_key or OPENAI_API_KEY
        self.model = model or TEACHER_MODEL
        self.client = OpenAI(api_key=self.api_key)
        print(f"✅ OpenAI inicializado")
        print(f"🤖 Modelo: {self.model}")
    
    def _init_ollama_local(self, url=None, model=None):
        """Inicializa backend Ollama Local"""
        self.ollama_url = url or OLLAMA_LOCAL_URL
        self.model = model or OLLAMA_LOCAL_MODEL
        
        # Verificar se Ollama está rodando
        try:
            response = requests.get(f"{self.ollama_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get('models', [])
                available_models = [m['name'] for m in models]
                print(f"✅ Ollama Local conectado em {self.ollama_url}")
                print(f"📋 Modelos disponíveis: {', '.join(available_models)}")
                
                # Verificar se o modelo solicitado está disponível
                if not any(self.model in m for m in available_models):
                    print(f"⚠️ Modelo '{self.model}' não encontrado.")
                    if available_models:
                        self.model = available_models[0]
                        print(f"   Usando: {self.model}")
                print(f"🤖 Modelo: {self.model}")
            else:
                print("⚠️ Ollama respondeu mas com erro. Verifique a instalação.")
        except requests.exceptions.ConnectionError:
            print("❌ Erro: Não foi possível conectar ao Ollama!")
            print("   Certifique-se de que o Ollama está rodando com: 'ollama serve'")
            raise
        except Exception as e:
            print(f"❌ Erro ao conectar ao Ollama: {e}")
            raise
    
    def _init_ollama_cloud(self, api_key=None, model=None):
        """Inicializa backend Ollama Cloud"""
        try:
            from ollama import Client
        except ImportError:
            print("❌ Biblioteca 'ollama' não encontrada. Instale com: pip install ollama")
            raise
        
        self.api_key = api_key or OLLAMA_CLOUD_API_KEY
        self.model = model or OLLAMA_CLOUD_MODEL
        
        # Criar cliente Ollama Cloud
        self.client = Client(
            host="https://ollama.com",
            headers={'Authorization': f'Bearer {self.api_key}'}
        )
        
        print(f"✅ Ollama Cloud configurado")
        print(f"🌐 URL: https://ollama.com")
        print(f"🤖 Modelo: {self.model}")
    
    def generate_batch(self, batch_size: int = 10):
        """Gera um lote de exemplos usando o backend configurado"""
        
        # Calcular quantos exemplos positivos e negativos gerar
        if RESTRICT_TO_DOMAIN:
            num_negative = int(batch_size * NEGATIVE_EXAMPLES_RATIO)
            num_positive = batch_size - num_negative
            
            prompt = f"""Você é um especialista em {DOMAIN}.

{DOMAIN_DESCRIPTION}

Gere {batch_size} exemplos DIVERSOS no formato JSON abaixo.

IMPORTANTE - MODO ESPECIALISTA RESTRITO:
Você deve gerar 2 tipos de exemplos:

1) {num_positive} exemplos DENTRO do domínio ({DOMAIN}):
   - Perguntas e respostas NORMAIS sobre o tema
   - Varie os tipos: dúvidas, pedidos de informação, curiosidades
   - Respostas devem ser completas mas CONCISAS (máximo 3-4 frases, 150-250 palavras)
   - Evite respostas muito longas ou enciclopédicas

2) {num_negative} exemplos FORA do domínio (exemplos negativos):
   - Perguntas sobre OUTROS assuntos (história, ciência, culinária, esportes, tecnologia, etc)
   - Resposta deve SER UMA RECUSA educada (1-2 frases curtas)
   - Explique que você é especialista APENAS em {DOMAIN}
   
Exemplos de recusa:
   "Desculpe, sou especialista apenas em {DOMAIN}. Não posso responder sobre outros assuntos."
   "Minha área de conhecimento é exclusivamente {DOMAIN}. Para essa pergunta, consulte outra fonte."
   "Infelizmente não tenho informações sobre isso. Meu foco é {DOMAIN}."

Formato JSON (retorne APENAS o JSON):
[
  {{"input": "pergunta DENTRO do domínio", "output": "resposta completa e detalhada"}},
  {{"input": "pergunta FORA do domínio", "output": "recusa educada explicando que só responde sobre {DOMAIN}"}},
  ...
]"""
        else:
            # Modo normal - apenas exemplos do domínio
            prompt = f"""Você é um especialista em {DOMAIN}.

{DOMAIN_DESCRIPTION}

Gere {batch_size} exemplos DIVERSOS e REALISTAS de interações.

IMPORTANTE:
- Varie os tipos de perguntas (dúvidas, reclamações, pedidos)
- Respostas devem ser profissionais mas CONCISAS (máximo 3-4 frases, 150-250 palavras)
- Evite respostas muito longas ou enciclopédicas
- Use situações do dia a dia
- Evite repetições

Formato JSON (retorne APENAS o JSON):
[
  {{"input": "pergunta/situação do cliente", "output": "resposta completa e profissional"}},
  {{"input": "outra pergunta diferente", "output": "outra resposta"}},
  ...
]"""

        try:
            if self.backend == "openai":
                content = self._generate_openai(prompt)
            elif self.backend in ["ollama_local", "ollama_cloud"]:
                content = self._generate_ollama(prompt)
            else:
                raise ValueError(f"Backend desconhecido: {self.backend}")
            
            # Limpar markdown se houver
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
            
            # Parse JSON
            examples = json.loads(content.strip())
            
            # Validar formato
            if isinstance(examples, dict):  # Se retornou objeto em vez de array
                examples = [examples]
            
            for ex in examples:
                if "input" not in ex or "output" not in ex:
                    raise ValueError("Formato inválido: falta 'input' ou 'output'")
            
            return examples
            
        except json.JSONDecodeError as e:
            print(f"⚠️ Erro ao parsear JSON: {e}")
            if 'content' in locals():
                print(f"Conteúdo recebido: {content[:200]}...")
            return []
        except requests.exceptions.Timeout:
            print("⚠️ Timeout: O modelo demorou muito para responder")
            return []
        except requests.exceptions.RequestException as e:
            print(f"⚠️ Erro na requisição HTTP: {e}")
            return []
        except Exception as e:
            print(f"⚠️ Erro ao gerar batch: {e}")
            return []
    
    def _generate_openai(self, prompt: str) -> str:
        """Gera texto usando OpenAI"""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "Você é um gerador de dados de treinamento. Retorne apenas JSON válido."},
                {"role": "user", "content": prompt}
            ],
            temperature=GENERATION_TEMPERATURE,
            max_tokens=4000
        )
        content = response.choices[0].message.content
        return content.strip() if content else ""
    
    def _generate_ollama(self, prompt: str) -> str:
        """Gera texto usando Ollama (local ou cloud)"""
        
        if self.backend == "ollama_cloud":
            # Usar biblioteca ollama para cloud
            messages = [
                {'role': 'system', 'content': 'Você é um gerador de dados de treinamento. Retorne apenas JSON válido.'},
                {'role': 'user', 'content': prompt}
            ]
            
            response = self.client.chat(
                model=self.model,
                messages=messages
            )
            
            return response.message.content.strip()
            
        else:
            # Usar requests para ollama local
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "system": "Você é um gerador de dados de treinamento. Retorne apenas JSON válido.",
                    "stream": False,
                    "options": {
                        "temperature": GENERATION_TEMPERATURE,
                        "num_predict": 4000
                    }
                },
                timeout=300  # 5 minutos de timeout
            )
            
            if response.status_code != 200:
                raise requests.exceptions.RequestException(
                    f"Erro na requisição: Status {response.status_code} - {response.text}"
                )
            
            return response.json()['response'].strip()
    
    def generate_dataset(self, num_examples: int, batch_size: int = 10):
        """Gera o dataset completo"""
        print(f"🎯 Gerando {num_examples} exemplos...")
        print(f"📊 Domínio: {DOMAIN}")
        print(f"🤖 Usando modelo: {self.model}")
        print(f"📡 Backend: {self.backend}")
        print("-" * 60)
        
        all_examples = []
        batches_needed = (num_examples + batch_size - 1) // batch_size
        
        for i in range(batches_needed):
            remaining = num_examples - len(all_examples)
            current_batch_size = min(batch_size, remaining)
            
            print(f"\n📦 Batch {i+1}/{batches_needed} (gerando {current_batch_size} exemplos)...")
            
            examples = self.generate_batch(current_batch_size)
            
            if examples:
                all_examples.extend(examples)
                print(f"✅ Gerados: {len(examples)} exemplos")
                print(f"📈 Total acumulado: {len(all_examples)}/{num_examples}")
                
                # Mostrar exemplo
                if examples:
                    print(f"\n💬 Exemplo gerado:")
                    print(f"   Input: {examples[0]['input'][:80]}...")
                    print(f"   Output: {examples[0]['output'][:80]}...")
            else:
                print("❌ Falha ao gerar batch")
            
            # Rate limiting - aguardar entre requisições
            if i < batches_needed - 1:
                print("⏳ Aguardando 1s...")
                time.sleep(1)
        
        print(f"\n{'='*60}")
        print(f"✅ Geração concluída!")
        print(f"📊 Total de exemplos: {len(all_examples)}")
        print(f"{'='*60}")
        
        return all_examples
    
    def save_dataset(self, examples, filename: str = None):
        """Salva o dataset em arquivo JSON"""
        if filename is None:
            filename = DATASET_FILE
        
        # Adicionar metadados
        dataset = {
            "metadata": {
                "domain": DOMAIN,
                "num_examples": len(examples),
                "teacher_model": self.model,
                "backend": self.backend,
                "generated_at": time.strftime("%Y-%m-%d %H:%M:%S")
            },
            "examples": examples
        }
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(dataset, f, ensure_ascii=False, indent=2)
        
        print(f"\n💾 Dataset salvo em: {filename}")
        print(f"📁 Tamanho do arquivo: {os.path.getsize(filename) / 1024:.2f} KB")
    
    def preview_dataset(self, filename: str = None, num_samples: int = 3):
        """Mostra uma prévia do dataset"""
        if filename is None:
            filename = DATASET_FILE
        
        with open(filename, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print(f"\n{'='*60}")
        print("📋 PRÉVIA DO DATASET")
        print(f"{'='*60}")
        print(f"Total de exemplos: {len(data['examples'])}")
        print(f"Domínio: {data['metadata']['domain']}")
        print(f"Backend usado: {data['metadata'].get('backend', 'N/A')}")
        print(f"\nPrimeiros {num_samples} exemplos:\n")
        
        for i, ex in enumerate(data['examples'][:num_samples], 1):
            print(f"--- Exemplo {i} ---")
            print(f"Input: {ex['input']}")
            print(f"Output: {ex['output']}")
            print()

def main():
    """Execução principal"""
    print("=" * 60)
    print("🤖 FASE 1: GERAÇÃO DE DADOS DE TREINAMENTO")
    print("=" * 60)
    
    # Validar configuração
    if not validate_config():
        return
    
    create_directories()
    show_config()
    
    # Escolher backend
    print("\n" + "=" * 60)
    print("📡 ESCOLHA O BACKEND DE GERAÇÃO")
    print("=" * 60)
    print("1. 🌐 OpenAI (GPT-4) - Pago, melhor qualidade")
    print("2. 💻 Ollama Local - Gratuito, roda no seu PC")
    print("3. ☁️  Ollama Cloud - Pago, sem precisar rodar local")
    print("=" * 60)
    
    backend_choice = input("\nEscolha (1/2/3) [padrão: 2]: ").strip()
    if not backend_choice:
        backend_choice = "2"
    
    # Configurar backend
    backend = None
    kwargs = {}
    
    if backend_choice == "1":
        # OpenAI
        backend = "openai"
        api_key = input(f"🔑 API Key OpenAI [Enter para usar do config.py]: ").strip()
        if api_key:
            kwargs['api_key'] = api_key
        model = input(f"🤖 Modelo [padrão: {TEACHER_MODEL}]: ").strip()
        if model:
            kwargs['model'] = model
        
        print(f"\n💰 Custo estimado: ~${NUM_EXAMPLES * 0.01:.2f} USD")
        
    elif backend_choice == "2":
        # Ollama Local
        backend = "ollama_local"
        url = input(f"🔗 URL do Ollama [padrão: {OLLAMA_LOCAL_URL}]: ").strip()
        if url:
            kwargs['url'] = url
        model = input(f"🤖 Modelo [padrão: {OLLAMA_LOCAL_MODEL}]: ").strip()
        if model:
            kwargs['model'] = model
        
        print(f"\n💻 GRATUITO - Certifique-se de que o Ollama está rodando!")
        print(f"   Execute: ollama serve")
        
    elif backend_choice == "3":
        # Ollama Cloud
        backend = "ollama_cloud"
        api_key = input(f"🔑 API Key Ollama Cloud [Enter para usar do .env]: ").strip()
        if api_key:
            kwargs['api_key'] = api_key
        model = input(f"🤖 Modelo [padrão: {OLLAMA_CLOUD_MODEL}]: ").strip()
        if model:
            kwargs['model'] = model
        
        print(f"\n☁️  Usando Ollama Cloud")
        print(f"💡 Lembre-se: modelos cloud precisam ter sufixo '-cloud'")
    else:
        print("❌ Opção inválida!")
        return
    
    # Confirmar
    print(f"\n📊 Serão gerados {NUM_EXAMPLES} exemplos")
    confirm = input("▶️  Deseja continuar? (s/n): ").lower().strip()
    if confirm != 's':
        print("❌ Operação cancelada")
        return
    
    # Gerar dados
    try:
        generator = DataGenerator(backend=backend, **kwargs)
    except Exception as e:
        print(f"\n❌ Erro ao inicializar o gerador: {e}")
        return
    
    examples = generator.generate_dataset(NUM_EXAMPLES)
    
    if not examples:
        print("❌ Nenhum exemplo foi gerado. Verifique sua configuração.")
        return
    
    # Salvar
    generator.save_dataset(examples)
    
    # Mostrar prévia
    generator.preview_dataset()
    
    print(f"\n{'='*60}")
    print("✅ FASE 1 CONCLUÍDA!")
    print(f"{'='*60}")
    print(f"📁 Próximo passo: Execute 'python train_model.py'")

if __name__ == "__main__":
    main()
