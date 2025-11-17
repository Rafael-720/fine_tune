"""
generate_data.py - Fase 1: Geração de Dados de Treinamento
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
            response = requests.get(f"{self.ollama_url}/api/tags")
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
    
    def _init_ollama_cloud(self, api_key=None, url=None, model=None):
        """Inicializa backend Ollama Cloud"""
        self.api_key = api_key or OLLAMA_CLOUD_API_KEY
        self.ollama_url = url or OLLAMA_CLOUD_URL
        self.model = model or OLLAMA_LOCAL_MODEL
        
        print(f"✅ Ollama Cloud configurado")
        print(f"🌐 URL: {self.ollama_url}")
        print(f"🤖 Modelo: {self.model}")
    
    def generate_batch(self, batch_size: int = 10):
        """Gera um lote de exemplos usando o backend configurado"""
        prompt = f"""Você é um especialista em {DOMAIN}.

{DOMAIN_DESCRIPTION}

Gere {batch_size} exemplos DIVERSOS e REALISTAS de interações.

IMPORTANTE:
- Varie os tipos de perguntas (dúvidas, reclamações, pedidos)
- Respostas devem ser profissionais e detalhadas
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
        return response.choices[0].message.content.strip()
    
    def _generate_ollama(self, prompt: str) -> str:
        """Gera texto usando Ollama (local ou cloud)"""
        headers = {}
        
        # Adicionar autenticação para Ollama Cloud
        if self.backend == "ollama_cloud":
            headers["Authorization"] = f"Bearer {self.api_key}"
        
        response = requests.post(
            f"{self.ollama_url}/api/generate",
            headers=headers,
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
            
            # Rate limiting - aguardar entre requisições (dar tempo para o modelo processar)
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
                "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "generator": "Ollama Local"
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
        print(f"\nPrimeiros {num_samples} exemplos:\n")
        
        for i, ex in enumerate(data['examples'][:num_samples], 1):
            print(f"--- Exemplo {i} ---")
            print(f"Input: {ex['input']}")
            print(f"Output: {ex['output']}")
            print()

def main():
    """Execução principal"""
    print("=" * 60)
    print("🤖 FASE 1: GERAÇÃO DE DADOS DE TREINAMENTO (OLLAMA LOCAL)")
    print("=" * 60)
    
    # Validar configuração
    if not validate_config():
        return
    
    create_directories()
    show_config()
    
    # Configuração do Ollama
    ollama_url = input("\n🔗 URL do Ollama (padrão: http://localhost:11434): ").strip()
    if not ollama_url:
        ollama_url = "http://localhost:11434"
    
    model_name = input("🤖 Modelo do Ollama (padrão: llama3.1): ").strip()
    if not model_name:
        model_name = "llama3.1"
    
    # Confirmar com usuário
    print(f"\n📊 Serão gerados {NUM_EXAMPLES} exemplos")
    print(f"� Usando Ollama local - GRATUITO!")
    print(f"⚠️  Certifique-se de que o Ollama está rodando")
    
    confirm = input("\n▶️  Deseja continuar? (s/n): ").lower().strip()
    if confirm != 's':
        print("❌ Operação cancelada")
        return
    
    # Gerar dados
    try:
        generator = DataGenerator(ollama_url=ollama_url, model=model_name)
    except Exception:
        print("\n❌ Não foi possível inicializar o gerador.")
        print("   Verifique se o Ollama está rodando com: 'ollama serve'")
        print("   E se o modelo está instalado com: 'ollama pull llama3.1'")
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
