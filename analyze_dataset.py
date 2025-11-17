import json

# Carregar dataset
with open('data/training_dataset.json', encoding='utf-8') as f:
    data = json.load(f)

total = len(data['examples'])
positivos = sum(1 for ex in data['examples'] if 'desculpe' not in ex['output'].lower() and 'infelizmente' not in ex['output'].lower() and 'minha área' not in ex['output'].lower())
negativos = total - positivos

print(f"Total de exemplos: {total}")
print(f"Exemplos positivos (responde): {positivos}")
print(f"Exemplos negativos (recusa): {negativos}")
print(f"Proporção de negativos: {negativos/total*100:.1f}%")

# Verificar tamanho médio
avg_input = sum(len(ex['input']) for ex in data['examples']) / total
avg_output = sum(len(ex['output']) for ex in data['examples']) / total

print(f"\nTamanho médio:")
print(f"  Input: {avg_input:.0f} caracteres")
print(f"  Output: {avg_output:.0f} caracteres")

# Verificar se há respostas muito longas
longas = [ex for ex in data['examples'] if len(ex['output']) > 2000]
print(f"\nRespostas muito longas (>2000 chars): {len(longas)}")
if longas:
    for ex in longas[:3]:
        print(f"  - {ex['input'][:60]}... ({len(ex['output'])} chars)")
