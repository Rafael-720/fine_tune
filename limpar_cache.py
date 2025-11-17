"""
Script para limpar cache do HuggingFace Datasets que está ocupando disco
"""
import os
import shutil
from pathlib import Path

# Caminhos de cache do datasets
cache_paths = [
    Path.home() / ".cache" / "huggingface" / "datasets",
    Path(os.getcwd()) / ".cache",
    Path(os.getcwd()) / "cache",
]

total_freed = 0

for cache_path in cache_paths:
    if cache_path.exists():
        # Calcular tamanho
        size = sum(f.stat().st_size for f in cache_path.rglob('*') if f.is_file())
        size_gb = size / (1024**3)
        
        print(f"\n📁 Encontrado: {cache_path}")
        print(f"   Tamanho: {size_gb:.2f} GB")
        
        if size_gb > 0.1:  # Se tiver mais de 100MB
            response = input(f"   Apagar? (s/n): ")
            if response.lower() == 's':
                shutil.rmtree(cache_path)
                print(f"   ✅ Apagado! Liberado {size_gb:.2f} GB")
                total_freed += size_gb
            else:
                print(f"   ⏭️  Pulado")

print(f"\n✅ Total liberado: {total_freed:.2f} GB")
