"""
fix_tokenizer.py
src klasoründen calistir: python fix_tokenizer.py
"""
import pickle
from preprocess import load_and_preprocess

print("Veri isleniyor ve tokenizer yeniden kaydediliyor...")
load_and_preprocess()
print("Tamamlandi!")