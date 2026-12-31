from main_tokenizer import BPETokinizer
import time

start=time.perf_counter()

tok=BPETokinizer()

print("Reading...",flush=True)


with open(r"data\splits\train_clean.txt","r",encoding="utf-8") as f:
    data1=f.read()

with open(r"data\splits\hugging_clean.txt","r",encoding="utf-8") as f:
    data2=f.read()

data=data1 + "\n" + data2

tok.train(data,5000)

print("Actual vocabulary size:", len(tok.vocab))
print("Total merges:", len(tok.merges))

tok.save("token_train_5000.json")

print("Training completed...")

print("Time taken: ",time.perf_counter()-start)

