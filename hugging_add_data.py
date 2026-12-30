from datasets import load_dataset

dataset = load_dataset(
    "HuggingFaceFW/fineweb-edu",
    name="sample-10BT",
    split="train",
    streaming=True
)

dataset = dataset.shuffle(seed=42, buffer_size=100)

train_count = 0
val_count = 0
documents = 0

with open(r"data\splits\hugging_clean.txt", "w", encoding="utf-8") as train, \
     open(r"data\splits\hugging_val.txt", "w", encoding="utf-8") as val:

    print("Starting download...", flush=True)

    for row in dataset:

        text = row["text"].strip()

        if not text:
            continue

        if train_count < 1_000_000:
            train.write(text + "\n\n")
            train_count += len(text)

        elif val_count < 100_000:
            val.write(text + "\n\n")
            val_count += len(text)

        documents += 1

        if documents % 10 == 0:
            print(
                f"Documents: {documents} | "
                f"Train: {train_count} | "
                f"Validation: {val_count}",
                flush=True
            )

        if train_count >= 1_000_000 and val_count >= 100_000:
            break

print("\nDownload completed!")
print("Training characters:", train_count)
print("Validation characters:", val_count)