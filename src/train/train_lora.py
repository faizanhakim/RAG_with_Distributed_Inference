import os
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import BitsAndBytesConfig

BASE_LLM = os.getenv("BASE_LLM", "meta-llama/Llama-3.2-3B-Instruct")
OUT_DIR = os.getenv("LORA_ADAPTER_DIR", "data/adapters/lora_adapter")

def format_example(ex):
    # Simple instruction formatting; adjust to your dataset format
    instruction = ex.get("instruction", "")
    context = ex.get("context", "")
    response = ex.get("response", "")

    prompt = f"""### Instruction:
{instruction}
### Context:
{context}
### Response:
{response}"""
    return {"text": prompt}

def main():
    assert torch.cuda.is_available(), "GPU required for this training flow."

    ds = load_dataset("databricks/databricks-dolly-15k", split="train[:2000]")  # small subset for project
    ds = ds.map(format_example, remove_columns=ds.column_names)

    tokenizer = AutoTokenizer.from_pretrained(BASE_LLM, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=512)

    tok = ds.map(tokenize, batched=True, remove_columns=["text"])

    # 4-bit load for training efficiency
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        BASE_LLM,
        quantization_config=bnb_cfg,
        device_map="auto",
    )

    model.gradient_checkpointing_enable()
    model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]  # typical for Llama-family
    )

    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir="data/checkpoints",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        num_train_epochs=1,
        learning_rate=2e-4,
        logging_steps=25,
        save_steps=200,
        fp16=True,
        report_to="none",
    )

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tok,
        data_collator=collator,
    )

    trainer.train()

    # Save adapter only (small + clean for inference)
    os.makedirs(OUT_DIR, exist_ok=True)
    model.save_pretrained(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)

    print(f"Saved LoRA adapter to: {OUT_DIR}")

if __name__ == "__main__":
    main()