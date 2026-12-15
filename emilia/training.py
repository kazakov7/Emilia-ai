"""QLoRA training with verified Trainer checkpoints and adapter reload."""
from dataclasses import asdict, replace
import gc
import json
import math
from pathlib import Path
import subprocess
import sys

from .baseline import checksum, spec_for
from .runtime import Generator, environment
from .training_data import collate, load_cases, prepare_examples
from .tutor import Tutor, load_default_cards

CHECKPOINT_FILES = ("adapter_config.json", "adapter_model.safetensors", "optimizer.pt",
                    "scheduler.pt", "rng_state.pth", "trainer_state.json")


def run_training(root, *, smoke):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.27.1",
                    "kiwipiepy==0.26.0", "peft==0.21.2", "bitsandbytes==0.51.0",
                    "accelerate==1.15.0"], check=True, timeout=480)
    import torch
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the QLoRA trial")
    set_seed(42)
    job = json.loads((root / "job-spec.json").read_text())
    if root.parent != Path("/kaggle/working/emilia"):
        raise ValueError(f"Unexpected Kaggle output directory: {root.parent}")
    split = root / "data/training/targeted-cases.tsv"
    cases = load_cases(split, json.loads((root / "job-prompts.json").read_text()))
    spec = replace(spec_for("gemma-tutor"), cuda_fp32_compute=True)
    generator = Generator(replace(spec, adapter=None))
    generator.load()
    processor = generator.tokenizer
    tokenizer = processor.tokenizer
    prepared = list(prepare_examples(cases, processor, tokenizer, max_length=1024))
    for row, features in prepared:
        target = tokenizer.decode([token for token in features["labels"] if token != -100],
                                  skip_special_tokens=True)
        if target != row["answer"]:
            raise ValueError(f"Mounted tokenizer changed target for {row['family_id']}")
    train_rows = []
    for task in ("C", "G"):
        matching = [f for row, f in prepared if row["split"] == "train" and row["task"] == task]
        train_rows.extend(matching[:4] if smoke else matching)
    validation = [row for row in cases if row["split"] == "validation"]
    val_features = [f for row, f in prepared if row["split"] == "validation"]
    if len(train_rows) != (8 if smoke else 32) or len(val_features) != 8:
        raise ValueError("Unexpected number of training or validation rows")
    print("Prepared and verified", len(prepared), "examples on the mounted Gemma tokenizer", flush=True)

    base = prepare_model_for_kbit_training(generator.model, use_gradient_checkpointing=True,
                                           gradient_checkpointing_kwargs={"use_reentrant": False})
    model = PeftModel.from_pretrained(base, spec.adapter, is_trainable=True)
    generator.model = None
    model.config.use_cache = False
    model.is_parallelizable = True
    model.model_parallel = True
    parameters = {name: value for name, value in model.named_parameters() if value.requires_grad}
    if not parameters or any("lora_" not in name or value.dtype != torch.float32
                             for name, value in parameters.items()):
        raise ValueError("Expected trainable FP32 LoRA parameters only")
    trainable = sum(value.numel() for value in parameters.values())

    output = root.parent / ("training-smoke" if smoke else "training")
    output.mkdir(exist_ok=False)
    checkpoint_interval = 1 if smoke else 4
    args = TrainingArguments(
        output_dir=str(output), num_train_epochs=1, per_device_train_batch_size=1,
        per_device_eval_batch_size=1, prediction_loss_only=True,
        gradient_accumulation_steps=4, learning_rate=5e-5, lr_scheduler_type="constant",
        optim="paged_adamw_8bit", fp16=False, bf16=False, seed=42, data_seed=42,
        save_strategy="steps", save_steps=checkpoint_interval, save_total_limit=2,
        logging_steps=1, logging_nan_inf_filter=False,
        eval_strategy="no" if smoke else "steps", eval_steps=checkpoint_interval,
        load_best_model_at_end=not smoke, metric_for_best_model="eval_loss", greater_is_better=False,
        report_to="none", remove_unused_columns=False, dataloader_pin_memory=False,
    )
    log = []

    class CheckOptimization(TrainerCallback):
        def __init__(self, expected_start, stop_after_one):
            self.expected_start = expected_start
            self.stop_after_one = stop_after_one

        def on_train_begin(self, args, state, control, **kwargs):
            log.append({"start_step": state.global_step})
            if state.global_step != self.expected_start:
                raise ValueError(f"Expected training to start at step {self.expected_start}")

        def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
            gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            if not gradients:
                raise ValueError("No trainable LoRA parameter received a gradient")
            if any(not torch.isfinite(g).all().item() for g in gradients):
                raise ValueError("Non-finite LoRA gradient after clipping")
            if not any(torch.count_nonzero(g).item() for g in gradients):
                raise ValueError("LoRA gradients are all zero")

        def on_step_end(self, args, state, control, **kwargs):
            if self.stop_after_one:
                control.should_training_stop = True

    def collator(batch):
        return {key: torch.tensor(value, dtype=torch.long)
                for key, value in collate(batch, tokenizer.pad_token_id).items()}

    def make_trainer(expected_start=0, stop=False):
        return Trainer(model=model, args=args, train_dataset=train_rows, data_collator=collator,
                       eval_dataset=val_features, processing_class=tokenizer,
                       callbacks=[CheckOptimization(expected_start, stop)])

    trainer = make_trainer(stop=smoke)
    if smoke:
        initial = trainer.train()
        if initial.global_step != 1 or not math.isfinite(initial.training_loss):
            raise ValueError("Initial training step did not complete")
        checkpoint = output / "checkpoint-1"
        checkpoint_hashes = fingerprint_checkpoint(checkpoint)
        print("Checkpoint 1 written with optimizer, scheduler and RNG", flush=True)
        del trainer
        gc.collect()
        trainer = make_trainer(expected_start=1)
        result = trainer.train(resume_from_checkpoint=str(checkpoint))
        best = latest = output / "checkpoint-2"
        best_hashes = latest_hashes = fingerprint_checkpoint(best)
        if result.global_step != 2 or best_hashes["adapter_model.safetensors"] == checkpoint_hashes["adapter_model.safetensors"]:
            raise ValueError("Resumed optimizer step did not update adapter weights")
        metrics = {"first_loss": initial.training_loss, "resumed_loss": result.training_loss,
                   "checkpoint_1": checkpoint_hashes, "checkpoint_2": latest_hashes}
    else:
        before = trainer.evaluate()["eval_loss"]
        result = trainer.train()
        if result.global_step != 8 or not trainer.state.best_model_checkpoint:
            raise ValueError("Expected eight optimizer steps and an evaluated best checkpoint")
        best = Path(trainer.state.best_model_checkpoint)
        latest = output / "checkpoint-8"
        best_hashes = fingerprint_checkpoint(best)
        latest_hashes = fingerprint_checkpoint(latest)
        losses = [entry["eval_loss"] for entry in trainer.state.log_history if "eval_loss" in entry]
        if not math.isfinite(before) or not losses or not all(map(math.isfinite, losses)):
            raise ValueError("Non-finite validation loss")
        metrics = {"validation_before": before, "validation_during": losses,
                   "validation_best": trainer.state.best_metric, "train_loss": result.training_loss}
    if not math.isfinite(result.training_loss):
        raise ValueError("Non-finite training loss")
    del trainer
    gc.collect()
    base = model.unload()
    base.gradient_checkpointing_disable()
    base.config.use_cache = True
    generator.model = PeftModel.from_pretrained(base, best, is_trainable=False).eval()
    tutor = Tutor(generator, load_default_cards())
    probes = ([next(row for row in validation if row["task"] == task) for task in ("C", "G")]
              if smoke else validation)
    reloaded = [{"family_id": row["family_id"], "answer": tutor(row["question"])} for row in probes]
    report = {**job, "spec": asdict(spec), "data_sha256": checksum(split),
              "seed": 42, "trained_rows": len(train_rows), "masked_rows_verified": len(prepared),
              "trainable_parameters": trainable, **metrics, "steps": log, "final_step": result.global_step,
              "best_checkpoint": {"path": str(best.relative_to(root.parent)), "sha256": best_hashes},
              "latest_checkpoint": {"path": str(latest.relative_to(root.parent)), "sha256": latest_hashes},
              "source_adapter_sha256": checksum(Path(spec.adapter) / "adapter_model.safetensors"),
              "mounted_tokenizer": {file: checksum(root_file) for file in
                  ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
                  if (root_file := Path(spec.model_id) / file).is_file()},
              "peak_gpu_bytes": [torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())],
              "environment": environment(root), "output_dir": str(root.parent),
              "reloaded_examples": reloaded}
    (root.parent / "run-manifest.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    print("EMILIA_TRAINING_OUTPUT " + json.dumps(report, ensure_ascii=False), flush=True)
    return report


def fingerprint_checkpoint(directory):
    return {name: checksum(directory / name) for name in CHECKPOINT_FILES}
