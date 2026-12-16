import logging
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
from typing import Any, Optional, Union
from transformers import Trainer, TrainerCallback
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
from transformers.trainer import _is_peft_model
from transformers.utils import logging
from transformers import TrainerCallback
from transformers.trainer import is_sagemaker_mp_enabled
logger = logging.get_logger(__name__)

FILE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(FILE_DIR, "../../../../../"))
sys.path.insert(0, PROJECT_ROOT)
from VLMEvalKit.vlmeval.vlm.neo.local_models.modeling_neo_chat import NEOChatModel

# VTC methods with learned compressor weights: trained alongside the LoRA, saved as <vtc_method>.bin
TRAINABLE_VTC_METHODS = ("drip", "perceiver", "drip_transformer")


class _CompressorGradNormCallback(TrainerCallback):
    """Records compressor and LoRA gradient norms right before each optimizer step for diagnostics."""

    def __init__(self, trainer):
        self._trainer = trainer

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        if model is None:
            return
        unwrapped = self._trainer.accelerator.unwrap_model(model)
        if getattr(unwrapped, "vtc_method", None) != "drip_transformer":
            return
        comp_ids = {id(p) for p in unwrapped.compressor.parameters()}
        bp_sq = 0.0
        lora_sq = 0.0
        for p in unwrapped.parameters():
            if not p.requires_grad or p.grad is None:
                continue
            gn2 = p.grad.detach().float().pow(2).sum().item()
            if id(p) in comp_ids:
                bp_sq += gn2
            else:
                lora_sq += gn2
        self._trainer._last_bp_grad_norm = bp_sq ** 0.5
        self._trainer._last_lora_grad_norm = lora_sq ** 0.5

# DRIP_LR = 1e-4
DRIP_LR = 1e-3

class FreezeBPCallback(TrainerCallback):
    def __init__(self, freeze_after_steps):
        self.freeze_after_steps = freeze_after_steps
        self.frozen = False

    def on_train_begin(self, args, state, control, **kwargs):
        optimizer = kwargs["optimizer"]
        if not any(g.get("is_bp_group", False) for g in optimizer.param_groups):
            raise RuntimeError("No BP optimizer groups found!")
    
    def on_step_begin(self, args, state, control, **kwargs):
        if state.global_step < self.freeze_after_steps:
            return
        
        optimizer = kwargs["optimizer"]
        for group in optimizer.param_groups:
            if group.get("is_bp_group", False):
                group["lr"] = 0.0
        if not self.frozen:
            if state.is_world_process_zero:
                print(f"[Early Freeze] BP frozen after {state.global_step} steps.", flush=True)
            self.frozen = True
    

class LoRATrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._boundary_loss_sum = 0.0
        self._boundary_loss_count = 0
        self._lm_loss_sum = 0.0
        self._lm_loss_count = 0
        self._boundary_rate_sum = 0.0
        self._boundary_rate_count = 0
        self._delta_z_std_sum = 0.0
        self._delta_z_std_count = 0
        self._logits_std_sum = 0.0
        self._logits_std_count = 0
        self._last_bp_grad_norm = None
        self._last_lora_grad_norm = None
        if getattr(self.model, "vtc_method", None) == "drip_transformer":
            self.add_callback(_CompressorGradNormCallback(self))

        self._llm_boundary_loss_sum = 0.0
        self._llm_boundary_loss_count = 0

        # Early BP freezing
        if self.args.freeze_bp_after_steps >= 0:
            self.add_callback(FreezeBPCallback(self.args.freeze_bp_after_steps))

    def create_optimizer(self):
        opt_model = self.model_wrapped if is_sagemaker_mp_enabled() else self.model

        if self.optimizer is None:
            decay_parameters = self.get_decay_parameter_names(opt_model)
            drip_lr = DRIP_LR

            def is_drip_param(name):
                return "compressor.boundary_predictor." in name

            optimizer_grouped_parameters = [
                # Other trainable parameters: weight decay
                {
                    "params": [
                        p for n, p in opt_model.named_parameters()
                        if p.requires_grad
                        and n in decay_parameters
                        and not is_drip_param(n)
                    ],
                    "weight_decay": self.args.weight_decay,
                    "lr": self.args.learning_rate,
                },

                # Other trainable parameters: no weight decay
                {
                    "params": [
                        p for n, p in opt_model.named_parameters()
                        if p.requires_grad
                        and n not in decay_parameters
                        and not is_drip_param(n)
                    ],
                    "weight_decay": 0.0,
                    "lr": self.args.learning_rate,
                },

                # DRIP boundary predictor: weight decay
                {
                    "params": [
                        p for n, p in opt_model.named_parameters()
                        if p.requires_grad
                        and n in decay_parameters
                        and is_drip_param(n)
                    ],
                    "weight_decay": self.args.weight_decay,
                    "lr": drip_lr,
                },

                # DRIP boundary predictor: no weight decay
                {
                    "params": [
                        p for n, p in opt_model.named_parameters()
                        if p.requires_grad
                        and n not in decay_parameters
                        and is_drip_param(n)
                    ],
                    "weight_decay": 0.0,
                    "lr": drip_lr,
                },
            ]

            if self.optimizer_cls_and_kwargs is not None:
                optimizer_cls, optimizer_kwargs = self.optimizer_cls_and_kwargs
            else:
                optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args, opt_model)

            if "params" in optimizer_kwargs:
                optimizer_grouped_parameters = optimizer_kwargs.pop("params")

            if "model" in optimizer_kwargs:
                optimizer_grouped_parameters = optimizer_kwargs.pop("model")

            if "optimizer_dict" in optimizer_kwargs:
                optimizer_grouped_parameters = optimizer_kwargs.pop("optimizer_dict")

            self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)

            if "bitsandbytes" in str(optimizer_cls) and optimizer_kwargs.get("optim_bits", None) == 8:
                import bitsandbytes
                manager = bitsandbytes.optim.GlobalOptimManager.get_instance()
                skipped = 0
                for module in opt_model.modules():
                    if isinstance(module, nn.Embedding):
                        skipped += sum({
                            p.data_ptr(): p.numel()
                            for p in module.parameters()
                        }.values())
                        logger.info(f"skipped {module}: {skipped / 2**20}M params")
                        manager.register_module_override(module, "weight", {"optim_bits": 32})
                        logger.debug(f"skipped: {skipped / 2**20}M params")
        
        for group in self.optimizer.param_groups:
            if any(
                p is bp
                for p in group["params"]
                for bp in self.model.compressor.boundary_predictor.parameters()
            ):
                print(f"✅ Boundary Predictor LR: {group['lr']:.2e}", flush=True)
        return self.optimizer

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None,
    ):
        loss, outputs = super().compute_loss(
            model,
            inputs,
            return_outputs=True,
            num_items_in_batch=num_items_in_batch,
        )

        # Log DRIP / DRIP-Transformer boundary regularization and diagnostics.
        vtc_method = getattr(self.model, "vtc_method", None)
        if self.model.training and vtc_method in ("drip", "drip_transformer"):
            boundary_loss = self.model.vision_model.embeddings.last_boundary_loss

            if boundary_loss is not None:
                self._boundary_loss_sum += boundary_loss.detach().float().item()
                self._boundary_loss_count += 1
            if vtc_method == "drip_transformer":
                lm_loss = getattr(self.model, "last_lm_loss", None)
                if lm_loss is not None:
                    self._lm_loss_sum += lm_loss.float().item()
                    self._lm_loss_count += 1
                last_b = getattr(self.model.compressor, "last_boundaries", None)
                if last_b is not None:
                    self._boundary_rate_sum += last_b.float().mean().item()
                    self._boundary_rate_count += 1
                bp = getattr(self.model.compressor, "boundary_predictor", None)
                if bp is not None:
                    if getattr(bp, "last_delta_z_std", None) is not None:
                        self._delta_z_std_sum += float(bp.last_delta_z_std)
                        self._delta_z_std_count += 1
                    if getattr(bp, "last_logits_std", None) is not None:
                        self._logits_std_sum += float(bp.last_logits_std)
                        self._logits_std_count += 1
        return (loss, outputs) if return_outputs else loss

    def log(self, logs, start_time=None):
        if "loss" in logs:
            if self._boundary_loss_count > 0:
                logs["boundary_loss"] = self._boundary_loss_sum / self._boundary_loss_count
                self._boundary_loss_sum = 0.0
                self._boundary_loss_count = 0
            if self._lm_loss_count > 0:
                logs["lm_loss"] = self._lm_loss_sum / self._lm_loss_count
                self._lm_loss_sum = 0.0
                self._lm_loss_count = 0
            if self._boundary_rate_count > 0:
                logs["boundary_rate"] = self._boundary_rate_sum / self._boundary_rate_count
                self._boundary_rate_sum = 0.0
                self._boundary_rate_count = 0
            if self._delta_z_std_count > 0:
                logs["delta_z_std"] = self._delta_z_std_sum / self._delta_z_std_count
                self._delta_z_std_sum = 0.0
                self._delta_z_std_count = 0
            if self._logits_std_count > 0:
                logs["logits_std"] = self._logits_std_sum / self._logits_std_count
                self._logits_std_sum = 0.0
                self._logits_std_count = 0
            bp = getattr(getattr(self.model, "compressor", None), "boundary_predictor", None)
            if bp is not None and getattr(bp, "struct_scale", None) is not None:
                logs["struct_scale"] = float(bp.struct_scale.detach().float().item())
            if self._last_bp_grad_norm is not None:
                logs["bp_grad_norm"] = self._last_bp_grad_norm
            if self._last_lora_grad_norm is not None:
                logs["lora_grad_norm"] = self._last_lora_grad_norm
        super().log(logs, start_time=start_time)

    def create_optimizer(self):
        optimizer = super().create_optimizer()
        compressor_lr = self.args.compressor_learning_rate
        if compressor_lr is not None and not getattr(self, "_compressor_group_added", False):
            # move the compressor's parameters into their own groups (same settings, own lr);
            # the scheduler is created afterwards, so it scales every group's lr alike
            compressor_params = {id(p) for p in self.model.compressor.parameters()}
            for group in list(optimizer.param_groups):
                moved = [p for p in group["params"] if id(p) in compressor_params]
                if moved:
                    group["params"] = [p for p in group["params"] if id(p) not in compressor_params]
                    optimizer.add_param_group(
                        {**{k: v for k, v in group.items() if k != "params"}, "params": moved, "lr": compressor_lr}
                    )
            self._compressor_group_added = True
        if getattr(self.model, "vtc_method", None) == "drip_transformer" and not getattr(self, "_logged_opt_groups", False):
            comp_ids = {id(p) for p in self.model.compressor.parameters()}
            for idx, group in enumerate(optimizer.param_groups):
                if not group["params"]:
                    continue
                n_comp = sum(p.numel() for p in group["params"] if id(p) in comp_ids)
                n_other = sum(p.numel() for p in group["params"] if id(p) not in comp_ids)
                print(
                    f"[Optimizer group {idx}] lr={group['lr']:.2e} wd={group.get('weight_decay', 0.0)} "
                    f"compressor_params={n_comp:,} other_params={n_other:,}",
                    flush=True,
                )
            self._logged_opt_groups = True
        self._compressor_group_added = True

        # NEW: LLM-stage DRIP compressor learning rate.
        llm_compressor_lr = self.args.llm_compressor_learning_rate
        if llm_compressor_lr is not None and not getattr(self, "_llm_compressor_group_added", False):
            language_model = self.model.language_model
            if _is_peft_model(language_model):
                language_model = language_model.get_base_model()
            llm_compressor = language_model.model.llm_compressor
            if llm_compressor is not None:
                llm_compressor_params = {id(p) for p in llm_compressor.parameters()}
                for group in list(optimizer.param_groups):
                    moved = [p for p in group["params"] if id(p) in llm_compressor_params]
                    if moved:
                        group["params"] = [p for p in group["params"] if id(p) not in llm_compressor_params]
                        optimizer.add_param_group({
                            **{k: v for k, v in group.items() if k != "params"},
                            "params": moved,
                            "lr": llm_compressor_lr,
                        })
            self._llm_compressor_group_added = True
        return optimizer

    # def create_optimizer(self):
    #     optimizer = super().create_optimizer()
    #     if getattr(self, "_vtc_groups_configured", False):
    #         return optimizer

    #     compressor_lr = self.args.compressor_learning_rate
    #     llm_compressor_lr = self.args.llm_compressor_learning_rate
    #     freeze_bp = self.args.freeze_bp_after_steps >= 0

    #     compressor = getattr(self.model, "compressor", None)

    #     # Encoder-stage compressor parameters
    #     compressor_ids = (
    #         {id(p) for p in compressor.parameters()}
    #         if compressor is not None
    #         else set()
    #     )

    #     # Encoder-stage boundary predictor parameters
    #     bp_ids = set()

    #     if freeze_bp:
    #         bp = getattr(compressor, "boundary_predictor", None)

    #         if bp is None:
    #             raise RuntimeError(
    #                 "Early freezing requires a boundary predictor."
    #             )

    #         bp_ids = {
    #             id(p) for p in bp.parameters()
    #             if p.requires_grad
    #         }

    #         if not bp_ids:
    #             raise RuntimeError("No trainable BP parameters found.")

    #     # LLM-stage compressor parameters
    #     llm_compressor_ids = set()

    #     if llm_compressor_lr is not None:
    #         language_model = self.model.language_model

    #         if _is_peft_model(language_model):
    #             language_model = language_model.get_base_model()

    #         llm_compressor = getattr(
    #             language_model.model, "llm_compressor", None
    #         )

    #         if llm_compressor is not None:
    #             llm_compressor_ids = {
    #                 id(p) for p in llm_compressor.parameters()
    #             }

    #     new_groups = []

    #     for group in optimizer.param_groups:
    #         buckets = {
    #             "default": [],
    #             "compressor": [],
    #             "llm_compressor": [],
    #             "bp": [],
    #         }

    #         for p in group["params"]:
    #             pid = id(p)

    #             if pid in bp_ids:
    #                 buckets["bp"].append(p)

    #             elif pid in compressor_ids and compressor_lr is not None:
    #                 buckets["compressor"].append(p)

    #             elif pid in llm_compressor_ids:
    #                 buckets["llm_compressor"].append(p)

    #             else:
    #                 buckets["default"].append(p)

    #         for name, params in buckets.items():
    #             if not params:
    #                 continue

    #             new_group = {
    #                 **group,
    #                 "params": params,
    #                 "is_bp_group": name == "bp",
    #             }

    #             if name in ("bp", "compressor"):
    #                 if compressor_lr is not None:
    #                     new_group["lr"] = compressor_lr

    #             elif name == "llm_compressor":
    #                 new_group["lr"] = llm_compressor_lr

    #             new_groups.append(new_group)

    #     optimizer.param_groups[:] = new_groups
    #     self._vtc_groups_configured = True

    #     # Verify optimizer groups
    #     if self.args.process_index == 0:
    #         print("\n========== OPTIMIZER GROUPS ==========")

    #         for i, group in enumerate(optimizer.param_groups):
    #             print(
    #                 f"Group {i}: "
    #                 f"lr={group['lr']:.2e}, "
    #                 f"weight_decay={group['weight_decay']}, "
    #                 f"is_bp={group['is_bp_group']}, "
    #                 f"tensors={len(group['params'])}",
    #                 flush=True,
    #             )

    #         print("======================================\n")

    #     return optimizer

    def _save_compressor(self, output_dir):
        model = self.accelerator.unwrap_model(self.model)

        if not self.args.should_save:
            return

        # Existing encoder-stage compressor checkpoint.
        if model.vtc_method in TRAINABLE_VTC_METHODS:
            torch.save(
                {
                    name: param.detach().cpu().clone()
                    for name, param in model.compressor.named_parameters()
                },
                os.path.join(output_dir, f"{model.vtc_method}.bin"),
            )

        # LLM-stage DRIP checkpoint.
        if getattr(model.config.llm_config, "llm_vtc_method", "none") == "llm_drip":
            language_model = model.language_model
            if _is_peft_model(language_model):
                language_model = language_model.get_base_model()
            llm_compressor = language_model.model.llm_compressor
            torch.save(
                {
                    name: param.detach().cpu().clone()
                    for name, param in llm_compressor.named_parameters()
                },
                os.path.join(output_dir, "llm_drip.bin"),
            )

    def _save(self, output_dir: str | None = None, state_dict=None):
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)

        # Save ONLY the LoRA adapter
        if hasattr(self.model, "language_model"):
            peft_model = self.model.language_model
        else:
            peft_model = self.model

        peft_model.save_pretrained(
            output_dir,
            safe_serialization=self.args.save_safetensors,
        )

        # Save tokenizer / processing class
        if self.processing_class is not None:
            self.processing_class.save_pretrained(output_dir)
        elif self.tokenizer is not None:
            self.tokenizer.save_pretrained(output_dir)

        # Keep training args for reproducibility
        torch.save(
            self.args,
            os.path.join(output_dir, "training_args.bin"),
        )

        self._save_compressor(output_dir)

    def _save_checkpoint(self, model, trial):
        # Let Trainer determine checkpoint-X naming
        checkpoint_folder = f"checkpoint-{self.state.global_step}"
        run_dir = self._get_output_dir(trial=trial)
        output_dir = os.path.join(run_dir, checkpoint_folder)

        os.makedirs(output_dir, exist_ok=True)

        # Save adapter + tokenizer
        self._save(output_dir)

        # Save optimizer / scheduler so resume_from_checkpoint still works
        if self.args.should_save:
            self._save_optimizer_and_scheduler(output_dir)

        # Save scaler if applicable
        self._save_scaler(output_dir)

        # Save RNG state
        self._save_rng_state(output_dir)

        # Save Trainer state
        if self.args.should_save:
            self.state.save_to_json(
                os.path.join(output_dir, "trainer_state.json")
            )

        # Respect save_total_limit
        if self.args.should_save:
            self._rotate_checkpoints(
                use_mtime=False,
                output_dir=run_dir,
            )


    def _load_rng_state(self, checkpoint):
        super()._load_rng_state(checkpoint)
        if checkpoint is not None:
            print(f"🔁 restored RNG state from {checkpoint}", flush=True)

    def _load_from_checkpoint(self, resume_from_checkpoint, model: NEOChatModel | None = None):
        target_model: NEOChatModel = model if model is not None else self.model
        target_model = self.accelerator.unwrap_model(target_model)
        peft_model = getattr(target_model, "language_model", None)
        if _is_peft_model(peft_model):
            # `_save` writes only the LoRA adapter (adapter_model.safetensors) + <vtc_method>.bin. The stock loader
            # sees NEOChatModel (not a PeftModel) and looks for full model weights, so load the adapter directly.
            import safetensors.torch
            from peft import set_peft_model_state_dict

            adapter_file = os.path.join(resume_from_checkpoint, "adapter_model.safetensors")
            if not os.path.isfile(adapter_file):
                raise FileNotFoundError(f"Missing LoRA adapter checkpoint: {adapter_file}")
            sd = safetensors.torch.load_file(adapter_file, device="cpu")
            result = set_peft_model_state_dict(peft_model, sd, adapter_name=peft_model.active_adapter)
            missing = [k for k in result.missing_keys if "lora_" in k]
            if missing or result.unexpected_keys:
                raise RuntimeError(
                    f"LoRA adapter resume mismatch: {len(missing)} missing LoRA tensors "
                    f"(e.g. {missing[:2]}), {len(result.unexpected_keys)} unexpected "
                    f"(e.g. {list(result.unexpected_keys)[:2]})"
                )
            print(f"🔁 Resumed LoRA adapter ({len(sd)} tensors) from {adapter_file}", flush=True)
            del sd
        else:
            super()._load_from_checkpoint(resume_from_checkpoint, model=model)
        vtc_method = getattr(target_model, "vtc_method", None)
        if vtc_method in TRAINABLE_VTC_METHODS:
            weights_path = os.path.join(resume_from_checkpoint, f"{vtc_method}.bin")
            if not os.path.isfile(weights_path):
                raise FileNotFoundError(f"Missing {vtc_method} checkpoint: {weights_path}")
            # load_drip_weights / load_perceiver_weights / load_drip_transformer_weights
            getattr(target_model.compressor, f"load_{vtc_method}_weights")(weights_path)

        # Restore LLM-stage DRIP checkpoint
        if getattr(target_model.config.llm_config, "llm_vtc_method", "none") == "llm_drip":
            language_model = target_model.language_model
            if _is_peft_model(language_model):
                language_model = language_model.get_base_model()
            llm_compressor = language_model.model.llm_compressor
            weights_path = os.path.join(resume_from_checkpoint, "llm_drip.bin")
            if not os.path.isfile(weights_path):
                raise FileNotFoundError(f"Missing LLMDRIP checkpoint: {weights_path}")
            state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
            llm_compressor.load_state_dict(state_dict, strict=True)

            print(f"🔁 Resumed LLMDRIP from {weights_path}", flush=True)


class DistillationLoRATrainer(LoRATrainer):
    def __init__(
        self,
        *args,
        teacher_model=None,
        kd_lambda=1.0,
        kd_temperature=1.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        if teacher_model is None:
            raise ValueError("teacher_model must be provided.")

        self.teacher_model = teacher_model
        self.kd_lambda = kd_lambda
        self.kd_temperature = kd_temperature

        self.teacher_model.eval()
        self.teacher_model.requires_grad_(False)

        # Accumulate component losses between HF logging events.
        self._sft_loss_sum =0.0
        self._kd_loss_sum = 0.0
        self._loss_count = 0



    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, Union[torch.Tensor, Any]],
        return_outputs: bool = False,
        num_items_in_batch: Optional[torch.Tensor] = None,
    ):
        """
            HF Trainer.compute_loss + knowledge distillation.
            Total loss: L = L_SFT + kd_lambda * L_KD
        """
        if (
            self.label_smoother is not None
            or self.compute_loss_func is not None
        ) and "labels" in inputs:
            labels = inputs.pop("labels")
        else:
            labels = None

        if self.model_accepts_loss_kwargs:
            kwargs = {}

            if num_items_in_batch is not None:
                kwargs["num_items_in_batch"] = num_items_in_batch

            inputs = {**inputs, **kwargs}

        # Student forward
        outputs = model(**inputs)

        # Save past state if it exists
        if self.args.past_index >= 0:
            self._past = outputs[self.args.past_index]

        # User-defined compute_loss function
        if self.compute_loss_func is not None:
            if labels is None:
                logger.warning(
                    "Trainer: `compute_loss_func` is defined but "
                    "`labels=None`. Your custom loss function will "
                    "still be called with labels=None."
                )

            loss = self.compute_loss_func(
                outputs,
                labels,
                num_items_in_batch=num_items_in_batch,
            )

        # Default HF loss handling (label smoothing)
        elif labels is not None:
            unwrapped_model = self.accelerator.unwrap_model(model)

            model_name = (
                unwrapped_model.base_model.model._get_name()
                if _is_peft_model(unwrapped_model)
                else unwrapped_model._get_name()
            )

            if model_name in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.values():
                loss = self.label_smoother(
                    outputs,
                    labels,
                    shift_labels=True,
                )
            else:
                loss = self.label_smoother(
                    outputs,
                    labels,
                )

        else:
            if isinstance(outputs, dict) and "loss" not in outputs:
                raise ValueError(
                    "The model did not return a loss from the inputs, "
                    "only the following keys: "
                    f"{','.join(outputs.keys())}. "
                    "For reference, the inputs it received are "
                    f"{','.join(inputs.keys())}."
                )

            loss = (
                outputs["loss"]
                if isinstance(outputs, dict)
                else outputs[0]
            )

        sft_loss = loss

        """Knowledge distillation."""
        # # We need labels for masking even when HF popped them above.
        # kd_labels = labels if labels is not None else inputs.get("labels")
        # with torch.no_grad():
        #     teacher_outputs = self.teacher_model(**inputs)
        # student_logits = outputs["logits"]
        # teacher_logits = teacher_outputs["logits"]

        # T = self.kd_temperature
        # student_log_probs = F.log_softmax(student_logits / T, dim=-1)
        # teacher_probs = F.softmax(teacher_logits / T, dim=-1)
        # # KL per token: [B, L]
        # kd_loss_per_token = F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(dim=-1)

        # # Only distill supervised response tokens.
        # if kd_labels is not None:
        #     kd_mask = kd_labels.ne(-100)            
        #     kd_loss = (kd_loss_per_token * kd_mask).sum() / kd_mask.sum().clamp_min(1)
        # else:
        #     kd_loss = kd_loss_per_token.mean()

        # # Standard temperature correction
        # kd_loss = kd_loss * (T ** 2)

        kd_labels = labels if labels is not None else inputs.get("labels")
        if kd_labels.dim() == 1:
            kd_labels = kd_labels.unsqueeze(0)
        with torch.no_grad():
            teacher_outputs = self.teacher_model(**inputs)
        student_logits = outputs["logits"]
        teacher_logits = teacher_outputs["logits"]

        T = self.kd_temperature

        student_kd_logits = []
        teacher_kd_logits = []
        batch_size = kd_labels.size(0)
        for b in range(batch_size):
            # Number of supervised tokens in this sample.
            num_supervised = kd_labels[b].ne(-100).sum().item()
            if num_supervised == 0:
                continue

            # Causal LM alignment - logits[t] predicts token[t + 1]
            student_kd_logits.append(student_logits[b, -(num_supervised + 1):-1, :])
            teacher_kd_logits.append(teacher_logits[b, -(num_supervised + 1):-1, :])

        if len(student_kd_logits) == 0:
            # Keep graph connection to student for backward().
            kd_loss = student_logits.sum() * 0.0
        else:
            student_kd_logits = torch.cat(student_kd_logits, dim=0)
            teacher_kd_logits = torch.cat(teacher_kd_logits, dim=0)

            student_log_probs = F.log_softmax(student_kd_logits / T, dim=-1)
            teacher_probs = F.softmax(teacher_kd_logits / T, dim=-1)
            kd_loss = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")
            # Standard temperature correction
            kd_loss = kd_loss * (T ** 2)

        # Accumulate detached values so we don't keep computation graphs alive.
        self._sft_loss_sum += sft_loss.detach().float().item()
        self._kd_loss_sum += kd_loss.detach().float().item()
        self._loss_count += 1


        # Add KD regularization to the original HF/SFT loss
        loss = sft_loss + self.kd_lambda * kd_loss


        if (
            self.args.average_tokens_across_devices
            and (
                self.model_accepts_loss_kwargs
                or self.compute_loss_func
            )
            and num_items_in_batch is not None
        ):
            loss *= (
                self.accelerator.num_processes
                if self.args.n_gpu <= 1
                else self.args.n_gpu
            )

        return (loss, outputs) if return_outputs else loss

    def log(self, logs, start_time=None):
        # HF puts "loss" in logs for the normal training-loss logging event.
        # Only consume/reset our accumulators at that point.
        if "loss" in logs and self._loss_count > 0:
            avg_sft_loss = self._sft_loss_sum / self._loss_count
            avg_kd_loss = self._kd_loss_sum / self._loss_count

            logs["sft_loss"] = avg_sft_loss
            logs["kd_loss"] = avg_kd_loss
            logs["kd_weighted_loss"] = self.kd_lambda * avg_kd_loss

            # NOTE: Reset for the next logging interval.
            self._sft_loss_sum = 0.0
            self._kd_loss_sum = 0.0
            self._loss_count = 0
        super().log(logs, start_time=start_time)