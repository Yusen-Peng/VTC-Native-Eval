from dataclasses import dataclass, field
from typing import Optional
from transformers import TrainingArguments as HfTrainingArguments


@dataclass
class ModelArguments:
    # Basic model paths
    model_name_or_path: Optional[str] = field(default=None)
    llm_model_name_or_path: Optional[str] = field(default=None)
    tokenizer_name_or_path: Optional[str] = field(default=None)
    model_max_length: int = field(default=8096)
    # position embedding settings
    rope_theta_hw: float = field(default=10000.0)
    max_position_embeddings_hw: int = field(default=10000)
    rope_theta_vision: float = field(default=1000.0)
    max_position_embeddings_vision: int = field(default=10000)
    vision_hidden_size: int = field(default=1024)
    vision_num_channels: int = field(default=3)
    extra_num_layers: int = field(default=1)
    num_hidden_layers: int = field(default=2)
    # Other model configs
    use_cache: bool = field(default=False)
    # Training control flags
    train_buffer: bool = field(default=False)

    # Visual Token Compression (VTC) settings
    vtc_method: str = field(default="none")
    compression_ratio: float = field(default=1.0)
    drip_temperature: float = field(default=0.1)
    drip_tf_dim: int = field(default=512)
    drip_tf_layers: int = field(default=1)
    drip_tf_heads: int = field(default=8)
    drip_tf_mlp_ratio: int = field(default=4)
    drip_tf_inference_mode: str = field(default="topk")
    drip_tf_struct_prior: str = field(default="none")
    drip_tf_pool_mode: str = field(default="mean")
    drip_tf_train_selection: str = field(default="bernoulli")
    drip_tf_struct_scale_init: float = field(default=1.5)
    boundary_loss_weight: float = field(default=1.0)
    perceiver_queries: str = field(default="pooled", metadata={"help": "Perceiver queries: pooled | learned"})
    perceiver_init_from: Optional[str] = field(
        default=None,
        metadata={"help": "perceiver.bin to warm-start a fresh Perceiver from (strict; e.g. scripts/perceiver_warmstart.py)."},
    )

    # LLM-stage token compression
    llm_vtc_method: str = field(default="none")
    llm_compression_ratio: float = field(default=1.0)
    compression_layer: int = field(default=2)
    llm_drip_temperature: float = field(default=0.1)
    llm_boundary_loss_weight: float = field(default=1.0)

@dataclass
class DataArguments:
    image_size: int = field(default=512)
    patch_size: int = field(default=16)
    max_pixels: int = field(default=262144)
    min_pixels: int = field(default=12544)
    dataset_use: str = field(default="sbu_captions")
    data_flatten: bool = field(default=True)
    downsample_ratio: float = field(default=0.5)
    dynamic_image_size: str = field(default="native_resolution")
    max_seq_length: int = field(default=8192)
    loss_reduction: str = field(default="square")


@dataclass
class TrainingArguments(HfTrainingArguments):
    seed: int = field(default=42)
    cache_dir: Optional[str] = field(default=None)
    dataloader_num_workers: int = field(default=4)
    learning_rate: float = field(default=2e-4)
    weight_decay: float = field(default=0.1)
    adam_beta1: float = field(default=0.9)
    adam_beta2: float = field(default=0.95)
    adam_epsilon: float = field(default=1e-8)
    lr_scheduler_type: str = field(default="cosine_with_min_lr")
    min_lr_ratio: float = field(default=0.0)
    warmup_ratio: float = field(default=0.0)
    warmup_steps: int = field(default=0)
    max_steps: int = field(default=-1)
    gradient_accumulation_steps: int = field(default=1)
    max_grad_norm: float = field(default=1.0)
    save_steps: int = field(default=5000)
    save_total_limit: Optional[int] = field(default=None)
    logging_steps: int = field(default=10)
    per_device_train_batch_size: int = field(default=1)
    per_device_eval_batch_size: int = field(default=1)
    remove_unused_columns: bool = field(default=False)
    gradient_checkpointing: bool = field(default=True)
    compressor_learning_rate: Optional[float] = field(
        default=None,
        metadata={"help": "Separate learning rate for a trainable VTC compressor (default: learning_rate)."},
    )
    llm_compressor_learning_rate: Optional[float] = field(
        default=None,
        metadata={
            "help": "Separate learning rate for the trainable LLM-stage DRIP compressor."
        },
    )

    kd_lambda: float = field(
        default=0.5,
        metadata={
            "help": "Weight of the knowledge distillation loss."
        },
    )

    kd_temperature: float = field(
        default=1.0,
        metadata={
            "help": "Temperature used for logit distillation."
        },
    )

    freeze_bp_after_steps: int = field(
        default=-1,
        metadata={
            "help": "Freeze boundary predictor after N optimizer steps. "
                    "-1 disables freezing."
        },
    )

    def __post_init__(self):
        super().__post_init__()
        if self.lr_scheduler_type == "cosine_with_min_lr":
            if self.lr_scheduler_kwargs is None:
                self.lr_scheduler_kwargs = {}
            self.lr_scheduler_kwargs["min_lr"] = self.learning_rate * self.min_lr_ratio
