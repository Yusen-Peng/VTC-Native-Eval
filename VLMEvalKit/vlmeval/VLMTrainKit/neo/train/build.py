from transformers import AutoTokenizer
from transformers.utils import logging
import torch
import os
import sys

from VLMEvalKit.vlmeval import config

from ..data.constants import (ALL_SPECIAL_TOKEN_LIST, IMG_CONTEXT_TOKEN,
                              IMG_START_TOKEN)

FILE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(FILE_DIR, "../../../../../"))
sys.path.insert(0, PROJECT_ROOT)

from VLMEvalKit.vlmeval.vlm.neo.local_models.configuration_neo_chat import NEOChatConfig
from VLMEvalKit.vlmeval.vlm.neo.local_models.modeling_neo_chat import NEOChatModel
 

# Set logging level to INFO to see all messages in console
logging.set_verbosity_info()
logger = logging.get_logger(__name__)


def build_model(model_args, data_args, tokenizer):
    config = NEOChatConfig.from_pretrained(model_args.model_name_or_path)
    config.vision_config.vtc_method = model_args.vtc_method
    config.vision_config.compression_ratio = model_args.compression_ratio
    config.vision_config.drip_temperature = model_args.drip_temperature
    config.vision_config.perceiver_queries = model_args.perceiver_queries
    if model_args.vtc_method == "drip_transformer":
        config.vision_config.drip_tf_dim = model_args.drip_tf_dim
        config.vision_config.drip_tf_layers = model_args.drip_tf_layers
        config.vision_config.drip_tf_heads = model_args.drip_tf_heads
        config.vision_config.drip_tf_mlp_ratio = model_args.drip_tf_mlp_ratio
        config.vision_config.drip_tf_inference_mode = model_args.drip_tf_inference_mode
        config.vision_config.drip_tf_struct_prior = model_args.drip_tf_struct_prior
        config.vision_config.drip_tf_pool_mode = model_args.drip_tf_pool_mode
        config.vision_config.drip_tf_train_selection = model_args.drip_tf_train_selection
        config.vision_config.drip_tf_struct_scale_init = model_args.drip_tf_struct_scale_init
        config.vision_config.boundary_loss_weight = model_args.boundary_loss_weight
    print(f"🤟🏻🤟🏻🤟🏻 [NEO VTC] method={config.vision_config.vtc_method}, compression_ratio={config.vision_config.compression_ratio}", flush=True)
    if config.vision_config.vtc_method in ["drip", "drip_prune", "drip_transformer"]:
        print(f"🐥🐥🐥 [NEO VTC] drip_temperature={config.vision_config.drip_temperature}", flush=True)
    
    # LLM-stage token compression
    config.llm_vtc_method = model_args.llm_vtc_method
    config.llm_compression_ratio = model_args.llm_compression_ratio
    config.compression_layer = model_args.compression_layer
    # LLM-stage token compression for training methods
    config.llm_config.llm_vtc_method = model_args.llm_vtc_method
    config.llm_config.compression_ratio = model_args.llm_compression_ratio
    config.llm_config.compression_layer = model_args.compression_layer
    config.llm_config.llm_drip_temperature = model_args.llm_drip_temperature
    config.llm_config.llm_boundary_loss_weight = model_args.llm_boundary_loss_weight
    print(f"🤟🏻🤟🏻🤟🏻 [NEO LLM VTC] method={config.llm_vtc_method}, compression_ratio={config.llm_compression_ratio}, compression_layer={config.compression_layer}", flush=True)
    
    model = NEOChatModel.from_pretrained(
        model_args.model_name_or_path,
        config=config,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    if config.vision_config.vtc_method == "perceiver":
        # from_pretrained re-initialises weights missing from the checkpoint (the whole new compressor);
        # keep fp32 master weights: lr-sized updates vanish when rounded to bf16
        model.compressor.float()
        model.compressor.reset_parameters()
        init_from = getattr(model_args, "perceiver_init_from", None)
        if init_from:
            # warm start (a resumed run re-loads its checkpoint's perceiver.bin on top of this)
            model.compressor.load_perceiver_weights(init_from)

    if config.vision_config.vtc_method == "drip_transformer":
        # Keep fp32 master weights and re-apply controlled init after from_pretrained.
        model.compressor.float()
        model.compressor.reset_parameters()
        print(
            f"[NEO VTC] drip_transformer dim={config.vision_config.drip_tf_dim}, "
            f"layers={config.vision_config.drip_tf_layers}, heads={config.vision_config.drip_tf_heads}, "
            f"mlp_ratio={config.vision_config.drip_tf_mlp_ratio}, temp={config.vision_config.drip_temperature}, "
            f"struct_prior={config.vision_config.drip_tf_struct_prior}, "
            f"pool_mode={config.vision_config.drip_tf_pool_mode}, "
            f"train_selection={config.vision_config.drip_tf_train_selection}, "
            f"struct_scale_init={config.vision_config.drip_tf_struct_scale_init}, "
            f"boundary_loss_weight={config.vision_config.boundary_loss_weight}",
            flush=True,
        )

    if config.vision_config.vtc_method == "drip":
        # verify actual DRIP temperature
        print("🔥🔥🔥 [NEO VTC] Actual DRIP temperature:", model.vision_model.embeddings.compressor.temperature, flush=True)

    # if model_args.llm_vtc_method == "llm_drip":
    #     llm_compressor = model.language_model.model.llm_compressor
    #     llm_compressor.float()
    #     print(f"🌊 [LLM DRIP] Compressor initialized in {next(llm_compressor.parameters()).dtype}", flush=True)
    logger.info("Loaded model from pretrained path.")
    return model


def build_tokenizer(model_args, data_args):
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.tokenizer_name_or_path,
        add_eos_token=False,
        trust_remote_code=True,
        use_fast=False,
    )
    tokenizer.model_max_length = data_args.max_seq_length
    tokenizer.add_tokens(ALL_SPECIAL_TOKEN_LIST, special_tokens=True)
    return tokenizer


def build_model_and_tokenizer(model_args, data_args):
    tokenizer = build_tokenizer(model_args, data_args)
    model = build_model(model_args, data_args, tokenizer)

    model.img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    model.img_start_token_id = tokenizer.convert_tokens_to_ids(IMG_START_TOKEN)

    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id

    return model, tokenizer
