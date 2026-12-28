from vlmeval.vlm import *
from vlmeval.api import *
from functools import partial
import os

PandaGPT_ROOT = None
MiniGPT4_ROOT = None
TransCore_ROOT = None
Yi_ROOT = None
OmniLMM_ROOT = None
Mini_Gemini_ROOT = None
VXVERSE_ROOT = None
VideoChat2_ROOT = None
VideoChatGPT_ROOT = None
PLLaVA_ROOT = None
RBDash_ROOT = None
VITA_ROOT = None
LLAVA_V1_7B_MODEL_PTH = "Please set your local path to LLaVA-7B-v1.1 here, the model weight is obtained by merging LLaVA delta weight based on vicuna-7b-v1.1 in https://github.com/haotian-liu/LLaVA/blob/main/docs/MODEL_ZOO.md with vicuna-7b-v1.1. "

video_models = {
    "Video-LLaVA-7B": partial(VideoLLaVA, model_path="LanguageBind/Video-LLaVA-7B"),
    "Video-LLaVA-7B-HF": partial(
        VideoLLaVA_HF, model_path="LanguageBind/Video-LLaVA-7B-hf"
    ),
    "VideoChat2-HD": partial(
        VideoChat2_HD,
        model_path="OpenGVLab/VideoChat2_HD_stage4_Mistral_7B",
        root=VideoChat2_ROOT,
        config_file="./vlmeval/vlm/video_llm/configs/videochat2_hd.json",
    ),
    "Chat-UniVi-7B": partial(Chatunivi, model_path="Chat-UniVi/Chat-UniVi"),
    "Chat-UniVi-7B-v1.5": partial(
        Chatunivi, model_path="Chat-UniVi/Chat-UniVi-7B-v1.5"
    ),
    "LLaMA-VID-7B": partial(
        LLaMAVID, model_path="YanweiLi/llama-vid-7b-full-224-video-fps-1"
    ),
    "Video-ChatGPT": partial(
        VideoChatGPT, model_path="MBZUAI/Video-ChatGPT-7B", dir_root=VideoChatGPT_ROOT
    ),
    "PLLaVA-7B": partial(PLLaVA, model_path="ermu2001/pllava-7b", dir_root=PLLaVA_ROOT),
    "PLLaVA-13B": partial(
        PLLaVA, model_path="ermu2001/pllava-13b", dir_root=PLLaVA_ROOT
    ),
    "PLLaVA-34B": partial(
        PLLaVA, model_path="ermu2001/pllava-34b", dir_root=PLLaVA_ROOT
    ),
}

ungrouped = {
    "AKI": partial(AKI, name="AKI", ckpt_pth="Sony/AKI-4B-phi-3.5-mini"),
    "TransCore_M": partial(TransCoreM, root=TransCore_ROOT),
    "PandaGPT_13B": partial(PandaGPT, name="PandaGPT_13B", root=PandaGPT_ROOT),
    "flamingov2": partial(
        OpenFlamingo,
        name="v2",
        mpt_pth="anas-awadalla/mpt-7b",
        ckpt_pth="openflamingo/OpenFlamingo-9B-vitl-mpt7b",
    ),
    "VisualGLM_6b": partial(VisualGLM, model_path="THUDM/visualglm-6b"),
    # "mPLUG-Owl2": partial(mPLUG_Owl2, model_path="MAGAer13/mplug-owl2-llama2-7b"),
    # "mPLUG-Owl3": partial(mPLUG_Owl3, model_path="mPLUG/mPLUG-Owl3-7B-240728"),
    "OmniLMM_12B": partial(
        OmniLMM12B, model_path="openbmb/OmniLMM-12B", root=OmniLMM_ROOT
    ),
    "MGM_7B": partial(
        Mini_Gemini, model_path="YanweiLi/MGM-7B-HD", root=Mini_Gemini_ROOT
    ),
    "Bunny-llama3-8B": partial(BunnyLLama3, model_path="BAAI/Bunny-v1_1-Llama-3-8B-V"),
    "VXVERSE": partial(VXVERSE, model_name="XVERSE-V-13B", root=VXVERSE_ROOT),
    "360VL-70B": partial(QH_360VL, model_path="qihoo360/360VL-70B"),
    "Llama-3-MixSenseV1_1": partial(
        LLama3Mixsense, model_path="Zero-Vision/Llama-3-MixSenseV1_1"
    ),
    "Parrot": partial(Parrot, model_path="AIDC-AI/Parrot-7B"),
    "OmChat": partial(OmChat, model_path="omlab/omchat-v2.0-13B-single-beta_hf"),
    "RBDash_72b": partial(
        RBDash, model_path="RBDash-Team/RBDash-v1.5", root=RBDash_ROOT
    ),
    "Pixtral-12B": partial(Pixtral, model_path="mistralai/Pixtral-12B-2409"),
    "Falcon2-VLM-11B": partial(Falcon2VLM, model_path="tiiuae/falcon-11B-vlm"),
}

o1_key = os.environ.get('O1_API_KEY', None)
o1_base = os.environ.get('O1_API_BASE', None)
o1_apis = {
    'o1': partial(
        GPT4V,
        model="o1-2024-12-17",
        key=o1_key,
        api_base=o1_base, 
        temperature=0,
        img_detail='high',
        retry=3,
        timeout=1800, 
        max_tokens=16384,
        verbose=False,

    ),
    'o3': partial(
        GPT4V, 
        model="o3-2025-04-16",
        key=o1_key,
        api_base=o1_base, 
        temperature=0,
        img_detail='high',
        retry=3,
        timeout=1800, 
        max_tokens=16384, 
        verbose=False,
    ),
    'o4-mini': partial(
        GPT4V, 
        model="o4-mini-2025-04-16",
        key=o1_key,
        api_base=o1_base, 
        temperature=0,
        img_detail='high',
        retry=3,
        timeout=1800,
        max_tokens=16384,
        verbose=False,
    ),
}

api_models = {
    # GPT
    "GPT4V": partial(
        GPT4V,
        model="gpt-4-1106-vision-preview",
        temperature=0,
        img_size=512,
        img_detail="low",
        retry=10,
        verbose=False,
    ),
    "GPT4V_HIGH": partial(
        GPT4V,
        model="gpt-4-1106-vision-preview",
        temperature=0,
        img_size=-1,
        img_detail="high",
        retry=10,
        verbose=False,
    ),
    "GPT4V_20240409": partial(
        GPT4V,
        model="gpt-4-turbo-2024-04-09",
        temperature=0,
        img_size=512,
        img_detail="low",
        retry=10,
        verbose=False,
    ),
    "GPT4V_20240409_HIGH": partial(
        GPT4V,
        model="gpt-4-turbo-2024-04-09",
        temperature=0,
        img_size=-1,
        img_detail="high",
        retry=10,
        verbose=False,
    ),
    "GPT4o": partial(
        GPT4V,
        model="gpt-4o-2024-05-13",
        temperature=0,
        img_size=512,
        img_detail="low",
        retry=10,
        verbose=False,
    ),
    "GPT4o_HIGH": partial(
        GPT4V,
        model="gpt-4o-2024-05-13",
        temperature=0,
        img_size=-1,
        img_detail="high",
        retry=10,
        verbose=False,
    ),
    "GPT4o_20240806": partial(
        GPT4V,
        model="gpt-4o-2024-08-06",
        temperature=0,
        img_size=-1,
        img_detail="high",
        retry=10,
        verbose=False,
    ),
    "GPT4o_20241120": partial(
        GPT4V,
        model="gpt-4o-2024-11-20",
        temperature=0,
        img_size=-1,
        img_detail="high",
        retry=10,
        verbose=False,
    ),
    "ChatGPT4o": partial(
        GPT4V,
        model="chatgpt-4o-latest",
        temperature=0,
        img_size=-1,
        img_detail="high",
        retry=10,
        verbose=False,
    ),
    "GPT4o_MINI": partial(
        GPT4V,
        model="gpt-4o-mini-2024-07-18",
        temperature=0,
        img_size=-1,
        img_detail="high",
        retry=10,
        verbose=False,
    ),
    "GPT4.5": partial(
        GPT4V, 
        model='gpt-4.5-preview-2025-02-27',
        temperature=0, 
        timeout=600,
        img_size=-1, 
        img_detail='high', 
        retry=10, 
        verbose=False,
    ),
    "gpt-4.1-2025-04-14": partial(
        GPT4V,
        model="gpt-4.1-2025-04-14",
        temperature=0,
        img_size=-1,
        img_detail="high",
        retry=10,
        verbose=False,
    ),
    "gpt-4.1-mini-2025-04-14": partial(
        GPT4V,
        model="gpt-4.1-mini-2025-04-14",
        temperature=0,
        img_size=-1,
        img_detail="high",
        retry=10,
        verbose=False,
    ),
    "gpt-4.1-nano-2025-04-14": partial(
        GPT4V,
        model="gpt-4.1-nano-2025-04-14",
        temperature=0,
        img_size=-1,
        img_detail="high",
        retry=10,
        verbose=False,
    ),
    "gpt-5-2025-08-07": partial(
        GPT4V,
        model="gpt-5-2025-08-07",
        img_detail="high",
        retry=3,
        verbose=False,
        max_tokens=2**14,
        timeout=300,
    ),
    "gpt-5-mini-2025-08-07": partial(
        GPT4V,
        model="gpt-5-mini-2025-08-07",
        img_detail="high",
        retry=3,
        verbose=False,
        max_tokens=2**14,
        timeout=300,
    ),
    "gpt-5-nano-2025-08-07": partial(
        GPT4V,
        model="gpt-5-nano-2025-08-07",
        img_detail="high",
        retry=3,
        verbose=False,
        max_tokens=2**14,
        timeout=300,
    ),
    # Gemini
    # "GeminiPro1-0": partial(
    #     Gemini, model="gemini-1.0-pro", temperature=0, retry=10
    # ),  # now GeminiPro1-0 is only supported by vertex backend
    # "GeminiPro1-5": partial(
    #     Gemini, model="gemini-1.5-pro", temperature=0, retry=10
    # ),
    # "GeminiFlash1-5": partial(
    #     Gemini, model="gemini-1.5-flash", temperature=0, retry=10
    # ),
    "GeminiPro1-5-002": partial(
        GPT4V, model="gemini-1.5-pro-002", temperature=0, retry=10
    ),  # Internal Use Only
    "GeminiFlash1-5-002": partial(
        GPT4V, model="gemini-1.5-flash-002", temperature=0, retry=10
    ),  # Internal Use Only
    # "GeminiFlash2-0": partial(
    #     Gemini, model="gemini-2.0-flash", temperature=0, retry=10
    # ),
    # "GeminiFlashLite2-0": partial(
    #     Gemini, model="gemini-2.0-flash-lite", temperature=0, retry=10
    # ),
    # "GeminiFlash2-5": partial(
    #     Gemini, model="gemini-2.5-flash", temperature=0, retry=10
    # ),
    # "GeminiPro2-5": partial(
    #     Gemini, model="gemini-2.5-pro", temperature=0, retry=10
    # ),
    
    # # Qwen-VL
    # "QwenVLPlus": partial(QwenVLAPI, model="qwen-vl-plus", temperature=0, retry=10),
    # "QwenVLMax": partial(QwenVLAPI, model="qwen-vl-max", temperature=0, retry=10),
    # "QwenVLMax-250408": partial(QwenVLAPI, model="qwen-vl-max-2025-04-08", temperature=0, retry=10),

    # # Reka
    # "RekaEdge": partial(Reka, model="reka-edge-20240208"),
    # "RekaFlash": partial(Reka, model="reka-flash-20240226"),
    # "RekaCore": partial(Reka, model="reka-core-20240415"),
    # Step1V
    "Step1V": partial(
        GPT4V,
        model="step-1v-32k",
        api_base="https://api.stepfun.com/v1/chat/completions",
        temperature=0,
        retry=10,
        img_size=-1,
        img_detail="high",
    ),
    "Step1.5V-mini": partial(
        GPT4V,
        model="step-1.5v-mini",
        api_base="https://api.stepfun.com/v1/chat/completions",
        temperature=0,
        retry=10,
        img_size=-1,
        img_detail="high",
    ),
    "Step1o": partial(
        GPT4V,
        model="step-1o-vision-32k",
        api_base="https://api.stepfun.com/v1/chat/completions",
        temperature=0,
        retry=10,
        img_size=-1,
        img_detail="high",
    ),
    # Yi-Vision
    "Yi-Vision": partial(
        GPT4V,
        model="yi-vision",
        api_base="https://api.lingyiwanwu.com/v1/chat/completions",
        temperature=0,
        retry=10,
    ),
    # Claude
    "Claude3V_Opus": partial(
        Claude3V, model="claude-3-opus-20240229", temperature=0, retry=10, verbose=False
    ),
    "Claude3V_Sonnet": partial(
        Claude3V,
        model="claude-3-sonnet-20240229",
        temperature=0,
        retry=10,
        verbose=False,
    ),
    "Claude3V_Haiku": partial(
        Claude3V,
        model="claude-3-haiku-20240307",
        temperature=0,
        retry=10,
        verbose=False,
    ),
    "Claude3-5V_Sonnet": partial(
        Claude3V,
        model="claude-3-5-sonnet-20240620",
        temperature=0,
        retry=10,
        verbose=False,
    ),
    "Claude3-5V_Sonnet_20241022": partial(
        Claude3V,
        model="claude-3-5-sonnet-20241022",
        temperature=0,
        retry=10,
        verbose=False,
    ),
    "Claude3-7V_Sonnet": partial(
        Claude3V,
        model="claude-3-7-sonnet-20250219",
        temperature=0,
        retry=10,
        verbose=False,
    ),
    "Claude4_Opus": partial(
        Claude3V,
        model="claude-4-opus-20250514",
        temperature=0,
        retry=10,
        verbose=False,
        timeout=1800
    ),
    "Claude4_Sonnet": partial(
        Claude3V,
        model="claude-4-sonnet-20250514",
        temperature=0,
        retry=10,
        verbose=False,
        timeout=1800
    ),
    # GLM4V
    "GLM4V": partial(GLMVisionAPI, model="glm4v-biz-eval", temperature=0, retry=10),
    "GLM4V_PLUS": partial(GLMVisionAPI, model="glm-4v-plus", temperature=0, retry=10),
    "GLM4V_PLUS_20250111": partial(
        GLMVisionAPI, model="glm-4v-plus-0111", temperature=0, retry=10
    ),
    # MiniMax
    "MiniMax-M3": partial(
        GPT4V,
        model="MiniMax-M3",
        api_base="https://api.minimax.io/v1/chat/completions",
        temperature=0.01,
        retry=10,
    ),
    "abab6.5s": partial(
        GPT4V,
        model="abab6.5s-chat",
        api_base="https://api.minimax.io/v1/chat/completions",
        temperature=0.01,
        retry=10,
    ),
    "abab7-preview": partial(
        GPT4V,
        model="abab7-chat-preview",
        api_base="https://api.minimax.io/v1/chat/completions",
        temperature=0.01,
        retry=10,
    ),
    "MiniMax-M2.7": partial(
        GPT4V,
        model="MiniMax-M2.7",
        api_base="https://api.minimax.io/v1/chat/completions",
        temperature=0.01,
        retry=10,
    ),
    "MiniMax-M2.7-highspeed": partial(
        GPT4V,
        model="MiniMax-M2.7-highspeed",
        api_base="https://api.minimax.io/v1/chat/completions",
        temperature=0.01,
        retry=10,
    ),
    # CongRong
    "CongRong-v1.5": partial(CWWrapper, model="cw-congrong-v1.5", temperature=0, retry=10),
    "CongRong-v2.0": partial(CWWrapper, model="cw-congrong-v2.0", temperature=0, retry=10),
    # SenseNova
    # "SenseNova-V6-Pro": partial(
    #     SenseChatVisionAPI, model="SenseNova-V6-Pro", temperature=0, retry=10
    # ),
    # "SenseNova-V6-Reasoner": partial(
    #     SenseChatVisionAPI, model="SenseNova-V6-Reasoner", temperature=0, retry=10
    # ),
    # "SenseNova-V6-5-Pro": partial(
    #     SenseChatVisionAPI, model="SenseNova-V6-5-Pro", retry=10
    # ),
    "HunYuan-Vision": partial(
        HunyuanVision, model="hunyuan-vision", temperature=0, retry=10
    ),
    "HunYuan-Standard-Vision": partial(
        HunyuanVision, model="hunyuan-standard-vision", temperature=0, retry=10
    ),
    "HunYuan-Large-Vision": partial(
        HunyuanVision, model="hunyuan-large-vision", temperature=0, retry=10
    ),
    # "BailingMM-Lite-1203": partial(
    #     bailingMMAPI, model="BailingMM-Lite-1203", temperature=0, retry=10
    # ),
    # "BailingMM-Pro-0120": partial(
    #     bailingMMAPI, model="BailingMM-Pro-0120", temperature=0, retry=10
    # ),
    # # BlueLM-2.5
    # "BlueLM-2.5-3B": partial(BlueLM_API, model="BlueLM-2.5-3B", temperature=0, retry=3),
    # JiuTian-VL
    "JTVL": partial(JTVLChatAPI, model="jt-vl-chat", temperature=0, retry=10),
    "Taiyi": partial(TaiyiAPI, model="taiyi", temperature=0, retry=10),
    # TeleMM
    "TeleMM": partial(TeleMMAPI, model="TeleAI/TeleMM", temperature=0, retry=10),
    "Qwen2.5-VL-32B-Instruct-SiliconFlow": partial(
        SiliconFlowAPI, model="Qwen/Qwen2.5-VL-32B-Instruct", temperature=0, retry=10),
    # lmdeploy api
    "lmdeploy": partial(
        LMDeployAPI,
        api_base="http://0.0.0.0:23333/v1/chat/completions",
        temperature=0,
        retry=10,
    ),
    "lmdeploy_internvl_78B_MPO": partial(
        LMDeployAPI,
        api_base="http://0.0.0.0:23333/v1/chat/completions",
        temperature=0,
        retry=10,
        timeout=100,
    ),
    "lmdeploy_qvq_72B_preview": partial(
        LMDeployAPI,
        api_base="http://0.0.0.0:23333/v1/chat/completions",
        temperature=0,
        retry=10,
        timeout=300,
    ),
    'Taichu-VLR-3B': partial(
        TaichuVLRAPI, 
        model='taichu_vlr_3b', 
        url="https://platform.wair.ac.cn/maas/v1/chat/completions"
    ),
    'Taichu-VLR-7B': partial(
        TaichuVLRAPI, 
        model='taichu_vlr_7b', 
        url="https://platform.wair.ac.cn/maas/v1/chat/completions"
    ),
    # doubao_vl
    "DoubaoVL": partial(
        DoubaoVL, model="Doubao-1.5-vision-pro", temperature=0, retry=3, verbose=False
    ),
    "Seed1.5-VL": partial(
        DoubaoVL, 
        model="doubao-1-5-thinking-vision-pro-250428", 
        temperature=0,
        retry=3, 
        verbose=False, 
        max_tokens=16384,
    ),
    "Seed1.6": partial(
        DoubaoVL, 
        model="doubao-seed-1.6-250615", 
        temperature=0,
        retry=3, 
        verbose=False, 
        max_tokens=16384,
    ),
    "Seed1.6-Flash": partial(
        DoubaoVL, 
        model="doubao-seed-1.6-flash-250615", 
        temperature=0,
        retry=3, 
        verbose=False, 
        max_tokens=16384,
    ),
    "Seed1.6-Thinking": partial(
        DoubaoVL, 
        model="doubao-seed-1.6-thinking-250615", 
        temperature=0,
        retry=3, 
        verbose=False, 
        max_tokens=16384,
    ),
    # Shopee MUG-U
    'MUG-U-7B': partial(
        MUGUAPI, 
        model='MUG-U', 
        temperature=0,  
        retry=10, 
        verbose=False, 
        timeout=300),
    # grok
    "grok-vision-beta": partial(
        GPT4V,
        model="grok-vision-beta",
        api_base="https://api.x.ai/v1/chat/completions",
        temperature=0,
        retry=10,
    ),
    "grok-2-vision-1212": partial(
        GPT4V,
        model="grok-2-vision",
        api_base="https://api.x.ai/v1/chat/completions",
        temperature=0,
        retry=10,
    ),
    "grok-4-0709": partial(
        GPT4V,
        model="grok-4-0709",
        api_base="https://api.x.ai/v1/chat/completions",
        temperature=0,
        retry=3,
        timeout=1200, 
        max_tokens=16384
    ),
    # kimi
    "moonshot-v1-8k": partial(
        GPT4V,
        model="moonshot-v1-8k-vision-preview",
        api_base="https://api.moonshot.cn/v1/chat/completions",
        temperature=0,
        retry=10,
    ),
    "moonshot-v1-32k": partial(
        GPT4V,
        model="moonshot-v1-32k-vision-preview",
        api_base="https://api.moonshot.cn/v1/chat/completions",
        temperature=0,
        retry=10,
    ),
    "moonshot-v1-128k": partial(
        GPT4V,
        model="moonshot-v1-128k-vision-preview",
        api_base="https://api.moonshot.cn/v1/chat/completions",
        temperature=0,
        retry=10,
    ),
    'ernie4.5-turbo': partial(
        GPT4V,
        model='ernie-4.5-turbo-vl-32k', 
        temperature=0,
        retry=3, 
        max_tokens=12000, 
    ),
    'ernie4.5-a3b': partial(
        GPT4V,
        model='ernie-4.5-vl-28b-a3b', 
        temperature=0,
        retry=3, 
        max_tokens=8000,
    )
}

import copy as cp
api_models['gpt-5'] = cp.deepcopy(api_models['gpt-5-2025-08-07'])
api_models['gpt-5-mini'] = cp.deepcopy(api_models['gpt-5-mini-2025-08-07'])
api_models['gpt-5-nano'] = cp.deepcopy(api_models['gpt-5-nano-2025-08-07'])

emu_series = {
    "emu2_chat": partial(Emu, model_path="BAAI/Emu2-Chat"),
    "emu3_chat": partial(Emu3_chat, model_path="BAAI/Emu3-Chat"),
    "emu3_gen": partial(Emu3_gen, model_path="BAAI/Emu3-Gen"),
}

granite_vision_series = {
    'granite_vision_3.1_2b_preview': partial(GraniteVision3, model_path="ibm-granite/granite-vision-3.1-2b-preview"),
    'granite_vision_3.2_2b': partial(GraniteVision3, model_path="ibm-granite/granite-vision-3.2-2b"),
    'granite_vision_3.3_2b': partial(GraniteVision3, model_path="ibm-granite/granite-vision-3.3-2b"),
}

mmalaya_series = {
    "MMAlaya": partial(MMAlaya, model_path="DataCanvas/MMAlaya"),
    "MMAlaya2": partial(MMAlaya2, model_path="DataCanvas/MMAlaya2"),
}

minicpm_series = {
    "MiniCPM-V": partial(MiniCPM_V, model_path="openbmb/MiniCPM-V"),
    "MiniCPM-V-2": partial(MiniCPM_V, model_path="openbmb/MiniCPM-V-2"),
    "MiniCPM-Llama3-V-2_5": partial(
        MiniCPM_Llama3_V, model_path="openbmb/MiniCPM-Llama3-V-2_5"
    ),
    "MiniCPM-V-2_6": partial(MiniCPM_V_2_6, model_path="openbmb/MiniCPM-V-2_6"),
    "MiniCPM-o-2_6": partial(MiniCPM_o_2_6, model_path="openbmb/MiniCPM-o-2_6"),
}

xtuner_series = {
    "llava-internlm2-7b": partial(
        LLaVA_XTuner,
        llm_path="internlm/internlm2-chat-7b",
        llava_path="xtuner/llava-internlm2-7b",
        visual_select_layer=-2,
        prompt_template="internlm2_chat",
    ),
    "llava-internlm2-20b": partial(
        LLaVA_XTuner,
        llm_path="internlm/internlm2-chat-20b",
        llava_path="xtuner/llava-internlm2-20b",
        visual_select_layer=-2,
        prompt_template="internlm2_chat",
    ),
    "llava-internlm-7b": partial(
        LLaVA_XTuner,
        llm_path="internlm/internlm-chat-7b",
        llava_path="xtuner/llava-internlm-7b",
        visual_select_layer=-2,
        prompt_template="internlm_chat",
    ),
    "llava-v1.5-7b-xtuner": partial(
        LLaVA_XTuner,
        llm_path="lmsys/vicuna-7b-v1.5",
        llava_path="xtuner/llava-v1.5-7b-xtuner",
        visual_select_layer=-2,
        prompt_template="vicuna",
    ),
    "llava-v1.5-13b-xtuner": partial(
        LLaVA_XTuner,
        llm_path="lmsys/vicuna-13b-v1.5",
        llava_path="xtuner/llava-v1.5-13b-xtuner",
        visual_select_layer=-2,
        prompt_template="vicuna",
    ),
    "llava-llama-3-8b": partial(
        LLaVA_XTuner,
        llm_path="xtuner/llava-llama-3-8b-v1_1",
        llava_path="xtuner/llava-llama-3-8b-v1_1",
        visual_select_layer=-2,
        prompt_template="llama3_chat",
    ),
}

qwen_series = {
    # "qwen_base": partial(QwenVL, model_path="Qwen/Qwen-VL"),
    # "qwen_chat": partial(QwenVLChat, model_path="Qwen/Qwen-VL-Chat"),
    "monkey": partial(Monkey, model_path="echo840/Monkey"),
    "monkey-chat": partial(MonkeyChat, model_path="echo840/Monkey-Chat"),
    "minimonkey": partial(MiniMonkey, model_path="mx262/MiniMonkey"),
}

thyme_series = {
    "Thyme-7B": partial(Thyme, model_path="Kwai-Keye/Thyme-RL")
}

llava_series = {
    "llava_v1.5_7b": partial(LLaVA, model_path="liuhaotian/llava-v1.5-7b"),
    "llava_v1.5_13b": partial(LLaVA, model_path="liuhaotian/llava-v1.5-13b"),
    "llava_v1_7b": partial(LLaVA, model_path=LLAVA_V1_7B_MODEL_PTH),
    "sharegpt4v_7b": partial(LLaVA, model_path="Lin-Chen/ShareGPT4V-7B"),
    "sharegpt4v_13b": partial(LLaVA, model_path="Lin-Chen/ShareGPT4V-13B"),
    "llava_next_vicuna_7b": partial(
        LLaVA_Next, model_path="llava-hf/llava-v1.6-vicuna-7b-hf"
    ),
    "llava_next_vicuna_13b": partial(
        LLaVA_Next, model_path="llava-hf/llava-v1.6-vicuna-13b-hf"
    ),
    "llava_next_mistral_7b": partial(
        LLaVA_Next, model_path="llava-hf/llava-v1.6-mistral-7b-hf"
    ),
    "llava_next_yi_34b": partial(LLaVA_Next, model_path="llava-hf/llava-v1.6-34b-hf"),
    "llava_next_llama3": partial(
        LLaVA_Next, model_path="llava-hf/llama3-llava-next-8b-hf"
    ),
    "llava_next_72b": partial(LLaVA_Next, model_path="llava-hf/llava-next-72b-hf"),
    "llava_next_110b": partial(LLaVA_Next, model_path="llava-hf/llava-next-110b-hf"),
    "llava_next_qwen_32b": partial(
        LLaVA_Next2, model_path="lmms-lab/llava-next-qwen-32b"
    ),
    "llava_next_interleave_7b": partial(
        LLaVA_Next, model_path="llava-hf/llava-interleave-qwen-7b-hf"
    ),
    "llava_next_interleave_7b_dpo": partial(
        LLaVA_Next, model_path="llava-hf/llava-interleave-qwen-7b-dpo-hf"
    ),
    "llava-onevision-qwen2-0.5b-ov-hf": partial(
        LLaVA_OneVision_HF, model_path="llava-hf/llava-onevision-qwen2-0.5b-ov-hf"
    ),
    "llava-onevision-qwen2-0.5b-si-hf": partial(
        LLaVA_OneVision_HF, model_path="llava-hf/llava-onevision-qwen2-0.5b-si-hf"
    ),
    "llava-onevision-qwen2-7b-ov-hf": partial(
        LLaVA_OneVision_HF, model_path="llava-hf/llava-onevision-qwen2-7b-ov-hf"
    ),
    "llava-onevision-qwen2-7b-si-hf": partial(
        LLaVA_OneVision_HF, model_path="llava-hf/llava-onevision-qwen2-7b-si-hf"
    ),
    "llava_onevision_qwen2_0.5b_si": partial(
        LLaVA_OneVision, model_path="lmms-lab/llava-onevision-qwen2-0.5b-si"
    ),
    "llava_onevision_qwen2_7b_si": partial(
        LLaVA_OneVision, model_path="lmms-lab/llava-onevision-qwen2-7b-si"
    ),
    "llava_onevision_qwen2_72b_si": partial(
        LLaVA_OneVision, model_path="lmms-lab/llava-onevision-qwen2-72b-si"
    ),
    "llava_onevision_qwen2_0.5b_ov": partial(
        LLaVA_OneVision, model_path="lmms-lab/llava-onevision-qwen2-0.5b-ov"
    ),
    "llava_onevision_qwen2_7b_ov": partial(
        LLaVA_OneVision, model_path="lmms-lab/llava-onevision-qwen2-7b-ov"
    ),
    "llava_onevision_qwen2_72b_ov": partial(
        LLaVA_OneVision, model_path="lmms-lab/llava-onevision-qwen2-72b-ov-sft"
    ),
    "Aquila-VL-2B": partial(LLaVA_OneVision, model_path="BAAI/Aquila-VL-2B-llava-qwen"),
    "llava_video_qwen2_7b": partial(
        LLaVA_OneVision, model_path="lmms-lab/LLaVA-Video-7B-Qwen2"
    ),
    "llava_video_qwen2_72b": partial(
        LLaVA_OneVision, model_path="lmms-lab/LLaVA-Video-72B-Qwen2"
    ),
}

varco_vision_series = {
    "varco-vision-hf": partial(
        LLaVA_OneVision_HF, model_path="NCSOFT/VARCO-VISION-14B-HF"
    ),
    "varco-vision-2-1.7b": partial(
        VarcoVision, model_path="NCSOFT/VARCO-VISION-2.0-1.7B"
    ),
    "varco-vision-2-14b": partial(
        VarcoVision, model_path="NCSOFT/VARCO-VISION-2.0-14B"
    ),
}

# vita_series = {
#     "vita": partial(VITA, model_path="VITA-MLLM/VITA", root=VITA_ROOT),
#     "vita_qwen2": partial(VITAQwen2, model_path="VITA-MLLM/VITA-1.5", root=VITA_ROOT),
# }

# long_vita_series = {
#     "Long-VITA-16K": partial(
#         LongVITA, model_path="VITA-MLLM/Long-VITA-16K_HF", max_num_frame=128
#     ),
#     "Long-VITA-128K": partial(
#         LongVITA, model_path="VITA-MLLM/Long-VITA-128K_HF", max_num_frame=256
#     ),
#     "Long-VITA-1M": partial(
#         LongVITA, model_path="VITA-MLLM/Long-VITA-1M_HF", max_num_frame=256
#     ),
# }

# internvl = {
#     "InternVL-Chat-V1-1": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL-Chat-V1-1", version="V1.1"
#     ),
#     "InternVL-Chat-V1-2": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL-Chat-V1-2", version="V1.2"
#     ),
#     "InternVL-Chat-V1-2-Plus": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL-Chat-V1-2-Plus", version="V1.2"
#     ),
#     "InternVL-Chat-V1-5": partial(
#         InternVLChat,
#         model_path="OpenGVLab/InternVL-Chat-V1-5",
#         version="V1.5",
#     )
# }

# mini_internvl = {
#     "Mini-InternVL-Chat-2B-V1-5": partial(
#         InternVLChat, model_path="OpenGVLab/Mini-InternVL-Chat-2B-V1-5", version="V1.5"
#     ),
#     "Mini-InternVL-Chat-4B-V1-5": partial(
#         InternVLChat, model_path="OpenGVLab/Mini-InternVL-Chat-4B-V1-5", version="V1.5"
#     ),
# }

# internvl2 = {
#     "InternVL2-1B": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL2-1B", version="V2.0"
#     ),
#     "InternVL2-2B": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL2-2B", version="V2.0"
#     ),
#     "InternVL2-4B": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL2-4B", version="V2.0"
#     ),
#     "InternVL2-8B": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL2-8B", version="V2.0"
#     ),
#     "InternVL2-26B": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL2-26B", version="V2.0"
#     ),
#     "InternVL2-40B": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL2-40B", version="V2.0"
#     ),
#     "InternVL2-76B": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL2-Llama3-76B", version="V2.0"
#     ),
#     "InternVL2-8B-MPO": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL2-8B-MPO", version="V2.0"
#     ),
#     "InternVL2-8B-MPO-CoT": partial(
#         InternVLChat,
#         model_path="OpenGVLab/InternVL2-8B-MPO",
#         version="V2.0",
#         use_mpo_prompt=True,
#     ),
# }

# internvl2_5 = {
#     "InternVL2_5-1B": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL2_5-1B", version="V2.0"
#     ),
#     "InternVL2_5-2B": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL2_5-2B", version="V2.0"
#     ),
#     "QTuneVL1-2B": partial(
#         InternVLChat, model_path="hanchaow/QTuneVL1-2B", version="V2.0"
#     ),
#     "InternVL2_5-4B": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL2_5-4B", version="V2.0"
#     ),
#     "InternVL2_5-8B": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL2_5-8B", version="V2.0"
#     ),
#     "InternVL2_5-26B": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL2_5-26B", version="V2.0"
#     ),
#     "InternVL2_5-38B": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL2_5-38B", version="V2.0"
#     ),
#     "InternVL2_5-78B": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL2_5-78B", version="V2.0"
#     ),
#     # InternVL2.5 series with Best-of-N evaluation
#     "InternVL2_5-8B-BoN-8": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL2_5-8B", version="V2.0",
#         best_of_n=8, reward_model_path="OpenGVLab/VisualPRM-8B",
#     ),
# }

# internvl2_5_mpo = {
#     "InternVL2_5-1B-MPO": partial(
#         InternVLChat,
#         model_path="OpenGVLab/InternVL2_5-1B-MPO",
#         version="V2.0",
#         use_mpo_prompt=True,
#     ),
#     "InternVL2_5-2B-MPO": partial(
#         InternVLChat,
#         model_path="OpenGVLab/InternVL2_5-2B-MPO",
#         version="V2.0",
#         use_mpo_prompt=True,
#     ),
#     "InternVL2_5-4B-MPO": partial(
#         InternVLChat,
#         model_path="OpenGVLab/InternVL2_5-4B-MPO",
#         version="V2.0",
#         use_mpo_prompt=True,
#     ),
#     "InternVL2_5-8B-MPO": partial(
#         InternVLChat,
#         model_path="OpenGVLab/InternVL2_5-8B-MPO",
#         version="V2.0",
#         use_mpo_prompt=True,
#     ),
#     "InternVL2_5-26B-MPO": partial(
#         InternVLChat,
#         model_path="OpenGVLab/InternVL2_5-26B-MPO",
#         version="V2.0",
#         use_mpo_prompt=True,
#     ),
#     "InternVL2_5-38B-MPO": partial(
#         InternVLChat,
#         model_path="OpenGVLab/InternVL2_5-38B-MPO",
#         version="V2.0",
#         use_mpo_prompt=True,
#     ),
#     "InternVL2_5-78B-MPO": partial(
#         InternVLChat,
#         model_path="OpenGVLab/InternVL2_5-78B-MPO",
#         version="V2.0",
#         use_mpo_prompt=True,
#     ),
#     "InternVL2_5-8B-GUI": partial(
#         InternVLChat,
#         model_path="/fs-computility/mllm1/shared/zhaoxiangyu/models/internvl2_5_8b_internlm2_5_7b_dynamic_res_stage1", 
#         version="V2.0", 
#         max_new_tokens=512,
#         screen_parse=False,
#     ),
#      "InternVL3-7B-GUI": partial(
#         InternVLChat,
#         model_path="/fs-computility/mllm1/shared/zhaoxiangyu/GUI/checkpoints/internvl3_7b_dynamic_res_stage1_56/", 
#         version="V2.0", 
#         max_new_tokens=512,
#         screen_parse=False,
#     ),
# }

# internvl3 = {
#     "InternVL3-1B": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL3-1B", version="V2.0"
#     ),
#     "InternVL3-2B": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL3-2B", version="V2.0"
#     ),
#     "InternVL3-8B": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL3-8B", version="V2.0",
#     ),
#     "InternVL3-9B": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL3-9B", version="V2.0"
#     ),
#     "InternVL3-14B": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL3-14B", version="V2.0"
#     ),
#     "InternVL3-38B": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL3-38B", version="V2.0"
#     ),
#     "InternVL3-78B": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL3-78B", version="V2.0"
#     ),
# }

# # --------- deserve deserve to note --------- #
# internvl3_5 = {
#     "InternVL3_5-1B": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL3_5-1B", version="V2.0"
#     ),
#     "InternVL3_5-2B": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL3_5-2B", version="V2.0"
#     ),
#     "InternVL3_5-4B": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL3_5-4B", version="V2.0"
#     ),
#     "InternVL3_5-8B": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL3_5-8B", version="V2.0"
#     ),
#     "InternVL3_5-14B": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL3_5-14B", version="V2.0"
#     ),
#     "InternVL3_5-GPT-OSS-20B-A4B-Preview": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL3_5-GPT-OSS-20B-A4B-Preview", version="V2.0"
#     ),
#     "InternVL3_5-30B-A3B": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL3_5-30B-A3B", version="V2.0"
#     ),
#     "InternVL3_5-38B": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL3_5-38B", version="V2.0"
#     ),
#     "InternVL3_5-241B-A28B": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL3_5-241B-A28B", version="V2.0"
#     ),

#     "InternVL3_5-1B-Thinking": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL3_5-1B", use_lmdeploy=True,
#         max_new_tokens=2**16, cot_prompt_version="r1", do_sample=True, version="V2.0"
#     ),
#     "InternVL3_5-2B-Thinking": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL3_5-2B", use_lmdeploy=True,
#         max_new_tokens=2**16, cot_prompt_version="r1", do_sample=True, version="V2.0"
#     ),
#     "InternVL3_5-4B-Thinking": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL3_5-4B", use_lmdeploy=True,
#         max_new_tokens=2**16, cot_prompt_version="r1", do_sample=True, version="V2.0"
#     ),
#     "InternVL3_5-8B-Thinking": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL3_5-8B", use_lmdeploy=True,
#         max_new_tokens=2**16, cot_prompt_version="r1", do_sample=True, version="V2.0"
#     ),
#     "InternVL3_5-14B-Thinking": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL3_5-14B", use_lmdeploy=True,
#         max_new_tokens=2**16, cot_prompt_version="r1", do_sample=True, version="V2.0"
#     ),
#     "InternVL3_5-GPT-OSS-20B-A4B-Preview-Thinking": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL3_5-GPT-OSS-20B-A4B-Preview", use_lmdeploy=True,
#         max_new_tokens=2**16, cot_prompt_version="r1", do_sample=True, version="V2.0"
#     ),
#     "InternVL3_5-30B-A3B-Thinking": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL3_5-30B-A3B", use_lmdeploy=True,
#         max_new_tokens=2**16, cot_prompt_version="r1", do_sample=True, version="V2.0"
#     ),
#     "InternVL3_5-38B-Thinking": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL3_5-38B", use_lmdeploy=True,
#         max_new_tokens=2**16, cot_prompt_version="r1", do_sample=True, version="V2.0"
#     ),
#     "InternVL3_5-241B-A28B-Thinking": partial(
#         InternVLChat, model_path="OpenGVLab/InternVL3_5-241B-A28B", use_lmdeploy=True,
#         max_new_tokens=2**16, cot_prompt_version="r1", do_sample=True, version="V2.0"
#     ),
# }

sail_series = {
    "SAIL-VL-2B": partial(SailVL, model_path="BytedanceDouyinContent/SAIL-VL-2B"),
    "SAIL-VL-1.5-2B": partial(SailVL, model_path="BytedanceDouyinContent/SAIL-VL-1d5-2B", use_msac = True),
    "SAIL-VL-1.5-8B": partial(SailVL, model_path="BytedanceDouyinContent/SAIL-VL-1d5-8B", use_msac = True),
    "SAIL-VL-1.6-8B": partial(SailVL, model_path="BytedanceDouyinContent/SAIL-VL-1d6-8B", use_msac = True),
    "SAIL-VL-1.7-Thinking-2B-2507": partial(SailVL, model_path="BytedanceDouyinContent/SAIL-VL-1d7-Thinking-2B-2507", use_msac = True, use_cot=True),
    "SAIL-VL-1.7-Thinking-8B-2507": partial(SailVL, model_path="BytedanceDouyinContent/SAIL-VL-1d7-Thinking-8B-2507", use_msac = True, use_cot=True),
}

ristretto_series = {
    "Ristretto-3B": partial(Ristretto, model_path="LiAutoAD/Ristretto-3B"),
}

yivl_series = {
    "Yi_VL_6B": partial(Yi_VL, model_path="01-ai/Yi-VL-6B", root=Yi_ROOT),
    "Yi_VL_34B": partial(Yi_VL, model_path="01-ai/Yi-VL-34B", root=Yi_ROOT),
}

xcomposer_series = {
    "XComposer": partial(XComposer, model_path="internlm/internlm-xcomposer-vl-7b"),
    "sharecaptioner": partial(ShareCaptioner, model_path="Lin-Chen/ShareCaptioner"),
    "XComposer2": partial(XComposer2, model_path="internlm/internlm-xcomposer2-vl-7b"),
    "XComposer2_1.8b": partial(
        XComposer2, model_path="internlm/internlm-xcomposer2-vl-1_8b"
    ),
    "XComposer2_4KHD": partial(
        XComposer2_4KHD, model_path="internlm/internlm-xcomposer2-4khd-7b"
    ),
    "XComposer2d5": partial(
        XComposer2d5, model_path="internlm/internlm-xcomposer2d5-7b"
    ),
}

minigpt4_series = {
    "MiniGPT-4-v2": partial(MiniGPT4, mode="v2", root=MiniGPT4_ROOT),
    "MiniGPT-4-v1-7B": partial(MiniGPT4, mode="v1_7b", root=MiniGPT4_ROOT),
    "MiniGPT-4-v1-13B": partial(MiniGPT4, mode="v1_13b", root=MiniGPT4_ROOT),
}

idefics_series = {
    "idefics_9b_instruct": partial(
        IDEFICS, model_path="HuggingFaceM4/idefics-9b-instruct"
    ),
    "idefics_80b_instruct": partial(
        IDEFICS, model_path="HuggingFaceM4/idefics-80b-instruct"
    ),
    "idefics2_8b": partial(IDEFICS2, model_path="HuggingFaceM4/idefics2-8b"),
    # Idefics3 follows Idefics2 Pattern
    "Idefics3-8B-Llama3": partial(
        IDEFICS2, model_path="HuggingFaceM4/Idefics3-8B-Llama3"
    ),
}

smolvlm_series = {
    "SmolVLM-256M": partial(SmolVLM, model_path="HuggingFaceTB/SmolVLM-256M-Instruct"),
    "SmolVLM-500M": partial(SmolVLM, model_path="HuggingFaceTB/SmolVLM-500M-Instruct"),
    "SmolVLM": partial(SmolVLM, model_path="HuggingFaceTB/SmolVLM-Instruct"),
    "SmolVLM-DPO": partial(SmolVLM, model_path="HuggingFaceTB/SmolVLM-Instruct-DPO"),
    "SmolVLM-Synthetic": partial(SmolVLM, model_path="HuggingFaceTB/SmolVLM-Synthetic"),
    "SmolVLM2-256M": partial(
        SmolVLM2, model_path="HuggingFaceTB/SmolVLM2-256M-Video-Instruct"
    ),
    "SmolVLM2-500M": partial(
        SmolVLM2, model_path="HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
    ),
    "SmolVLM2": partial(SmolVLM2, model_path="HuggingFaceTB/SmolVLM2-2.2B-Instruct"),
}

instructblip_series = {
    "instructblip_7b": partial(InstructBLIP, name="instructblip_7b"),
    "instructblip_13b": partial(InstructBLIP, name="instructblip_13b"),
}

deepseekvl_series = {
    "deepseek_vl_7b": partial(DeepSeekVL, model_path="deepseek-ai/deepseek-vl-7b-chat"),
    "deepseek_vl_1.3b": partial(
        DeepSeekVL, model_path="deepseek-ai/deepseek-vl-1.3b-chat"
    ),
}

deepseekvl2_series = {
    "deepseek_vl2_tiny": partial(
        DeepSeekVL2, model_path="deepseek-ai/deepseek-vl2-tiny"
    ),
    "deepseek_vl2_small": partial(
        DeepSeekVL2, model_path="deepseek-ai/deepseek-vl2-small"
    ),
    "deepseek_vl2": partial(DeepSeekVL2, model_path="deepseek-ai/deepseek-vl2"),
}

janus_series = {
    "Janus-1.3B": partial(Janus, model_path="deepseek-ai/Janus-1.3B"),
    "Janus-Pro-1B": partial(Janus, model_path="deepseek-ai/Janus-Pro-1B"),
    "Janus-Pro-7B": partial(Janus, model_path="deepseek-ai/Janus-Pro-7B"),
}

cogvlm_series = {
    "cogvlm-grounding-generalist": partial(
        CogVlm,
        model_path="THUDM/cogvlm-grounding-generalist-hf",
        tokenizer_name="lmsys/vicuna-7b-v1.5",
    ),
    "cogvlm-chat": partial(
        CogVlm, model_path="THUDM/cogvlm-chat-hf", tokenizer_name="lmsys/vicuna-7b-v1.5"
    ),
    "cogvlm2-llama3-chat-19B": partial(
        CogVlm, model_path="THUDM/cogvlm2-llama3-chat-19B"
    ),
    "glm-4v-9b": partial(GLM4v, model_path="THUDM/glm-4v-9b"),
    "glm-4.1v-9b-base": partial(GLM4_1v, model_path="THUDM/GLM-4.1V-9B-Base"),
    "glm-4.1v-9b-thinking": partial(GLM4_1v, model_path="THUDM/GLM-4.1V-9B-Thinking"),
}

wemm_series = {
    "WeMM": partial(WeMM, model_path="feipengma/WeMM"),
}

cambrian_series = {
    "cambrian_8b": partial(Cambrian, model_path="nyu-visionx/cambrian-8b"),
    "cambrian_13b": partial(Cambrian, model_path="nyu-visionx/cambrian-13b"),
    "cambrian_34b": partial(Cambrian, model_path="nyu-visionx/cambrian-34b"),
}

chameleon_series = {
    "chameleon_7b": partial(Chameleon, model_path="facebook/chameleon-7b"),
    "chameleon_30b": partial(Chameleon, model_path="facebook/chameleon-30b"),
}

# vila_series = {
#     "VILA1.5-3b": partial(VILA, model_path="Efficient-Large-Model/VILA1.5-3b"),
#     "Llama-3-VILA1.5-8b": partial(
#         VILA, model_path="Efficient-Large-Model/Llama-3-VILA1.5-8b"
#     ),
#     "VILA1.5-13b": partial(VILA, model_path="Efficient-Large-Model/VILA1.5-13b"),
#     "VILA1.5-40b": partial(VILA, model_path="Efficient-Large-Model/VILA1.5-40b"),
#     "NVILA-8B": partial(NVILA, model_path="Efficient-Large-Model/NVILA-8B"),
#     "NVILA-15B": partial(NVILA, model_path="Efficient-Large-Model/NVILA-15B"),
# }

ovis_series = {
    "Ovis1.5-Llama3-8B": partial(Ovis, model_path="AIDC-AI/Ovis1.5-Llama3-8B"),
    "Ovis1.5-Gemma2-9B": partial(Ovis, model_path="AIDC-AI/Ovis1.5-Gemma2-9B"),
    "Ovis1.6-Gemma2-9B": partial(Ovis1_6, model_path="AIDC-AI/Ovis1.6-Gemma2-9B"),
    "Ovis1.6-Llama3.2-3B": partial(Ovis1_6, model_path="AIDC-AI/Ovis1.6-Llama3.2-3B"),
    "Ovis1.6-Gemma2-27B": partial(
        Ovis1_6_Plus, model_path="AIDC-AI/Ovis1.6-Gemma2-27B"
    ),
    "Ovis2-1B": partial(Ovis2, model_path="AIDC-AI/Ovis2-1B"),
    "Ovis2-2B": partial(Ovis2, model_path="AIDC-AI/Ovis2-2B"),
    "Ovis2-4B": partial(Ovis2, model_path="AIDC-AI/Ovis2-4B"),
    "Ovis2-8B": partial(Ovis2, model_path="AIDC-AI/Ovis2-8B"),
    "Ovis2-16B": partial(Ovis2, model_path="AIDC-AI/Ovis2-16B"),
    "Ovis2-34B": partial(Ovis2, model_path="AIDC-AI/Ovis2-34B"),
    "Ovis-U1-3B": partial(OvisU1, model_path="AIDC-AI/Ovis-U1-3B"),
}

mantis_series = {
    "Mantis-8B-siglip-llama3": partial(
        Mantis, model_path="TIGER-Lab/Mantis-8B-siglip-llama3"
    ),
    "Mantis-8B-clip-llama3": partial(
        Mantis, model_path="TIGER-Lab/Mantis-8B-clip-llama3"
    ),
    "Mantis-8B-Idefics2": partial(Mantis, model_path="TIGER-Lab/Mantis-8B-Idefics2"),
    "Mantis-8B-Fuyu": partial(Mantis, model_path="TIGER-Lab/Mantis-8B-Fuyu"),
}

phi3_series = {
    "Phi-3-Vision": partial(
        Phi3Vision, model_path="microsoft/Phi-3-vision-128k-instruct"
    ),
    "Phi-3.5-Vision": partial(
        Phi3_5Vision, model_path="microsoft/Phi-3.5-vision-instruct"
    ),
}

phi4_series = {
    'Phi-4-Vision': partial(Phi4Multimodal, model_path='microsoft/Phi-4-multimodal-instruct'),
}

xgen_mm_series = {
    "xgen-mm-phi3-interleave-r-v1.5": partial(
        XGenMM, model_path="Salesforce/xgen-mm-phi3-mini-instruct-interleave-r-v1.5"
    ),
    "xgen-mm-phi3-dpo-r-v1.5": partial(
        XGenMM, model_path="Salesforce/xgen-mm-phi3-mini-instruct-dpo-r-v1.5"
    ),
}

hawkvl_series = {
    "HawkVL-2B": partial(
        HawkVL,
        model_path="xjtupanda/HawkVL-2B",
        min_pixels=4 * 28 * 28,
        max_pixels=6800 * 28 * 28,
        use_custom_prompt=True
    )
}

# qwen2vl_series = {
    # "Qwen-VL-Max-20250813": partial(
    #     Qwen2VLAPI,
    #     model="qwen-vl-max-2025-08-13",
    #     min_pixels=1280 * 28 * 28,
    #     max_pixels=16384 * 28 * 28,
    #     max_length=8192,
    # ),
    # "Qwen-VL-Max-0809": partial(
    #     Qwen2VLAPI,
    #     model="qwen-vl-max-0809",
    #     min_pixels=1280 * 28 * 28,
    #     max_pixels=16384 * 28 * 28,
    # ),
    # "Qwen-VL-Plus-0809": partial(
    #     Qwen2VLAPI,
    #     model="qwen-vl-plus-0809",
    #     min_pixels=1280 * 28 * 28,
    #     max_pixels=16384 * 28 * 28,
    # ),
#     "QVQ-72B-Preview": partial(
#         Qwen2VLChat,
#         model_path="Qwen/QVQ-72B-Preview",
#         min_pixels=1280 * 28 * 28,
#         max_pixels=16384 * 28 * 28,
#         system_prompt="You are a helpful and harmless assistant. You are Qwen developed by Alibaba. You should think step-by-step.",
#         max_new_tokens=8192,
#         post_process=False,
#     ),
#     "Qwen2-VL-72B-Instruct": partial(
#         Qwen2VLChat,
#         model_path="Qwen/Qwen2-VL-72B-Instruct",
#         min_pixels=1280 * 28 * 28,
#         max_pixels=16384 * 28 * 28,
#     ),
#     "Qwen2-VL-7B-Instruct": partial(
#         Qwen2VLChat,
#         model_path="Qwen/Qwen2-VL-7B-Instruct",
#         min_pixels=1280 * 28 * 28,
#         max_pixels=16384 * 28 * 28,
#     ),
#     "Qwen2-VL-7B-Instruct-AWQ": partial(
#         Qwen2VLChat,
#         model_path="Qwen/Qwen2-VL-7B-Instruct-AWQ",
#         min_pixels=1280 * 28 * 28,
#         max_pixels=16384 * 28 * 28,
#     ),
#     "Qwen2-VL-7B-Instruct-GPTQ-Int4": partial(
#         Qwen2VLChat,
#         model_path="Qwen/Qwen2-VL-7B-Instruct-GPTQ-Int4",
#         min_pixels=1280 * 28 * 28,
#         max_pixels=16384 * 28 * 28,
#     ),
#     "Qwen2-VL-7B-Instruct-GPTQ-Int8": partial(
#         Qwen2VLChat,
#         model_path="Qwen/Qwen2-VL-7B-Instruct-GPTQ-Int8",
#         min_pixels=1280 * 28 * 28,
#         max_pixels=16384 * 28 * 28,
#     ),
#     "Qwen2-VL-2B-Instruct": partial(
#         Qwen2VLChat,
#         model_path="Qwen/Qwen2-VL-2B-Instruct",
#         min_pixels=1280 * 28 * 28,
#         max_pixels=16384 * 28 * 28,
#     ),
#     "Qwen2-VL-2B-Instruct-AWQ": partial(
#         Qwen2VLChat,
#         model_path="Qwen/Qwen2-VL-2B-Instruct-AWQ",
#         min_pixels=1280 * 28 * 28,
#         max_pixels=16384 * 28 * 28,
#     ),
#     "Qwen2-VL-2B-Instruct-GPTQ-Int4": partial(
#         Qwen2VLChat,
#         model_path="Qwen/Qwen2-VL-2B-Instruct-GPTQ-Int4",
#         min_pixels=1280 * 28 * 28,
#         max_pixels=16384 * 28 * 28,
#     ),
#     "Qwen2-VL-2B-Instruct-GPTQ-Int8": partial(
#         Qwen2VLChat,
#         model_path="Qwen/Qwen2-VL-2B-Instruct-GPTQ-Int8",
#         min_pixels=1280 * 28 * 28,
#         max_pixels=16384 * 28 * 28,
#     ),
#     "XinYuan-VL-2B-Instruct": partial(
#         Qwen2VLChat,
#         model_path="Cylingo/Xinyuan-VL-2B",
#         min_pixels=1280 * 28 * 28,
#         max_pixels=16384 * 28 * 28,
#     ),
#     "Qwen2.5-VL-3B-Instruct": partial(
#         Qwen2VLChat,
#         model_path="Qwen/Qwen2.5-VL-3B-Instruct",
#         min_pixels=1280 * 28 * 28,
#         max_pixels=16384 * 28 * 28,
#         use_custom_prompt=False,
#     ),
#     "Qwen2.5-VL-3B-Instruct-AWQ": partial(
#         Qwen2VLChat,
#         model_path="Qwen/Qwen2.5-VL-3B-Instruct-AWQ",
#         min_pixels=1280 * 28 * 28,
#         max_pixels=16384 * 28 * 28,
#         use_custom_prompt=False,
#     ),
#     "Qwen2.5-VL-7B-Instruct": partial(
#         Qwen2VLChat,
#         model_path="Qwen/Qwen2.5-VL-7B-Instruct",
#         min_pixels=1280 * 28 * 28,
#         max_pixels=16384 * 28 * 28,
#         use_custom_prompt=False,
#     ),
#     "Qwen2.5-VL-7B-Instruct-ForVideo": partial(
#         Qwen2VLChat,
#         model_path="Qwen/Qwen2.5-VL-7B-Instruct",
#         min_pixels=128 * 28 * 28,
#         max_pixels=768 * 28 * 28,
#         total_pixels=24576 * 28 * 28,
#         use_custom_prompt=False,
#     ),
#     "Qwen2.5-VL-7B-Instruct-AWQ": partial(
#         Qwen2VLChat,
#         model_path="Qwen/Qwen2.5-VL-7B-Instruct-AWQ",
#         min_pixels=1280 * 28 * 28,
#         max_pixels=16384 * 28 * 28,
#         use_custom_prompt=False,
#     ),
#     "Qwen2.5-VL-32B-Instruct": partial(
#         Qwen2VLChat,
#         model_path="Qwen/Qwen2.5-VL-32B-Instruct",
#         min_pixels=1280 * 28 * 28,
#         max_pixels=16384 * 28 * 28,
#         use_custom_prompt=False,
#     ),
#     "Qwen2.5-VL-72B-Instruct": partial(
#         Qwen2VLChat,
#         model_path="Qwen/Qwen2.5-VL-72B-Instruct",
#         min_pixels=1280 * 28 * 28,
#         max_pixels=16384 * 28 * 28,
#         use_custom_prompt=False,
#     ),
#     "MiMo-VL-7B-SFT": partial(
#         Qwen2VLChat,
#         model_path="XiaomiMiMo/MiMo-VL-7B-SFT",
#         min_pixels=1280 * 28 * 28,
#         max_pixels=16384 * 28 * 28,
#         use_custom_prompt=False,
#         use_lmdeploy=True
#     ),
#     "MiMo-VL-7B-RL": partial(
#         Qwen2VLChat,
#         model_path="XiaomiMiMo/MiMo-VL-7B-RL",
#         min_pixels=1280 * 28 * 28,
#         max_pixels=16384 * 28 * 28,
#         use_custom_prompt=False,
#         use_lmdeploy=True
#     ),
#     "Qwen2.5-VL-72B-Instruct-ForVideo": partial(
#         Qwen2VLChat,
#         model_path="Qwen/Qwen2.5-VL-72B-Instruct",
#         min_pixels=128 * 28 * 28,
#         max_pixels=768 * 28 * 28,
#         total_pixels=24576 * 28 * 28,
#         use_custom_prompt=False,
#     ),
#     "Qwen2.5-VL-72B-Instruct-AWQ": partial(
#         Qwen2VLChat,
#         model_path="Qwen/Qwen2.5-VL-72B-Instruct-AWQ",
#         min_pixels=1280 * 28 * 28,
#         max_pixels=16384 * 28 * 28,
#         use_custom_prompt=False,
#     ),
#     "Qwen2.5-Omni-7B-ForVideo": partial(
#         Qwen2VLChat,
#         model_path="Qwen/Qwen2.5-Omni-7B",
#         min_pixels=128 * 28 * 28,
#         max_pixels=768 * 28 * 28,
#         total_pixels=24576 * 28 * 28,
#         use_custom_prompt=False,
#         use_audio_in_video=True, # set use audio in video
#     ),
#     "Qwen2.5-Omni-7B": partial(
#         Qwen2VLChat,
#         model_path="Qwen/Qwen2.5-Omni-7B",
#         min_pixels=1280 * 28 * 28,
#         max_pixels=16384 * 28 * 28,
#         use_custom_prompt=False,
#     ),
#     'VLM-R1': partial(
#         VLMR1Chat, 
#         model_path='omlab/VLM-R1-Qwen2.5VL-3B-Math-0305', 
#         min_pixels=1280*28*28, 
#         max_pixels=16384*28*28, 
#         use_custom_prompt=False),
#     'VLAA-Thinker-Qwen2.5VL-3B': partial(
#         VLAAThinkerChat, 
#         model_path='UCSC-VLAA/VLAA-Thinker-Qwen2.5VL-3B', 
#         min_pixels=1280*28*28, 
#         max_pixels=16384*28*28, 
#         use_custom_prompt=False,
#         post_process=True, # post processing for evaluation
#         system_prompt=(''
#                     "You are VL-Thinking🤔, a helpful assistant with excellent reasoning ability."
#                     " A user asks you a question, and you should try to solve it."
#                     " You should first think about the reasoning process in the mind and then provides the user with the answer."
#                     " The reasoning process and answer are enclosed within <think> </think> and"
#                     "<answer> </answer> tags, respectively, i.e., <think> reasoning process here </think>"
#                     "<answer> answer here </answer>"
#                 ),
#     ),
#     'VLAA-Thinker-Qwen2.5VL-7B': partial(
#         VLAAThinkerChat, 
#         model_path='UCSC-VLAA/VLAA-Thinker-Qwen2.5VL-7B', 
#         min_pixels=1280*28*28, 
#         max_pixels=16384*28*28, 
#         use_custom_prompt=False,
#         post_process=True, # post processing for evaluation
#         system_prompt=(''
#                     "You are VL-Thinking🤔, a helpful assistant with excellent reasoning ability."
#                     " A user asks you a question, and you should try to solve it."
#                     " You should first think about the reasoning process in the mind and then provides the user with the answer."
#                     " The reasoning process and answer are enclosed within <think> </think> and"
#                     "<answer> </answer> tags, respectively, i.e., <think> reasoning process here </think>"
#                     "<answer> answer here </answer>"
#                 ),
#     ),
#     'WeThink-Qwen2.5VL-7B': partial(
#         WeThinkVL, 
#         model_path='yangjie-cv/WeThink-Qwen2.5VL-7B', 
#         min_pixels=1280*28*28, 
#         max_pixels=16384*28*28, 
#         use_custom_prompt=False,
#         system_prompt=("You FIRST think about the reasoning process as an internal monologue and then provide the final answer.\nThe reasoning process MUST BE enclosed within <think> </think> tags. The final answer MUST BE enclosed within <answer> </answer> tags."
#         ),
#     ),
# }

slime_series = {
    "Slime-7B": partial(SliME, model_path="yifanzhang114/SliME-vicuna-7B"),
    "Slime-8B": partial(SliME, model_path="yifanzhang114/SliME-Llama3-8B"),
    "Slime-13B": partial(SliME, model_path="yifanzhang114/SliME-vicuna-13B"),
}

eagle_series = {
    "Eagle-X4-8B-Plus": partial(Eagle, model_path="NVEagle/Eagle-X4-8B-Plus"),
    "Eagle-X4-13B-Plus": partial(Eagle, model_path="NVEagle/Eagle-X4-13B-Plus"),
    "Eagle-X5-7B": partial(Eagle, model_path="NVEagle/Eagle-X5-7B"),
    "Eagle-X5-13B": partial(Eagle, model_path="NVEagle/Eagle-X5-13B"),
    "Eagle-X5-13B-Chat": partial(Eagle, model_path="NVEagle/Eagle-X5-13B-Chat"),
    "Eagle-X5-34B-Chat": partial(Eagle, model_path="NVEagle/Eagle-X5-34B-Chat"),
    "Eagle-X5-34B-Plus": partial(Eagle, model_path="NVEagle/Eagle-X5-34B-Plus"),
}

moondream_series = {
    "Moondream1": partial(Moondream1, model_path="vikhyatk/moondream1"),
    "Moondream2": partial(Moondream2, model_path="vikhyatk/moondream2"),
}

llama_series = {
    "Llama-3.2-11B-Vision-Instruct": partial(
        llama_vision, model_path="meta-llama/Llama-3.2-11B-Vision-Instruct"
    ),
    "LLaVA-CoT": partial(llama_vision, model_path="Xkev/Llama-3.2V-11B-cot"),
    "Llama-3.2-90B-Vision-Instruct": partial(
        llama_vision, model_path="meta-llama/Llama-3.2-90B-Vision-Instruct"
    ),
    "Llama-4-Scout-17B-16E-Instruct": partial(
        llama4, model_path="meta-llama/Llama-4-Scout-17B-16E-Instruct", use_vllm=True
    ),
}

molmo_series = {
    "molmoE-1B-0924": partial(molmo, model_path="allenai/MolmoE-1B-0924"),
    "molmo-7B-D-0924": partial(molmo, model_path="allenai/Molmo-7B-D-0924"),
    "molmo-7B-O-0924": partial(molmo, model_path="allenai/Molmo-7B-O-0924"),
    "molmo-72B-0924": partial(molmo, model_path="allenai/Molmo-72B-0924"),
}

kosmos_series = {
    "Kosmos2": partial(Kosmos2, model_path="microsoft/kosmos-2-patch14-224")
}

points_series = {
    "POINTS-Yi-1.5-9B-Chat": partial(
        POINTS, model_path="WePOINTS/POINTS-Yi-1-5-9B-Chat"
    ),
    "POINTS-Qwen-2.5-7B-Chat": partial(
        POINTS, model_path="WePOINTS/POINTS-Qwen-2-5-7B-Chat"
    ),
    "POINTSV15-Qwen-2.5-7B-Chat": partial(
        POINTSV15, model_path="WePOINTS/POINTS-1-5-Qwen-2-5-7B-Chat"
    ),
}

nvlm_series = {
    "NVLM": partial(NVLM, model_path="nvidia/NVLM-D-72B"),
}

vintern_series = {
    "Vintern-3B-beta": partial(VinternChat, model_path="5CD-AI/Vintern-3B-beta"),
    "Vintern-1B-v2": partial(VinternChat, model_path="5CD-AI/Vintern-1B-v2"),
}

aria_series = {"Aria": partial(Aria, model_path="rhymes-ai/Aria")}

h2ovl_series = {
    "h2ovl-mississippi-2b": partial(H2OVLChat, model_path="h2oai/h2ovl-mississippi-2b"),
    "h2ovl-mississippi-1b": partial(
        H2OVLChat, model_path="h2oai/h2ovl-mississippi-800m"
    ),
}

valley_series = {
    "valley2": partial(
        Valley2Chat, model_path="bytedance-research/Valley-Eagle-7B"
    ),
    "valley2_dpo": partial(
        Valley2Chat, model_path="bytedance-research/Valley2-DPO"
    ),
}

ola_series = {
    "ola": partial(Ola, model_path="THUdyh/Ola-7b"),
}

xvl_series = {
    "X-VL-4B": partial(X_VL_HF, model_path="YannQi/X-VL-4B", temperature=0, retry=10),
}

ross_series = {
    "ross-qwen2-7b": partial(Ross, model_path="HaochenWang/ross-qwen2-7b"),
}

ursa_series = {
    "URSA-8B": partial(UrsaChat, model_path="URSA-MATH/URSA-8B"),
    "URSA-8B-PS-GRPO": partial(UrsaChat, model_path="URSA-MATH/URSA-8B-PS-GRPO")    
}

gemma_series = {
    "paligemma-3b-mix-448": partial(
        PaliGemma, model_path="google/paligemma-3b-mix-448"
    ),
    'Gemma3-4B': partial(Gemma3, model_path='google/gemma-3-4b-it'),
    'Gemma3-12B': partial(Gemma3, model_path='google/gemma-3-12b-it'),
    'Gemma3-27B': partial(Gemma3, model_path='google/gemma-3-27b-it')
}

# aguvis_series = {
#     "aguvis_7b": partial(
#         Qwen2VLChatAguvis,
#         model_path=os.getenv(
#             "EVAL_MODEL",
#             "xlangai/Aguvis-7B-720P",
#         ),
#         min_pixels=256 * 28 * 28,
#         max_pixels=46 * 26 * 28 * 28,
#         use_custom_prompt=False,
#         mode='grounding',
#     )
# }

kimi_series = {
    'Kimi-VL-A3B-Thinking': partial(KimiVL, model_path='moonshotai/Kimi-VL-A3B-Thinking'),
    'Kimi-VL-A3B-Instruct': partial(KimiVL, model_path='moonshotai/Kimi-VL-A3B-Instruct'),
    'Kimi-VL-A3B-Thinking-2506': partial(KimiVL, model_path='moonshotai/Kimi-VL-A3B-Thinking-2506', temperature=0.8, max_tokens=32768, extract_summary=True)
}

flash_vl = {
    'Flash-VL-2B-Dynamic-ISS': partial(FlashVL, model_path='FlashVL/FlashVL-2B-Dynamic-ISS')
}


oryx_series = {
    'oryx': partial(Oryx, model_path="THUdyh/Oryx-1.5-7B"),
}

# recommend: vllm serve moonshotai/Kimi-VL-A3B-Thinking-2506 
# --served-model-name api-kimi-vl-thinking-2506 --trust-remote-code
# --tensor-parallel-size 2 --max-num-batched-tokens 131072 
# --max-model-len 131072 --limit-mm-per-prompt image=256
kimi_vllm_series = {
    "api-kimi-vl-thinking-2506": partial(
        KimiVLAPI,
        model="api-kimi-vl-thinking-2506",
    ),
    "api-kimi-vl-thinking": partial(
        KimiVLAPI,
        model="api-kimi-vl-thinking",
    ),
    "api-kimi-vl": partial(
        KimiVLAPI,
        model="api-kimi-vl",
        max_new_tokens=2048,
        temperature=0,
    ),
}


# treevgr_series = {
#     'TreeVGR-7B': partial(
#         TreeVGR, 
#         model_path='HaochenWang/TreeVGR-7B',
#         min_pixels=1280*28*28, max_pixels=16384*28*28,
#     ),
# }

# QTuneVL series
qtunevl_series = {
    "QTuneVL1_5-2B": partial(
        QTuneVLChat, model_path="hanchaow/QTuneVL1_5-2B", version="V1.5"
    ),

    "QTuneVL1_5-3B": partial(
        QTuneVL,
        model_path="hanchaow/QTuneVL1_5-3B",
        min_pixels=1280 * 28 * 28,
        max_pixels=16384 * 28 * 28,
        use_custom_prompt=True,
        post_process=True
    ),
}

###### NOTE: do not touch stuff above #####






neo_series = {


    ## training-free methods ####
    "NEO-2B-MT": partial(
        NEOChat, model_path="Paranioar/NEO1_0-2B-MT", 
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
    ),

    "NEO-2B-SFT": partial(
        NEOChat, model_path="Paranioar/NEO1_0-2B-SFT", 
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
    ),
    "NEO-2B-SFT-Fixed-4x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="fixed",
        compression_ratio=0.25,
    ),
    "NEO-2B-SFT-Fixed-2x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="fixed",
        compression_ratio=0.5,
    ),
    "NEO-2B-SFT-Fixed-8x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="fixed",
        compression_ratio=0.125,
    ),
    "NEO-2B-SFT-Random-2x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="random",
        compression_ratio=0.5,
    ),
    "NEO-2B-SFT-Random-4x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="random",
        compression_ratio=0.25,
    ),
    "NEO-2B-SFT-Random-8x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="random",
        compression_ratio=0.125,
    ),
    "NEO-2B-SFT-ToMe-2x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="tome",
        compression_ratio=0.5,
    ),
    "NEO-2B-SFT-ToMe-4x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="tome",
        compression_ratio=0.25,
    ),
    "NEO-2B-SFT-ToMe-8x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="tome",
        compression_ratio=0.125,
    ),

    "NEO-2B-SFT-ToMe-2x-0.5": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="tome",
        compression_ratio=0.5,
        max_merge_ratio=0.5
    ),
    "NEO-2B-SFT-ToMe-4x-0.5": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="tome",
        compression_ratio=0.25,
        max_merge_ratio=0.5
    ),
    "NEO-2B-SFT-ToMe-8x-0.5": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="tome",
        compression_ratio=0.125,
        max_merge_ratio=0.5
    ),

    "NEO-2B-SFT-PruneSID-2x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="prunesid",
        compression_ratio=0.5,
    ),
    "NEO-2B-SFT-PruneSID-4x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="prunesid",
        compression_ratio=0.25,
    ),
    "NEO-2B-SFT-PruneSID-8x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="prunesid",
        compression_ratio=0.125,
    ),
    "NEO-2B-SFT-Spatial-2x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="spatial",
        compression_ratio=0.5,
    ),
    "NEO-2B-SFT-Spatial-4x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="spatial",
        compression_ratio=0.25,
    ),
    "NEO-2B-SFT-Spatial-8x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="spatial",
        compression_ratio=0.125,
    ),
    "NEO-9B-SFT": partial(
        NEOChat, model_path="Paranioar/NEO1_0-9B-SFT", 
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
    ),
    "NEO-9B-SFT-Fixed-2x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="fixed",
        compression_ratio=0.5,
    ),
    "NEO-9B-SFT-Fixed-4x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="fixed",
        compression_ratio=0.25,
    ),
    "NEO-9B-SFT-Fixed-8x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="fixed",
        compression_ratio=0.125,
    ),
    "NEO-9B-SFT-Random-2x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="random",
        compression_ratio=0.5,
    ),
    "NEO-9B-SFT-Random-4x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="random",
        compression_ratio=0.25,
    ),
    "NEO-9B-SFT-Random-8x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="random",
        compression_ratio=0.125,
    ),
    "NEO-9B-SFT-ToMe-2x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="tome",
        compression_ratio=0.5,
    ),
    "NEO-9B-SFT-ToMe-4x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="tome",
        compression_ratio=0.25,
    ),
    "NEO-9B-SFT-ToMe-8x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="tome",
        compression_ratio=0.125,
    ),

    "NEO-9B-SFT-ToMe-2x-0.5": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="tome",
        compression_ratio=0.5,
        max_merge_ratio=0.5
    ),
    "NEO-9B-SFT-ToMe-4x-0.5": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="tome",
        compression_ratio=0.25,
        max_merge_ratio=0.5
    ),
    "NEO-9B-SFT-ToMe-8x-0.5": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="tome",
        compression_ratio=0.125,
        max_merge_ratio=0.5
    ),
    "NEO-9B-SFT-PruneSID-2x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="prunesid",
        compression_ratio=0.5,
    ),
    "NEO-9B-SFT-PruneSID-4x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="prunesid",
        compression_ratio=0.25,
    ),
    "NEO-9B-SFT-PruneSID-8x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="prunesid",
        compression_ratio=0.125,
    ),
    "NEO-9B-SFT-Spatial-4x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="spatial",
        compression_ratio=0.25,
    ),
    "NEO-9B-SFT-Spatial-8x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="spatial",
        compression_ratio=0.125,
    ),


    "NEO-2B-SFT-CDPruner-2x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="cdpruner",
        compression_ratio=0.5,
    ),
    "NEO-2B-SFT-CDPruner-4x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="cdpruner",
        compression_ratio=0.25,
    ),
    "NEO-2B-SFT-CDPruner-8x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="cdpruner",
        compression_ratio=0.125,
    ),
    "NEO-9B-SFT-CDPruner-2x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="cdpruner",
        compression_ratio=0.5,
    ),
    "NEO-9B-SFT-CDPruner-4x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="cdpruner",
        compression_ratio=0.25,
    ),
    "NEO-9B-SFT-CDPruner-8x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="cdpruner",
        compression_ratio=0.125,
    ),

    ################# PyramidDrop #################

    "NEO-2B-SFT-PDrop-layer16-2x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        llm_vtc_method="pdrop",
        llm_compression_ratio=0.5,
        compression_layer=16,
    ),
    "NEO-2B-SFT-PDrop-layer16-4x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        llm_vtc_method="pdrop",
        llm_compression_ratio=0.25,
        compression_layer=16,
    ),
    "NEO-2B-SFT-PDrop-layer16-8x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        llm_vtc_method="pdrop",
        llm_compression_ratio=0.125,
        compression_layer=16,
    ),
    "NEO-9B-SFT-PDrop-layer16-2x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        llm_vtc_method="pdrop",
        llm_compression_ratio=0.5,
        compression_layer=16,
    ),
    "NEO-9B-SFT-PDrop-layer16-4x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        llm_vtc_method="pdrop",
        llm_compression_ratio=0.25,
        compression_layer=16,
    ),
    "NEO-9B-SFT-PDrop-layer16-8x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        llm_vtc_method="pdrop",
        llm_compression_ratio=0.125,
        compression_layer=16,
    ),
    
    ################# FastV #################
    "NEO-2B-SFT-FastV-layer2-2x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        llm_vtc_method="fastv",
        llm_compression_ratio=0.5,
        compression_layer=2,
    ),
    "NEO-2B-SFT-FastV-layer2-4x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        llm_vtc_method="fastv",
        llm_compression_ratio=0.25,
        compression_layer=2,
    ),
    "NEO-2B-SFT-FastV-layer2-8x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        llm_vtc_method="fastv",
        llm_compression_ratio=0.125,
        compression_layer=2,
    ),
    "NEO-9B-SFT-FastV-layer2-2x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        llm_vtc_method="fastv",
        llm_compression_ratio=0.5,
        compression_layer=2,
    ),
    "NEO-9B-SFT-FastV-layer2-4x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        llm_vtc_method="fastv",
        llm_compression_ratio=0.25,
        compression_layer=2,
    ),
    "NEO-9B-SFT-FastV-layer2-8x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        llm_vtc_method="fastv",
        llm_compression_ratio=0.125,
        compression_layer=2,
    ),

    #### training-based methods ####    
    "NEO-2B-SFT-OV-LLaVA-65K": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        lora_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_LLaVA_OV_LLaVA_65K",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
    ),

    "NEO-2B-SFT-OV-LLaVA-65K-Fixed-2x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        lora_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_LLaVA_OV_LLaVA_65K_Fixed_2x",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="fixed",
        compression_ratio=0.5,
    ),

    "NEO-2B-SFT-OV-LLaVA-332K": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        lora_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_LLaVA_OV_LLaVA_332K",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
    ),
    "NEO-2B-SFT-OV-LLaVA-65K-KD": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        lora_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_LLaVA_OV_LLaVA_65K_KD",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
    ),
    "NEO-2B-SFT-OV-LLaVA-332K-Fixed-2x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        lora_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_LLaVA_OV_LLaVA_332K_Fixed_2x",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="fixed",
        compression_ratio=0.5,
    ),
    "NEO-2B-SFT-OV-LLaVA-332K-KD": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        lora_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_LLaVA_OV_LLaVA_332K_KD",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
    ),
    "NEO-2B-SFT-OV-LLaVA-65K-KD-Fixed-2x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        lora_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_LLaVA_OV_LLaVA_65K_KD_Fixed_2x",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="fixed",
        compression_ratio=0.5,
    ),

    "NEO-2B-SFT-OV-LLaVA-askmodelanything-66K-Fixed-2x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        lora_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_LLaVA_OV_askmodelanything_66k_Fixed_2x",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="fixed",
        compression_ratio=0.5,
    ),

    "NEO-2B-SFT-OV-LLaVA-llava66k-Random-2x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        lora_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_LLaVA_OV_llava66k_Random_2x",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="random",
        compression_ratio=0.5,
    ),


    "NEO-2B-SFT-OV-LLaVA-llava66k-DRIP-2x-two-tailed": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        lora_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_LLaVA_OV_llava66k_DRIP_2x",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="drip",
        compression_ratio=0.5,
        drip_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_LLaVA_OV_llava66k_DRIP_2x/drip.bin",
    ),


    "NEO-2B-SFT-OV-LLaVA-llava66k-DRIP-4x-two-tailed": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        lora_path="/fs/scratch/PAS2836/jacktaylor/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_LLaVA_OV_llava66k_DRIP_4x",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="drip",
        compression_ratio=0.5,
        drip_path="/fs/scratch/PAS2836/jacktaylor/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_LLaVA_OV_llava66k_DRIP_4x/drip.bin",
    ),

    "NEO-2B-SFT-OV-LLaVA-llava66k-DRIP-8x-two-tailed": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        lora_path="/fs/scratch/PAS2836/jacktaylor/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_LLaVA_OV_llava66k_DRIP_8x",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="drip",
        compression_ratio=0.5,
        drip_path="/fs/scratch/PAS2836/jacktaylor/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_LLaVA_OV_llava66k_DRIP_8x/drip.bin",
    ),

    "NEO-9B-SFT-OV-LLaVA-llava66k-DRIP-2x-two-tailed": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        lora_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_9B_DRIP_2x",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="drip",
        compression_ratio=0.5,
        drip_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_9B_DRIP_2x/drip.bin",
    ),

    "NEO-9B-SFT-OV-LLaVA-llava66k-DRIP-4x-two-tailed": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        lora_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_9B_DRIP_4x",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="drip",
        compression_ratio=0.25,
        drip_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_9B_DRIP_4x/drip.bin",
    ),

    "NEO-9B-SFT-OV-LLaVA-llava66k-DRIP-8x-two-tailed": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        lora_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_9B_DRIP_8x",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="drip",
        compression_ratio=0.125,
        drip_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_9B_DRIP_8x/drip.bin",
    ),

    # "NEO-9B-SFT-OV-LLaVA-llava66k-DRIP-2x-ratio4-earlystop": partial(
    #     NEOChat,
    #     model_path="Paranioar/NEO1_0-9B-SFT",
    #     lora_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_9B_DRIP_2x_ratio4_earlystop/checkpoint-10",
    #     patch_size=16,
    #     min_pixels=1280 * 32 * 32,
    #     max_pixels=4096 * 32 * 32,
    #     downsample_ratio=0.5,
    #     vtc_method="drip",
    #     compression_ratio=0.5,
    #     drip_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_9B_DRIP_2x_ratio4_earlystop/checkpoint-10/drip.bin",
    # ),

    # "NEO-9B-SFT-OV-LLaVA-llava66k-DRIP-4x-ratio4-earlystop": partial(
    #     NEOChat,
    #     model_path="Paranioar/NEO1_0-9B-SFT",
    #     lora_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_9B_DRIP_4x_ratio4_earlystop/checkpoint-10",
    #     patch_size=16,
    #     min_pixels=1280 * 32 * 32,
    #     max_pixels=4096 * 32 * 32,
    #     downsample_ratio=0.5,
    #     vtc_method="drip",
    #     compression_ratio=0.25,
    #     drip_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_9B_DRIP_4x_ratio4_earlystop/checkpoint-10/drip.bin",
    # ),
    # "NEO-9B-SFT-OV-LLaVA-llava66k-DRIP-8x-ratio4-earlystop": partial(
    #     NEOChat,
    #     model_path="Paranioar/NEO1_0-9B-SFT",
    #     lora_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_9B_DRIP_8x_ratio4_earlystop/checkpoint-10",
    #     patch_size=16,
    #     min_pixels=1280 * 32 * 32,
    #     max_pixels=4096 * 32 * 32,
    #     downsample_ratio=0.5,
    #     vtc_method="drip",
    #     compression_ratio=0.125,
    #     drip_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_9B_DRIP_8x_ratio4_earlystop/checkpoint-10/drip.bin",
    # ),

    "NEO-2B-SFT-OV-LLaVA-llava66k-LLM_DRIP-2x-layer1": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        lora_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_LLaVA_OV_llava66k_LLM_DRIP_2x_layer_1",
        llm_vtc_method="llm_drip",
        llm_compression_ratio=0.5,
        compression_layer=1,
        llm_drip_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_LLaVA_OV_llava66k_LLM_DRIP_2x_layer_1/llm_drip.bin"
    ),

    "NEO-9B-SFT-OV-LLaVA-llava66k-LLM_DRIP-2x-layer1": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        lora_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_9B_LLM_DRIP_2x_layer1",
        llm_vtc_method="llm_drip",
        llm_compression_ratio=0.5,
        compression_layer=1,
        llm_drip_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_9B_LLM_DRIP_2x_layer1/llm_drip.bin"
    ),



    "NEO-9B-SFT-OV-LLaVA-llava66k-LLM_DRIP-2x-layer7": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        lora_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_9B_LLM_DRIP_2x_layer7",
        llm_vtc_method="llm_drip",
        llm_compression_ratio=0.5,
        compression_layer=7,
        llm_drip_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_9B_LLM_DRIP_2x_layer7/llm_drip.bin"
    ),
    "NEO-9B-SFT-OV-LLaVA-llava66k-LLM_DRIP-4x-layer7": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        lora_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_9B_LLM_DRIP_4x_layer7",
        llm_vtc_method="llm_drip",
        llm_compression_ratio=0.25,
        compression_layer=7,
        llm_drip_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_9B_LLM_DRIP_4x_layer7/llm_drip.bin"
    ),
    "NEO-9B-SFT-OV-LLaVA-llava66k-LLM_DRIP-8x-layer7": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-9B-SFT",
        lora_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_9B_LLM_DRIP_8x_layer7",
        llm_vtc_method="llm_drip",
        llm_compression_ratio=0.125,
        compression_layer=7,
        llm_drip_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_9B_LLM_DRIP_8x_layer7/llm_drip.bin"
    ),



    "NEO-2B-SFT-OV-LLaVA-llava66k-LLM_DRIP-2x-layer13": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        lora_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_LLaVA_OV_llava66k_LLM_DRIP_2x_layer_13",
        llm_vtc_method="llm_drip",
        llm_compression_ratio=0.5,
        compression_layer=13,
        llm_drip_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_LLaVA_OV_llava66k_LLM_DRIP_2x_layer_13/llm_drip.bin"
    ),
    "NEO-2B-SFT-OV-LLaVA-llava66k-LLM_DRIP-4x-layer13": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        lora_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_LLaVA_OV_llava66k_LLM_DRIP_4x_layer_13",
        llm_vtc_method="llm_drip",
        llm_compression_ratio=0.25,
        compression_layer=13,
        llm_drip_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_LLaVA_OV_llava66k_LLM_DRIP_4x_layer_13/llm_drip.bin"
    ),
    "NEO-2B-SFT-OV-LLaVA-llava66k-LLM_DRIP-8x-layer13": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        lora_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_LLaVA_OV_llava66k_LLM_DRIP_8x_layer_13",
        llm_vtc_method="llm_drip",
        llm_compression_ratio=0.125,
        compression_layer=13,
        llm_drip_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_LLaVA_OV_llava66k_LLM_DRIP_8x_layer_13/llm_drip.bin"
    ),


    "NEO-2B-SFT-OV-LLaVA-llava66k-LLM_DRIP-2x-layer2": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        lora_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_LLaVA_OV_llava66k_LLM_DRIP_2x_layer_2",
        llm_vtc_method="llm_drip",
        llm_compression_ratio=0.5,
        compression_layer=2,
        llm_drip_path="/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_LLaVA_OV_llava66k_LLM_DRIP_2x_layer_2/llm_drip.bin"
    ),


}

# Perceiver resampler + LoRA, trained by VLMTrainKit/SFT_perceiver.sh (RATIO=2|4|8, QUERIES=pooled|learned)
PERCEIVER_CKPTS = "/fs/scratch/PAS2836/jacktaylor/VTC-Native-Eval-ckpts/output"
neo_series.update({
    f"NEO-2B-SFT-OV-LLaVA-llava66k-{name}-{r}x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        lora_path=f"{PERCEIVER_CKPTS}/NEO_continue_SFT_LLaVA_OV_llava66k_{name}_{r}x",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="perceiver",
        compression_ratio=1 / r,
        perceiver_path=f"{PERCEIVER_CKPTS}/NEO_continue_SFT_LLaVA_OV_llava66k_{name}_{r}x/perceiver.bin",
        perceiver_queries=queries,
    )
    for name, queries in (("Perceiver", "pooled"), ("PerceiverLearned", "learned"))
    for r in (2, 4, 8)
})

# FastV pruning once after decoder layer K (16 = PyramidDrop-16's first layer; 24 = 2B 2x only, saturation check);
# otherwise identical to the -layer2- keys
neo_series.update({
    f"NEO-{scale}-SFT-FastV-layer{k}-{r}x": partial(
        NEOChat,
        model_path=f"Paranioar/NEO1_0-{scale}-SFT",
        llm_vtc_method="fastv",
        llm_compression_ratio=1 / r,
        compression_layer=k,
    )
    for scale, k, r in [(s, 16, r) for s in ("2B", "9B") for r in (2, 4, 8)] + [("2B", 24, 2)]
})


# LLM-stage fixed pooling baseline (no training yet)
neo_series.update({
    f"NEO-{scale}-SFT-LLM_Fixed-layer{k}-{r}x": partial(
        NEOChat,
        model_path=f"Paranioar/NEO1_0-{scale}-SFT",
        llm_vtc_method="llm_fixed",
        llm_compression_ratio=1 / r,
        compression_layer=k,
    )
    for scale, k, r in [(s, 2, r) for s in ("2B", "9B") for r in (2, 4, 8)]
}) # example: NEO-2B-SFT-LLM_Fixed-layer2-2x

neo_series.update({
    f"NEO-{scale}-SFT-OV-LLaVA-llava66k-LLM_Fixed-layer{k}-{r}x": partial(
        NEOChat,
        model_path=f"Paranioar/NEO1_0-{scale}-SFT",        
        lora_path=f"/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_LLaVA_OV_llava66k_LLM_Fixed_{r}x",
        llm_vtc_method="llm_fixed",
        llm_compression_ratio=1 / r,
        compression_layer=k,
    )
    for scale, k, r in [(s, 2, r) for s in ("2B", "9B") for r in (2, 4, 8)]
}) # example: NEO-2B-SFT-OV-LLaVA-llava66k-LLM_Fixed-layer2-2x

# DRIP-Transformer + LoRA, trained by VLMTrainKit/SFT_drip_tf.sh (RATIO=2|4|8, topk | two_tailed inference)
# DRIPTF_CKPTS = "/fs/scratch/PAS2836/jacktaylor/VTC-Native-Eval-ckpts/output"
DRIPTF_CKPTS = "/fs/scratch/PAS2836/yusenpeng_checkpoint/VTC-Native-Eval-ckpts/output"
neo_series.update({
    f"NEO-2B-SFT-OV-LLaVA-llava66k-DRIPTF-{r}x-{mode_tag}": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        lora_path=f"{DRIPTF_CKPTS}/NEO_continue_SFT_LLaVA_OV_llava66k_DRIPTF_{r}x",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="drip_transformer",
        compression_ratio=1 / r,
        drip_transformer_path=f"{DRIPTF_CKPTS}/NEO_continue_SFT_LLaVA_OV_llava66k_DRIPTF_{r}x/drip_transformer.bin",
        drip_tf_dim=512,
        drip_tf_layers=1,
        drip_tf_heads=8,
        drip_tf_mlp_ratio=4,
        drip_tf_inference_mode=mode,
    )
    for r in (2, 4, 8)
    for mode_tag, mode in (("topk", "topk"), ("twotailed", "two_tailed"))
})

neo_series.update({
    f"NEO-2B-SFT-OV-LLaVA-llava66k-DRIPTF-2x-baseline": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        lora_path=f"{DRIPTF_CKPTS}/NEO_continue_SFT_2B_DRIPTF_2x_baseline",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="drip_transformer",
        compression_ratio=0.5,
        drip_transformer_path=f"{DRIPTF_CKPTS}/NEO_continue_SFT_2B_DRIPTF_2x_baseline/drip_transformer.bin",
        drip_tf_dim=512,
        drip_tf_layers=1,
        drip_tf_heads=8,
        drip_tf_mlp_ratio=4,
        drip_tf_inference_mode="topk",
        drip_tf_struct_prior="none",
        drip_tf_pool_mode="mean",
        drip_tf_train_selection="bernoulli",
        drip_tf_struct_scale_init=1.5,
    )
})

neo_series.update({
    f"NEO-2B-SFT-OV-LLaVA-llava66k-DRIPTF-2x-weighted": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        lora_path=f"{DRIPTF_CKPTS}/NEO_continue_SFT_2B_DRIPTF_2x_weighted",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="drip_transformer",
        compression_ratio=0.5,
        drip_transformer_path=f"{DRIPTF_CKPTS}/NEO_continue_SFT_2B_DRIPTF_2x_weighted/drip_transformer.bin",
        drip_tf_dim=512,
        drip_tf_layers=1,
        drip_tf_heads=8,
        drip_tf_mlp_ratio=4,
        drip_tf_inference_mode="topk",
        drip_tf_struct_prior="none",
        drip_tf_pool_mode="weighted",
        drip_tf_train_selection="bernoulli",
        drip_tf_struct_scale_init=1.5,
    )
})

neo_series.update({
    f"NEO-2B-SFT-OV-LLaVA-llava66k-DRIPTF-2x-weighted-topk-nbr_l2_2d": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        lora_path=f"{DRIPTF_CKPTS}/NEO_continue_SFT_2B_DRIPTF_2x_weighted_topk_nbr_l2_2d",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="drip_transformer",
        compression_ratio=0.5,
        drip_transformer_path=f"{DRIPTF_CKPTS}/NEO_continue_SFT_2B_DRIPTF_2x_weighted_topk_nbr_l2_2d/drip_transformer.bin",
        drip_tf_dim=512,
        drip_tf_layers=1,
        drip_tf_heads=8,
        drip_tf_mlp_ratio=4,
        drip_tf_inference_mode="topk",
        drip_tf_struct_prior="nbr_l2_2d",
        drip_tf_pool_mode="weighted",
        drip_tf_train_selection="topk",
        drip_tf_struct_scale_init=1.5,
    )
})


# DRIP-Transformer v2 + LoRA (nbr_l2_2d structural residual prior + weighted segment pooling + topk training)
neo_series.update({
    f"NEO-2B-SFT-OV-LLaVA-llava66k-DRIPTF-v2-{r}x-{mode_tag}": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        lora_path=f"{DRIPTF_CKPTS}/NEO_continue_SFT_LLaVA_OV_llava66k_DRIPTF_{r}x_v2",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="drip_transformer",
        compression_ratio=1 / r,
        drip_transformer_path=f"{DRIPTF_CKPTS}/NEO_continue_SFT_LLaVA_OV_llava66k_DRIPTF_{r}x_v2/drip_transformer.bin",
        drip_tf_dim=512,
        drip_tf_layers=1,
        drip_tf_heads=8,
        drip_tf_mlp_ratio=4,
        drip_tf_inference_mode=mode,
        drip_tf_struct_prior="nbr_l2_2d",
        drip_tf_pool_mode="weighted",
        drip_tf_train_selection="topk",
        drip_tf_struct_scale_init=1.5,
    )
    for r in (2, 4, 8)
    for mode_tag, mode in (("topk", "topk"), ("twotailed", "two_tailed"))
})


# direction perceiver-learned: new Perceiver query modes (same recipe, QUERIES=learned_residual, COMP_LR 1e-3)
neo_series.update({
    f"NEO-2B-SFT-OV-LLaVA-llava66k-{name}-{r}x": partial(
        NEOChat,
        model_path="Paranioar/NEO1_0-2B-SFT",
        lora_path=f"{PERCEIVER_CKPTS}/NEO_continue_SFT_LLaVA_OV_llava66k_{name}_{r}x",
        vtc_method="perceiver",
        compression_ratio=1 / r,
        perceiver_path=f"{PERCEIVER_CKPTS}/NEO_continue_SFT_LLaVA_OV_llava66k_{name}_{r}x/perceiver.bin",
        perceiver_queries=queries,
    )
    for name, queries in (("PerceiverLearnedResidual", "learned_residual"),
                          ("PerceiverLearnedWarm", "learned"),  # paper-faithful module, warm-started (INIT_FROM)
                          ("PerceiverLearnedWarmC", "learned"),  # same, centred latent grid (INIT_TAG=C, e010)
                          ("PerceiverLr1e3", "pooled"))  # pooled queries, compressor lr 1e-3 (lr-only control, e009)
    for r in (2, 4, 8)
})

neo_series.update({
    "NEO-OV-2B-SFT": partial(
        NEOChat,
        model_path="Paranioar/NEO1_5-2B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
    ),
})

neo_series.update({
    "NEO-OV-2B-SFT": partial(
        NEOChat,
        model_path="Paranioar/NEO1_5-2B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
    ),
    "NEO-OV-9B-SFT": partial(
        NEOChat,
        model_path="Paranioar/NEO1_5-9B-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
    ),
})

# NEO-OV: ToMe with max_merge_ratio=0.25
neo_series.update({
    f"NEO-OV-{scale}-SFT-ToMe-{r}x-0.25": partial(
        NEOChat,
        model_path=f"Paranioar/NEO1_5-{scale}-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method="tome",
        compression_ratio=1 / r,
        max_merge_ratio=0.25,
    )
    for scale in ("2B", "9B")
    for r in (2, 4, 8)
})


# NEO-OV: PruneSID and CDPruner
neo_series.update({
    f"NEO-OV-{scale}-SFT-{name}-{r}x": partial(
        NEOChat,
        model_path=f"Paranioar/NEO1_5-{scale}-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        vtc_method=method,
        compression_ratio=1 / r,
    )
    for scale in ("2B", "9B")
    for name, method in (
        ("PruneSID", "prunesid"),
        ("CDPruner", "cdpruner"),
    )
    for r in (2, 4, 8)
})

# NEO-OV: FastV at layer 2
neo_series.update({
    f"NEO-OV-{scale}-SFT-FastV-layer2-{r}x": partial(
        NEOChat,
        model_path=f"Paranioar/NEO1_5-{scale}-SFT",
        patch_size=16,
        min_pixels=1280 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        downsample_ratio=0.5,
        llm_vtc_method="fastv",
        llm_compression_ratio=1 / r,
        compression_layer=2,
    )
    for scale in ("2B", "9B")
    for r in (2, 4, 8)
})

supported_VLM = {}
model_groups = [neo_series]

for grp in model_groups:
    supported_VLM.update(grp)


supported_VLM["NEO-2B-SFT-TextOnly"] = partial(
    supported_VLM["NEO-2B-SFT"],
    text_only=True,
)

supported_VLM["NEO-9B-SFT-TextOnly"] = partial(
    supported_VLM["NEO-9B-SFT"],
    text_only=True,
)
