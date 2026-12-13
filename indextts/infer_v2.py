import os
from subprocess import CalledProcessError

import json
import re
import time
import librosa
import torch
import torchaudio
from torch.nn.utils.rnn import pad_sequence

import warnings
import hashlib

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from omegaconf import OmegaConf

from indextts.gpt.model_v2 import UnifiedVoice
from indextts.utils.maskgct_utils import build_semantic_model, build_semantic_codec
from indextts.utils.checkpoint import load_checkpoint
from indextts.utils.front import TextNormalizer, TextTokenizer
from indextts.tail_guard import stop_at_long_silence

from indextts.s2mel.modules.commons import load_checkpoint2, MyModel
from indextts.s2mel.modules.bigvgan import bigvgan
from indextts.s2mel.modules.campplus.DTDNN import CAMPPlus
from indextts.s2mel.modules.audio import mel_spectrogram

from transformers import AutoTokenizer
from modelscope import AutoModelForCausalLM
import safetensors
from transformers import SeamlessM4TFeatureExtractor
import random
import numpy as np
import torch.nn.functional as F

# Optional tail guard (2026-11-29): truncate the code stream at the first long
# run of silence codes, BEFORE the vocoder, so a resumed-after-pause junk tail is
# never synthesised. 0 = disabled (default: behaviour identical to before).
# Value is in codes (1 code = 20 ms): 50 = 1.0 s, 100 = 2.0 s.
try:
    _STOP_ON_SILENCE_TOKENS = int(os.environ.get("INDEXTTS_STOP_ON_SILENCE_TOKENS", "0") or 0)
except (TypeError, ValueError):
    _STOP_ON_SILENCE_TOKENS = 0
# Second, codec-agnostic rule: a long run of ANY identical code (a stuck code is
# not speech - 100 codes = 2.0 s). Diagnostic value: with both enabled the log
# shows whether token 52 actually forms the pause this model produces.
try:
    _STOP_ON_REPEAT_TOKENS = int(os.environ.get("INDEXTTS_STOP_ON_REPEAT_TOKENS", "0") or 0)
except (TypeError, ValueError):
    _STOP_ON_REPEAT_TOKENS = 0
# Duration-targeted stop: hand the AR loop a mel-token count estimated from the
# text at this characters-per-second rate. The T2S module was trained with a
# duration target (the official paper zeroes it 30% of the time), so this is an
# in-distribution conditioning signal, not a hard truncation. Amharic measured
# median ~7.6 c/s on real scene lines. 0 = off (previous behaviour).
try:
    _DURATION_TARGET_CPS = float(os.environ.get("INDEXTTS_DURATION_TARGET_CPS", "0") or 0)
except (TypeError, ValueError):
    _DURATION_TARGET_CPS = 0.0


def set_seed(seed: int):
    """
    Set random seed for reproducibility across all random number generators.

    Args:
        seed (int): Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class IndexTTS2:
    def __init__(
            self, cfg_path="checkpoints/config.yaml", model_dir="checkpoints", use_fp16=False, device=None,
            use_cuda_kernel=None,use_deepspeed=False, use_accel=False, use_torch_compile=False,
            aux_paths=None
    ):
        """
        Args:
            cfg_path (str): path to the config file.
            model_dir (str): path to the model directory.
            use_fp16 (bool): whether to use fp16.
            device (str): device to use (e.g., 'cuda:0', 'cpu'). If None, it will be set automatically based on the availability of CUDA or MPS.
            use_cuda_kernel (None | bool): whether to use BigVGan custom fused activation CUDA kernel, only for CUDA device.
            use_deepspeed (bool): whether to use DeepSpeed or not.
            use_accel (bool): whether to use acceleration engine for GPT2 or not.
            use_torch_compile (bool): whether to use torch.compile for optimization or not.
            aux_paths (dict | None): pre-downloaded auxiliary model paths from ensure_models_available().
                If None, downloads are performed automatically.
        """
        # Ensure auxiliary models are available
        if aux_paths is None:
            from indextts.utils.model_download import ensure_models_available
            aux_paths = ensure_models_available(model_dir)

        if device is not None:
            self.device = device
            self.use_fp16 = False if device == "cpu" else use_fp16
            self.use_cuda_kernel = use_cuda_kernel is not None and use_cuda_kernel and device.startswith("cuda")
        elif torch.cuda.is_available():
            self.device = "cuda:0"
            self.use_fp16 = use_fp16
            self.use_cuda_kernel = use_cuda_kernel is None or use_cuda_kernel
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            self.device = "xpu"
            self.use_fp16 = use_fp16
            self.use_cuda_kernel = False
        elif hasattr(torch, "mps") and torch.backends.mps.is_available():
            self.device = "mps"
            self.use_fp16 = False  # Use float16 on MPS is overhead than float32
            self.use_cuda_kernel = False
        else:
            self.device = "cpu"
            self.use_fp16 = False
            self.use_cuda_kernel = False
            print(">> Be patient, it may take a while to run in CPU mode.")

        self.cfg = OmegaConf.load(cfg_path)
        self.model_dir = model_dir
        self.dtype = torch.float16 if self.use_fp16 else None
        self.stop_mel_token = self.cfg.gpt.stop_mel_token
        self.use_accel = use_accel
        self.use_torch_compile = use_torch_compile

        self.qwen_emo = QwenEmotion(os.path.join(self.model_dir, self.cfg.qwen_emo_path))
        #self.gpt = torch.compile(self.gpt, mode="reduce-overhead")
        self.gpt = UnifiedVoice(**self.cfg.gpt, use_accel=self.use_accel)
        self.gpt_path = os.path.join(self.model_dir, self.cfg.gpt_checkpoint)
        load_checkpoint(self.gpt, self.gpt_path)
        self.gpt = self.gpt.to(self.device)
        if self.use_fp16:
            self.gpt.eval().half()
        else:
            self.gpt.eval()
        print(">> GPT weights restored from:", self.gpt_path)

        if use_deepspeed:
            try:
                import deepspeed
            except (ImportError, OSError, CalledProcessError) as e:
                use_deepspeed = False
                print(f">> Failed to load DeepSpeed. Falling back to normal inference. Error: {e}")

        self.gpt.post_init_gpt2_config(use_deepspeed=use_deepspeed, kv_cache=True, half=self.use_fp16)

        if self.use_cuda_kernel:
            # preload the CUDA kernel for BigVGAN
            try:
                from indextts.s2mel.modules.bigvgan.alias_free_activation.cuda import activation1d

                print(">> Preload custom CUDA kernel for BigVGAN", activation1d.anti_alias_activation_cuda)
            except Exception as e:
                print(">> Failed to load custom CUDA kernel for BigVGAN. Falling back to torch.")
                print(f"{e!r}")
                self.use_cuda_kernel = False

        # Load w2v-bert-2.0 from pre-downloaded local dir
        w2v_bert_dir = aux_paths["w2v_bert"]
        self.extract_features = SeamlessM4TFeatureExtractor.from_pretrained(w2v_bert_dir, local_files_only=True)
        self.semantic_model, self.semantic_mean, self.semantic_std = build_semantic_model(
            os.path.join(self.model_dir, self.cfg.w2v_stat),
            model_path=w2v_bert_dir)
        self.semantic_model = self.semantic_model.to(self.device)
        self.semantic_model.eval()
        self.semantic_mean = self.semantic_mean.to(self.device)
        self.semantic_std = self.semantic_std.to(self.device)

        semantic_codec = build_semantic_codec(self.cfg.semantic_codec)
        semantic_code_ckpt = aux_paths["semantic_codec"]
        safetensors.torch.load_model(semantic_codec, semantic_code_ckpt)
        self.semantic_codec = semantic_codec.to(self.device)
        self.semantic_codec.eval()
        print('>> semantic_codec weights restored from: {}'.format(semantic_code_ckpt))

        s2mel_path = os.path.join(self.model_dir, self.cfg.s2mel_checkpoint)
        s2mel = MyModel(self.cfg.s2mel, use_gpt_latent=True)
        s2mel, _, _, _ = load_checkpoint2(
            s2mel,
            None,
            s2mel_path,
            load_only_params=True,
            ignore_modules=[],
            is_distributed=False,
        )
        self.s2mel = s2mel.to(self.device)
        self.s2mel.models['cfm'].estimator.setup_caches(max_batch_size=1, max_seq_length=8192)
        
        # Enable torch.compile optimization if requested
        if self.use_torch_compile:
            print(">> Enabling torch.compile optimization")
            self.s2mel.enable_torch_compile()
            print(">> torch.compile optimization enabled successfully")
        
        self.s2mel.eval()
        print(">> s2mel weights restored from:", s2mel_path)

        # load campplus_model
        campplus_ckpt_path = aux_paths["campplus"]
        campplus_model = CAMPPlus(feat_dim=80, embedding_size=192)
        campplus_model.load_state_dict(torch.load(campplus_ckpt_path, map_location="cpu"))
        self.campplus_model = campplus_model.to(self.device)
        self.campplus_model.eval()
        print(">> campplus_model weights restored from:", campplus_ckpt_path)

        # load BigVGAN from pre-downloaded local dir
        bigvgan_dir = aux_paths["bigvgan"]
        self.bigvgan = bigvgan.BigVGAN.from_pretrained(bigvgan_dir, use_cuda_kernel=self.use_cuda_kernel)
        self.bigvgan = self.bigvgan.to(self.device)
        self.bigvgan.remove_weight_norm()
        self.bigvgan.eval()
        print(">> bigvgan weights restored from:", bigvgan_dir)

        self.bpe_path = os.path.join(self.model_dir, self.cfg.dataset["bpe_model"])
        self.normalizer = TextNormalizer(enable_glossary=True)
        self.normalizer.load()
        print(">> TextNormalizer loaded")
        self.tokenizer = TextTokenizer(self.bpe_path, self.normalizer)
        print(">> bpe model loaded from:", self.bpe_path)

        # 加载术语词汇表（如果存在）
        self.glossary_path = os.path.join(self.model_dir, "glossary.yaml")
        if os.path.exists(self.glossary_path):
            self.normalizer.load_glossary_from_yaml(self.glossary_path)
            print(">> Glossary loaded from:", self.glossary_path)

        emo_matrix = torch.load(os.path.join(self.model_dir, self.cfg.emo_matrix))
        self.emo_matrix = emo_matrix.to(self.device)
        self.emo_num = list(self.cfg.emo_num)

        spk_matrix = torch.load(os.path.join(self.model_dir, self.cfg.spk_matrix))
        self.spk_matrix = spk_matrix.to(self.device)

        self.emo_matrix = torch.split(self.emo_matrix, self.emo_num)
        self.spk_matrix = torch.split(self.spk_matrix, self.emo_num)

        mel_fn_args = {
            "n_fft": self.cfg.s2mel['preprocess_params']['spect_params']['n_fft'],
            "win_size": self.cfg.s2mel['preprocess_params']['spect_params']['win_length'],
            "hop_size": self.cfg.s2mel['preprocess_params']['spect_params']['hop_length'],
            "num_mels": self.cfg.s2mel['preprocess_params']['spect_params']['n_mels'],
            "sampling_rate": self.cfg.s2mel["preprocess_params"]["sr"],
            "fmin": self.cfg.s2mel['preprocess_params']['spect_params'].get('fmin', 0),
            "fmax": None if self.cfg.s2mel['preprocess_params']['spect_params'].get('fmax', "None") == "None" else 8000,
            "center": False
        }
        self.mel_fn = lambda x: mel_spectrogram(x, **mel_fn_args)
        # Exact mel-frames per 50 Hz semantic code: sr / (hop * 50).
        # 22050/(256*50) = 1.72265625; the old 1.72 drifted ~0.15 % (~45 ms/30 s).
        # Note: when a target duration is given, this factor cancels in the ratio.
        _sp = self.cfg.s2mel["preprocess_params"]["spect_params"]
        self.mel_frames_per_code = float(self.cfg.s2mel["preprocess_params"]["sr"]) / (
            float(_sp["hop_length"]) * 50.0)

        # 缓存参考音频：
        self.cache_spk_cond = None
        self.cache_s2mel_style = None
        self.cache_s2mel_prompt = None
        self.cache_spk_audio_prompt = None
        self.cache_spk_audio_hash = None
        self.cache_emo_cond = None
        self.cache_emo_audio_prompt = None
        self.cache_emo_audio_hash = None
        self.cache_mel = None

        # 进度引用显示（可选）
        self.gr_progress = None
        self.model_version = self.cfg.version if hasattr(self.cfg, "version") else None

    @torch.no_grad()
    def get_emb(self, input_features, attention_mask):
        vq_emb = self.semantic_model(
            input_features=input_features,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        feat = vq_emb.hidden_states[17]  # (B, T, C)
        feat = (feat - self.semantic_mean) / self.semantic_std
        return feat

    def remove_long_silence(self, codes: torch.Tensor, silent_token=52, max_consecutive=30):
        """
        Shrink special tokens (silent_token and stop_mel_token) in codes
        codes: [B, T]
        """
        code_lens = []
        codes_list = []
        device = codes.device
        dtype = codes.dtype
        isfix = False
        for i in range(0, codes.shape[0]):
            code = codes[i]
            if not torch.any(code == self.stop_mel_token).item():
                len_ = code.size(0)
            else:
                stop_mel_idx = (code == self.stop_mel_token).nonzero(as_tuple=False)
                len_ = stop_mel_idx[0].item() if len(stop_mel_idx) > 0 else code.size(0)

            count = torch.sum(code == silent_token).item()
            if count > max_consecutive:
                ncode_idx = []
                n = 0
                for k in range(len_):
                    assert code[
                               k] != self.stop_mel_token, f"stop_mel_token {self.stop_mel_token} should be shrinked here"
                    if code[k] != silent_token:
                        ncode_idx.append(k)
                        n = 0
                    elif code[k] == silent_token and n < 10:
                        ncode_idx.append(k)
                        n += 1
                # new code
                len_ = len(ncode_idx)
                codes_list.append(code[ncode_idx])
                isfix = True
            else:
                # shrink to len_
                codes_list.append(code[:len_])
            code_lens.append(len_)
        if isfix:
            if len(codes_list) > 1:
                codes = pad_sequence(codes_list, batch_first=True, padding_value=self.stop_mel_token)
            else:
                codes = codes_list[0].unsqueeze(0)
        else:
            # unchanged
            pass
        # clip codes to max length
        max_len = max(code_lens)
        if max_len < codes.shape[1]:
            codes = codes[:, :max_len]
        code_lens = torch.tensor(code_lens, dtype=torch.long, device=device)
        return codes, code_lens

    def interval_silence(self, wavs, sampling_rate=22050, interval_silence=200):
        """
        Silences to be insert between generated segments.
        """

        if not wavs or interval_silence <= 0:
            return wavs

        # get channel_size
        channel_size = wavs[0].size(0)
        # get silence tensor
        sil_dur = int(sampling_rate * interval_silence / 1000.0)
        return torch.zeros(channel_size, sil_dur)

    def insert_interval_silence(self, wavs, sampling_rate=22050, interval_silence=200):
        """
        Insert silences between generated segments.
        wavs: List[torch.tensor]
        """

        if not wavs or interval_silence <= 0:
            return wavs

        # get channel_size
        channel_size = wavs[0].size(0)
        # get silence tensor
        sil_dur = int(sampling_rate * interval_silence / 1000.0)
        sil_tensor = torch.zeros(channel_size, sil_dur)

        wavs_list = []
        for i, wav in enumerate(wavs):
            wavs_list.append(wav)
            if i < len(wavs) - 1:
                wavs_list.append(sil_tensor)

        return wavs_list

    def _set_gr_progress(self, value, desc):
        if self.gr_progress is not None:
            self.gr_progress(value, desc=desc)

    def _load_and_cut_audio(self,audio_path,max_audio_length_seconds,verbose=False,sr=None,
                            preprocess=True,target_dbfs=-23.0,trim_db=30.0):
        if not sr:
            audio, sr = librosa.load(audio_path)
        else:
            audio, _ = librosa.load(audio_path,sr=sr)

        # --- REFERENCE PREPROCESSING (raises the cloning ceiling) ---
        # The reference clip is the hard ceiling on cloned quality. Cleaning it
        # up before feature extraction makes cloning robust to messy inputs.
        # Applied to a numpy 1-D array while we still have one (pre-tensor).
        if preprocess and audio.size > 0:
            # 1) Trim leading/trailing silence. trim_db = how far below peak
            #    still counts as silence (30 dB is conservative, keeps soft
            #    speech onsets). Falls back to the original if trim nukes
            #    everything (e.g. a very quiet clip).
            trimmed, _ = librosa.effects.trim(audio, top_db=trim_db)
            if trimmed.size >= sr * 0.5:  # keep only if >=0.5s survives
                audio = trimmed
            elif verbose:
                print(">> ref-prep: trim would leave <0.5s, keeping untrimmed audio")

            # 2) RMS loudness-normalize to a consistent target so every
            #    reference presents the model with comparable energy. Guarded
            #    against silence (rms==0) and clipping (peak cap at 0.99).
            rms = np.sqrt(np.mean(audio ** 2))
            if rms > 1e-6:
                target_rms = 10 ** (target_dbfs / 20.0)
                gain = target_rms / rms
                peak = np.max(np.abs(audio)) * gain
                if peak > 0.99:            # prevent clipping after gain
                    gain *= 0.99 / peak
                audio = audio * gain
                if verbose:
                    print(f">> ref-prep: trimmed+normalized (rms {rms:.4f}->{target_rms:.4f}, gain {gain:.3f})")

        audio = torch.tensor(audio).unsqueeze(0)
        max_audio_samples = int(max_audio_length_seconds * sr)

        if audio.shape[1] > max_audio_samples:
            if verbose:
                print(f"Audio too long ({audio.shape[1]} samples), truncating to {max_audio_samples} samples")
            audio = audio[:, :max_audio_samples]
        return audio, sr
    
    def normalize_emo_vec(self, emo_vector, apply_bias=True):
        # apply biased emotion factors for better user experience,
        # by de-emphasizing emotions that can cause strange results
        if apply_bias:
            # [happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]
            emo_bias = [0.9375, 0.875, 1.0, 1.0, 0.9375, 0.9375, 0.6875, 0.5625]
            emo_vector = [vec * bias for vec, bias in zip(emo_vector, emo_bias)]

        # the total emotion sum must be 0.8 or less
        emo_sum = sum(emo_vector)
        if emo_sum > 0.8:
            scale_factor = 0.8 / emo_sum
            emo_vector = [vec * scale_factor for vec in emo_vector]

        return emo_vector

    # 原始推理模式
    def infer(self, spk_audio_prompt, text, output_path,
              emo_audio_prompt=None, emo_alpha=1.0,
              emo_vector=None,
              use_emo_text=False, emo_text=None, use_random=False, interval_silence=200,
              verbose=False, max_text_tokens_per_segment=120, stream_return=False, more_segment_before=0,
              seed=None, **generation_kwargs):
        if stream_return:
            return self.infer_generator(
                spk_audio_prompt, text, output_path,
                emo_audio_prompt, emo_alpha,
                emo_vector,
                use_emo_text, emo_text, use_random, interval_silence,
                verbose, max_text_tokens_per_segment, stream_return, more_segment_before,
                seed=seed, **generation_kwargs
            )
        else:
            try:
                return list(self.infer_generator(
                    spk_audio_prompt, text, output_path,
                    emo_audio_prompt, emo_alpha,
                    emo_vector,
                    use_emo_text, emo_text, use_random, interval_silence,
                    verbose, max_text_tokens_per_segment, stream_return, more_segment_before,
                    seed=seed, **generation_kwargs
                ))[0]
            except IndexError:
                return None

    def infer_generator(self, spk_audio_prompt, text, output_path,
              emo_audio_prompt=None, emo_alpha=1.0,
              emo_vector=None,
              use_emo_text=False, emo_text=None, use_random=False, interval_silence=200,
              verbose=False, max_text_tokens_per_segment=120, stream_return=False, quick_streaming_tokens=0,
              seed=None, use_speed=False, target_dur=None, **generation_kwargs):
        # Set seed for reproducibility if provided
        if seed is not None:
            set_seed(seed)
            if verbose:
                print(f">> Random seed set to: {seed}")

        print(">> starting inference...")
        self._set_gr_progress(0, "starting inference...")
        if verbose:
            print(f"origin text:{text}, spk_audio_prompt:{spk_audio_prompt}, "
                  f"emo_audio_prompt:{emo_audio_prompt}, emo_alpha:{emo_alpha}, "
                  f"emo_vector:{emo_vector}, use_emo_text:{use_emo_text}, "
                  f"emo_text:{emo_text}")
        start_time = time.perf_counter()

        if use_emo_text or emo_vector is not None:
            emo_audio_prompt = None

        if use_emo_text:
            if emo_text is None:
                emo_text = text
            emo_dict = self.qwen_emo.inference(emo_text)
            print(f"detected emotion vectors from text: {emo_dict}")
            emo_vector = list(emo_dict.values())

        if emo_vector is not None:
            emo_vector_scale = max(0.0, min(1.0, emo_alpha))
            if emo_vector_scale != 1.0:
                emo_vector = [int(x * emo_vector_scale * 10000) / 10000 for x in emo_vector]
                print(f"scaled emotion vectors to {emo_vector_scale}x: {emo_vector}")

        if emo_audio_prompt is None:
            emo_audio_prompt = spk_audio_prompt
            emo_alpha = 1.0

        # Cache logic — keyed by audio content hash (not file path) so different
        # per-segment reference slices from the SAME speaker reuse one embedding
        # set instead of triggering a full feature-extraction cache miss every
        # segment (critical for Dynamic movie mode speed).
        _spk_path_mismatch = (self.cache_spk_cond is None or self.cache_spk_audio_prompt != spk_audio_prompt)
        _spk_hash_match = False
        if _spk_path_mismatch and self.cache_spk_audio_hash is not None:
            try:
                with open(spk_audio_prompt, 'rb') as _f:
                    _new_hash = hashlib.md5(_f.read()).hexdigest()
                _spk_hash_match = (_new_hash == self.cache_spk_audio_hash)
            except Exception:
                pass
        if _spk_path_mismatch and not _spk_hash_match:
            if self.cache_spk_cond is not None:
                self.cache_spk_cond = None
                self.cache_s2mel_style = None
                self.cache_s2mel_prompt = None
                self.cache_mel = None
                torch.cuda.empty_cache()
            audio,sr = self._load_and_cut_audio(spk_audio_prompt,15,verbose)
            audio_22k = torchaudio.transforms.Resample(sr, 22050)(audio)
            audio_16k = torchaudio.transforms.Resample(sr, 16000)(audio)

            inputs = self.extract_features(audio_16k, sampling_rate=16000, return_tensors="pt")
            input_features = inputs["input_features"]
            attention_mask = inputs["attention_mask"]
            input_features = input_features.to(self.device)
            attention_mask = attention_mask.to(self.device)
            spk_cond_emb = self.get_emb(input_features, attention_mask)

            _, S_ref = self.semantic_codec.quantize(spk_cond_emb)
            ref_mel = self.mel_fn(audio_22k.to(spk_cond_emb.device).float())
            ref_target_lengths = torch.LongTensor([ref_mel.size(2)]).to(ref_mel.device)
            feat = torchaudio.compliance.kaldi.fbank(audio_16k.to(ref_mel.device),
                                                     num_mel_bins=80,
                                                     dither=0,
                                                     sample_frequency=16000)
            feat = feat - feat.mean(dim=0, keepdim=True)
            style = self.campplus_model(feat.unsqueeze(0))

            prompt_condition = self.s2mel.models['length_regulator'](S_ref,
                                                                     ylens=ref_target_lengths,
                                                                     n_quantizers=3,
                                                                     f0=None)[0]

            # Cache embeddings with .detach() to prevent gradient graph accumulation
            self.cache_spk_cond = spk_cond_emb.detach()
            self.cache_s2mel_style = style.detach()
            self.cache_s2mel_prompt = prompt_condition.detach()
            self.cache_spk_audio_prompt = spk_audio_prompt
            self.cache_mel = ref_mel.detach()
            # Compute content hash AFTER _load_and_cut_audio has trimmed the file
            # (the same hash is used for future comparisons even if the path differs)
            try:
                with open(spk_audio_prompt, 'rb') as _f:
                    self.cache_spk_audio_hash = hashlib.md5(_f.read()).hexdigest()
            except Exception:
                self.cache_spk_audio_hash = None
        else:
            style = self.cache_s2mel_style
            prompt_condition = self.cache_s2mel_prompt
            spk_cond_emb = self.cache_spk_cond
            ref_mel = self.cache_mel

        if emo_vector is not None:
            weight_vector = torch.tensor(emo_vector, device=self.device)
            if use_random:
                random_index = [random.randint(0, x - 1) for x in self.emo_num]
            else:
                random_index = [find_most_similar_cosine(style, tmp) for tmp in self.spk_matrix]

            emo_matrix = [tmp[index].unsqueeze(0) for index, tmp in zip(random_index, self.emo_matrix)]
            emo_matrix = torch.cat(emo_matrix, 0)
            emovec_mat = weight_vector.unsqueeze(1) * emo_matrix
            emovec_mat = torch.sum(emovec_mat, 0)
            emovec_mat = emovec_mat.unsqueeze(0)

        # Emotion-embedding cache — same content-hash strategy as the speaker
        # cache: key by audio CONTENT, not file path, so per-segment Dynamic-mode
        # slices that are actually the same audio reuse one embedding instead of
        # recomputing feature extraction every segment.
        _emo_path_mismatch = (self.cache_emo_cond is None or self.cache_emo_audio_prompt != emo_audio_prompt)
        _emo_hash_match = False
        if _emo_path_mismatch and self.cache_emo_audio_hash is not None:
            try:
                with open(emo_audio_prompt, 'rb') as _f:
                    _new_emo_hash = hashlib.md5(_f.read()).hexdigest()
                _emo_hash_match = (_new_emo_hash == self.cache_emo_audio_hash)
            except Exception:
                pass
        if _emo_path_mismatch and not _emo_hash_match:
            if self.cache_emo_cond is not None:
                self.cache_emo_cond = None
                torch.cuda.empty_cache()
            emo_audio, _ = self._load_and_cut_audio(emo_audio_prompt,15,verbose,sr=16000)
            emo_inputs = self.extract_features(emo_audio, sampling_rate=16000, return_tensors="pt")
            emo_input_features = emo_inputs["input_features"]
            emo_attention_mask = emo_inputs["attention_mask"]
            emo_input_features = emo_input_features.to(self.device)
            emo_attention_mask = emo_attention_mask.to(self.device)
            emo_cond_emb = self.get_emb(emo_input_features, emo_attention_mask)

            # Cache emotion embedding with .detach() to prevent gradient graph accumulation
            self.cache_emo_cond = emo_cond_emb.detach()
            self.cache_emo_audio_prompt = emo_audio_prompt
            try:
                with open(emo_audio_prompt, 'rb') as _f:
                    self.cache_emo_audio_hash = hashlib.md5(_f.read()).hexdigest()
            except Exception:
                self.cache_emo_audio_hash = None
        else:
            emo_cond_emb = self.cache_emo_cond

        self._set_gr_progress(0.1, "text processing...")
        text_tokens_list = self.tokenizer.tokenize(text)
        segments = self.tokenizer.split_segments(text_tokens_list, max_text_tokens_per_segment, quick_streaming_tokens = quick_streaming_tokens)
        segments_count = len(segments)

        # Per-internal-segment text-token counts — lets a whole-text target duration
        # be distributed proportionally across internal GPT segments (s2mel-level
        # duration targeting below works for multi-segment text, unlike the old
        # GPT-level num_codes clamp which was disabled whenever segments_count > 1).
        seg_text_lens = [len(self.tokenizer.convert_tokens_to_ids(sent)) for sent in segments]
        total_text_tokens = max(1, sum(seg_text_lens))

        text_token_ids = self.tokenizer.convert_tokens_to_ids(text_tokens_list)
        if self.tokenizer.unk_token_id in text_token_ids:
            print(f"  >> Warning: input text contains {text_token_ids.count(self.tokenizer.unk_token_id)} unknown tokens (id={self.tokenizer.unk_token_id}):")
            print( "     Tokens which can't be encoded: ", [t for t, id in zip(text_tokens_list, text_token_ids) if id == self.tokenizer.unk_token_id])
            print(f"     Consider updating the BPE model or modifying the text to avoid unknown tokens.")
                  
        if verbose:
            print("text_tokens_list:", text_tokens_list)
            print("segments count:", segments_count)
            print("max_text_tokens_per_segment:", max_text_tokens_per_segment)
            print(*segments, sep="\n")
        do_sample = generation_kwargs.pop("do_sample", True)
        top_p = generation_kwargs.pop("top_p", 0.8)
        top_k = generation_kwargs.pop("top_k", 30)
        temperature = generation_kwargs.pop("temperature", 0.8)
        min_p = generation_kwargs.pop("min_p", None)   # None = disabled (Warper skipped)
        autoregressive_batch_size = 1
        length_penalty = generation_kwargs.pop("length_penalty", 0.0)
        num_beams = generation_kwargs.pop("num_beams", 3)
        repetition_penalty = generation_kwargs.pop("repetition_penalty", 10.0)
        max_mel_tokens = generation_kwargs.pop("max_mel_tokens", 1500)
        # Per-request duration-target rate (0 = fall back to the env default).
        try:
            _dur_cps_req = float(generation_kwargs.pop("duration_target_cps", 0) or 0)
        except (TypeError, ValueError):
            _dur_cps_req = 0.0
        # --- QUALITY LEVERS (now runtime-configurable, previously hardcoded) ---
        # diffusion_steps: CFM vocoder solver steps. 25 = speed default; 32 =
        # production sweet spot; 40 = last audible gains. Higher = crisper,
        # slower s2mel stage only. Pass per-job for draft-vs-final control.
        diffusion_steps = generation_kwargs.pop("diffusion_steps", 32)
        # inference_cfg_rate: how tightly the vocoder adheres to reference
        # timbre. 0.7 = balanced default; raise toward 1.0 for more timbre lock.
        inference_cfg_rate = generation_kwargs.pop("inference_cfg_rate", 0.7)
        sampling_rate = 22050

        # Inject safeguards against AR repetition loops if supported by backend
        if "no_repeat_ngram_size" not in generation_kwargs:
            generation_kwargs["no_repeat_ngram_size"] = 3
        if "early_stopping" not in generation_kwargs:
            generation_kwargs["early_stopping"] = True

        wavs = []
        gpt_gen_time = 0
        gpt_forward_time = 0
        s2mel_time = 0
        bigvgan_time = 0
        silence = None # for stream_return
        for seg_idx, sent in enumerate(segments):
            self._set_gr_progress(0.2 + 0.7 * seg_idx / segments_count,
                                  f"speech synthesis {seg_idx + 1}/{segments_count}...")

            text_tokens = self.tokenizer.convert_tokens_to_ids(sent)
            text_tokens = torch.tensor(text_tokens, dtype=torch.int32, device=self.device).unsqueeze(0)
            if verbose:
                print(text_tokens)
                print(f"text_tokens shape: {text_tokens.shape}, text_tokens type: {text_tokens.dtype}")
                text_token_syms = self.tokenizer.convert_ids_to_tokens(text_tokens[0].tolist())
                print("text_token_syms is same as segment tokens", text_token_syms == sent)

            # --- DYNAMIC MAX LENGTH LOGIC ---
            # ORIGINAL (caused forced mid-generation cutoffs on this Amharic
            # finetune): estimated_max = (text_tokens.shape[1] * 15) + 200
            # Confirmed via direct log evidence: a 24-text-token segment got
            # a 560 mel-token cap and was truncated mid-utterance (this
            # exact RuntimeWarning fired, codes hit exactly 560/560), while
            # a 54-text-token segment got a 1010 cap and finished naturally
            # at only 705/1010. The "15 mel-tokens per text-token + 200
            # buffer" ratio was evidently tuned for the base model's
            # training languages (Chinese/English). Amharic's
            # morphologically dense BPE subword tokenization (a single word
            # frequently splits into 5-6 tiny pieces) appears to require
            # materially more mel-frames of audio per text token to
            # pronounce naturally, so this heuristic silently truncated GPT
            # generation before it reached its natural end-of-speech token
            # -- especially on SHORT segments (typical of SRT subtitle
            # lines), which get the least absolute buffer under this
            # formula. This was the confirmed root cause of "some segments
            # perfect, some broken/inconsistent" in SRT batch dubbing.
            estimated_max = (text_tokens.shape[1] * 25) + 500
            dynamic_max_mel_tokens = max(100, min(max_mel_tokens, estimated_max))
            if verbose:
                print(f"Dynamic max_mel_tokens for this segment: {dynamic_max_mel_tokens} (Text tokens: {text_tokens.shape[1]})")
            # ---------------------------------

            # --- DURATION CONTROL (s2mel-level, OutofLipSync-style) ---
            # Target duration is applied at the vocoder ylens (per-frame ratio)
            # instead of clamping GPT generation. GPT runs at natural length, so
            # long / multi-internal-segment texts are never truncated
            # mid-sentence; the output is resynthesized to land inside the
            # requested window. The whole-text target_dur is split across this
            # text's internal GPT segments in proportion to their text tokens.
            seg_target_dur = None
            if use_speed and target_dur is not None and target_dur > 0:
                seg_target_dur = float(target_dur) * (seg_text_lens[seg_idx] / total_text_tokens)
            num_codes = None          # never clamp GPT
            seg_use_speed = False     # GPT forward always natural
            # --- DURATION-TARGETED STOP (paper-native; opt-in, default off) ---
            # The T2S module was TRAINED with a duration target: the paper drops
            # the duration input to zero 30% of the time, so conditioned and
            # free-form generation are both in-distribution. This fork disables
            # the target and only rescales the vocoder afterwards, so the AR loop
            # receives no length signal at all. Measured consequence: on some
            # (text, seed) pairs it keeps emitting codes after the last word --
            # the trailing tail.
            # INDEXTTS_DURATION_TARGET_CPS > 0 passes a token count estimated
            # from the text at that characters-per-second rate (Amharic median
            # ~7.6 c/s on real scene lines). It is a conditioning HINT the model
            # was trained to honour, not a hard cap, so a slightly low value
            # does not truncate the way max_mel_tokens does.
            # 0 = previous behaviour, byte-identical.
            _dur_cps = _dur_cps_req if _dur_cps_req > 0 else _DURATION_TARGET_CPS
            if _dur_cps > 0:
                _chars = sum(len(_t.lstrip("▁")) for _t in sent)
                if _chars >= 4:
                    num_codes = max(20, int(round(_chars / _dur_cps * 50.0)))
                    # emb() needs a LongTensor, not an int (measured: TypeError
                    # "indices must be Tensor, not int"). Shape (1,) = batch 1.
                    num_codes = torch.tensor([num_codes], device=text_tokens.device, dtype=torch.long)
                    seg_use_speed = True
                    if verbose:
                        print(f"Duration target: {_chars} chars / {_dur_cps:g} cps "
                              f"-> {int(num_codes.item())} codes ({int(num_codes.item()) * 0.02:.2f}s)", flush=True)

            # ------------------------------------------------------

            m_start_time = time.perf_counter()
            with torch.no_grad():
                with torch.amp.autocast(text_tokens.device.type, enabled=self.dtype is not None, dtype=self.dtype):
                    emovec = self.gpt.merge_emovec(
                        spk_cond_emb,
                        emo_cond_emb,
                        torch.tensor([spk_cond_emb.shape[-1]], device=text_tokens.device),
                        torch.tensor([emo_cond_emb.shape[-1]], device=text_tokens.device),
                        alpha=emo_alpha
                    )

                    if emo_vector is not None:
                        emovec = emovec_mat + (1 - torch.sum(weight_vector)) * emovec

                    codes, speech_conditioning_latent = self.gpt.inference_speech(
                        spk_cond_emb,
                        text_tokens,
                        emo_cond_emb,
                        cond_lengths=torch.tensor([spk_cond_emb.shape[-1]], device=text_tokens.device),
                        emo_cond_lengths=torch.tensor([emo_cond_emb.shape[-1]], device=text_tokens.device),
                        emo_vec=emovec,
                        use_speed=seg_use_speed,
                        num_codes=num_codes,
                        do_sample=do_sample,
                        top_p=top_p,
                        top_k=top_k,
                        min_p=min_p,
                        temperature=temperature,
                        num_return_sequences=autoregressive_batch_size,
                        length_penalty=length_penalty,
                        num_beams=num_beams,
                        repetition_penalty=repetition_penalty,
                        max_generate_length=dynamic_max_mel_tokens,  # Inject dynamic cap
                        **generation_kwargs
                    )

                gpt_gen_time += time.perf_counter() - m_start_time
                # --- FIX: previously gated by a per-CALL `has_warned` flag,
                # which permanently suppressed this warning for every
                # subsequent segment after the first truncation within the
                # same infer() call (i.e. when one SRT line's text is split
                # into multiple internal segments by max_text_tokens_per_
                # segment). Now fires independently for every segment that
                # is actually truncated, correctly scoped per-segment. ---
                if codes.shape[-1] >= dynamic_max_mel_tokens:
                    warnings.warn(
                        f"WARN: generation stopped due to exceeding dynamic `max_mel_tokens` ({dynamic_max_mel_tokens}) "
                        f"on segment {seg_idx + 1}/{segments_count}. "
                        f"Input text tokens: {text_tokens.shape[1]}. "
                        f"Consider reducing `max_text_tokens_per_segment`({max_text_tokens_per_segment}).",
                        category=RuntimeWarning
                    )

                # --- OPTIONAL tail guard: stop at the first long silence run ---
                # Measured on the live API (2026-11-29): after a line the model can
                # emit 2-6 s of silence and then RESUME for 5-9 s of junk codes.
                # Cutting here (before the vocoder) prevents that junk from ever
                # being synthesised. Must run BEFORE remove_long_silence, which
                # collapses those runs to 10 codes and would hide them.
                if _STOP_ON_SILENCE_TOKENS > 0 or _STOP_ON_REPEAT_TOKENS > 0:
                    _tg_stats: dict = {}
                    codes, _n_cut = stop_at_long_silence(
                        codes, max_run=_STOP_ON_SILENCE_TOKENS,
                        max_repeat=_STOP_ON_REPEAT_TOKENS, stats=_tg_stats)
                    # Always log (not only verbose): a silent no-op is otherwise
                    # indistinguishable from the guard not being loaded at all.
                    print(f"[tail-guard] enabled(silence={_STOP_ON_SILENCE_TOKENS} "
                          f"repeat={_STOP_ON_REPEAT_TOKENS} codes) rows_cut={_n_cut} "
                          f"longest_52_run={_tg_stats.get('max_run', 0)} "
                          f"longest_any_repeat={_tg_stats.get('max_repeat', 0)} "
                          f"(={(max(_tg_stats.get('max_run', 0), _tg_stats.get('max_repeat', 0))) * 0.02:.1f}s)",
                          flush=True)

                # --- APPLY remove_long_silence BEFORE VOCODER ---
                # This strips dead-air loop tokens (Token 52) before they waste s2mel and BigVGAN compute time.
                codes, code_lens = self.remove_long_silence(codes, silent_token=52, max_consecutive=15)
                if verbose:
                    print(f"fix codes shape: {codes.shape}, codes type: {codes.dtype}")
                    print(f"code len: {code_lens}")
                # -----------------------------------------------

                m_start_time = time.perf_counter()
                if seg_use_speed:
                    use_speed_tensor = torch.ones(spk_cond_emb.size(0)).to(spk_cond_emb.device).long()
                else:
                    use_speed_tensor = torch.zeros(spk_cond_emb.size(0)).to(spk_cond_emb.device).long()
                with torch.amp.autocast(text_tokens.device.type, enabled=self.dtype is not None, dtype=self.dtype):
                    latent = self.gpt(
                        speech_conditioning_latent,
                        text_tokens,
                        torch.tensor([text_tokens.shape[-1]], device=text_tokens.device),
                        codes,
                        torch.tensor([codes.shape[-1]], device=text_tokens.device),
                        emo_cond_emb,
                        cond_mel_lengths=torch.tensor([spk_cond_emb.shape[-1]], device=text_tokens.device),
                        emo_cond_mel_lengths=torch.tensor([emo_cond_emb.shape[-1]], device=text_tokens.device),
                        emo_vec=emovec,
                        use_speed=use_speed_tensor,
                    )
                    gpt_forward_time += time.perf_counter() - m_start_time

                dtype = None
                with torch.amp.autocast(text_tokens.device.type, enabled=dtype is not None, dtype=dtype):
                    m_start_time = time.perf_counter()
                    # diffusion_steps / inference_cfg_rate now come from the
                    # infer() call (defaults 32 / 0.7). See quality levers above.
                    latent = self.s2mel.models['gpt_layer'](latent)
                    S_infer = self.semantic_codec.quantizer.vq2emb(codes.unsqueeze(1))
                    S_infer = S_infer.transpose(1, 2)
                    S_infer = S_infer + latent
                    # Apply the s2mel-level duration ratio (OutofLipSync method):
                    # estimate this segment's natural length from its mel-frame
                    # count, then rescale ylens so the vocoder resynthesizes the
                    # speech to land inside the target window. Fall back to the
                    # natural length when no target was given.
                    if seg_target_dur is not None and seg_target_dur > 0:
                        _hop = self.cfg.s2mel['preprocess_params']['spect_params']['hop_length']
                        _sr = self.cfg.s2mel['preprocess_params']['sr']
                        _base_frames = code_lens.float() * self.mel_frames_per_code
                        _est_sec = (_base_frames * _hop).float() / float(_sr)
                        if _est_sec > 1e-3:
                            _ratio = seg_target_dur / _est_sec.item()
                            target_lengths = (_base_frames * _ratio).clamp(min=1.0).long()
                        else:
                            target_lengths = (code_lens * self.mel_frames_per_code).long()
                    else:
                        target_lengths = (code_lens * self.mel_frames_per_code).long()

                    cond = self.s2mel.models['length_regulator'](S_infer,
                                                                 ylens=target_lengths,
                                                                 n_quantizers=3,
                                                                 f0=None)[0]
                    cat_condition = torch.cat([prompt_condition, cond], dim=1)
                    vc_target = self.s2mel.models['cfm'].inference(cat_condition,
                                                                   torch.LongTensor([cat_condition.size(1)]).to(
                                                                       cond.device),
                                                                   ref_mel, style, None, diffusion_steps,
                                                                   inference_cfg_rate=inference_cfg_rate)
                    vc_target = vc_target[:, :, ref_mel.size(-1):]
                    s2mel_time += time.perf_counter() - m_start_time

                    m_start_time = time.perf_counter()
                    wav = self.bigvgan(vc_target.float()).squeeze().unsqueeze(0)
                    print(wav.shape)
                    bigvgan_time += time.perf_counter() - m_start_time
                    wav = wav.squeeze(1)

                wav = torch.clamp(32767 * wav, -32767.0, 32767.0)
                if verbose:
                    print(f"wav shape: {wav.shape}", "min:", wav.min(), "max:", wav.max())
                wavs.append(wav.cpu())
                if stream_return:
                    yield wav.cpu()
                    if silence == None:
                        silence = self.interval_silence(wavs, sampling_rate=sampling_rate, interval_silence=interval_silence)
                    yield silence
        end_time = time.perf_counter()

        self._set_gr_progress(0.9, "saving audio...")
        wavs = self.insert_interval_silence(wavs, sampling_rate=sampling_rate, interval_silence=interval_silence)
        wav = torch.cat(wavs, dim=1)
        wav_length = wav.shape[-1] / sampling_rate
        print(f">> gpt_gen_time: {gpt_gen_time:.2f} seconds")
        print(f">> gpt_forward_time: {gpt_forward_time:.2f} seconds")
        print(f">> s2mel_time: {s2mel_time:.2f} seconds")
        print(f">> bigvgan_time: {bigvgan_time:.2f} seconds")
        print(f">> Total inference time: {end_time - start_time:.2f} seconds")
        print(f">> Generated audio length: {wav_length:.2f} seconds")
        print(f">> RTF: {(end_time - start_time) / wav_length:.4f}")

        wav = wav.cpu()
        if output_path:
            if os.path.isfile(output_path):
                os.remove(output_path)
                print(">> remove old wav file:", output_path)
            if os.path.dirname(output_path) != "":
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
            torchaudio.save(output_path, wav.type(torch.int16), sampling_rate)
            print(">> wav file saved to:", output_path)
            if stream_return:
                return None
            yield output_path
        else:
            if stream_return:
                return None
            wav_data = wav.type(torch.int16)
            wav_data = wav_data.numpy().T
            yield (sampling_rate, wav_data)


def find_most_similar_cosine(query_vector, matrix):
    query_vector = query_vector.float()
    matrix = matrix.float()

    similarities = F.cosine_similarity(query_vector, matrix, dim=1)
    most_similar_index = torch.argmax(similarities)
    return most_similar_index

class QwenEmotion:
    def __init__(self, model_dir):
        self.model_dir = model_dir
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_dir,
            torch_dtype="float16",  # "auto"
            device_map={"": 0}
        )
        self.prompt = "文本情感分类"
        self.cn_key_to_en = {
            "高兴": "happy",
            "愤怒": "angry",
            "悲伤": "sad",
            "恐惧": "afraid",
            "反感": "disgusted",
            "低落": "melancholic",
            "惊讶": "surprised",
            "自然": "calm",
        }
        self.desired_vector_order = ["高兴", "愤怒", "悲伤", "恐惧", "反感", "低落", "惊讶", "自然"]
        self.melancholic_words = {
            "低落",
            "melancholy",
            "melancholic",
            "depression",
            "depressed",
            "gloomy",
        }
        self.max_score = 1.2
        self.min_score = 0.0

    def clamp_score(self, value):
        return max(self.min_score, min(self.max_score, value))

    def convert(self, content):
        emotion_dict = {
            self.cn_key_to_en[cn_key]: self.clamp_score(content.get(cn_key, 0.0))
            for cn_key in self.desired_vector_order
        }

        if all(val <= 0.0 for val in emotion_dict.values()):
            print(">> no emotions detected; using default calm/neutral voice")
            emotion_dict["calm"] = 1.0

        return emotion_dict

    def inference(self, text_input):
        start = time.time()
        messages = [
            {"role": "system", "content": f"{self.prompt}"},
            {"role": "user", "content": f"{text_input}"}
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)

        generated_ids = self.model.generate(
            **model_inputs,
            max_new_tokens=32768,
            pad_token_id=self.tokenizer.eos_token_id
        )
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()

        try:
            index = len(output_ids) - output_ids[::-1].index(151668)
        except ValueError:
            index = 0

        content = self.tokenizer.decode(output_ids[index:], skip_special_tokens=True)

        try:
            content = json.loads(content)
        except json.decoder.JSONDecodeError:
            content = {
                m.group(1): float(m.group(2))
                for m in re.finditer(r'([^\s":.,]+?)"?\s*:\s*([\d.]+)', content)
            }

        text_input_lower = text_input.lower()
        if any(word in text_input_lower for word in self.melancholic_words):
            content["悲伤"], content["低落"] = content.get("低落", 0.0), content.get("悲伤", 0.0)

        return self.convert(content)


if __name__ == "__main__":
    prompt_wav = "examples/voice_01.wav"
    text = '欢迎大家来体验indextts2，并给予我们意见与反馈，谢谢大家。'
    tts = IndexTTS2(
        cfg_path="checkpoints/config.yaml", 
        model_dir="checkpoints", 
        use_cuda_kernel=False,
        use_torch_compile=True
    )
    tts.infer(spk_audio_prompt=prompt_wav, text=text, output_path="gen.wav", verbose=True)
    char_size = 5
    import string
    time_buckets = []
    for i in range(10):
        text = ''.join(random.choices(string.ascii_letters, k=char_size))
        start_time = time.time()
        tts.infer(spk_audio_prompt=prompt_wav, text=text, output_path="gen.wav", verbose=True)
        time_buckets.append(time.time() - start_time)
    print(time_buckets)