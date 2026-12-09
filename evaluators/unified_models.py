import importlib
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path


class CheckpointModel:
    candidate_batching = False

    def __init__(self, spec, device):
        import torch
        from transformers import AutoConfig
        from training.methods.shield_jev.runtime import install_kernels
        torch.cuda.set_device(device)
        install_kernels(inference_only=True)
        checkpoint = Path(spec["path"])
        config = json.loads((checkpoint / "model.json").read_text())
        method = config.get("method", "shield_jev")
        if method != "shield_jev":
            raise ValueError(f"Unsupported checkpoint method {method!r}; expected 'shield_jev'")
        from training.runtime.model_parallel import configure_inference_chunking
        model_config = AutoConfig.from_pretrained(spec.get('base', config['model_id']), local_files_only=True)
        self.optimization = configure_inference_chunking(model_config, settings=spec.get('optimization'), device=device)
        self.multi_choice_mode = spec.get("multi_choice_mode", "native")
        self.candidate_batching = False
        self.batch_tokens = spec.get("batch_tokens", 32768)
        from training.methods.shield_jev import ShieldJevModel
        from training.runtime.environment import model_load_lock
        with model_load_lock(f'checkpoint-{method}'):
            self.model = ShieldJevModel.load(checkpoint, device=device, model_id=spec.get("base"))
        if "candidate_token_budget" in spec:
            if method != "openjev":
                raise ValueError("Candidate token budgeting requires the Open-Jev method")
            self.model.candidate_token_budget = spec["candidate_token_budget"]
        if "max_input_tokens" in spec:
            model_config = AutoConfig.from_pretrained(spec.get("base", config["model_id"]), local_files_only=True)
            text = getattr(model_config, "text_config", model_config)
            if spec["max_input_tokens"] > text.max_position_embeddings:
                raise ValueError("Requested input limit exceeds the published model configuration")
            self.model.max_length = spec["max_input_tokens"]
        self.model.eval()
        self.weight_readback = None
        if method in ("v3", "v4", "shield_jev"):
            tensors = 0
            if config["lora_rank"]:
                from peft import get_peft_model_state_dict
                from peft.utils.save_and_load import load_peft_weights
                saved = load_peft_weights(str(checkpoint / "adapter"), device="cpu")
                loaded = get_peft_model_state_dict(self.model.backbone)
                if set(saved) != set(loaded) or any(not torch.equal(value, loaded[key].detach().cpu())
                                                   for key, value in saved.items()):
                    raise ValueError("Loaded LoRA tensors differ from the frozen checkpoint")
                tensors = len(saved)
            slot = torch.load(checkpoint / "slot_weight.pt", map_location="cpu", weights_only=True)
            if not torch.equal(slot, self.model.slot_weight.detach().cpu()):
                raise ValueError("Loaded slot weights differ from the frozen checkpoint")
            self.weight_readback = {"lora_tensors": tensors, "slot_weight_equal": True}
            saved_readout = config.get("multi_choice_readout")
            if saved_readout is not None:
                loaded = self.model.multi_choice_readout_state()
                if loaded is None or any(loaded[key] != saved_readout[key] for key in ("bias", "log_temperature")):
                    raise ValueError("Loaded multi-choice readout differs from the checkpoint")
                readback_mc = {key: loaded[key] for key in ("bias", "log_temperature")}
                if saved_readout.get("context_adaptive"):
                    ctx_saved = torch.load(checkpoint / "mc_context_readout.pt", map_location="cpu", weights_only=True)
                    if (not torch.equal(ctx_saved["context_proj_weight"], self.model.mc_context_proj.weight.detach().cpu())
                            or not torch.equal(ctx_saved["stats_weight"], self.model.mc_stats_weight.detach().cpu())):
                        raise ValueError("Loaded context-adaptive multi-choice readout differs from the checkpoint")
                    readback_mc["context_adaptive"] = True
                    if saved_readout.get("spectrum_readout"):
                        sm_saved = ctx_saved.get("spectrum_mlp_state", {})
                        sm_loaded = self.model.mc_spectrum_mlp.state_dict()
                        if set(sm_saved) != set(sm_loaded) or any(
                                not torch.equal(sm_saved[k_s], sm_loaded[k_s].detach().cpu()) for k_s in sm_saved):
                            raise ValueError("Loaded spectrum multi-choice readout differs from the checkpoint")
                        readback_mc["spectrum_readout"] = True
                self.weight_readback["multi_choice_readout"] = readback_mc
            # Low-LR LoRA updates (~1e-4) suffer BF16 ULP truncation if merged into BF16 base weights;
            # keep unmerged by default for exact numerical parity, and allow explicit opt-in via env.
            if (config["lora_rank"] and os.environ.get("JEV_EVAL_MERGE_LORA") == "1"
                    and hasattr(self.model.backbone, "merge_and_unload")):
                with torch.no_grad():
                    self.model.backbone = self.model.backbone.merge_and_unload(safe_merge=True)
                if hasattr(self.model, "materialize_special_embeddings"):
                    self.model.materialize_special_embeddings()
                self.weight_readback["lora_merged"] = True
            else:
                self.weight_readback["lora_merged"] = False
            print(json.dumps({"event": "checkpoint_weights_verified", "method": method,
                              **self.weight_readback}), flush=True)
        self.state_prefix_cache = (
            method == "shield_jev" and os.environ.get("JEV_EVAL_STATE_PREFIX_CACHE", "1") != "0"
        )
        self.min_prefix_cache_tokens = int(os.environ.get("JEV_EVAL_MIN_PREFIX_TOKENS", "1024"))
        temperature_path = checkpoint / "temperature.json"
        calibration = json.loads(temperature_path.read_text()) if temperature_path.is_file() else {}
        self.temperature = spec.get("temperature", calibration.get("temperature", 1.0))
        self.multi_choice_temperature = spec.get(
            "multi_choice_temperature",
            calibration.get("multi_choice_temperature", config.get("multi_choice_temperature", 1.0)))
        if any(not 0 < value < float("inf") for value in (self.temperature, self.multi_choice_temperature)):
            raise ValueError("Checkpoint temperatures must be finite and positive")
        self.torch = torch
        self.method = method

    def score(self, row):
        if row["kind"] == "multi-choice" and self.method == "openjev" and self.multi_choice_mode == "native":
            scored, = self.score_openjev_batch([row])
            return scored
        if row["kind"] == "multi-choice" and self.multi_choice_mode == "option_noul":
            from core.api import compile_request
            from .multichoice import binary_questions
            values, calls = [], []
            for key, question in binary_questions(row):
                compiled = compile_request(row["state"], {"decision": question})[0]
                probabilities, audit = self.score({**row, "kind": "noul", "compiled": compiled})
                if compiled["answer_keys"] != ["false", "true"]:
                    raise ValueError("Noul candidate order changed")
                values.append(probabilities[1])
                calls.append({"candidate": key, "question": question, "probabilities": probabilities, **audit})
            return values, {"method": self.method, "temperature": self.temperature,
                "protocol": "independent_native_noul_per_original_candidate", "native_binary_calls": calls,
                "native_calls": len(calls), "truncation": False}
        from metrics.calibration import decision_probabilities
        record = row["compiled"]
        if row["kind"] == "multi-choice":
            self.input_tokens(row)
        with self.torch.inference_mode():
            logits = self.model([record])[0].detach().float().cpu().tolist()
        if any(getattr(self.model, "last_skipped", [])):
            raise ValueError("Model skipped an evaluation input")
        temperature = self.multi_choice_temperature if row["kind"] == "multi-choice" else self.temperature
        values = decision_probabilities(logits, row["kind"], temperature)
        return values, {"method": self.method, "temperature": temperature, "logits": logits, "native_calls": 1,
                        "checkpoint_weight_readback": self.weight_readback,
                        "input_tokens": getattr(self.model, "last_input_tokens", None),
                        "max_input_tokens": self.model.max_length, "truncation": False}

    def encode_row(self, row):
        if hasattr(self.model, "encode_row"):
            tokens, prefix = self.model.encode_row(row["compiled"])
        else:
            from training.methods.shield_jev.prompt import encode_row
            tokens, prefix = encode_row(self.model.tokenizer, row["compiled"])
        if len(tokens) > self.model.max_length:
            raise ValueError("Complete checkpoint input exceeds its context limit")
        return tokens, prefix

    def input_tokens(self, row):
        return len(self.encode_row(row)[0])

    def _shared_prefix_eligible(self, encoded):
        if not self.state_prefix_cache or len(encoded) < 2:
            return False
        prefix_len = encoded[0][1]
        if prefix_len < self.min_prefix_cache_tokens:
            return False
        prefix_tokens = encoded[0][0][:prefix_len]
        return all(
            p == prefix_len and len(tokens) > prefix_len and tokens[:prefix_len] == prefix_tokens
            for tokens, p in encoded[1:]
        )

    def score_batch(self, rows, *, preencoded=None, use_prefix_cache=None):
        if self.candidate_batching:
            return self.score_openjev_batch(rows)
        from metrics.calibration import decision_probabilities
        encoded = [self.encode_row(row) for row in rows] if preencoded is None else list(preencoded)
        lengths = [len(tokens) for tokens, _ in encoded]
        shared_prefix = (
            self._shared_prefix_eligible(encoded)
            if use_prefix_cache is None
            else (bool(use_prefix_cache) and self._shared_prefix_eligible(encoded))
        )
        compiled_rows = [row["compiled"] for row in rows]
        with self.torch.inference_mode():
            if self.method == "shield_jev":
                logits = self.model(compiled_rows, preencoded=encoded, use_prefix_cache=shared_prefix)
            elif hasattr(self.model, "forward_prefix_cached"):
                logits = self.model(compiled_rows, preencoded=encoded)
            else:
                logits = self.model(compiled_rows)
        if len(logits) != len(rows) or any(self.model.last_skipped) or self.model.last_input_tokens != sum(lengths):
            raise ValueError("Native checkpoint batch coverage or token count differs")
        padded_tokens = getattr(self.model, "last_padded_tokens", len(rows) * max(lengths))
        saved_prefix = getattr(self.model, "last_prefix_cache_saved_tokens", 0)
        results = []
        for row, values, length in zip(rows, logits, lengths):
            temperature = self.multi_choice_temperature if row["kind"] == "multi-choice" else self.temperature
            raw_logits = values.detach().float().cpu().tolist()
            probabilities = decision_probabilities(raw_logits, row["kind"], temperature)
            audit = {
                "method": self.method,
                "temperature": temperature,
                "native_calls": 1,
                "input_tokens": length,
                "max_input_tokens": self.model.max_length,
                "truncation": False,
                "batch_size": len(rows),
                "padded_batch_tokens": padded_tokens,
            }
            if row["kind"] == "multi-choice":
                audit["logits"] = raw_logits
            if saved_prefix:
                audit["prefix_cache_saved_tokens"] = saved_prefix
            results.append((probabilities, audit))
        return results

    def score_openjev_batch(self, rows):
        from core.api import compile_request
        from core.prefix_cache import eligible_prefix, score_hybrid_branches
        from metrics.calibration import decision_probabilities
        from training.batching.packed import candidate_packs, prepare_rows
        from .multichoice import binary_questions

        profile = os.environ.get('JEV_EVAL_PHASE_TIMING') == '1'
        if profile:
            self.torch.cuda.synchronize(self.model.device_name)
        began = time.perf_counter()
        calls, requests = [], []
        for row in rows:
            multi_choice = row["kind"] == "multi-choice"
            if multi_choice and row["answer_keys"] != row["compiled"]["answer_keys"]:
                raise ValueError("多选候选键与编译结果不同")
            binary = list(binary_questions(row)) if multi_choice and self.multi_choice_mode == "option_noul" else []
            calls.append(binary)
            if binary:
                for _, question in binary:
                    record = compile_request(row["state"], {"decision": question})[0]
                    if record["answer_keys"] != ["false", "true"]:
                        raise ValueError("Noul 候选顺序发生变化")
                    requests.append(record)
            else:
                requests.append(row["compiled"])
        tokenizer = self.model.tokenizer
        encoded = iter(prepare_rows(requests, tokenizer, self.model.max_length))
        candidates = []
        for binary in calls:
            if binary:
                sequences = []
                for _ in binary:
                    sequence, = next(encoded)["sequences"]
                    sequences.append(sequence)
            else:
                sequences = next(encoded)["sequences"]
            candidates.append({"sequences": sequences})
        scores = [[None] * len(row["sequences"]) for row in candidates]
        shared = (self.model.backbone.config.model_type == "qwen3_5_text"
                  and str(self.model.device_name).startswith("cuda")
                  and not os.environ.get("JEV_DEVICE_MAP"))
        prefixes = [eligible_prefix(row["sequences"]) if shared else 0 for row in candidates]
        packs = candidate_packs([{"sequences": []} if prefix else row
                                 for row, prefix in zip(candidates, prefixes, strict=True)], self.batch_tokens)
        prepared_at = time.perf_counter()
        cross_question_forwards = 0
        largest_pack = 0
        prefix_batch_sizes = []
        with self.torch.inference_mode():
            for owner, prefix in enumerate(prefixes):
                if prefix:
                    sequences = candidates[owner]["sequences"]
                    values, _ = score_hybrid_branches(self.model, sequences, prefix, len(sequences),
                                                      forward_batch_sizes=prefix_batch_sizes)
                    scores[owner] = values.float().cpu().tolist()
            for pack in packs:
                self._score_candidate_pack(pack, scores)
                cross_question_forwards += len({owner for owner, _, _ in pack}) > 1
                largest_pack = max(largest_pack, len(pack))
            if profile:
                self.torch.cuda.synchronize(self.model.device_name)
            forwarded_at = time.perf_counter()
            reference_packs = self._boundary_packs(rows, scores, candidates)
            for width, pack in reference_packs:
                self._score_candidate_pack(pack, scores, reference_width=width)
            if profile:
                self.torch.cuda.synchronize(self.model.device_name)
            boundary_at = time.perf_counter()
        audit = {"method": self.method, "temperature": self.temperature, "truncation": False,
                 "max_input_tokens": self.model.max_length, "checkpoint_weight_readback": self.weight_readback,
                 "batch_size": len(rows), "window_forwards": len(packs) + len(prefix_batch_sizes),
                 "cross_question_forwards": cross_question_forwards,
                 "max_forward_sequences": max(largest_pack, max(prefix_batch_sizes, default=0)),
                 "boundary_forwards": len(reference_packs)}
        if profile:
            audit['phase_seconds'] = {'preparation': prepared_at - began,
                                      'forward': forwarded_at - prepared_at,
                                      'boundary': boundary_at - forwarded_at}
        results = []
        for row, binary, raw, prepared, prefix in zip(rows, calls, scores, candidates, prefixes, strict=True):
            lengths = [len(sequence) for sequence in prepared["sequences"]]
            audit = {**audit, "shared_prefix_tokens": prefix,
                     "avoided_prefix_tokens": prefix * (len(lengths) - 1)}
            if any(value is None for value in raw):
                raise ValueError("批量评测缺少原始候选分数")
            if binary:
                details, values = [], []
                for (key, question), score, length in zip(binary, raw, lengths, strict=True):
                    logits = [0.0, score]
                    probabilities = decision_probabilities(logits, "noul", self.temperature)
                    details.append({**audit, "candidate": key, "question": question, "logits": logits,
                                    "probabilities": probabilities, "input_tokens": length, "native_calls": 1})
                    values.append(probabilities[1])
                results.append((values, {**audit, "protocol": "independent_native_noul_per_original_candidate",
                                "native_binary_calls": details, "native_calls": len(binary),
                                "input_tokens": sum(lengths)}))
            else:
                logits = [0.0, raw[0]] if row["kind"] == "noul" else raw
                temperature = 1.0 if row["kind"] == "multi-choice" else self.temperature
                values = decision_probabilities(logits, row["kind"], temperature)
                result = {**audit, "temperature": temperature, "logits": logits,
                          "native_calls": 1, "input_tokens": sum(lengths)}
                if row["kind"] == "multi-choice":
                    result["protocol"] = "original_candidate_multilabel"
                results.append((values, result))
        if profile:
            audit['phase_seconds']['readout'] = time.perf_counter() - boundary_at
            audit['phase_seconds']['total'] = time.perf_counter() - began
        return results

    def _score_candidate_pack(self, pack, scores, reference_width=None):
        tokenizer = self.model.tokenizer
        tensors = tokenizer.pad({"input_ids": [seq for _, _, seq in pack]},
                                padding="max_length" if reference_width else True,
                                max_length=reference_width, return_tensors="pt")
        causal_padding = (reference_width is None and tokenizer.padding_side == "right"
                          and self.model.backbone.config.model_type == "qwen3_5_text")
        values = self.model.score_encoded_candidates(tensors, causal_right_padding=causal_padding)
        for (owner, index, _), value in zip(pack, values.float().cpu().tolist(), strict=True):
            scores[owner][index] = value

    def _boundary_packs(self, rows, scores, candidates):
        from metrics.calibration import decision_probabilities

        # 按项目真实批量验收的 logit 容差检查排序区间，并保留 DecisionClient 的近似平局检查。
        def error_bound(value):
            return 0.08 + 0.01 * abs(value)

        groups = defaultdict(list)
        for owner, (row, raw, candidate) in enumerate(zip(rows, scores, candidates, strict=True)):
            sequences = candidate["sequences"]
            if row["kind"] in ("multi-choice", "noul"):
                threshold = row["compiled"].get("threshold", 0.5)
                native = row["kind"] == "multi-choice" and self.multi_choice_mode == "native"
                temperature = 1.0 if native else self.temperature
                boundary = (temperature * math.log(threshold / (1 - threshold))
                            if 0 < threshold < 1 else math.inf)
                for index, value in enumerate(raw):
                    probability = decision_probabilities([0.0, value], "noul", temperature)[1]
                    if abs(probability - threshold) < 0.02 or abs(value - boundary) <= error_bound(value):
                        seq = sequences[index]
                        groups[len(seq), False].append((owner, index, seq))
            else:
                ordered = sorted(decision_probabilities(raw, row["kind"], self.temperature), reverse=True)
                best = max(range(len(raw)), key=raw.__getitem__)
                separated = all(raw[best] - error_bound(raw[best]) > value + error_bound(value)
                                for index, value in enumerate(raw) if index != best)
                if len(ordered) < 2 or (ordered[0] - ordered[1] >= 0.04 and separated):
                    continue
                budget = self.model.candidate_token_budget
                size = max(1, budget // max(map(len, sequences))) if budget else len(sequences)
                for start in range(0, len(sequences), size):
                    part = sequences[start:start + size]
                    width = max(map(len, part))
                    padded = any(len(seq) != width for seq in part)
                    groups[width, padded].extend((owner, start + i, seq) for i, seq in enumerate(part))
        packs = []
        for (width, _), entries in groups.items():
            size = max(1, self.batch_tokens // width)
            packs.extend((width, entries[start:start + size]) for start in range(0, len(entries), size))
        return packs


class KEVCheckpointModel(CheckpointModel):
    def __init__(self, spec, device):
        import torch
        from clients.kev import KEVDecisionClient

        if "base" in spec or "temperature" in spec or "max_input_tokens" in spec:
            raise ValueError("KEV checkpoints use their saved base, temperature and context limit")
        if spec.get("multi_choice_mode", "option_noul") != "option_noul":
            raise ValueError("KEV multi-choice uses independent option_noul calls")
        self.client = KEVDecisionClient(spec["path"], device, spec.get("candidate_token_budget", 49152))
        self.model = self.client.scorer
        self.optimization = self.client.optimization
        self.temperature = self.client.temperature
        self.torch, self.method = torch, "kev"
        self.weight_readback = None
        self.multi_choice_mode = "option_noul"

    def score(self, row):
        required = self.client.required_input_protocol
        if required and row["compiled"].get("input_protocol") != required:
            raise ValueError("Checkpoint requires the training input protocol: " + required)
        return super().score(row)

    def input_tokens(self, row):
        return self.model.encode([row["compiled"]])[0].tokens

    def score_batch(self, rows):
        return [self.score(row) for row in rows]


def load_model(spec, device):
    if "model_device_groups" in spec:
        groups = [group for group in spec["model_device_groups"] if group[0] == str(device)]
        if len(groups) != 1:
            raise ValueError('工作进程必须对应唯一模型设备组：' + str(device))
        spec = {key: value for key, value in spec.items() if key != "model_device_groups"}
        spec["model_devices"] = groups[0]
    if spec["kind"] == "checkpoint":
        if (Path(spec["path"]) / "kev.json").is_file():
            return KEVCheckpointModel(spec, device)
        return CheckpointModel(spec, device)
    from .methods.published import PublishedModel
    return PublishedModel(spec, device)
