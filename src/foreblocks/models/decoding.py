"""Decoder rollout, teacher forcing and sequence-to-sequence forecasting strategies.

Strategies return raw predictions. ForecastingModel owns the projections,
head inversion and final output transformation."""

from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn


class _DecoderStrategies:
    @staticmethod
    def _targets_to_horizon(
        targets: torch.Tensor | None,
        horizon: int,
        *,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        if targets is None:
            return None
        if targets.size(1) >= horizon:
            return targets[:, :horizon, :]
        pad = torch.zeros(
            batch_size,
            horizon - targets.size(1),
            targets.size(2),
            device=device,
            dtype=dtype,
        )
        return torch.cat([targets, pad], dim=1)

    def _next_decoder_input(
        self,
        output: torch.Tensor,
        targets: torch.Tensor | None,
        t: int,
        use_tf: bool,
    ) -> torch.Tensor:
        if use_tf and targets is not None:
            return targets[:, t : t + 1, :]
        return output if output.dim() == 3 else output.unsqueeze(1)

    def _rollout_decoder(
        self,
        *,
        decoder_input: torch.Tensor,
        steps: int,
        targets: torch.Tensor | None,
        epoch: int | None,
        step_fn: Callable[[torch.Tensor, int], torch.Tensor],
        select_fn: Callable[[torch.Tensor], torch.Tensor] = lambda x: x,
        aggregate: str = "cat",
    ) -> torch.Tensor:
        use_tf = self._should_use_teacher_forcing(targets, epoch)
        outputs = []

        for t in range(steps):
            step_out = step_fn(decoder_input, t)
            selected = select_fn(step_out)
            outputs.append(selected)

            if t < steps - 1:
                next_in = self._next_decoder_input(selected, targets, t, use_tf)
                decoder_input = self.dec_feedback_proj(next_in)

        if aggregate == "cat":
            return torch.cat(outputs, dim=1)
        if aggregate == "stack":
            return torch.stack(outputs, dim=1)
        raise ValueError(f"Unknown aggregate mode: {aggregate}")

    def _should_use_teacher_forcing(
        self,
        targets: torch.Tensor | None = None,
        epoch: int | None = None,
        fallback_device: str = "cpu",
    ) -> bool:
        if (not self.training) or (targets is None):
            return False
        # avoid randomness during tracing
        if self._is_fx_tracing() or torch.jit.is_tracing():
            return False
        if self.scheduled_sampling_fn is not None and epoch is not None:
            ratio = float(self.scheduled_sampling_fn(epoch))
        else:
            ratio = self.teacher_forcing_ratio
        ratio = float(max(0.0, min(1.0, ratio)))
        device = getattr(targets, "device", torch.device(fallback_device))
        return torch.rand((1,), device=device).item() < ratio

    def _prepare_decoder_hidden(self, encoder_hidden: Any) -> Any:
        if self.encoder is None or not getattr(self.encoder, "bidirectional", False):
            return encoder_hidden
        # Bidirectional RNN handling
        if isinstance(encoder_hidden, tuple):  # LSTM
            h_n, c_n = encoder_hidden
            return (self._merge_bidirectional(h_n), self._merge_bidirectional(c_n))
        return self._merge_bidirectional(encoder_hidden)

    def _merge_bidirectional(self, hidden: torch.Tensor) -> torch.Tensor:
        assert hidden.size(0) % 2 == 0, (
            "Expected even number of layers for bidirectional RNN"
        )
        num_layers = hidden.size(0) // 2
        reshaped = hidden.reshape(num_layers, 2, *hidden.shape[1:])
        return reshaped.sum(dim=1)

    def _get_attention_query(
        self, decoder_output: torch.Tensor, decoder_hidden: Any
    ) -> torch.Tensor:
        if hasattr(self.decoder, "is_transformer") and self.decoder.is_transformer:
            return decoder_hidden.permute(1, 0, 2)  # (batch, seq_len, hidden)
        return (
            decoder_hidden[0][-1]
            if isinstance(decoder_hidden, tuple)
            else decoder_hidden[-1]
        )

    def _decoder_model_dim(self) -> int | None:
        if self.decoder is None:
            return None
        for name in ("d_model", "model_dim", "embed_dim", "dim", "hidden_dim"):
            if hasattr(self.decoder, name) and isinstance(
                getattr(self.decoder, name), int
            ):
                return getattr(self.decoder, name)
        return None

    def _align_memory_to_decoder(self, memory: torch.Tensor) -> torch.Tensor:
        d_model = self._decoder_model_dim()
        if d_model is None or memory is None or memory.size(-1) == d_model:
            return memory
        if self._mem_model_bridge is None:
            self._mem_model_bridge = nn.Linear(memory.size(-1), d_model).to(
                device=memory.device,
                dtype=memory.dtype,
            )
        else:
            self._mem_model_bridge = self._mem_model_bridge.to(
                device=memory.device,
                dtype=memory.dtype,
            )
        return self._mem_model_bridge(memory)

    def _supports_time(self, module: nn.Module) -> bool:
        return (
            hasattr(module, "supports_time_features")
            or "time" in " ".join(dir(module)).lower()
        )

    # --- mask cache helpers ---------------------------------------------------
    def _causal_mask(self, L: int, device: torch.device) -> torch.Tensor:
        mask = self._cached_causal_mask
        if (
            mask is None
            or mask.device != device
            or mask.size(0) < L
            or mask.is_inference()
        ):
            with torch.inference_mode(False):
                positions = torch.arange(L, device=device)
                mask = positions[None, :] > positions[:, None]
            self._cached_causal_mask = mask
        return mask[:L, :L]

    def _forward_autoregressive(
        self,
        src: torch.Tensor,
        targets: torch.Tensor | None = None,
        time_features: torch.Tensor | None = None,
        epoch: int | None = None,
    ) -> torch.Tensor:
        if self.decoder is None:
            raise RuntimeError("Autoregressive strategy requires a decoder.")
        decoder_input = self.dec_init_proj(src[:, -1:, :])

        def step_fn(x_in: torch.Tensor, _: int) -> torch.Tensor:
            out = self._unwrap_sequence_output(self.decoder(x_in), source="decoder")
            return self.output_head(out)  # map to output dims; keep RAW

        return self._rollout_decoder(
            decoder_input=decoder_input,
            steps=self.target_len,
            targets=targets,
            epoch=epoch,
            step_fn=step_fn,
            aggregate="cat",
        )  # RAW

    def _forward_seq2seq(
        self,
        src: torch.Tensor,
        targets: torch.Tensor | None = None,
        time_features: torch.Tensor | None = None,
        epoch: int | None = None,
    ) -> torch.Tensor:
        if self.encoder is None or self.decoder is None:
            raise RuntimeError("Seq2seq strategy requires both encoder and decoder.")
        strategy = {
            "informer-like": self._forward_informer_style,
            "transformer": self._forward_transformer_style,
        }.get(self.model_type, self._forward_rnn_style)
        return strategy(src, targets, time_features, epoch)  # RAW

    def _forward_rnn_style(
        self,
        src: torch.Tensor,
        targets: torch.Tensor | None = None,
        time_features: torch.Tensor | None = None,
        epoch: int | None = None,
    ) -> torch.Tensor:
        enc_out, enc_hidden = self.encoder(src)
        dec_hidden = self._prepare_decoder_hidden(enc_hidden)
        decoder_input = self.dec_init_proj(src[:, -1:, :])

        def step_fn(x_in: torch.Tensor, _: int) -> torch.Tensor:
            nonlocal dec_hidden
            dec_out, dec_hidden = self.decoder(x_in, dec_hidden)
            if self.use_attention:
                context, _ = self.attention_module(dec_hidden, enc_out)
                dec_out = torch.cat([dec_out, context], dim=-1)
            return self.output_head(dec_out)  # RAW mapping

        return self._rollout_decoder(
            decoder_input=decoder_input,
            steps=self.target_len,
            targets=targets,
            epoch=epoch,
            step_fn=step_fn,
            select_fn=lambda out: out.squeeze(1) if out.dim() == 3 else out,
            aggregate="stack",
        )  # RAW

    def _forward_transformer_style(
        self,
        src: torch.Tensor,
        targets: torch.Tensor | None = None,
        time_features: torch.Tensor | None = None,
        epoch: int | None = None,
    ) -> torch.Tensor:
        device = src.device
        memory = self._encode_memory(src, time_features=time_features)

        decoder_input = (
            src[:, -self.label_len :, :]
            if (self.label_len and self.label_len > 0)
            else src[:, -1:, :]
        )
        decoder_input = self.dec_init_proj(decoder_input)
        prompt_len = decoder_input.size(1)

        outputs = []
        use_tf = self._should_use_teacher_forcing(targets, epoch)

        for t in range(self.pred_len):
            L_tgt = decoder_input.size(1)
            tgt_mask = self._causal_mask(L_tgt, device=device)
            mtp_base = None
            if self.training and (targets is not None):
                n_future = max(0, L_tgt - prompt_len)
                if n_future > 0:
                    gt_now = self.dec_feedback_proj(targets[:, :n_future, :])
                    mtp_base = torch.cat(
                        [decoder_input[:, :prompt_len, :], gt_now], dim=1
                    )
                else:
                    mtp_base = decoder_input
            try:
                out = self.decoder(
                    decoder_input,
                    memory,
                    tgt_mask=tgt_mask,
                    mtp_targets=mtp_base,
                )
            except TypeError:
                out = self.decoder(decoder_input, memory)
            out = self._unwrap_sequence_output(out, source="decoder")
            out = self.output_head(out)  # RAW mapping
            outputs.append(out[:, -1:, :] if out.size(1) > 1 else out)

            if t < self.pred_len - 1:
                next_in = self._next_decoder_input(outputs[-1], targets, t, use_tf)
                next_in = self.dec_feedback_proj(next_in)
                decoder_input = torch.cat([decoder_input, next_in], dim=1)

        return torch.cat(outputs, dim=1)  # RAW

    def _forward_informer_style(
        self,
        src: torch.Tensor,
        targets: torch.Tensor | None = None,
        time_features: torch.Tensor | None = None,
        epoch: int | None = None,
        *,
        teacher_forcing: str = "none",  # "none" | "prefix" | "scheduled"
        teacher_forcing_k: int = 0,  # used when teacher_forcing == "prefix"
    ) -> torch.Tensor:
        B, L_enc, F_in = src.shape
        L_label = int(self.label_len)
        H = int(self.pred_len)
        device, dtype = src.device, src.dtype

        # Clamp to avoid slicing issues
        L_label = max(0, min(L_label, L_enc))
        L_dec = L_label + H

        # ----- Encoder -----
        enc_out = self._encode_memory(src, time_features=time_features)

        # ----- Build decoder features: [known label] + [future zeros] -----
        dec_known_feats = (
            src[:, -L_label:, :] if L_label > 0 else src[:, :0, :]
        )  # [B, L_label, F_in]
        dec_future_feats = torch.zeros(
            B, H, F_in, device=device, dtype=dtype
        )  # [B, H, F_in]

        # Project known part
        dec_known_emb = self.dec_init_proj(dec_known_feats)  # [B, L_label, d_model]

        # Prepare future segment default (zeros) in d_model
        zeros_emb = self.dec_init_proj(dec_future_feats)  # [B, H, d_model]

        # ----- Teacher forcing over the horizon (no last_src_step, direct fill) -----
        use_tf = self.training and teacher_forcing != "none" and targets is not None
        tgt_full = None
        if use_tf:
            # Ensure targets cover H steps (pad if shorter)
            tgt_full = self._targets_to_horizon(
                targets,
                H,
                batch_size=B,
                device=targets.device,
                dtype=targets.dtype,
            )

            # Project GT to d_model (if output features differ from input features,
            # provide a dedicated proj)
            gt_emb = self.dec_init_proj(tgt_full[:, :H, :])  # [B, H, d_model]

            # Choose which horizon positions to force
            if teacher_forcing == "prefix":
                k = max(0, min(int(teacher_forcing_k), H))
                force_mask = torch.zeros(B, H, dtype=torch.bool, device=device)
                if k > 0:
                    force_mask[:, :k] = True
            elif teacher_forcing == "scheduled":
                ratio = (
                    self.scheduled_sampling_fn(epoch)
                    if (self.scheduled_sampling_fn and epoch is not None)
                    else self.teacher_forcing_ratio
                )
                p = float(max(0.0, min(1.0, ratio)))
                force_mask = torch.rand(B, H, device=device) < p  # [B, H]
            else:
                force_mask = torch.zeros(B, H, dtype=torch.bool, device=device)

            # Mix: GT where forced, zeros elsewhere
            dec_future_emb = torch.where(
                force_mask.unsqueeze(-1), gt_emb, zeros_emb
            )  # [B, H, d_model]
        else:
            dec_future_emb = zeros_emb
            force_mask = torch.zeros(B, H, dtype=torch.bool, device=device)

        mtp_base = None
        if self.training and (targets is not None):
            if tgt_full is None:
                tgt_full = self._targets_to_horizon(
                    targets,
                    H,
                    batch_size=B,
                    device=targets.device,
                    dtype=targets.dtype,
                )
            gt_future_in = self.dec_feedback_proj(tgt_full[:, :H, :])  # [B, H, dec_in]
            mtp_base = torch.cat(
                [dec_known_emb, gt_future_in], dim=1
            )  # [B, L_dec, dec_in]

        # Final decoder input
        dec_input = torch.cat(
            [dec_known_emb, dec_future_emb], dim=1
        )  # [B, L_dec, d_model]

        # ----- Optional decoder time features -----
        dec_time = None
        if isinstance(time_features, dict) and "dec" in time_features:
            dec_time = time_features["dec"]  # [B, L_dec, ...]
        elif time_features is not None and not isinstance(time_features, dict):
            tf = time_features
            if tf.size(1) >= L_enc:
                tf_known = tf[:, -L_label:, ...] if L_label > 0 else tf[:, :0, ...]
                tf_zeros = torch.zeros(
                    B, H, *tf.shape[2:], device=device, dtype=tf.dtype
                )
                dec_time = torch.cat([tf_known, tf_zeros], dim=1)  # [B, L_dec, *]

        # ----- Masks -----
        # Causal mask over the entire decoder sequence (label + horizon)
        tgt_mask = self._causal_mask(L_dec, device=device)

        # K/V padding mask:
        #   - known label segment: valid (False)
        #   - horizon segment: mask only positions that remain zeros
        #     (i.e., NOT teacher-forced)
        if H > 0:
            horiz_placeholder = ~force_mask  # True -> mask K/V
            kpm_known = torch.zeros(B, L_label, dtype=torch.bool, device=device)
            tgt_key_padding_mask = torch.cat(
                [kpm_known, horiz_placeholder], dim=1
            )  # [B, L_dec]
        else:
            tgt_key_padding_mask = torch.zeros(
                B, L_dec, dtype=torch.bool, device=device
            )

        # ----- Decode -----
        try:
            dec_out_full = self.decoder(
                dec_input,
                enc_out,
                tgt_mask=tgt_mask,
                memory_mask=None,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=None,
                time_features=dec_time,
                mtp_targets=mtp_base,
            )
        except TypeError:
            try:
                dec_out_full = self.decoder(
                    dec_input,
                    enc_out,
                    tgt_mask=tgt_mask,
                    tgt_key_padding_mask=tgt_key_padding_mask,
                )
            except TypeError:
                dec_out_full = self.decoder(dec_input, enc_out)

        dec_out_full = self._unwrap_sequence_output(dec_out_full, source="decoder")

        # Keep only the forecast window
        dec_out = dec_out_full[:, -H:, :]  # [B, H, d_model]
        return self._project_decoder_output(dec_out)
