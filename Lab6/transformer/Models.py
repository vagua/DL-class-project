''' Define the Transformer model '''
from multiprocessing import context
import torch
import torch.nn as nn
import numpy as np
from typing import List, Optional
from transformer.Layers import DecoderLayer_Flash
from transformer.utils import *
from transformer.Const import *
class PositionalEncoding(nn.Module):

    def __init__(self, d_hid, n_position=200):
        super(PositionalEncoding, self).__init__()

        # Not a parameter
        self.register_buffer('pos_table', self._get_sinusoid_encoding_table(n_position, d_hid))

    def _get_sinusoid_encoding_table(self, n_position, d_hid):
        ''' Sinusoid position encoding table '''
        # TODO: make it with torch instead of numpy

        def get_position_angle_vec(position):
            # 使用 torch.arange 和 torch.exp 計算分母，避免迴圈
            # div_term = 10000^(2i/d_model)
            div_term = torch.exp(torch.arange(0, d_hid, 2, dtype=torch.float) * -(np.log(10000.0) / d_hid))
            return position.unsqueeze(1) * div_term

        # 建立位置索引 (0 to n_position-1)
        position = torch.arange(n_position, dtype=torch.float)
        # 計算角度
        sinusoid_table = get_position_angle_vec(position)
        
        # 建立空的 encoding table
        pos_emb = torch.zeros(n_position, d_hid)
        
        # 填入 sin 和 cos
        pos_emb[:, 0::2] = torch.sin(sinusoid_table)  # even indices
        pos_emb[:, 1::2] = torch.cos(sinusoid_table)  # odd indices

        return pos_emb.unsqueeze(0) # (1, n_position, d_model)
    
    def forward(self, x, seq_lens=None):
        if seq_lens is None:
            return x + self.pos_table[:, :x.size(1)].clone().detach()

        seq_lens = seq_lens.to(device=x.device, dtype=torch.long)
        total_seq_len = int(seq_lens.sum().item())
        if total_seq_len != x.size(0):
            raise ValueError(
                f"Packed sequence length mismatch: got {x.size(0)} tokens, "
                f"but seq_lens sum to {total_seq_len}."
            )

        seq_starts = torch.cumsum(seq_lens, dim=0) - seq_lens
        token_seq_ids = torch.arange(seq_lens.size(0), device=x.device).repeat_interleave(seq_lens)
        seq_offsets = seq_starts[token_seq_ids]
        position_ids = torch.arange(total_seq_len, device=x.device) - seq_offsets

        max_pos = int(position_ids.max().item())
        if max_pos >= self.pos_table.size(1):
            raise ValueError(
                f"Requested position {max_pos} exceeds available sinusoid size {self.pos_table.size(1)}."
            )

        pos_emb = self.pos_table[:, position_ids, :].squeeze(0)
        return x + pos_emb
    
class Decoder(nn.Module):
    ''' A decoder model with self attention mechanism. '''

    def __init__(
            self, n_trg_vocab, d_word_vec, n_layers, n_head, d_k, d_v,
            d_model, d_inner, pad_idx, n_position=200, dropout=0.3, flash_attn=True):

        super().__init__()

        self.trg_word_emb = nn.Embedding(n_trg_vocab, d_word_vec, padding_idx=pad_idx)
        self.position_enc = PositionalEncoding(d_model, n_position=n_position)
        self.dropout = nn.Dropout(dropout)
        self.flash_attn = flash_attn
        
        # 使用 ModuleList 堆疊 Decoder Layers
        # 注意：這裡假設 DecoderLayer_Flash 的 d_qkv 參數使用 d_k (或 d_v，通常兩者相等)
        self.layer_stack = nn.ModuleList([
            DecoderLayer_Flash(d_model, d_inner, n_head, d_k, dropout=dropout)
            for _ in range(n_layers)
        ])
        
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.d_model = d_model

    def forward(self, trg_seq, trg_mask, enc_output, src_mask):
        ######### YOUR CODE STARTS HERE #########
        # HINTS:
        # 1. IF flash_attn is True, trg_mask and src_mask are SEQ_LEN tensors.
        # 2. Process will be embedding -> positional encoding -> dropout -> decoder layers -> layer norm
        #########################################
        
        # 1. Embedding
        # trg_seq shape: (total_tokens, ) if flash attention is used (flattened)
        x = self.trg_word_emb(trg_seq)
        
        # 2. Positional Encoding
        # 需要傳入 trg_mask (即 seq_lens) 讓 PositionalEncoding 正確計算 offset
        x = self.position_enc(x, seq_lens=trg_mask)
        
        # 3. Dropout
        x = self.dropout(x)
        
        # 4. Decoder Layers
        # trg_mask 是 dec_seq_lens, src_mask 是 enc_seq_lens
        for layer in self.layer_stack:
            x = layer(x, trg_mask, enc_output, src_mask)
            
        # 5. Layer Norm
        dec_output = self.layer_norm(x)
        
        return dec_output
from transformers import ModernBertModel, AutoTokenizer
from transformer.Const import *
class Seq2SeqModelWithFlashAttn(nn.Module):
    def __init__(
        self,
        transformer_model_path: str = "answerdotai/ModernBERT-base",
        freeze_encoder: bool = True,
        weight_dtype: Optional[torch.dtype] = torch.bfloat16,
    ):
        super().__init__()
        encoder_kwargs = {}
        if weight_dtype is not None:
            encoder_kwargs["torch_dtype"] = weight_dtype
        self.encoder = ModernBertModel.from_pretrained(transformer_model_path, **encoder_kwargs)
        self.tokenizer = AutoTokenizer.from_pretrained(transformer_model_path)
        self.decoder = Decoder(
            n_trg_vocab=len(self.tokenizer),
            d_word_vec=768,
            n_layers=6,
            n_head=12,
            d_k=768 // 12,
            d_v=768 // 12,
            d_model=768,
            d_inner=768 * 2,
            pad_idx=self.tokenizer.pad_token_id,
            n_position=MAX_TARGET_LEN,
            dropout=0.3,
            flash_attn=True)
        self.output_projection = nn.Linear(768, len(self.tokenizer), bias=False)
        self._cast_modules_to_dtype(weight_dtype)
        self._tie_decoder_embeddings()
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
        self.weight_dtype = weight_dtype
    def forward(self, src_input_ids, trg_input_ids, src_seq_len, trg_seq_len):
        # src_input and trg_input are assumed to be already tokenized and sequence packed.
        # src_input and trg_input shape should be (total_seq_len, )
        # Encode
        dummy_mask = torch.tensor(1, device=src_input_ids.device)
        bsz = src_seq_len.size(0)
        src_cu_seqlens = seqlen2cu_len(src_seq_len)
        max_src_len = src_seq_len.max().item()
        enc_outputs = self.encoder(
            input_ids=src_input_ids,
            attention_mask=dummy_mask,
            cu_seqlens=src_cu_seqlens,
            max_seqlen=max_src_len,
            batch_size=bsz
        )
        enc_output = enc_outputs["last_hidden_state"] # shape: (total_src_seq_len, d_model)
        assert enc_output.size(0) == src_input_ids.size(0), (enc_output.size(), src_input_ids.size())
        dec_output = self.decoder(
            trg_seq=trg_input_ids,
            trg_mask=trg_seq_len,
            enc_output=enc_output,
            src_mask=src_seq_len
        )
        # Project to vocabulary
        logits = self.output_projection(dec_output)
        return logits
    
    def top_k_top_p_filtering(
        self,
        logits: torch.Tensor,
        top_k,
        top_p
    ) -> torch.Tensor:
        # logits: (bsz, vocab_size)
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)
        filter_value: float = -float('Inf')
        vocab_size = logits.size(-1)
        if top_k > 0 and top_k < vocab_size:
            ############# YOUR CODE STARTS HERE #############
            # HINT:
            # USE torch.topk TO GET THE TOP-K LOGITS AND SET OTHERS TO filter_value
            
            ###############################################
            # 找出第 k 大的數值 (threshold)
            top_k_values = torch.topk(logits, top_k)[0][..., -1, None]
            # 將小於 threshold 的 logits 設為負無窮大
            indices_to_remove = logits < top_k_values
            logits[indices_to_remove] = filter_value
        
        if 0.0 < top_p < 1.0:
            ############# YOUR CODE STARTS HERE #############
            # HINTS:
            # 1. USE torch.sort TO SORT THE LOGITS
            # 2. CALCULATE SOFTMAX PROBABILITIES UNDER FILTERED LOGITS
            # 3. CALCULATE CUMULATIVE PROBABILITIES
            # 4. SET LOGITS WITH CUMULATIVE PROBABILITIES > top_p TO filter_value
            
            ###############################################
            
            # 1. Sort logits
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            
            # 2. Softmax & 3. Cumulative Probabilities
            cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
            
            # 4. Filter
            # 找出累積機率大於 top_p 的 indices
            sorted_indices_to_remove = cumulative_probs > top_p
            
            # Shift the indices to the right to keep also the first token above the threshold
            # (我們要保留累積機率剛好超過 top_p 的那個 token，所以 mask 向右移一位)
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            
            # Scatter sorted tensors to original indexing
            # 將 mask 映射回原本的 logits 順序
            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            logits[indices_to_remove] = filter_value
            
        return logits # YOU NEED TO RETURN THE FILTERED RAW LOGITS, NOT PROBABILITIES
            
    def generate(
        self,
        input_ids: torch.Tensor,
        src_seq_len: torch.Tensor,
        generation_limit: int,
        sampling: bool = False,
        top_k: int = 10,
        top_p: float = 0.9,
    ) -> List[str]:
        device = self.output_projection.weight.device
        
        # 使用 inference_mode 加速，這比 no_grad 更快
        with torch.inference_mode():
            src_seq_len = src_seq_len.to(device=device, dtype=torch.int32)
            bsz = src_seq_len.size(0)
            
            # 1. Encode Source
            dummy_mask = torch.tensor(1, device=device)
            src_cu_seqlens = seqlen2cu_len(src_seq_len)
            max_src_len = src_seq_len.max().item()
            
            enc_outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=dummy_mask,
                cu_seqlens=src_cu_seqlens,
                max_seqlen=max_src_len,
                batch_size=bsz
            )
            enc_output = enc_outputs["last_hidden_state"]
            
            # 2. 預先分配 GPU 記憶體
            max_gen_len = generation_limit + 1
            output_ids = torch.full(
                (bsz, max_gen_len), 
                self.tokenizer.pad_token_id, 
                dtype=torch.long, 
                device=device
            )

            # Initialize
            start_token = self.tokenizer.cls_token_id if self.tokenizer.cls_token_id is not None else self.tokenizer.bos_token_id
            output_ids[:, 0] = start_token
            
            # 紀錄每個 batch 目前的"有效"長度
            cur_len = torch.ones(bsz, dtype=torch.int32, device=device)
            finished = torch.zeros(bsz, dtype=torch.bool, device=device)
            
            # 製作一個 range tensor 供後續 mask 使用，避免在迴圈內重複建立
            # Shape: (1, Max_Len)
            range_tensor = torch.arange(max_gen_len, device=device).unsqueeze(0)
            
            for step in range(generation_limit):
                # A. 準備 Input (只取有效 token，不取 padding)
                # 這是加速關鍵：原本我寫 step+1，現在改用 cur_len 動態遮罩
                
                # 1. 建立 Mask: 只選取 <= cur_len 的位置
                # 因為 step 會持續增加，但 finished 的句子的 cur_len 會停住
                # 我們只看目前 step 範圍內的資料
                
                # 優化：只切片到目前最大需要的長度 (step + 1)
                current_block = output_ids[:, :step+1]
                
                # 製作 Mask: (Batch, Step+1)
                # valid_mask[i, j] is True if j < cur_len[i]
                valid_mask = range_tensor[:, :step+1] < cur_len.unsqueeze(1)
                
                # 2. Flatten & Filter
                # 利用 Mask 直接選出有效 token，這會自動 flatten
                trg_input_ids = current_block[valid_mask]
                
                # 3. 準備 cu_seqlens
                # 因為每個 batch 長度不一 (有的已經停了)，所以要重新算
                # 雖然這裡要算 cumsum，但比起讓模型算 padding，這點開銷微不足道
                trg_seq_len = cur_len
                trg_cu_seqlens = seqlen2cu_len(trg_seq_len)

                # B. Decoder Forward
                dec_output = self.decoder(
                    trg_seq=trg_input_ids,
                    trg_mask=trg_seq_len,
                    enc_output=enc_output,
                    src_mask=src_seq_len
                )
                
                # C. Output Projection
                logits = self.output_projection(dec_output) 

                # D. 取出最後一個 token 的 logits
                # 利用 cu_seqlens 定位每個句子的最後一個有效 token
                last_token_indices = trg_cu_seqlens[1:] - 1
                next_token_logits = logits[last_token_indices]
                
                # --- Sampling Logic (不變) ---
                if finished.any():
                    next_token_logits[finished] = -float("inf")
                    next_token_logits[finished, self.tokenizer.pad_token_id] = 0.0

                if sampling:
                    filtered_logits = self.top_k_top_p_filtering(
                        next_token_logits, top_k=top_k, top_p=top_p
                    )
                    probabilities = torch.softmax(filtered_logits, dim=-1)
                    next_token = torch.multinomial(probabilities, num_samples=1).squeeze(-1)
                else:
                    next_token = torch.argmax(next_token_logits, dim=-1)

                # E. 更新 Tensor
                # 寫入位置：每個 batch 的寫入位置就是它的 cur_len (因為 index 從 0 開始)
                # 例如長度 1 (只有 Start)，下一個字寫在 index 1
                
                # 使用 scatter 或單純 index assignment
                # output_ids[rows, cols] = values
                batch_indices = torch.arange(bsz, device=device)
                
                # 注意：如果已經 finish，其實寫進去也沒關係，因為之後也不會用到
                # 但為了保險，我們只更新沒 finish 的，或者全部更新反正 mask 會擋掉
                # 這裡直接寫入，因為 cur_len 對於 finished 的句子不會增加，所以會覆寫同一個位置(PAD)，沒差
                output_ids[batch_indices, cur_len] = next_token
                
                # 只增加沒結束的句子的長度
                cur_len[~finished] += 1
                
                # 更新 finished
                has_eos = (next_token == self.tokenizer.sep_token_id)
                finished = finished | has_eos
                
                if finished.all():
                    break

            # 4. 轉回文字 (不變)
            output_text = []
            cpu_outputs = output_ids.cpu().tolist()
            for i, seq in enumerate(cpu_outputs):
                length = cur_len[i].item()
                valid_seq = seq[1:length]
                if self.tokenizer.sep_token_id in valid_seq:
                    valid_seq = valid_seq[:valid_seq.index(self.tokenizer.sep_token_id)]
                output_text.append(self.tokenizer.decode(valid_seq, skip_special_tokens=True))
                
            return output_text
        
        
    def generate_beam(
        self,
        input_ids: torch.Tensor,
        src_seq_len: torch.Tensor,
        generation_limit: int,
        beam_size: int = 4,           # 建議設 4 或 5
        length_penalty: float = 1.0,  # 長度懲罰，越大越鼓勵長句 (建議 0.6 ~ 1.0)
        no_repeat_ngram_size: int = 3 # 摘要任務必備！禁止重複 3-gram
    ) -> List[str]:
        device = self.output_projection.weight.device
        
        with torch.inference_mode():
            # 1. 準備 Source & Encode
            src_seq_len = src_seq_len.to(device=device, dtype=torch.int32)
            bsz = src_seq_len.size(0)
            
            # --- [Step A: Encode Source] ---
            dummy_mask = torch.tensor(1, device=device)
            src_cu_seqlens = seqlen2cu_len(src_seq_len)
            max_src_len = src_seq_len.max().item()
            
            enc_outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=dummy_mask,
                cu_seqlens=src_cu_seqlens,
                max_seqlen=max_src_len,
                batch_size=bsz
            )
            enc_output = enc_outputs["last_hidden_state"]

            # --- [Step B: Expand for Beam Search] ---
            # 我們需要把所有 Encoder 的資訊複製 Beam Size 倍
            # 例如: [Batch1, Batch2] -> [Batch1_Beam1, Batch1_Beam2, Batch2_Beam1...]
            
            # 1. Expand Encoder Output
            # enc_output: (Total_Src_Tokens, Dim) -> 無法直接 expand，因為是 flatten 的
            # 這裡我們利用 Flash Attention 的機制，只需要 expand src_seq_len 即可
            # 但因為 enc_output 是 flatten 的，每個 batch 的長度不一樣，直接 repeat_interleave 會錯亂
            # 解法：我們必須針對 enc_output 做正確的 repeat
            # 為了簡單起見，我們這裡需要先把 enc_output 還原成 (Batch, Max, Dim) 再 expand，或者利用 index 操作
            # 鑑於 Flash Attention 實作複雜度，最穩的做法是：
            # 重新計算 src_seq_len 和 enc_output 的對應關係。
            
            # 更簡單的方法：既然 Encoder 跑得快，我們直接在一開始就把 input_ids expand，然後讓 Encoder 跑 B*K 次？
            # 不行，那樣太慢。
            
            # 正確做法：利用 index 複製 enc_output
            # 建立一個 index mapping，把每個 token 複製 K 次
            # 例如 src_len=[2, 3]，K=2。 tokens=[A,B, C,D,E]
            # 我們要變成 [A,B, A,B, C,D,E, C,D,E]
            
            # 製作 repeat index
            repeat_idx = []
            current_idx = 0
            for l in src_seq_len.cpu().tolist():
                # 這個句子的 indices
                indices = torch.arange(current_idx, current_idx + l, device=device)
                # 重複 K 次並串接
                repeat_idx.append(indices.repeat(beam_size))
                current_idx += l
            repeat_idx = torch.cat(repeat_idx) # (Total_Src_Tokens * K)
            
            enc_output = enc_output[repeat_idx] # Expanded Encoder Output
            
            # Expand Source Lengths
            # [L1, L2] -> [L1, L1, ..., L2, L2, ...]
            src_seq_len = src_seq_len.repeat_interleave(beam_size)
            
            # 更新 batch size
            batch_size = bsz * beam_size 
            
            # --- [Step C: Initialize Beams] ---
            # 預先分配 Output Tensor (B*K, Max_Len)
            max_gen_len = generation_limit + 1
            output_ids = torch.full(
                (batch_size, max_gen_len), 
                self.tokenizer.pad_token_id, 
                dtype=torch.long, 
                device=device
            )
            
            # 填入 Start Token
            start_token = self.tokenizer.cls_token_id if self.tokenizer.cls_token_id is not None else self.tokenizer.bos_token_id
            output_ids[:, 0] = start_token
            
            cur_len = torch.ones(batch_size, dtype=torch.int32, device=device)
            
            # Beam Scores: (Batch, Beam)
            # 初始化：第一個 beam 分數為 0，其他為 -inf (強制第一步只從第一個 beam 擴展)
            beam_scores = torch.zeros((bsz, beam_size), device=device)
            beam_scores[:, 1:] = -1e9
            beam_scores = beam_scores.view(-1) # Flatten -> (B*K)
            
            # 紀錄哪些 beam 已經結束
            # 注意：Beam Search 中，就算結束了也要參與排序 (為了 Length Penalty)
            finished_beams = torch.zeros(batch_size, dtype=torch.bool, device=device)
            
            # 輔助變數
            vocab_size = len(self.tokenizer)
            batch_indices = torch.arange(bsz, device=device).unsqueeze(1).repeat(1, beam_size).view(-1) # [0,0,0,0, 1,1,1,1...]

            # --- [Step D: Generation Loop] ---
            range_tensor = torch.arange(max_gen_len, device=device).unsqueeze(0)
            
            for step in range(generation_limit):
                # 1. Prepare Input (Method 2.1 Logic: Masking)
                # 這裡跟之前優化版一樣，只取有效長度
                current_block = output_ids[:, :step+1]
                valid_mask = range_tensor[:, :step+1] < cur_len.unsqueeze(1)
                trg_input_ids = current_block[valid_mask]
                
                trg_seq_len = cur_len
                trg_cu_seqlens = seqlen2cu_len(trg_seq_len)
                
                # 2. Forward
                dec_output = self.decoder(
                    trg_seq=trg_input_ids,
                    trg_mask=trg_seq_len,
                    enc_output=enc_output,
                    src_mask=src_seq_len
                )
                logits = self.output_projection(dec_output)
                
                # 取出最後一個 token 的 logits
                last_token_indices = trg_cu_seqlens[1:] - 1
                next_token_logits = logits[last_token_indices] # (B*K, Vocab)
                
                # 3. Log Softmax (轉成 Log Probabilities)
                next_token_scores = torch.log_softmax(next_token_logits, dim=-1) # (B*K, Vocab)
                
                # 4. No-Repeat N-Gram Blocking (非常重要！)
                if no_repeat_ngram_size > 0 and step + 1 >= no_repeat_ngram_size:
                     self._apply_no_repeat_ngram(
                         next_token_scores, 
                         output_ids[:, :step+1], 
                         cur_len, 
                         no_repeat_ngram_size
                     )

                # 5. Add to cumulative scores
                # 如果這個 beam 已經結束了，我們不能讓它繼續選字增加分數
                # 對於 finished beam，我們只允許它選 PAD (如果還沒填滿)，或者將所有分數設為 -inf
                # 這裡簡化處理：如果 finished，分數不變 (加 0)，但為了不選到其他字，把其他字設為 -inf
                if finished_beams.any():
                    # 暫存 finished 的分數
                    next_token_scores[finished_beams, :] = -1e9
                    # 讓它只能選 PAD (或 EOS)，分數不變
                    next_token_scores[finished_beams, self.tokenizer.pad_token_id] = 0
                
                # 累加分數: (B*K, 1) + (B*K, Vocab) -> (B*K, Vocab)
                next_scores = beam_scores.unsqueeze(1) + next_token_scores
                
                # 6. Reshape for TopK Selection
                # 把 (B*K, Vocab) 變成 (B, K * Vocab)，這樣才能在每個 Batch 內部挑最好的 K 個
                next_scores = next_scores.view(bsz, beam_size * vocab_size)
                
                # 7. TopK Selection
                # 選出每個 Batch 最好的 beam_size 個候選
                topk_scores, topk_indices = next_scores.topk(beam_size, dim=1, largest=True, sorted=True)
                
                # 8. Decode Indices
                # topk_indices 是 0 ~ (K*V)-1 的數字
                # 我們要把它還原成：是來自哪個 Beam (beam_idx)？是哪個 Token (token_idx)？
                beam_indices = topk_indices // vocab_size # 0 ~ K-1
                token_indices = topk_indices % vocab_size # 0 ~ V-1
                
                # 9. Update Beam State (Reordering)
                # 這是最複雜的一步：我們需要根據選出來的 beam_idx，重新排列 output_ids 和 scores
                
                # 建立全局索引： (Batch_Idx * K) + Selected_Beam_Idx
                # 這些是我們要從上一輪保留下來的 Beam 的絕對位置
                gather_indices = (batch_indices.view(bsz, beam_size) * beam_size + beam_indices).view(-1)
                
                # Reorder Output IDs
                # output_ids: (B*K, MaxLen)
                output_ids = output_ids[gather_indices]
                
                # Append New Tokens
                # 填入新的 token 到 step+1 的位置
                # 注意：這裡的 cur_len 需要先 reorder
                cur_len = cur_len[gather_indices]
                finished_beams = finished_beams[gather_indices]
                
                # 只有未結束的 beam 才填入新 token
                # 這裡利用 scatter 或者直接賦值
                flat_token_indices = token_indices.view(-1)
                
                # 如果 beam 已經 finished，不要填入新 token (保持原樣或 PAD)
                # 但為了方便，直接填入也沒差，因為 cur_len 不會增加
                # 這裡直接填入
                output_ids[torch.arange(batch_size, device=device), cur_len] = flat_token_indices
                
                # 更新分數
                beam_scores = topk_scores.view(-1)
                
                # 更新長度 & Finished 狀態
                # 如果選到了 EOS，標記為 finished
                newly_finished = (flat_token_indices == self.tokenizer.sep_token_id)
                
                # 只有原本沒 finished 且現在也沒 finished 的，長度才 +1
                cur_len[~finished_beams] += 1
                
                finished_beams = finished_beams | newly_finished
                
                if finished_beams.all():
                    break
            
            # --- [Step E: Finalize] ---
            # 選出每個 Batch 中分數最高的那一條 (通常是 Beam 0，因為我們有 sorted)
            # 這裡可以加入 Length Penalty 的最終計算
            
            output_text = []
            
            # Reshape back to (B, K, MaxLen)
            final_outputs = output_ids.view(bsz, beam_size, -1)
            final_scores = beam_scores.view(bsz, beam_size)
            final_lens = cur_len.view(bsz, beam_size)
            
            for i in range(bsz):
                # Apply Length Penalty: Score / (Length ^ alpha)
                # 注意：Score 是 log prob (負數)，除以長度會變大 (接近0)，符合邏輯
                # 但通常 scores 是負的，penalty 應該是讓長句子分數「不要那麼負」
                # 標準公式： score / (len ** alpha)
                
                scores = final_scores[i]
                lens = final_lens[i].float()
                penalized_scores = scores / (lens ** length_penalty)
                
                best_beam_idx = torch.argmax(penalized_scores).item()
                
                # Decode best beam
                seq = final_outputs[i, best_beam_idx].cpu().tolist()
                valid_len = final_lens[i, best_beam_idx].item()
                
                # 去除 Start Token 和 EOS
                valid_seq = seq[1:valid_len]
                if self.tokenizer.sep_token_id in valid_seq:
                    valid_seq = valid_seq[:valid_seq.index(self.tokenizer.sep_token_id)]
                
                output_text.append(self.tokenizer.decode(valid_seq, skip_special_tokens=True))
                
            return output_text

    def _apply_no_repeat_ngram(self, logits, output_ids, cur_len, ngram_size):
        # 簡易實作：對每個 beam 檢查目前的 sequence
        # 如果效率太差，這部分可以用 CUDA kernel 優化，但在 Python 裡只能用迴圈
        # 由於是 inference，batch * beam 不會太大 (e.g. 100 * 4 = 400)，迴圈還扛得住
        
        # output_ids: (B*K, Step+1)
        # logits: (B*K, Vocab)
        batch_size = output_ids.size(0)
        cpu_ids = output_ids.cpu().tolist()
        cpu_lens = cur_len.cpu().tolist()
        
        for i in range(batch_size):
            seq = cpu_ids[i][:cpu_lens[i]] # 目前生成的序列
            if len(seq) < ngram_size - 1:
                continue
            
            # 找出最後 (N-1) 個 token
            last_ngram_prefix = tuple(seq[-(ngram_size-1):])
            
            # 在過去的序列中尋找這個 prefix 出現過的位置
            # 並且禁止它接原本接過的字
            for j in range(len(seq) - ngram_size + 1):
                ngram = tuple(seq[j : j + ngram_size])
                if ngram[:-1] == last_ngram_prefix:
                    forbidden_token = ngram[-1]
                    logits[i, forbidden_token] = -1e9 # Block    
        
        

    def _cast_modules_to_dtype(self, dtype: Optional[torch.dtype]) -> None:
        if dtype is None:
            return
        self.encoder.to(dtype=dtype)
        self.decoder.to(dtype=dtype)
        self.output_projection.to(dtype=dtype)

    def _tie_decoder_embeddings(self) -> None:
        # 1. 把 Encoder (ModernBERT) 的 Embedding 複製給 Decoder
        # 這是救 PPL 的神招
        if hasattr(self.encoder, "embeddings"):
            enc_emb = self.encoder.embeddings.tok_embeddings.weight
        elif hasattr(self.encoder, "get_input_embeddings"):
            enc_emb = self.encoder.get_input_embeddings().weight
        else:
            # 針對 ModernBERT 可能的結構
            enc_emb = self.encoder.model.embeddings.tok_embeddings.weight
    
        # 複製權重
        with torch.no_grad():
            self.decoder.trg_word_emb.weight.copy_(enc_emb)
    
        # 2. 綁定 Output Projection (你原本做的)
        self.output_projection.weight = self.decoder.trg_word_emb.weight
