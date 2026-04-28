''' Define the sublayers in encoder/decoder layer '''
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torch
from flash_attn import flash_attn_varlen_qkvpacked_func, flash_attn_varlen_func
from transformer.utils import seqlen2cu_len
class MultiHeadSelfAttention_Flash(nn.Module):
    ''' Multi-Head self Attention module with Flash Attention '''

    def __init__(self, n_head, d_model, d_qkv, dropout=0.1, causal=False):
        super().__init__()
        self.n_head = n_head
        self.d_qkv = d_qkv
        
        # 1. 定義 Linear 層
        # Self-Attention 需要同時產生 Q, K, V，所以輸出維度是 3 * n_head * d_qkv
        self.w_qkv = nn.Linear(d_model, 3 * n_head * d_qkv)
        # 輸出層投影回 d_model
        self.w_o = nn.Linear(n_head * d_qkv, d_model)
        
        self.dropout_rate = dropout
        self.dropout_layer = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.causal = causal
    def forward(self, x, seq_lens):
        # x should be of shape (total_len, d_model)
        # seq_lens should be of shape (batch_size,) like (4, 3, 2, 23, 1, ...)
        drop_rate = self.dropout_rate if self.training else 0.0
        residual = x
        ################# YOUR CODE HERE #################
        # Hints: 
        # 1. use self.w_qkv to get qkv
        # 2. change seq_lens to cu_seqlens by using seqlen2cu_len function
        # 3. get max_len from seq_lens
        ##################################################
        
        # 1. 投影並轉換形狀
        # output shape: (total_len, 3 * n_head * d_qkv)
        qkv = self.w_qkv(x)
        
        # Flash Attention (varlen_qkvpacked) 需要的輸入形狀為: (total_tokens, 3, n_heads, head_dim)
        # 這裡利用 view 進行維度重整
        qkv_packed = qkv.view(x.shape[0], 3, self.n_head, self.d_qkv)

        # 2. 計算累積長度 (Cumulative Sequence Lengths)
        # 這是 Variable Length Flash Attention 的核心，用來標記每個 batch 在 flattened tensor 中的位置
        cu_seqlens = seqlen2cu_len(seq_lens)

        # 3. 獲取最大序列長度
        max_len = seq_lens.max().item()
        
        output = flash_attn_varlen_qkvpacked_func(qkv_packed, cu_seqlens, max_len, dropout_p=drop_rate, causal=self.causal)
        output = output.reshape(-1, self.n_head * self.d_qkv)
        ################# YOUR CODE HERE ###################
        # Hints:
        # 1. use self.w_o to project output back to d_model
        # 2. apply dropout, residual connection and layer norm
        ##################################################
        
        # 1. Project back
        output = self.w_o(output)
        
        # 2. Add & Norm (Post-Norm 架構通常是 Norm(x + Sublayer(x)))
        output = self.dropout_layer(output)
        output = self.layer_norm(output + residual)
        
        return output

class MultiHeadCrossAttention_Flash(nn.Module):
    def __init__(self, n_head, d_model, d_qkv, dropout=0.1, causal=False):
        super().__init__()
        self.n_head = n_head
        self.d_qkv = d_qkv
        
        # 1. 定義 Linear 層
        # Cross Attention 中，Query 來自 Decoder (x_q)，Key/Value 來自 Encoder (x_kv)
        self.w_q = nn.Linear(d_model, n_head * d_qkv)       # 只產生 Q
        self.w_kv = nn.Linear(d_model, 2 * n_head * d_qkv)  # 同時產生 K, V
        self.w_o = nn.Linear(n_head * d_qkv, d_model)       # 輸出層
        
        self.dropout_layer = nn.Dropout(dropout)
        self.dropout_rate = dropout
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.causal = causal
    def forward(self, x_q, x_kv, seq_lens_q, seq_lens_kv):
        # x_q should be of shape (total, d_model)
        # x_kv should be of shape (total, d_model)
        # seq_lens_q should be of shape (batch_size,) like (4, 3, 2, 23, 1, ...)
        # seq_lens_kv should be of shape (batch_size,) like (4, 3, 2, 23, 1, ...)
        drop_rate = self.dropout_rate if self.training else 0.0 # flash attention won't change dropout rate to 0 during eval automatically
        residual = x_q
        ################# YOUR CODE HERE #################
        # Hints: 
        # 1. use self.w_q, self.w_kv to get q, k, v
        # 2. change seq_lens to cu_seqlens by using seqlen2cu_len function
        # 3. get max_len_q and max_len_kv from seq_lens_q
        ##################################################
        
        # 1. 處理 Query
        q = self.w_q(x_q) # (total_q, n_head * d_qkv)
        # Flash Attention func 需要 shape: (total_tokens, n_heads, head_dim)
        q = q.view(x_q.shape[0], self.n_head, self.d_qkv)

        # 1. 處理 Key/Value
        kv = self.w_kv(x_kv) # (total_kv, 2 * n_head * d_qkv)
        # 先拆成 (total_kv, 2, n_head, d_qkv)
        kv = kv.view(x_kv.shape[0], 2, self.n_head, self.d_qkv)
        k = kv[:, 0] # (total_kv, n_head, d_qkv)
        v = kv[:, 1] # (total_kv, n_head, d_qkv)

        # 2. 計算累積長度
        cu_seqlens_q = seqlen2cu_len(seq_lens_q)
        cu_seqlens_kv = seqlen2cu_len(seq_lens_kv)

        # 3. 獲取最大序列長度
        max_len_q = seq_lens_q.max().item()
        max_len_kv = seq_lens_kv.max().item()
        
        # output shape: (total_tokens_q, n_head, d_kv)
        output = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_kv,
            max_seqlen_q=max_len_q,
            max_seqlen_k=max_len_kv,
            dropout_p=drop_rate,
            causal=self.causal, # flash attention will handle causal masking inside
        )
        ################# YOUR CODE HERE ###################
        # Hints:
        # 1. use self.w_o to project output back to d_model
        # 2. apply dropout, residual connection and layer norm
        ##################################################
        
        # 注意：這裡必須先 reshape 才能進 Linear 層
        output = output.reshape(-1, self.n_head * self.d_qkv)
        
        # 1. Project back
        output = self.w_o(output)
        
        # 2. Add & Norm
        output = self.dropout_layer(output)
        output = self.layer_norm(output + residual)
        
        return output
    
class PositionwiseFeedForward(nn.Module):
    ''' A two-feed-forward-layer module '''

    def __init__(self, d_in, d_hid, dropout=0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_in, d_hid) # position-wise
        self.w_2 = nn.Linear(d_hid, d_in) # position-wise
        self.layer_norm = nn.LayerNorm(d_in, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        residual = x

        x = self.w_2(F.relu(self.w_1(x)))
        x = self.dropout(x)
        x += residual

        x = self.layer_norm(x)

        return x
