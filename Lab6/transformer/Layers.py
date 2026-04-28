''' Define the Layers '''
import torch.nn as nn
from transformer.SubLayers import PositionwiseFeedForward, MultiHeadCrossAttention_Flash, MultiHeadSelfAttention_Flash
class DecoderLayer_Flash(nn.Module):
    ''' Compose with three layers using Flash Attention '''
    def __init__(self, d_model, d_inner, n_head, d_qkv, dropout=0.1):
        super(DecoderLayer_Flash, self).__init__()
        # 1. Self-Attention (Masked)
        # 這裡一定要開啟 causal=True，因為這是 Decoder，不能看到未來的資訊
        self.slf_attn = MultiHeadSelfAttention_Flash(
            n_head, d_model, d_qkv, dropout=dropout, causal=True
        )
        
        # 2. Cross-Attention (Encoder-Decoder Attention)
        # 這裡是讓 Decoder 去看 Encoder 的輸出，不需要 causal mask
        self.enc_attn = MultiHeadCrossAttention_Flash(
            n_head, d_model, d_qkv, dropout=dropout, causal=False
        )
        
        # 3. Position-wise Feed-Forward Network
        self.pos_ffn = PositionwiseFeedForward(d_model, d_inner, dropout=dropout)

    def forward(self, dec_input, dec_seq_lens, enc_output, enc_seq_lens):
        #################YOUR CODE HERE#################
        # 1. Self-Attention
        # 2. Encoder-Decoder Attention
        # 3. Position-wise Feed-Forward Network
        ################################################
        
        # 1. Self-Attention
        # 輸入是 Decoder 當前的 hidden states
        dec_output = self.slf_attn(dec_input, dec_seq_lens)
        
        # 2. Encoder-Decoder Attention
        # Query (x_q) 來自 Decoder 上一步的輸出 (dec_output)
        # Key/Value (x_kv) 來自 Encoder 的輸出 (enc_output)
        # 兩者的長度可能不同，需要分別傳入 dec_seq_lens 和 enc_seq_lens
        dec_output = self.enc_attn(
            x_q=dec_output, 
            x_kv=enc_output, 
            seq_lens_q=dec_seq_lens, 
            seq_lens_kv=enc_seq_lens
        )
        
        # 3. Position-wise Feed-Forward Network
        dec_output = self.pos_ffn(dec_output)
        
        return dec_output