
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class LoRALinear(nn.Module):
    def __init__(self, model, rank, alpha, dropout):
        super(LoRALinear, self).__init__()

        self.rank = rank
        self.lora_alpha = alpha

        if not isinstance(model, nn.Linear):
            raise NotImplementedError("For Linear layer!")

        out_dim, in_dim = model.weight.size()
        self.lora_A = nn.Parameter(model.weight.new_zeros((rank, in_dim)))
        self.lora_B = nn.Parameter(model.weight.new_zeros((out_dim, rank)))
        self.scaling = alpha / rank
        
        if dropout > 0:
            self.lora_dropout = nn.Dropout(p=dropout)
        else:
            self.lora_dropout = lambda x: x

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

class LoRAConv(nn.Module):
    def __init__(self, model, rank, alpha, dropout):
        super(LoRAConv, self).__init__()

        self.rank = rank
        self.lora_alpha = alpha

        if not isinstance(model, nn.Conv1d):
            raise NotImplementedError("For Conv1d layer!")

        in_dim = model.in_channels
        out_dim = model.out_channels
        kernel_size = model.kernel_size[0]
        groups = model.groups
        self.lora_A = nn.Parameter(model.weight.new_zeros((rank, in_dim * kernel_size)))
        self.lora_B = nn.Parameter(model.weight.new_zeros((int(out_dim/groups), rank)))
        self.scaling = alpha / rank
        
        if dropout > 0:
            self.lora_dropout = nn.Dropout(p=dropout)
        else:
            self.lora_dropout = lambda x: x

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

class GCLora(nn.Module):
    def __init__(self, in_dim, rank=32, kernel_size=31, alpha=32.0, dropout=0.1):
        super().__init__()
        self.scaling = alpha / rank
        
        # 1. Down Projection (A)
        self.lora_A = nn.Linear(in_dim, rank, bias=False)
        
        # 2. Conformer "Lite" Block (Operating on Rank)
        # Pointwise 1 -> GLU
        self.pointwise_conv1 = nn.Conv1d(rank, 2 * rank, kernel_size=1, bias=False)
        self.glu = nn.GLU(dim=1) 

        # Depthwise Conv
        self.depthwise_conv = nn.Conv1d(
            rank, rank, kernel_size, 
            stride=1, padding=kernel_size // 2, 
            groups=rank, bias=False
        )
        
        # Stabilization (The "Safe" replacement for BatchNorm)
        # GroupNorm(1, rank) acts like LayerNorm per channel
        self.norm = nn.GroupNorm(num_groups=1, num_channels=rank)
        self.act = nn.SiLU()

        # Pointwise 2
        self.pointwise_conv2 = nn.Conv1d(rank, rank, kernel_size=1, bias=False)
        self.dropout = nn.Dropout(dropout)
        
        # 3. Up Projection (B)
        self.lora_B = nn.Linear(rank, in_dim, bias=False)
        
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        # Init convs reasonably
        nn.init.xavier_uniform_(self.pointwise_conv1.weight)
        nn.init.kaiming_normal_(self.depthwise_conv.weight)
        nn.init.xavier_uniform_(self.pointwise_conv2.weight)

    def forward(self, x):
        # x: (B, S, D)
        
        # Down-project
        x_low = self.lora_A(x) # (B, S, R)

        # Transpose for Conv: (B, R, S)
        h = x_low.transpose(1, 2)
        
        # --- The Conformer "Sandwich" ---
        residual = h
        
        # 1. Expand & Gate (GLU)
        h = self.pointwise_conv1(h)
        h = self.glu(h)
        
        # 2. Spatial Context (Depthwise)
        h = self.depthwise_conv(h)
        h = self.norm(h)
        h = self.act(h)
        
        # 3. Compress (Pointwise)
        h = self.pointwise_conv2(h)
        h = self.dropout(h)
        
        # Residual connection specific to the Conv block
        h = residual + h
        # -------------------------------

        # Transpose back: (B, S, R)
        h = h.transpose(1, 2)
        
        # Up-project & Scale
        return self.lora_B(h) * self.scaling

def mark_only_lora_as_trainable(model: nn.Module, bias: str = 'none') -> None:
    for p in model.parameters():
        p.requires_grad = False

    # 2. Unfreeze specific known adapter classes
    # This matches the logic of "bias='lora_only'" but applies it to weights too
    target_classes = (LoRALinear, LoRAConv, GCLora)
    
    for m in model.modules():
        if isinstance(m, target_classes):
            for p in m.parameters():
                p.requires_grad = True
    
    # 3. Handle 'bias' argument for the REST of the model
    if bias == 'all':
        for n, p in model.named_parameters():
            if 'bias' in n:
                p.requires_grad = True
    elif bias == 'lora_only':
        # Already handled in step 2 (all params of lora modules are set to true)
        pass