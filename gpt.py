import torch
import torch.nn as nn
import torch.nn.functional as f

#vocab_size = 10000
#max_seq_len = 64
# GPT Language Model
# Combines token embeddings, positional embeddings,
# transformer blocks, and output projection.
class GPT(nn.Module) :
    def __init__(
            self,
            vocab_size,
            emb_dim,
            max_seq_len,
            num_heads,
            num_layers):
        super().__init__()

        # Convert token IDs into dense vectors
        self.token_embedding = nn.Embedding(
            vocab_size, 
            emb_dim
        )
        # Learn positional information for each token
        self.position_embedding = nn.Embedding(
            max_seq_len,
            emb_dim
        )
        # Stack multiple transformer blocks
        layers = []
        for _ in range(num_layers):
            layers.append(TransformerBlock(emb_dim, num_heads))
        self.blocks = nn.Sequential(*layers)

        self.ln_f = nn.LayerNorm(
            emb_dim
        )

        self.head = nn.Linear(
            emb_dim,
            vocab_size
        )
    def forward(self,idx) :
        B,T = idx.shape
        
        tok_emb = self.token_embedding(idx)         # Get token embeddings

        positions = torch.arange(                   # Create position indices
            T,
            device=idx.device
        )

        pos_emb = self.position_embedding(
            positions
        )

        x = tok_emb + pos_emb                       # Add positional information

        x = self.blocks(x)                          # Pass through transformer layers

        x = self.ln_f(x)                            # Final normalization

        logits = self.head(x)
        return logits


# Single-head masked self-attention
class SelfAttention(nn.Module) :
    def __init__(self,emb_dim) :
        super().__init__()

        self.query = nn.Linear(emb_dim,emb_dim)
        self.key = nn.Linear(emb_dim,emb_dim)
        self.value = nn.Linear(emb_dim,emb_dim)

    def forward(self,x) :
        B,T,C = x.shape

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        scores = Q @ K.transpose(-2,-1)
        scores = scores/(C ** 0.5)
        mask = torch.tril(
            torch.ones(T,T, device=x.device)
        )

        scores = scores.masked_fill(
            mask == 0,
            float('-inf')
        )

        weights = f.softmax(
            scores,
            dim=-1
        )
        output = weights @ V
        return output
        
# Multi-head masked self-attention
class MultiHeadAttention(nn.Module) :
    def __init__(self,emb_dim,num_heads) :
        super().__init__()

        self.num_heads = num_heads
        self.head_dim = emb_dim // num_heads

        self.query = nn.Linear(emb_dim,emb_dim)
        self.key = nn.Linear(emb_dim,emb_dim)
        self.value = nn.Linear(emb_dim,emb_dim)

        self.proj = nn.Linear(emb_dim,emb_dim)
        
    def forward(self,x) :
        B,T,C = x.shape

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        Q = Q.view(
            B,T,
            self.num_heads,
            self.head_dim
        ).transpose(1,2)
        K = K.view(
            B,T,
            self.num_heads,
            self.head_dim
        ).transpose(1,2)
        V = V.view(
            B,T,
            self.num_heads,
            self.head_dim
        ).transpose(1,2)
        scores = (
            Q @ K.transpose(-2,-1)
        )

        scores = scores / (
            self.head_dim ** 0.5
        )

        mask = torch.tril(
            torch.ones(
                T,T,
                device=x.device
            )
        )
        scores = scores.masked_fill(
            mask == 0,
            float('-inf')
        )

        weights = f.softmax(
            scores,
            dim=-1
        )

        out = weights @ V
        out = out.transpose(
            1,2
        ).contiguous().view(
            B,T,C
        )
        out = self.proj(out)
        return out
        
# Transformer block consisting of
# Multi-head attention + Feed Forward Network
class TransformerBlock(nn.Module) :
    def __init__(self,emb_dim,num_heads) :
        super().__init__()

        self.attn = MultiHeadAttention(emb_dim,num_heads)

        self.norm1 = nn.LayerNorm(emb_dim)
        self.norm2 = nn.LayerNorm(emb_dim)

        self.fnn = nn.Sequential(
            nn.Linear(emb_dim,4 * emb_dim),
            nn.GELU(),
            nn.Linear(4 * emb_dim,emb_dim)
        )
    def forward(self,x) :
        attn_out = self.attn(x)
        x = x+attn_out
        x = self.norm1(x)
        ffn_out = self.fnn(x)
        x = x+ffn_out
        x = self.norm2(x)
        return x
        

with open("input.txt", "r", encoding="utf-8") as file:
    text = file.read()

# Character-level vocabulary
chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = {ch:i for i,ch in enumerate(chars)}
itos = {i:ch for i,ch in enumerate(chars)}

def encode(s): return [stoi[c] for c in s]
def decode(l): return ''.join([itos[i] for i in l])

# Numerical data
data = torch.tensor(encode(text), dtype=torch.long)

# Train/val split
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

# Parameters
block_size = 128
batch_size = 32

def get_batch(split):
    source = train_data if split == "train" else val_data
    ix = torch.randint(len(source) - block_size, (batch_size,))
    x = torch.stack([source[i:i+block_size] for i in ix])
    y = torch.stack([source[i+1:i+block_size+1] for i in ix])
    return x, y

# Model
model = GPT(
    vocab_size=vocab_size,
    emb_dim=128,
    max_seq_len=block_size,
    num_heads=4,
    num_layers=2
)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

# Training loop
def train() :
    for step in range(4000):
        xb, yb = get_batch("train")
        logits = model(xb)
        loss = f.cross_entropy(
            logits.reshape(-1, vocab_size),
            yb.reshape(-1)
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 400 == 0:
            print(step, loss.item())



def generate(
    model,
    prompt,
    max_new_tokens=300,
    temperature=1.0
):
    model.eval()

    for c in prompt:
        if c not in stoi:
            print(f"Unknown character: {c}")
            return

    ids = [stoi[c] for c in prompt]

    context = torch.tensor(
        [ids],
        dtype=torch.long
    )

    with torch.no_grad():

        for _ in range(max_new_tokens):

            idx = context[:, -block_size:]

            logits = model(idx)

            logits = logits[:, -1, :]

            logits = logits / temperature

            probs = torch.softmax(
                logits,
                dim=-1
            )

            next_token = torch.multinomial(
                probs,
                num_samples=1
            )

            context = torch.cat(
                [context, next_token],
                dim=1
            )

    return decode(context[0].tolist())

if __name__ == "__main__":
    train()
    torch.save({
        "model_state_dict": model.state_dict(),
        "stoi": stoi,
        "itos": itos,
        "block_size": block_size
    }, "gpt_model.pth")
    while True:

        prompt = input("You: ")

        if prompt.lower() == "exit":
            break

        print(
            generate(
                model,
                prompt,
                300,
                temperature=0.7
            )
        )