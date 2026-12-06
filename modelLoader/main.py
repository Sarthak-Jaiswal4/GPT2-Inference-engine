from transformers import GPT2LMHeadModel, GPT2Tokenizer
from typing import Any

model = GPT2LMHeadModel.from_pretrained('gpt2')

for name, param in model.named_parameters():
    print(name, tuple[Any,...](param.shape))
    value = param.detach().numpy().flatten()
    with open(f'../weights/{name}.txt', 'w') as f:
        f.write(' '.join(str(v) for v in value))

tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
tokenizer.save_pretrained('../weights/tokenizer')