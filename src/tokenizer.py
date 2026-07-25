# %%
import pandas as pd
import string
import torch
import re

print("start exectuion")
# %%
file_path = "C://Users//USER//Downloads//archive (8)//wiki.train.tokens"
with open(file_path, 'r', encoding='utf-8') as f:
    text_line_train = f.readlines()   
file_path = "C://Users//USER//Downloads//archive (8)//wiki.valid.tokens"
with open(file_path, 'r', encoding='utf-8') as f:
    text_line_valid = f.readlines()   
file_path = "C://Users//USER//Downloads//archive (8)//wiki.test.tokens"
with open(file_path, 'r', encoding='utf-8') as f:
    text_line_test = f.readlines()   

text_series_train = pd.Series(text_line_train)
text_series_valid = pd.Series(text_line_valid)
text_series_test = pd.Series(text_line_test)
# %% 
text_series_train = (text_series_train.dropna().str.strip()) 
text_series_valid = (text_series_valid.dropna().str.strip())
text_series_test = (text_series_test.dropna().str.strip())

text_series_train = text_series_train[text_series_train != ""]
text_series_train = text_series_train.reset_index(drop=True)
text_series_valid = text_series_valid[text_series_valid != ""]
text_series_valid = text_series_valid.reset_index(drop=True)
text_series_test = text_series_test[text_series_test != ""]
text_series_test = text_series_test.reset_index(drop=True)
# %%
def clean_text(series):
    return (series.astype(str).str.lower()
            .str.replace(r"https\S+", "", regex=True)
            .str.replace(r"<.*?>", "", regex=True)
            .str.replace(r"[^a-zA-Z0-9\s]", "", regex=True)
            .str.replace(r"\s+", " ", regex=True)
            .str.strip())

text_train = clean_text(text_series_train)
text_valid = clean_text(text_series_valid)
text_test = clean_text(text_series_test)


# %%
corpus_train = " ".join(text_train)

word_train = corpus_train.split()

training_word_count = pd.Series(word_train).value_counts()


# %%
bpe_vocab = {
    " ".join(list(word)) +" </w>": count 
    for word, count in training_word_count.items()
}
original_bpe_vocab = bpe_vocab
# %%
merges_step = 1000
merges_word ={}
for i in range(merges_step):
    pairs = {}
    for word, freq in bpe_vocab.items():
        symbols = word.split()
        for j in range(len(symbols)-1):
            pair = (symbols[j],symbols[j+1])
            if pair in pairs: 
                pairs[pair] += freq
            else: 
                pairs[pair] = freq
    best_pair = max(pairs, key=pairs.get)
    best_pair_str= "".join(best_pair)
    merges_word[best_pair] = best_pair_str
    escaped_pair = (re.escape(best_pair[0]), re.escape(best_pair[1]))
    pattern = re.compile(r'(?<!\S)' + escaped_pair[0] + r'\s+' + escaped_pair[1] + r'(?!\S)')
    new_bpe_vocab = {}
    for word,freq in bpe_vocab.items():
        new_word = pattern.sub(best_pair_str, word)
        new_bpe_vocab[new_word] = freq
   
    bpe_vocab=new_bpe_vocab       
        
merges_bpe_vocab = bpe_vocab
def count_symbols(vocab):
    total = 0
    for word, freq in vocab.items():
        total += len(word.split()) * freq
    return total
original_symbols = count_symbols(original_bpe_vocab)
merged_symbols = count_symbols(merges_bpe_vocab)
    
# %%
vocab_size = 40000
i=1
vocab = {"<UNK>":0}
for word,freq in bpe_vocab.items():
    split_word = word.split()
    for token in split_word:
        if token not in vocab:
            vocab[token] = i
            i+=1           
        
vocab_opposite ={}
vocab_opposite = {num_token:token for token,num_token in vocab.items()}
             
# %%
class BPETokenizer:
    def __init__(self,vocab, vocab_opposite, merges):
        super().__init__()
        self.vocab = vocab
        self.vocab_opposite = vocab_opposite
        self.merges = merges
    
    def encode_text(self, sentence):
        token_encode=[]
        tokenization_text=[]
        if isinstance(sentence, str):
            sentence = sentence.split()
        for word in sentence:
            symbols = list(word)
            while True:
                pair_found = False

                for i in range(len(symbols)-1):
                    pair = (symbols[i], symbols[i+1])
                    if pair in self.merges:
                        merged = self.merges[pair]
                        symbols = (symbols[:i]+ [merged]+ symbols[i+2:])
                        
                        pair_found = True
                        break
                if not pair_found:
                    break
            tokenization_text.append(symbols)    
            tokens = [self.vocab.get(symbol, self.vocab["<UNK>"]) for symbol in symbols]
            token_encode.append(tokens)
        return token_encode
    def decode_text(self, encoded_sentence):
        sentence = []
        for word_tokens in encoded_sentence:
            word = ""
            for token in word_tokens:
                word += self.vocab_opposite[token]
            sentence.append(word)

        return " ".join(sentence)
    

# %%
bpe_tokenizer = BPETokenizer(vocab, vocab_opposite, merges_word)

# %%
encode_token_train = bpe_tokenizer.encode_text(text_train)
encode_token_valid = bpe_tokenizer.encode_text(text_valid)   
encode_token_test = bpe_tokenizer.encode_text(text_test)




