BYTE PAIR ENCODING
----------------------------------------------------------------------------------------------------------------------------------------------------------------------
Minimal, clean code for the (byte-level) Byte Pair Encoding (BPE) algorithm commonly used in LLM tokenization. The BPE algorithm is "byte-level" because it runs on UTF-8 encoded strings.
Many modern Natural Language Processing (NLP) models rely on Byte-Pair Encoding (BPE), including GPT-1, GPT-2, RoBERTa, BART, and MarianMT . Today BPE is famous algorthim for tokenization of text ,it is also called subword tokenization.
This repo contains three main file's :
tokenizer.py : In this file's we focus on developing BPE from scratch. how subword tokenization proceeds and how encoding and decoding the text input .
model.py : implement the MINIGPT from using pytroch 
training_model.ipynb : Focus on implement the training model over BPE algorithm. 

quick start
----------------------------------------------------------------------------------------------------------------------------------------------------------------------
<img width="784" height="299" alt="{5E7D69E8-7352-4438-92E0-3E8E33AA23A3}" src="https://github.com/user-attachments/assets/cef56502-5df4-43e0-a3b6-b7270a3f02d6" />
Text preprocess including convert text into lowercase, remove the digits, removingn html tags, removing the puctuation tags, removing the links.

<img width="965" height="253" alt="{C443EE71-8A6A-4DD7-AABD-3FDB13C0D30B}" src="https://github.com/user-attachments/assets/16dd96b8-881e-40f6-bdc6-c30bff736159" />
word level vocabulary construction using training datasets and in vocabulary map their every unique word with frequency count

<img width="969" height="784" alt="{8F500D38-3B01-437B-9E84-891786CD1235}" src="https://github.com/user-attachments/assets/39d89bcc-fd19-4b0d-84f1-93118658b6bd" />
