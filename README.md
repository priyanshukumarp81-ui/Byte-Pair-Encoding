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

<img width="963" height="194" alt="{46FD6E02-2224-47D0-B479-CD6013515390}" src="https://github.com/user-attachments/assets/fc8ce091-bb2d-4638-bfc3-7d507f0e3a53" />

word level vocabulary construction using training datasets and in vocabulary map their every unique word with frequency count

<img width="969" height="784" alt="{8F500D38-3B01-437B-9E84-891786CD1235}" src="https://github.com/user-attachments/assets/39d89bcc-fd19-4b0d-84f1-93118658b6bd" />

This stage implements the core Byte Pair Encoding (BPE) merge process. The algorithm iteratively identifies the most frequent adjacent pair of symbols and merges it into a new token. This process gradually builds a subword vocabulary while reducing the total number of symbols required to represent the corpus.
STEPS
1. Initialize Merge Iterations
      * Set the number of merge operations (merges_step = 1000).
2. Count Adjacent Symbol Pairs
      * For every word in the vocabulary, split it into individual symbols.
      * Count the frequency of every adjacent symbol pair.
      * Each pair's count is weighted by the frequency of the word in which it appears.  
3. Select the Most Frequent Pair
      * Identify the adjacent pair with the highest frequency.
      * Store the merge operation in the merges_word dictionary.
4. Merge the Pair
      * Create a regular expression to match only the selected adjacent pair.
      * Replace every occurrence of the pair with a new merged symbol throughout the vocabulary.
5. Update the Vocabulary
      * Construct a new vocabulary containing the merged symbols.
      * Repeat the process for the specified number of merge iterations.
6. Evaluate Compression
       * Count the total number of symbols before merging.
       * Count the total number of symbols after merging.
       * Compare the two values to measure the reduction in token count achieved by BPE which is 66.32%.

<img width="921" height="860" alt="{EE51F05E-58E6-4E2D-AD55-969C2B987E8D}" src="https://github.com/user-attachments/assets/0de854ec-11ef-440a-ba8f-0f323ec595bb" />

BPETokenizer Class

The BPETokenizer class performs both encoding and decoding using the merge rules learned during Byte Pair Encoding (BPE) training. It converts raw text into token IDs that can be used by machine learning models and reconstructs the original text from those token IDs.

Initialization

The tokenizer is initialized with three components:

* Vocabulary (vocab) – Maps each token to a unique integer ID.
* Reverse Vocabulary (vocab_opposite) – Maps token IDs back to their corresponding tokens.
* Merge Rules (merges) – Stores the sequence of learned BPE merge operations.
* 
Encoding Process

The encode_text() function converts text into token IDs through the following steps:

1. Accepts either a string or a list of words as input.
2. Splits each word into individual character symbols.
3. Repeatedly applies the learned BPE merge rules.
4. Continues merging until no valid merge rule remains.
5. Converts the final subword tokens into integer IDs using the vocabulary.
6. If a token is not present in the vocabulary, it is replaced with the <UNK> (unknown) token.
7. Returns the encoded representation as a list of token IDs.
8. 
Decoding Process

The decode_text() function reconstructs text from token IDs.

1. Reads the encoded token IDs.
2. Converts each token ID back to its corresponding subword using the reverse vocabulary.
3. Concatenates the subwords to reconstruct each word.
4. Joins all reconstructed words into the original sentence.
5. Returns the decoded text.
   
