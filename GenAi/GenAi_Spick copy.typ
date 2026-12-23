#import "../template_zusammenf.typ": *
#import "@preview/wrap-it:0.1.1": wrap-content

#show: project.with(
  authors: ("Jonas Gerber"),
  fach: "GenAI",
  fach-long: "Generative AI",
  semester: "HS25",
  language: "en",
  column-count: 4,
  font-size: 4pt,
  landscape: true,
)

= Latent Space
_Latent space_: learned hidden vector space where inputs are encoded; sampling/moving yields meaningful variations.
- Nearby points ≈ semantically similar.
- Vector arithmetic can encode relations #hinweis("king - man + woman ≈ queen").

= Deep Neural Networks (DNN) - Recap

_N-Grams_: Fixed-size context windows → sparse reps, limited generalization; cannot capture long-range deps beyond window size $n$.

_Hyperparameters_:
Learning rate, number of epochs, batch size, architecture choices #hinweis[(layers, neurons per layer, activations)], regularization #hinweis[(L1, L2, dropout)].

== Training a Neural Network
*Stochastic Gradient Descent (SGD):*
Update weights using single data point
$ w_(t+1) <- w_t - alpha partial/(partial w) log(p(x_t)) $

*Batch Gradient Descent:*
Update weights using all N data points
$ w_(t+1) <- w_t - alpha (1/N) sum^N_(i=1) partial/(partial w) log(p(x_i)) $
More stable but computationally expensive

*Mini-batch Gradient Descent:*
Updates using m data points
$ w_(t+1) <- w_t - alpha (1/m) sum^m_(i=1) partial/(partial w) log(p(x_i)) $
Balances stability and computational efficiency

== Activation Functions
#table(
  columns: (1.2fr, 1fr, 1.5fr, 1.5fr),
  table.header([*Function*], [*Formula*], [*Pros*], [*Cons*]),
  [ReLU], [$f(x) = max(0, x)$], [Fast, avoids vanishing gradients, default for hidden layers], ["Dying ReLU" where neurons become inactive],
  [Sigmoid], [$f(x) = 1/(1 + e^(-x))$], [Outputs in $(0, 1)$, for binary classification], [Vanishing gradient, not zero-centered],
  [Tanh], [$f(x) = (e^x - e^(-x))/(e^x + e^(-x))$], [Outputs in $(-1, 1)$, zero-centered], [Vanishing gradient for large inputs],
  [Leaky ReLU], [$f(x) = max(alpha x, x)$\ #hinweis[($alpha approx 0.01$)]], [Prevents dead neurons, allows small gradient], [Introduces hyperparameter $alpha$],
  [Softmax], [$f(x_i) = e^(x_i) / sum_j e^(x_j)$], [Outputs probability distribution], [Only suitable for output layer],
)

== Loss Functions
#table(
  columns: (1.2fr, 1.8fr, 1fr),
  table.header([*Loss Function*], [*Formula*], [*Use Case*]),
  [Mean Squared Error\ (MSE)], [$L = 1/n sum_(i=1)^n (y_i - hat(y)_i)^2$], [Regression],
  [Binary Cross-Entropy], [$L = -1/n sum_(i=1)^n [y_i log(hat(y)_i) + (1-y_i)log(1-hat(y)_i)]$], [Binary\ classification],
  [Cross Entropy], [Measures difference between true and predicted probability distributions], [Multi-class],
  [Categorical Cross-Entropy], [$L = -sum_(i=1)^n sum_(c=1)^C y_(i,c) log(hat(y)_(i,c))$], [One-hot encoded\ multi-class],
)

*Rule of thumb:* ReLU for hidden layers, MSE for regression, BCE for binary classification, Cross Entropy for multi-class classification.

== Likelihood
*Likelihood:* $L(theta) = p(x | theta)$ - Probability of observed data given model parameters.

*Log-Likelihood:* $log L(theta) = log p(x | theta) = sum_i log p(x_i | theta)$
Simplifies optimization by converting products into sums. Higher → better

*Negative Log-Likelihood (NLL):* $"NLL" = -sum_i log p(x_i | theta)$
Loss minimized during training; equivalent to maximizing log-likelihood. Lower → better

== Convolutional Neural Networks (CNN)

=== Parameters in a Convolutional Layer
The number of trainable parameters depends on:
- kernel size $(k_h times k_w)$
- number of input channels $C_"in"$
- number of filters (output channels) $C_"out"$
- one bias per filter

Total parameters: $(k_h times k_w times C_"in") times C_"out" + C_"out"$

*Example:* Input: $28 times 28$ grayscale $(C_"in" = 1)$, Filters: 10, Kernel: $3 times 3$\
Parameters: $(3 times 3 times 1) times 10 + 10 = 100$

*Key concepts:*
- *Convolution:* slide kernel/filter over input to detect local patterns
- *Padding:* add borders to maintain spatial dimensions
  #hinweis[(SAME padding: output size = input size; VALID: no padding)]
- *Stride:* step size of kernel movement
  $ "output size" = ((n + 2p - f)/s) + 1 $
  where $n$ = input size, $p$ = padding, $f$ = filter size, $s$ = stride
- *Pooling:* downsample feature maps
  #hinweis[(Max pooling: maximum value; Average pooling: mean)]

== Evaluation Metrics
#table(
  columns: (1fr, 1.5fr, 1.5fr),
  table.header([*Metric*], [*Formula*], [*When to Use*]),
  [Accuracy], [$("TP" + "TN")/"n"$], [Balanced datasets],
  [Precision], [$"TP"/("TP" + "FP")$], [When false positives matter],
  [Recall], [$"TP"/("TP" + "FN")$], [When false negatives matter],
  [F1 Score], [$(2 dot "Precision" dot "Recall")/("Precision" + "Recall")$], [Both precision and recall important],
)

*Rule of thumb:* Use Accuracy for balanced data, Precision when false positives matter, Recall when false negatives matter, and F1 when both are important.

== Regularization Techniques
*L1 Regularization (Lasso):*
$ L = L_"original" + lambda sum_i |w_i| $
Promotes sparsity #hinweis[(many weights become exactly zero)]

*L2 Regularization (Ridge):*
$ L = L_"original" + lambda sum_i w_i^2 $
Encourages small weights, prevents overfitting

*Dropout:*
Randomly deactivate neurons during training with probability $p$ #hinweis[(typically $p = 0.5$)].
Forces network to learn robust features.

*Early Stopping:*
Monitor validation loss and stop when it stops improving.

= Transformers

A _transformer_ uses attention mechanisms to process sequences in parallel, unlike RNNs which process sequentially.

== Why Not Increase N (in N-grams)?
- Scaling N explodes context space: counts blow up; neural inputs and params grow and overfit
- Data needed grows fast: more context → more examples needed
- Fixed window inflexible: long sparse dependencies are common; fixed windows waste capacity
- *Attention solves it:* dynamically focuses on relevant tokens, better efficiency and flexibility

== Flavors of Transformers
- _Encoder-Only_ (e.g., BERT): Good for understanding tasks like classification, QA (Embedding Models)
- _Decoder-Only_ (e.g., GPT): Good for generation tasks (Causal LM / autoregressive)
- _Encoder-Decoder_ (e.g., T5): Good for seq2seq tasks like translation

== Inputs: Tokens, Embeddings, Positional Encoding

_Tokenization_: Text split into tokens #hinweis[(subwords)], mapped to integer IDs\
_Embedding_: Matrix $E$ maps token IDs to vectors in $d_"model"$ dimensions\
_Positional Encoding_: Explicit position information added to embeddings

Transformers are order-invariant, so positional information is added:
$ x_i = "TokenEmbedding"_i + "PositionalEmbedding"_i $

Positions encoded using sine and cosine functions:
$ "PE"("pos", 2k) = sin("pos" / 10000^((2k) / d_"model")), "PE"("pos", 2k + 1) = cos("pos" / 10000^((2k) / d_"model")) $

Low frequencies encode coarse position, high frequencies encode fine-grained position. These embeddings are fixed (not learned).

Final input vectors: $X = "Embedding"("tokens") + "PE"$ with $X in RR^("seq_len" times d_"model")$

== Self-Attention

The position-aware embedding $x_i$ is projected into (Query, Key, Value):

_Q_ (*queries*): $Q = X W_Q$ "What am I looking for?"\
_K_ (*keys*): $K = X W_K$ "What do I offer?"\
_V_ (*values*): $V = X W_V$ "The content to transfer"

$W_Q, W_K, W_V$ are learned and different. Positional information is contained in Q, K, and V.

$ "Attention"(Q, K, V) = "softmax"((Q K^T) / sqrt(d_k)) dot V $

Here $Q K^T in RR^(n times n)$ are similarity scores; dividing by $sqrt(d_k)$ stabilizes training; each row of softmax sums to 1.

*Masking:* Prevents attention to certain positions (e.g., padding tokens or future tokens in autoregressive decoding).

== Multi-Head Attention

Multiple attention heads run in parallel, each with own $W_Q^((h)), W_K^((h)), W_V^((h))$ projections, allowing model to capture different relationships simultaneously.

$ Y_h = "Attention"(Q_h, K_h, V_h), quad "MHA"(X) = "Concat"(Y_1, dots, Y_H) W_O $

== Feed-Forward Layer (FFN)

Position-wise neural network applied independently to each token, adding non-linearity and expressive power after attention:

$ "FFN"(x) = W_2 ("ReLU"(W_1 x + b_1)) + b_2 $

Parameters per layer:
$ "FFN params" = 2 times d_"model" times d_"ff" + d_"ff" + d_"model" $
where $d_"ff"$ is typically $approx 4 d_"model"$

== Layer Normalization

Normalizes activations across features for each token, stabilizing training and improving convergence:

$ mu = 1/d sum^d_(j=1) x_j, quad sigma^2 = 1/d sum^d_(j=1)(x_j - mu)^2 $
$ "LN"(x) = gamma ⊙ (x - mu)/(sqrt(sigma^2 + epsilon)) + beta $

Where $gamma$ and $beta$ are learnable parameters.

*Batch Normalization:* Normalizes activations across the batch dimension, less suitable for Transformers due to variable sequence lengths.

*Dropout:* Randomly disables neurons during training to reduce overfitting.

== Cross-Attention

In encoder-decoder models:
Encoder output $H in RR^(n_"src" times d)$, decoder states $D in RR^(n_"tgt" times d)$.

$ "CrossAttention"(D, H) = "Attention"(D W_Q, H W_K, H W_V) $

Decoder can attend to most relevant source tokens while generating each target token.

== Causal Masking

Prevents seeing future tokens. Apply triangular mask so position $i$ can only attend to positions $<= i$. Scores for $j > i$ set to $-infinity$ before softmax, making attention weight $0$.

== Example: Transformer Parameter Count

Vocabulary: $|V| = 100$, model dim: $d_"model" = 32$, heads: $h = 4$ → $d_"head" = 8$, FFN dim: $d_"ff" = 64$, Layers: $L = 2$, Seq length: $n=10$

*Token Embeddings:* $V times d_"model" = 100 times 32 = 3200$\
*Positional Embeddings:* $n times d_"model" = 10 times 32 = 320$\
*Attention params:* $W_Q, W_K, W_V => 3(32 times 32) = 3072$; $W_O: 32 times 32 = 1024$\
*Total attention per layer:* $3072 + 1024 = 4096$\
*FFN per layer:* $2(32 times 64) + 64 + 32 = 4192$\
*LayerNorm per layer:* $2 times 2 times 32 = 128$\
*Total per layer:* $4096 + 4192 + 128 = 8416$\
*Overall:* $2 times 8416 + 3200 + 320 = 20352$

= LLMs (Large Language Models)

== Tokenizer
*Purpose:* Convert raw text into discrete token IDs for Transformer models.

*Pipeline:* Text → Tokens → Token IDs → Embeddings

*Tokenization Levels:*
- Character-level: small vocabulary, long sequences
- Word-level: large vocabulary, unknown-word problem
- Subword-level (BPE, WordPiece, Unigram): splits words into frequent subwords, avoids OOV issues

*Special Tokens:* `<BOS>`/`<EOS>` mark boundaries, `<PAD>` enables batching, `<UNK>` for unknown tokens.

*Why it matters:* Determines sequence length, vocabulary size, memory usage, and model behavior.

== Decoder Architecture
*Decoder:* Uses masked self-attention so each token can only attend to previous tokens, enforcing causality during generation.

*Autoregressive Generation:* Text generated one token at a time, each predicted token fed back as input.

*Next-Word Prediction:* Model predicts probability distribution over vocabulary for next token, trained using cross-entropy (negative log-likelihood).

*LM Head:* Final linear layer mapping decoder hidden states to vocabulary logits, converted to probabilities via softmax.

== KV Cache
Stores past Keys and Values to avoid recomputing attention during autoregressive decoding.

Cache per layer:
$ K_(1:t) = [K_1; dots; K_t], quad V_(1:t) = [V_1; dots; V_t] $

At step $t+1$, compute only $K_(t+1), V_(t+1)$ and reuse cache:
$ y_t = "softmax"((Q_t K_(1:t)^T) / sqrt(d_k)) V_(1:t) $

*Benefit:* faster inference; *Cost:* extra memory

== Training vs Inference

*Training:* Uses teacher forcing - model sees full input sequence and predicts next token at every position in parallel. LM head outputs logits for all tokens, loss (cross-entropy) computed over entire sequence.

*Inference (Generation):* Text generated step by step - only last hidden state passed through LM head to predict next token. Predicted token appended to input and process repeated autoregressively.

== Encoder-Only (BERT, DistilBERT)

Uses bidirectional self-attention to produce contextual embeddings for each token (good for understanding, not generation).

*BERT:* Pretrained with Masked Language Modeling (MLM) and Next Sentence Prediction (NSP).
- MLM: mask tokens and predict them using left+right context

*DistilBERT:* Smaller BERT trained via knowledge distillation (student mimics teacher). Reduces depth (~half layers) and uses distillation losses (incl. cosine loss aligning hidden states).

== Special Tokens
- `<pad>` / [PAD]: padding for batching (ignored via attention_mask)
- `<unk>` / [UNK]: unknown token
- `<bos>` / `<s>`: begin of sequence
- `<eos>` / `</s>`: end of sequence (stops generation)
- [CLS]: sequence-level representation for classification (BERT)
- [SEP]: separates segments/sentences (BERT)
- [MASK]: masked LM pre-training target (BERT)

== Transfer Learning
Splits model into body and head. Head is task-specific final network layer. Only change LM Head to customize for your needs (body gets frozen).

== Sampling Strategies

*Greedy Sampling:* Token with highest probability
$ y_t = arg max_y P(y_t | y_(<t), x) $

*Random Sampling:* Sample from probability distribution over full vocab
$ P(y_t = w_i | y_(<t), x) = "softmax"(z_(i,t)) = (exp(z_(i,t)))/(sum_(j=1)^(|V|) exp(z_(i,j))) $

*Temperature (T):* Controls output diversity by rescaling logits before softmax
$ P(y_t = w_i | y_(<t), x) = (exp(z_(t,i) / T))/(sum_j exp(z_(t,j) / T)) $
- $T < 1$: sharper distribution, low diversity
- $T = 1$: normal softmax
- $T > 1$: flatter distribution, higher diversity

*Beam Search:* Keeps top-k partial sequences at each step and prunes rest

*Top-k Sampling:* Keep k most probable tokens, renormalize, and sample. Controls diversity by limiting candidate set size.

*Nucleus Sampling (Top-p):* Keep smallest set of tokens whose cumulative probability ≥ p, then sample. Adapts candidate set to model's confidence.

*Difference:* Top-k uses fixed number of tokens; top-p uses fixed probability mass.

= Post-Training & Fine-Tuning

== Post-Training (Make an Assistant)
Language modeling ≠ assisting users: want model to follow instructions and align with safety/helpfulness goals.

*Problem:* High-quality "desired behavior" data is scarce/expensive compared to web-scale pre-training data.

*Supervised Fine-Tuning (SFT):* Train on instructions → response pairs
- *Full Fine-Tuning (FFT):* update all model weights → expensive, SFT data smaller than pretrained
- *Less is more idea (LIMA):* little instruction data can convert format/behavior; most knowledge in pre-trained weights

== Preference Tuning / RLHF
*Reinforcement Learning with Human Feedback:*
- Train reward model from human preferences (preferred vs rejected answers)
- Optimize policy model
- Multiple reward models possible (helpfulness, safety, etc.)
- *Methods:* Proximal Policy Optimization (PPO) (classic RLHF), Direct Preference Optimization (DPO) alternative without RL loop
- *InstructGPT pipeline:* collect demos (SFT) → collect comparisons (reward model) → optimize with RL (PPO)

== PEFT (Parameter-Efficient Fine-Tuning)
*Motivation:* FFT is costly in time, memory, storage.

*Methods:* Adapters, LoRA, QLoRA, Prefix/Prompt tuning

*Adapters:* Small modules inside transformer; different adapters can specialize per task.

*LoRA (Low-Rank Adaptation):*
- Freeze $W$, learn low-rank update: $W' = W + alpha * B * A$ (rank $r$)
- Only $A$, $B$ trained
- Strong performance with few trainable parameters

*QLoRA (Quantized LoRA):*
- Extension of LoRA with weight quantization
- Frozen base model stored in low precision (e.g., 4-bit)
- LoRA adapters trained in higher precision
- Enables fine-tuning very large LLMs on limited hardware

*Key Difference:*
- LoRA: reduces number of trainable parameters
- QLoRA: reduces both trainable parameters and memory usage

= RAG (Retrieval-Augmented Generation)

LLMs don't know everything. RAG retrieves additional knowledge from external knowledge base. Uses Vector Search with cosine similarity to find relevant documents.

*Vector DB:* Rely on K nearest neighbors like Annoy or FAISS

== Core Pipeline
Query → Embed → Search Vector DB → get relevant context → append to prompt → LLM answers ("grounded generation")

== Chunking Strategies
*One vector per document:*
- Entire document embedded as one vector
- Strong compression → loss of fine-grained information

*Many vectors per document:*
- Split document into chunks
- Chunk units: lines, paragraphs, sections
- Often use overlapping windows to preserve context
- Goal: balance semantic completeness and retrieval precision

== RAG Answer Generation
- User prompt converted into embedding
- Embedding used to search vector database
- Most relevant chunks retrieved
- Retrieved context injected into prompt
- LLM generates answer conditioned on retrieved evidence

== Retrieval Evaluation
$ "Precision@K" = ("# relevant retrieved in top-k") / K $
$ "Recall@K" = ("# relevant retrieved") / ("# relevant in dataset") $

== Retrieval Shortcomings + Fix
- Top-k cutoff / threshold matters
- Exact phrase match → dense retrieval may fail → use *hybrid search* (semantic + keyword)
- Domain shift: retriever trained on web/Wikipedia may perform worse on legal/medical unless trained with domain data
- Long-context issue ("lost in the middle"): LLM may miss relevant info if buried in prompt

== Reranking (Solution)
*Goal tradeoff:* retrieve many (high retrieval recall) but send few to LLM (LLM uses short context better)

*Two-stage:* first retrieve (dense/keyword/hybrid) → rerank → take top-n

*How:* cross-encoder scores each (query, doc) pair jointly → reorder by relevance score

= Agents

An agent is a system where LLMs dynamically direct their own processes and tool usage, maintaining control over how they accomplish tasks. Need Tools to execute, memory to remember, and reasoning ability to plan.

== Tools
- Pure LLM is stateless, text in → text out
- Tools give ability to interact with external environment or extract data and use external applications

== M×N Problem
- With M LLM-Models and N Tools, integration is $M times N$
- *MCP reduces to* $M + N$ by providing standard interface
- Each AI-Application implements client side of MCP once
- Each tool/data implements server side once
- Standardized interface prevents repeated custom integrations
- *MCP:* open protocol enabling 2-way communication between LLM apps and tool servers

== MCP Flow
*MCP Server:* Provides context, tools and capabilities to LLM\
*MCP Host:* LLM application that manages connection\
*MCP Client:* Maintains 1-to-1 connection with MCP Server\
*Resources:* The tools, data, or services provided locally or remotely

== Transport
*Streamable HTTP* is default transport for remote MCP servers
- Supported out-of-the-box by official MCP SDKs
- MCP servers run as independent processes and handle multiple clients
- Communication uses HTTP methods (GET, PUT)
- Optional Server-Sent Events (SSE) enable streaming responses

#table(
  columns: (1fr, 1.5fr, 1.5fr, 1.5fr),
  table.header([*Transport*], [*Pros*], [*Cons*], [*When to Use*]),
  [gRPC], [Fast, streaming, strongly typed, low latency], [Higher setup, requires Protobuf], [Internal MCP, high-performance multi-client],
  [HTTP/HTTPS], [Universal, easy to debug, browser-friendly], [Higher latency, no streaming by default], [Exposing MCP tools to external clients, web APIs],
  [stdio], [Minimal setup], [Local only, single client], [Teaching, local experiments],
)

== Small Models & Tool RAG
- Question: can small language models emulate function-calling well?
- ToolRAG ("RAG for tools") can miss auxiliary tools if embeddings don't match query
- Example: scheduling may also require `get_email_address`
- Fix idea: tool selection as *classification* (which tools needed), not just similarity search

= LLM Evaluation

== BLEU (N-gram Score)
BLEU compares produced output with reference using overlapping n-grams (often for translation/summarization).

- Count matching n-grams in candidate & reference
- BLEU_n intuition:
  - small n → meaning/word choice
  - large n → fluency/well-formedness
- Common practice: geometric mean of BLEU_n for n=1..4 (Mean BLEU)

=== BLEU with Penalty
Adds penalty for candidate translations whose length is less than references → *Brevity Penalty (BP)*

$ "BLEU" = min(1, exp(1 - "reference-length" / "output-length")) dot (product_(i=1)^4 "precision"_i)^(1/4) $

Practical BLEU (for floating point arithmetic):
$ "BLEU" = "BP" times e^(1/4 times sum_(n=1)^4 log p_n) $

=== BLEU Limitations
- Doesn't consider meaning
- Doesn't directly consider sentence structure
- Doesn't handle morphologically rich languages well
- Doesn't map well to human judgements

== ROUGE
*Recall-Oriented Understudy for Gisting Evaluation*

Measures overlap between generated summary and reference summaries, focusing on how much reference content is recovered.

*Comparison to BLEU:*
- BLEU → precision ("How much of what I generated is correct?")
- ROUGE → recall ("How much of important reference content did I cover?")

=== ROUGE Variants
*ROUGE-N:* n-gram overlap (like BLEU but recall)
- Example: ROUGE-2 → Bigram overlap

*ROUGE-L:* LCS (Longest common subsequence)
- Measures longest common subsequence between candidate and reference
- Captures sentence-level structure and word order
- Does not require consecutive words

*ROUGE-S:* skip bigram overlap
- Counts pairs of words appearing in same order, not necessarily adjacent
- More flexible than ROUGE-2
- Sensitive to overall flow

=== ROUGE-1 Example
Reference tokens: the, cat, sat, on, the, mat\
Prediction tokens: the, cat, is, on, the, mat\
Total overlapping: 5 (the×2, cat, on, mat)\
Total reference: 6
$ "ROUGE-1" = "Total overlapping" / "Total reference" = 5/6 $

== Perplexity
Measures how well a language model predicts a sequence of tokens. Evaluates average uncertainty when assigning probabilities to next token.

*Range:* 1 (best) to $|V|$ (vocab size, worst case)

$ "PPL"(X) = exp{-1/t sum^t_i log p_theta (x_i | x_(<i))} $

Simplified: $"PPL"(X) = (product^t_i p(y_i | y_(<i), x))^(-1/t)$

=== Example
Probabilities: 0.5, 0.25, 0.125, 0.25 for N=4 tokens

$ "PPL"(X) = exp{-1/4 times (log(0.5) + log(0.25) + log(0.125) + log(0.25))} approx 4 $

*Interpretation:* Model is, on average, as uncertain as choosing between 4 tokens

=== Fine-Tuning and Perplexity
- Fine-tuned model hesitates over fewer tokens during next word predictions
- Perplexity score expected to improve (decrease) after fine-tuning
- Fine-tuning allows model to adapt to specific dataset/task → better predictions, lower perplexity

= Autoencoder / Variational AE

== Autoencoder (AE)
AE = encoder + decoder trained to *reconstruct* input (output ≈ input)

*Process:*
- *Encoding:* encode data into latent space of new features
- *Sampling:* sample from distribution, decode back to original feature space
- *Decoding:* generating new samples

=== Magic of Latent Space
- Images compressed into low-dimensional latent space (embeddings)
- New images generated by sampling points in latent space
- Decoder maps latent vectors back to valid images
- Decoder learned how latent representations correspond to image structure

=== Convolution
Encoder/decoder often use convolution + (transposed conv) for down/up-sampling.

=== Activation: ReLU vs LeakyReLU
- ReLU: $f(x) = max(0, x)$ (dead neurons possible for negative region)
- LeakyReLU: small slope for $x < 0$ (keeps gradients alive)

=== Problems with Vanilla AE Latent Space
- Latent space is uneven: data clusters occupy only small regions
- Distribution is unknown and often asymmetric
- Random sampling unreliable due to unknown latent distribution
- Gaps exist: many latent points decode to invalid or poor images
- Latent space not enforced to be continuous
- Nearby latent points may decode very differently
- Higher latent dimensions amplify empty regions

=== Reconstruction Losses
- RMSE (Root Mean Squared Error): L2-style reconstruction
- Binary cross entropy: often for normalized pixel outputs; asymmetric

== Variational Autoencoder (VAE)
Instead of mapping $x$ → single latent point, map $x$ → *distribution* in latent space. Each input produces parameters of multivariate normal distribution.

=== Normal Distribution
"Normalverteilt", represented as $N$, $mu$ → mean, $sigma^2$ → variance

$ mu = (1/N) sum_(i=1)^N x_i $
$ sigma^2 = (1/N) sum_(i=1)^N (x_i - mu)^2 $

Standard deviation: $sigma = sqrt(sigma^2)$

=== Encoder
Encoder takes each input image and encodes it to 2 vectors that define a multivariate normal distribution in latent space.

- Latent $"dim" = d$
- Encoder predicts:
  - mean vector: $z_"mean" in RR^d$
  - variance (via log-variance): $z_"log-var" in RR^d$
- Use log variance because variance must be positive, but log-var can be any real number

=== Reparameterization Trick
Sample a point p from normal distribution with mean $mu$ and std deviation $sigma$:
$ p = mu + sigma epsilon quad (epsilon "sampled from" N(0,I)) $

With log variance:
$ sigma = exp(0.5 times z_"log_var") $
$ z = z_"mean" + exp(0.5 times z_