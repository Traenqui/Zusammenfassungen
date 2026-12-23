#import "../template_zusammenf.typ": *
#import "@preview/wrap-it:0.1.1": wrap-content

#show: project.with(
  authors: ("Lukas Zoller", " "),
  fach: "Gen-AI",
  fach-long: "Generative AI",
  semester: "HS25",
  language: "en",
  column-count: 5,
  font-size: 4pt,
  landscape: true,
)

= Deep Learning Revision

*Stochastic Gradient Descent (SGD):* Updates weights using single data point

$ w_(t+1) <- w_t - alpha (partial)/(partial w) log(p(x_t)) $

*Batch GD:* Updates using all N data points

$ w_(t+1) <- w_t - alpha (1/N) sum_(i=1)^N (partial)/(partial w) log(p(x_i)) $

*Mini-Batch GD:* Updates using m data points

$ w_(t+1) <- w_t - alpha (1/m) sum_(i=1)^m (partial)/(partial w) log(p(x_i)) $

$w_t$ = weights at time $t$, $alpha$ = learning rate, $log(p(x_i))$ = log likelihood of point $x_i$, $(partial)/(partial w)$ = gradient w.r.t the weights

== Functions
=== Activation Functions

*ReLU*: $f(x) = max(0, x)$  
Fast, avoids vanishing gradients, default for hidden layers.

*Leaky ReLU*: allows small negative slope, prevents dead neurons.

*Sigmoid*: outputs values in $(0,1)$, used for binary classification outputs, suffers from vanishing gradients.

*Tanh*: outputs values in $(-1,1)$, zero-centered but still prone to vanishing gradients.

=== Loss Functions

*MSE*: $(1/N) sum (y - hat(y))^2$  
Used for regression tasks.

*Binary Cross Entropy*:  
Used for binary classification with sigmoid outputs.

*Cross Entropy*:  
Measures difference between true and predicted probability distributions.

*Categorical Cross Entropy*:  
Cross entropy for one-hot encoded multi-class labels.

#text(weight: "bold")[Rule of thumb:]
ReLU for hidden layers, MSE for regression, BCE for binary classification, Cross Entropy for multi-class classification.


== Parameters in a Convolutional Layer

The number of trainable parameters in a convolutional layer depends on:

- kernel size $(k_h times k_w)$
- number of input channels $C_("in")$
- number of filters (output channels) $C_("out")$
- one bias per filter

The total number of parameters is:

$(
k_h times k_w times C_("in")
) times C_("out")
+ C_("out")$

== Example
Input: $28 times 28$ grayscale image ($C_("in")=1$)  
Filters: $10$  
Kernel size: $3 times 3$

Parameters:
$(3 times 3 times 1) times 10 + 10 = 100$

== Evaluation Metrics

#wrap-content(
  image("img/evaluation_metrics.png"),
  align: top + right,
  columns: (25%, 75%),
)[
  #text(weight: "bold")[Rule of thumb:]
  Use Accuracy for balanced data, Precision when false positives matter,
  Recall when false negatives matter, and F1 when both are important.
]

== Likelihood
*Likelihood*:
$L(theta) = p(x | theta)$  
Probability of observed data given model parameters.

*Log-Likelihood*:
$log L(theta) = log p(x | theta) = sum_i log p(x_i | theta)$  
Simplifies optimization by converting products into sums. higher -> better

*Negative Log-Likelihood (NLL)*:
$"NLL" = - sum_i log p(x_i | theta)$  
Loss minimized during training; equivalent to maximizing log-likelihood. lower -> better


= Transformers

== N-Gram
An n-gram model predicts the next token based on the previous n - 1 tokens.
Training: Count on how often a token follows a given context.
Normalize counts to probabilities.

$P("next" | "context") = "count"("context", "next") / "count"("context")$

*Generation: * Start with start token, repeat sample next token, stop at stop token
#image("img/n_gram.png")

== Why not increase N?
*Scaling N explodes context space:* counts blow up; neural inputs and params grow and overfitt

*Data needed grows fast:* more context -> more exmaples

*Fixed window inflexible:* long sparse dependencies are common; fixed widows wastes capacity

*Attentions solves it:* dynamically focuses on relevant tokens, better efficiency and flexibility

== Transformers
=== Attention
Transformers are order-invariant, so positional information is added to token embeddings:

$x_i = "TokenEmbedding_i" + "PositionalEmbedding_i"$

Positions are encoded using *sine and cosine functions*:
$"PE"("pos", 2k) = sin("pos" / 10000^(2k/d))$  

$"PE"("pos", 2k+1) = cos("pos" / 10000^(2k/d))$

Low frequencies encode coarse position, high frequencies encode fine-grained position.
These embeddings are fixed (not learned).

#wrap-content(
  image("img/attention_matrix.png"),
  align: top + left,
  columns: (50%, 50%)
)[
  *Q, K, V: *The position-aware embedding $x_i$ is projected into (Query, Key, Value):

$Q = "xW_Q",\ K = "xW_K",\ V = "xW_V"$

$W_Q, W_K, W_V$ are learned and different.
Positional information is therefore contained in Q, K, and V.

Attention is computed as:
$"Attention"(Q, K, V) = "softmax"(("QK"^T)/sqrt(d_k)) · V$

]

*Masking:*  
Masking prevents the attention mechanism from attending to certain positions, e.g. padding tokens or future tokens in autoregressive decoding.
*Multi-Head Attention:*  
Multiple attention heads run in parallel, each with its own Q, K, V projections, allowing the model to capture different types of relationships simultaneously.
*Feed-Forward Layer:*  
A position-wise neural network applied independently to each token, adding non-linearity and expressive power after attention.
*Layer Normalization:*  
Normalizes activations across features for each token, stabilizing training and improving convergence in deep Transformer models.
*Batch Normalization:*  
Normalizes activations across the batch dimension, but is less suitable for Transformers due to variable sequence lengths.
*Dropout:*  
Randomly disables neurons during training to reduce overfitting and improve generalization.

= From Transformers to LLMs
== Tokenizer
*Purpose:*  
Tokenizers convert raw text into discrete token IDs that can be processed by Transformer models.

*Pipeline:*  
Text → Tokens → Token IDs → Embeddings

*Tokenization Levels:*  
- Character-level: small vocabulary, long sequences  
- Word-level: large vocabulary, unknown-word problem  
- Subword-level (BPE, WordPiece, Unigram): splits words into frequent subwords, avoids OOV issues

*Special Tokens:*  
`<BOS>`/`<EOS>` mark sequence boundaries, `<PAD>` enables batching, `<UNK>` represents unknown tokens.

*Why Tokenizers Matter:*  
Tokenization determines sequence length, vocabulary size, memory usage, and model behavior.
*Decoder:*  
Uses masked self-attention so each token can only attend to previous tokens, enforcing causality during generation.
*Autoregressive Generation:*  
Text is generated one token at a time, where each predicted token is fed back as input to predict the next one.
*Next-Word Prediction:*  
At each position, the model predicts a probability distribution over the vocabulary for the next token, trained using cross-entropy (negative log-likelihood).
*LM Head:*  
A final linear layer that maps decoder hidden states to vocabulary logits, which are converted to probabilities via softmax.
*K-V cache:* stores past Keys and Values to avoid recomputing attention during autoregressive decoding.

*Training:*  
Uses teacher forcing: the model sees the full input sequence and predicts the next token at every position in parallel.  
The LM head outputs logits for all tokens, and the loss (cross-entropy) is computed over the entire sequence.

*Inference (Generation):*  
Text is generated step by step: only the last hidden state is passed through the LM head to predict the next token.  
The predicted token is appended to the input and the process is repeated autoregressively.

== Encoder-Only (BERT, DistilBERT)
Encoder-only Transformers use bidirectional self-attention to produce contextual embeddings for each token (good for understanding tasks, not autoregressive generation).

*BERT* (Bidirectional Encoder Representations from Transformers): pretrained with Masked Language Modeling (MLM) and (in the original paper) Next Sentence Prediction (NSP). MLM: mask tokens and predict them using left+right context.

*DistilBERT:* a smaller BERT-like encoder trained via knowledge distillation (student mimics teacher). DistilBERT reduces depth (about half the layers) and uses distillation losses (incl. cosine loss aligning hidden states) during training.

== Special Tokens
Special tokens are reserved tokens used for structure/control (not normal text).

- `<pad>` / [PAD]: padding for batching (ignored via attention_mask)
- `<unk>` / [UNK]: unknown token
- `<bos>` / `<s>`: begin of sequence
- `<eos>` / `</s>`: end of sequence (often stops generation)
- [CLS]: sequence-level representation for classification (BERT-style)
- [SEP]: separates segments/sentences (BERT-style)
- [MASK]: masked LM pre-training target (BERT-style)

== Transfer Learning
involves splitting the model into body and head, the head is a 
task-specific final network layer. Then you only change the LM Head to customize it for your needs. (body gets freezed)
== Sampling Stategies
*Greedy Sampling: * token with highest probability $y_t = arg max_y P(y_t | y_{<t}, x)$
*Random Sampling: * random sample from probability distribution over full vocab 
$ P(y_t = w_i | y_(< t), x) = "softmax"(z_(i,t)) = (exp(z_(i,t)))/(sum_(j=1)^(|V|) exp(z_(i,j))) $
*Temperature (T):*  
Controls output diversity by rescaling logits before softmax.

$P(y_t = w_i | y_{<t}, x) =
exp(z_{t,i} / T) / sum_j exp(z_{t,j} / T)$

_T < 1_ #hinweis[sharper distribution, low diversity.]  
_T = 1_ #hinweis[normal softmax.]  
_T > 1_ #hinweis[flatter distribution, higher diversity.]

#wrap-content(
  image("img/beam_search.png"),
  align: top,
  columns: (50%, 40%)
)[
*Beam search:* Beam search keeps the top-k partial sequences at each step and prunes the rest.

beam_width=3

length=4
]
*Top-k Sampling:*  
At each step, keep the k most probable tokens, renormalize, and sample from them.  
Controls diversity by limiting the candidate set size.

*Nucleus Sampling (Top-p):*  
At each step, keep the smallest set of tokens whose cumulative probability ≥ p, then sample.  
Adapts the candidate set size to the model's confidence.

*Difference:*  
Top-k uses a fixed number of tokens; top-p uses a fixed probability mass.

= LLM

== Post-Training (Make an Assistant)
Language modeling = assisting users: we want the model to follow instructions and align with safety/helpfulness goals.  
Problem: high-quality "desired behavior" data is scarce/expensive compared to web-scale pre-training data.

*Supervised Fine-Tuning (SFT):* train on instructions → response pairs  
- *Full Fine-Tuning (FFT):* update all model weights → expensive, SFT data is smaller then pre-trained  
- *Less is more idea (LIMA):* little instruction data can convert format/behavior; most knowledge is in pre-trained weights.

== Preference Tuning / RLHF (Reinforcement Learning with Human Feedback)
- Train on *reward model* from human preferences (preferred vs rejected answers), then optimize the policy model  
- Multiple reward models possible (helpfulness, safety, etc.)  
- Methods: *Proximal Policy Optimization (PPO)* (classic RLHF), and *Direct Preference Optimization (DPO)* alternative without RL loop  
- InstructGPT pipeline: collect demos (SFT) → collect comparisons (reward model) → optimize with RL (PPO).

== PEFT (Parameter-Efficient Fine-Tuning)
- Motivation: *FFT* is costly in time, memory, storage.  
- Methods: *Adapters, LoRA, QLoRA, Prefix / Prompt tuning*  
- *Adapters:* small modules inside transformer; different adapters can specialize per task.  
- *LoRA:* freeze $W$, learn low-rank update: $W' = W + alpha * B * A("rank" r)$. Only $A, B$ trained.  
- *QLoRA:* quantize original weights (e.g., 4-bit) to reduce memory, then apply LoRA.

== LoRA (Low-Rank Adaptation)
- Parameter-efficient fine-tuning method
- Base model weights are frozen
- Learn low-rank matrices A and B such that:
  $"W_lora" = W + alpha * B * A$
- Only A and B are trained
- Strong performance with very few trainable parameters

== QLoRA (Quantized LoRA)
- Extension of LoRA with weight quantization
- Frozen base model stored in low precision (e.g. 4-bit)
- LoRA adapters trained in higher precision
- Enables fine-tuning very large LLMs on limited hardware
*Key Difference:*
- LoRA: reduces number of trainable parameters
- QLoRA: reduces both trainable parameters and memory usage
- LoRA adapts models efficiently via low-rank updates; QLoRA adds quantization to make large-model fine-tuning memory-feasible.

= RAG
LLM's don't know anything, to give them additional knowledge, *RAG* retrives additional knowledge from documents from an external knowledge base.
RAG uses a Vector Search with cosine similarity to find relevant documents.
- VectorDB rely on K nearest neighbours like `Annoy` or `FAISS`
== Core Pipeline
Query → Embed → Search Vector DB → get relevant context → append to prompt → LLM answers (“grounded generation”). 

== Chunking Strategies
- One vector per document:
  - Entire document embedded as one vector
  - Strong compression → loss of fine-grained information
- Many vectors per document:
  - Split document into chunks
  - Chunk units: lines, paragraphs, sections
  - Often use overlapping windows to preserve context
- Goal: balance semantic completeness and retrieval precision

== RAG Answer Generation
- User prompt is converted into an embedding
- Embedding is used to search a vector database
- Most relevant chunks are retrieved
- Retrieved context is injected into the prompt
- LLM generates answer conditioned on retrieved evidence

== Retrieval Evaluation
Precision\@K = $("# relevant retrieved in top-k")/K$ and Recall\@K = $("# relevant retrieved")/("# relevant in dataset")$.

== Retrieval Shortcomings + Fix
- Top-k cutoff / threshold matters  
- Exact phrase match → dense retrieval may fail → use *hybrid search* (semantic + keyword)  
- Domain shift: retriever trained on web/Wikipedia may perform worse on legal/medical unless trained with domain data.  
- Long-context issue ("lost in the middle"): LLM may miss relevant info if it is buried in the prompt.

== Reranking (Solution)
- Goal tradeoff: *retrieve many* (high retrieval recall) but *send few* to LLM (LLM uses short context better)  
- Two-stage: first retrieve (dense/keyword/hybrid) → rerank → take top-n.  
- How: cross-encoder scores each (query, doc) pair jointly → reorder by relevance score.

= Agents
_An agent_ is a system where LLMs dynamically direct their own processes and tool usage, maintaining control over how they accomplish tasks.
They need _Tools_ to execute, _memory_ to remember, and _reasoning ability_ to plan.

*Tools:*
- Pure LLM ist stateless, text in -> text out
- Tools give them ability to interact with _ external environment_ or _extract data_ and use _external applications_

== MxN Problem
- With _M_ LLM-Models and _N_ Tools, the integration is $M * N$
- _MCP_ reduces this Problem to $M + N$ with providing standard interface
  - each _AI-Application_ implements _client_ side of MCP once.
  - each _tool/data_ implements the _server_ side once.
- standardized interface prevents repeated custom integrations.
- MCP: open protocol enabling 2-way communication between LLM apps and tool servers.

== MCP FLOW
#grid(
  columns: 2,
  gutter: 5pt,
  image("img/MCP_FLOW_1.png", width: 100%),
  image("img/MCP_FLOW_2.png", width: 100%),
  image("img/MCP_FLOW_3.png", width: 100%),
  [
    _MCP Server_ #hinweis[Provides context, tools and capabilities to the LLM.]  
    _MCP Host_ #hinweis[LLM application that manages connection]  
    _MCP Client_ #hinweis[maintains 1 to 1 connection with MCP Server]  
    _Resources_ #hinweis[The tools, data, or services that provided locally or remotely.]
  ]
)

== Transport

- Streamable HTTP is the default transport for remote MCP servers
- Supported out-of-the-box by official MCP SDKs
- MCP servers run as independent processes and handle multiple clients
- Communication uses HTTP methods (GET, PUT)
- Optional Server-Sent Events (SSE) enable streaming responses

#table(
  columns: 4,
  table.header[*Transport*][*Pros*][*Cons*][*When to Use*],
  [gRPC], [Fast, streaming, strongly typed, low latency], [Higher setup, requires Protobuf], [Internal MCP, high-performance multi-client systems],
  [HTTP/HTTPS], [Universal, easy to debug, browser-friendly], [Higher latency, no streaming by default], [Exposing MCP tools to external clients, web APIs],
  [stdio], [Minimal setup], [Local only, single client], [Teaching, local experiments]
)

== Small models & TOOL RAG
- Question: can small language models emulate function-calling well?
- ToolRAG (“RAG for tools”) can miss auxiliary tools if embeddings don't match query.
- Example: scheduling may also require get_email_address.
- Fix idea: tool selection as classification (which tools are needed), not just similarity search.

= LLM Eval
== Bleu_ngram score
- BLEU compares the produced output with the reference using overlapping n-grams. (often for translation/summarization).
- Count the matching n-grams in candidate & reference -> gives score Bsp. 5/7
- BLEU_n intuition:
  - small n -> meaning/word choice
  - large n -> fluency/well formedness
- Common practive: geometric mean of BLEU_n for n = 1..4 (_Mean BLEU_)

=== BLEU with penalty
Adds a penalty for candidate translations whose length is less than the ones of reference translations. -> _Brevity Penalty (#text(fill: red)[BP])_

Brevity Penalty: 
_if_ $"candidate" >= "reference" -> 1$
_else_ $e^(1-"reference"/"candidate")$ 

*Final: * #text(fill: red)[_BP_] x #text(fill: orange)[_MEAN_BLEU_]

*Formula: *  
$ "BLEU" = underbrace(min(1, exp(1 - "reference-length"/"output-length")), #text(fill: red, size: 6pt)["brevity penalty"]) dot underbrace((product_(i=1)^4 "precision"_i)^(1/4), #text(fill: orange, size: 6pt)["n-gram overlap"]) $

*Practical BLEU: * For floating point arithemic reason many people implement a slightly different formula.

$"BLEU" = "BP" * e^(1/4*sum_(n=1)^4 log p_n)$

=== BLEU limitations
- It doesn't consider meaning
- It doesn't directly consider sentence structure
- It doesn't handle morphologically rich languages well
- It doesn't map well to human judgements

== Rogue
_Recall-Oriented Understudy for Gisting Evaluation_

ROUGE measures overlap between a generated summary and one or more reference summaries, focusing on how much of the reference content is recovered.

*Comparison to BLEU*
- BLEU → precision (“How much of what I generated is correct?”)
- ROUGE → recall (“How much of the important reference content did I cover?”)

=== Rouge Variants
- _ROUGE-N_ n-gram overlap (like BLEU but recall)
  - Example: ROUGE-2 -> Bigram overlap
- _ROUGE-L_ LCS (Longest common subsequence)
  - Measures the longest common subsequence (LCS) between candidate and reference
  - Captures sentence-level structure and word order
  - Does not require consecutive words
- _ROUGE-S_ skip bigram overlap
  - Counts pairs of words appearing in the same order, but not necessarily adjacent
  - More flexible than ROUGE-2
  - Sensitive to overall flow

=== Rouge-1 Example
*Reference tokens:* the, cat, sat, on, the, mat

*Prediction tokens:* the, cat, is, on, the, mat

*Overlapping unigrams:*
#table(
  columns: 4,
  table.header[Token][Reference][Predicition][overlapping],
  [the], [2], [2], [2],
  [cat], [1], [1], [1],
  [sat], [1], [0], [0],
  [is], [0], [1], [0],
  [on], [1], [1], [1],
  [mat], [1], [1], [1],
  [*sum*], [#text(fill: red)[*6*]], [*-*], [#text(fill: green)[*5*]]
)
Total overlapping: #text(fill: green)[5], Total reference: #text(fill: red)[6]

$"ROUGE-1" = "Total overlapping"/"Total reference" = #text(fill: green)[5]/#text(fill: red)[6]$

== Perplexity
_Perplexity_ measures how well a language model predicts a sequence of tokens. It evaluates the average uncertainty of the model when assigning probabilities to the next token.

*Range:* 1 (best) to $|V|$ (vocab size, worst case)

$"PPL"(X) = exp{-1/t sum_i^t log p_0(x_i|x_(<i))}$

*Simplified:* $"PPL"(X) = product_i^t p(y_i|y_(<i), x)^(-1/t)$

=== Example
The model assigns these probabilities to the correct next token at each step:

#table(
  columns: 2,
  table.header[*Token*][*Probability*],
  [the], [0.5],
  [cat], [0.25],
  [sat], [0.125],
  [down], [0.25]
)
N=4

$"PPL"(X) = exp{-1/4*(log(0.5)+log(0.25)+log(0.125)+log(0.25))} approx 4$

*Interpretation:* The model is, on average, as uncertain as choosing between 4 tokens

=== Fine Tuning and Perplexity
-  It is generally expected that a fine-tuned model is _hesitating over fewer tokens_ during next word predictions.
- Perplexity score is expected to _improve_ after fine-tuning a language model.
- Fine tuning allows the model to _adapt to a specific dataset or task_, which typically leads to _better predictions_ and, consequently, _lower perplexity scores_.

= MCP Advanced
#text(fill: red)[*ADD SOMETHING*]
= Autoencoder / Variational AE
== Autoencoder
AE = encoder + decoder trained to reconstruct input -> (output $approx$ input)

- *Encoding: * encode data into latent space of the new features
- *Sampling: * sample from distribution, decode back to original feature space
- *Decoding: * generating new samples

=== Magic of Latent Space
- Images are compressed into a low-dimensional _latent space_ (embeddings).
- New images are generated by sampling points in the _latent space_.
- A _decoder_ maps latent vectors back to valid images.
- The _decoder_ has learned how latent representations correspond to image structure.

=== Convolution
_Encoder/decoder_ often use _convolution_ + (transposed conv) for down/up-sampling.

=== Activation: ReLU vs LeakyReLU
- _ReLU:_ $f(x) = max(0, x)$ (dead neurons possible for negative region)
- _LeakyReLU:_ small slope for $x<0$ (keeps gradients alive)

=== Problems with vanilla AE latent space (why VAE exists)
- Latent space is _uneven_: data clusters occupy only _small regions_.
- Distribution is _unknown_ and often _asymmetric_.
- Random sampling is _unreliable_ due to _unknown latent distribution_.
- _Gaps_ exist: many latent points decode to _invalid or poor_ images.
- Latent space is _not enforced_ to be _continuous_.
- _Nearby_ latent points may decode _very differently_.
- Higher latent dimensions _amplify empty regions_.

=== Reconstruction losses (examples)
- RMSE (Root Mean Squared Error) #hinweis[L2-style reconstruction.]
- Binary cross entropy #hinweis[often for normalized pixel outputs; asymetric]

== Variational Autoencoder
- Instead of mapping x -> _single latent point_, map x -> _distribution_ in latent space
- Each input produces parameters of a multivariate _normal distribution._

=== Normal Distribution
"Normalverteilt", is represented as N, $mu ->"mean"$, $sigma^2 -> "variance"$

$mu = (1/N) sum_(i=1)^N x_i$

$sigma^2 = (1/N) sum_(i=1)^N (x_i - mu)^2$

$"Standard deviation" sigma = sqrt(sigma^2)$

=== Encoder
The _encoder_ take each input image and encode it two 2 vectors that together define a multivariate normal distribution in the latent space.

- Latent dim = $d$
- Encoder predicts:
  - mean vector: $z_("mean") in RR^d$
  - variance (often via log-variance): $z_("log-var") in RR^d$
- Use log variance because variance must be positive, but log-var can be any real number.

=== Reparameterization trick
We can sample a point p from normal distribution with mean $mu$ and standard deviation $sigma$ using: $p = mu + sigma epsilon$ ($epsilon$ is sampled from normal distribution)

With log variance:

$sigma = exp(0.5*z_("log_var"))$

$z = z_"mean" + exp(0.5*z_"log_var") * epsilon$

== VAE Loss
- Total Loss = _reconstruction loss_ + _KL divergence_ term.
  - _KL divergence_ penalize if distribution is far away from std normal distribution
- KL term pushes learned latent distributions toward standard normal N(0, I) → smoother, more “fillable” latent space.

=== KL (Kullback-Leibler) divergence
$"KL_Loss" = -0.5 * sum(1+z_"log_var" - z^2_"mean" - e^"z_log_var")$

- The sum is taken over all dimensions in the latent space
- _kl_loss_ is minimized to 0 when $z_"mean"$ = 0 and $z_"log_var"$ = 0 for all dimensions.

=== Nice Properties (Intuition)
- _Sampling_: pick $z tilde N(0,1)$ -> decode -> plausible outputs (less gaps than AE).
- _Smoothness_: nearby latent samples decode to similar outputs (ideally).

=== Latent space arithemic / Editing
make a sad person smile:
- find a vector in latent space that points to direction of "smiling"
  - take average latent of _smiling faces_ _minus_ average latent of _non-smiling faces_ -> $z_"diff"$
- Edit: $z_"new" = z_"origin" + alpha * z_"diff"$

=== Morphing
- _Linear interpolation_ between two latent points: $z_"new" = z_A * (1-alpha)+z_B*alpha$
- Decode along the path (each point on the way) -> gradual transition from A to B

= Vision Transformers (Vit)
== Why VIT?
- Transformers successful in NLP -> tried in images.
- Naive self attention would require each pixel to attend to every other pixel
  - results in quadratic costs in number of pixels
- *Fix: * craete small _patches_ of image and treat them as _tokens_

== ViT Architecture
#wrap-content(
  image("img/ViT_Architecture.png"),
  align: top,
  columns: (70%, 30%)
)[
- Split img into _patches_ with _feature extractor_.
- Build _vocabulary_ of image patches with _feat extractor_.
- Patches are input of _transformer encoder only_ model.
  - model embedds input -> produces raw logits that will convert into final probabilities.
]

=== Patches Math
- image is split into _n patches_ with _feature extractor_.
- patches of equal dimensions represent words of our sequence.

*Input image:* $X in RR^(X*W*C)$
*Sequence of patches:* $X_p in RR^(N * (P^2*C))$
*Patch size:* $P * P$
*number of patches:* $N = (H*W)/P^2$ #hinweis("(effective sequence length)")

=== Training ViT / ViT flavors
#table(columns: 6,
  table.header[Model][Layers][Hidden size D][MLP size][Heads][Params],
  [ViT-Base], [12], [768], [3072], [12], [86M],
  [ViT-Large], [24], [1024], [4096], [16], [307M],
  [ViT-Huge], [32], [1280], [5120], [16], [632M])

=== ViT advantages
- inherits the _scaling capabilities_ of the original Transformer model
- can capture _long-term dependencies_ better than CNN-only architectures
- learn_ relationship between all patches_ in _self-attention layers_ -> more accurate predictions.

== ViT vs. CNNs

#table(columns: 3,
  table.header[][CNN's][ViT's],
  [*Locality*], [
    - assume _nearby parts_ in image are _related_.
      - _Receptive Fields_ (RF) -> _size of region_ which defines feature
  ], [
    - no assumption -> RF is _global_
      - we can see _mean attention distance_ vs. _depth_
    - Highly localized attention is less pronounced in hybrid models that apply a ResNet before the Transformer
  ],
  [*Translational invariance*], [
    - assume a moved shape is the same shape
      - _invariance:_ you can recognize an entity in image, even when its _appearance_ or _position_ varies.
      - _translation:_ implies each image pixel has been moved a fixed amount in a particular direction.
  ], [
    - no such assumption
  - needs large training dataset to compensate
  ])

=== When to use ViT vs CNN
- _*Limited data → CNNs*_: Strong inductive biases (locality, translation invariance) enable good generalization with small datasets. ViTs usually require large labeled datasets.
- _*Real-time / low-latency requirements → CNNs*_: Lower inference latency and higher computational efficiency, especially on mobile and edge devices.
- _*Limited compute budget → CNNs*_: Fewer parameters, lower memory usage, and cheaper training or fine-tuning compared to ViTs.
- _*Long-range spatial dependencies → ViTs*_: Self-attention captures global relationships between image patches, useful when full-image context matters.
- _*Pretrained models & transfer learning → ViTs*_: ViTs benefit strongly from large-scale pretraining and transfer learning.

=== Mean attention distance (definition)
#wrap-content(
  image("img/mean_attention_distance.png"),
  align: top + right,
  columns: (50%, 50%)
)[
  For a single query pixel $q$:
  + Consider all key pixels $k_i$ in the patch.
  + Compute the *spatial distance* between $q$ and each $k_i$, e.g., Euclidean distance. Call it $d_i$
  + Multiply each distance by the *attention weight* $a_i$ that $q$ assigns to $k_i$.
  + weighted distance for $q = sum_i a_i dot d_i$
  + Average across all queries in the patch or image.
  + Finally, average across multiple images (e.g., 128 images) to get the *mean attention distance* for a layer.
]

== Multi-modal transformers (CLIP)
- Train on many image-text pairs; map _both modalities_ into a _shared embedding space_.
- a _feature extractor_ like ViT, produces _image tokens_
- text is also _input token_
- _attention layer_ learns the relationships between _image and text tokens_ with _cross attention_
- output is _raw logits_

=== Constractive Learning
- encode _inputs_ (e.g., image and text) into _vectors_.
- Compute _similarity_ (cosine similarity or dot product) _between all pairs_ in a batch.
- Apply a contrastive loss (e.g., InfoNCE) that:
  - *Maximizes similarity* for matchting pairs.
  - *Minimizes similarity* for non matching pairs.

$ -1/N sum_i ln (e^(v_i dot w_i slash T))/(sum_j e^(v_i dot w_j slash T)) - 1/N sum_j ln (e^(v_j dot w_j slash T))/(sum_i e^(v_i dot w_j slash T)) $

For $v_i$, we take *dot product with all targets* $w_i$ to get similarities.  
Apply *softmax* over these similarities.

Compute *cross-entropy loss* treating the correct match $w_i$ as the true class.

_Intuition:_ $v_i$ should assign most probability to its positive pair $w_i$.

=== SigLip (Sigmoid Loss for Language Image Pre-Training)
Instead of using a _softmax + cross-entropy_ over all negative _pairs_ (image-text pairs) in the batch _SigLIP_ uses a _binary classification (sigmoid)_ for each pair.

- for each _image-text pair ($v_i, w_j$)_ compute _dot product_ and apply _sigmoid_ to classify _positive_ (i=j) or _negative_ ($!=j$)
- No global normalization across batch required.

=== Zero-Shot Classification with CLIP
- Turn labels into _text prompts_ (e.g., “a photo of a “).
- Encode image and all label texts; choose label with _max cosine similarity_.

= Diffusion
Train a network (DNN) to _denoise_ images with different noise levels. In inference, begin with _pure Gaussian-Noise_ and _iteravely_ denoise -> image that _matches training distribution_

Key difference vs VAE/GAN: VAE/GAN generate in _one forward pass_; diffusion does _many refinement steps_ (can “correct
itself”).

*We need Two processes:*
+ fixed forward diffusion process $q$
+ learned reverse denoising diffusion process $p_0$

*Preprocessing:*
- normalize training images to _0 mean_ and _unit variance_.

== Forward Diffusion $q$
- _starting point:_ starting image $x_0$
- corrupt it step by step over large number of stats $T$
  - sample some noise from a Gaussian distribution at each time step and add it to $x$
  - $T$ is large enough that the image is indistinguishable from std Gaussian noise
- _Final image:_ $x_T$
#image("img/forward_diffusion.png")

=== One step noising
- Add small noise at each timestep $t = 1..T$ with variance $beta_t$
  - Sample: $epsilon tilde N(0,1)$
  - $x_t = sqrt(1-beta_t)*x_(t-1)+sqrt(beta_t)*epsilon_(t-1)$
  - Scaling ensures: if $x_(t-1)$ has mean 0 and var 1, then $x_t$ also stays mean 0, var 1.

=== Reparameterization
We can sample _$x_t$_ at _any arbitrary noise level_ conditioned on _$x_0$_ #hinweis("sum of Gaussians is also Gaussian")
- Define $alpha_t = 1 - beta_t$ and $overline(alpha)_t = product_(i=1)^t*a_i$
- Then we can sample directly from $x_0:x_t = sqrt(overline(alpha_t))*x_0+sqrt(1-overline(alpha_t))*epsilon$
- _Benefit:_ training can pick a random t without simulating all intermediate steps.

=== Diffusion Schedules
$beta_t$ or equivalently $overline(alpha_t)$ are _not constant_ and changes with time.

The schedule can be _linear, quadratic, cosine_ etc.
#table(columns: 2, table.header[Linear][Cosine],
[
  $beta_t$ increases linear (e.g. 0.0001 -> 0.2)

  -> _early:_ tiny noising steps
  -> _late:_ larger steps (image is already very noisy)
],[
   noise increases _more gradually_ → often improves _training efficiency_ and _generation quality_.

  $overline(alpha_t)=cos^2(t/T*pi/2)$

  $x_t=cos(t/T*pi/2)*x_0+sin(t/T*pi/2)*epsilon$
])

== Reverse Diffusion

=== Goal
- We want $p(x_(t-1) | x_t)$ (denoise), but true distribution is _*intractable*_.
- Learn an _approximation_ with a neural network (parameters $theta$).

=== What the NN predicts (DDPM training simplification)
- Provide network with: noisy image $x_t$ + timestep (or schedule value).
- Network predicts the _noise $epsilon_theta (x_t, t)$_.
- Train with mean squared error: _minimize $||epsilon - epsilon_theta (x_t, t)||^2$_

== Training
- take _random sample $x_0$_ from real unknown _data distribution $q(x_0)$_
- sample _noise level $t$_ where $t>1 and t < T$ (random timestep)
- sample noise from Gaussian distribution $epsilon tilde N(0,1)$
- Form $x_t$ using known schedule
- Train NN to predict $epsilon$ from $(x_t, t)$ (SGD on batches)

== U-Net
U-Net is an _encoder-decoder CNN with skip connections_.

*Architecture:*
- Encoder (downsampling):
  - _Convolutions_ and _pooling_
  - Extracts _high-level, global features_
- Decoder (upsampling)
  - _Transposed_ convolutions / upsampling
  - Reconstructs image details
- Skip connections
  - Copy encoder feature maps to decoder
  - _Preserve fine-grained spatial details_

Helps DNN to _learn complex patterns_ and _avoiding vanishing gradient issues_. (provides highway for the gradients to flow)

*Timestep encoding:*
Use _sinusoidal embedding_ to map scalar timestep/noise-level to a higher-dim vector (like Transformers).

$gamma(x) = (sin(2 pi e^(0/f)x), ..., sin(2 pi e^((L-1)/f)x), cos(2 pi e^(0/f)x), ..., cos(2 pi e^((L-1)/f)x))$

== Generation (Sampling)
- Start with $x_T tilde N(0, I)$
- For $t = T..1$:
  - predict noise (or mean)
  - compute $x_(t-1)$ (denoise one step)
- Model predicts total noise component; iterative updates move from noisy → clean.

== LATENT diffusion / stable diffusion / imagen
=== Latent Diffusion Models (LDM)
- Key idea: run diffusion in _latent space_ instead of pixel space:
  - autoencoder encodes image → latent
  - diffusion operates on latent (cheaper)
  - decoder reconstructs final image

=== Stable Diffusion (key points)
- Released Aug 2022 (public weights via Hugging Face).
- Denoising U-Net can be lighter because it operates in latent space.
- Autoencoder handles encoding/decoding "heavy lifting".
- Can be guided by text prompt via text encoder (v1 used CLIP; later versions use OpenCLIP).

=== Imagen (pipeline idea)
- Frozen text encoder: T5-XXL.
- Text-to-image diffusion model (U-Net conditioned on text embeddings).
- Super-resolution diffusion upsamplers: 64x64 → 256x256 → 1024x1024 (still conditioned on text).

= Multi-Modality (DALL.E, Flamingo)
Train Generative Models to convert between _two or more_ different kinds of data (e.g. text \<-> image, text \<-> video). This requires to learn _a shared representation to bridge modalities_.

== DALL.E 2
=== Architecture
+ _Encoder:_ text -> text embedding vector
  - needs discrete text
  - uses _CLIP_ as text encoder
+ _Prior:_ text embedding vector -> image embedding vector
  - two options: _autoregressive model_ or _diffusion model_
    - diffusion outperformed the autoregressive model
  - *Autoregressive Prior*
    - generates output _sequentially_, by placing an ordering on the output tokens (e.g., words, pixels) and _conditioning_ the next token on previous tokens.
    - The output of the encoder is fed to the decoder, alongside the current generated output image embedding.
    - The output is generated one element at a time, using teacher forcing to compare the predicted next element to the actual CLIP image embedding.
  - *Diffusion Prior*
    - diffusion process in embedded space
    - noise image embedding → random noise
    - learn to denoise step-by-step, conditioned on text embedding
    - loss: average MSE across denoising steps
+ _Decoder:_ generates image
  - based on text prompt and predicted image embedding by prior
  - final part of decoder is _Upsampler_ (2 seperate diffusion models)
    - The first DF transforms the image from 64x64 to 256x256 and the second again from 256x256 to 1024x1024


=== Image Variations
- Compute CLIP image embedding for an input image using CLIP image encoder.
- Feed that embedding into decoder -> generate variations.

=== Limitations
- _*Attribute binding limitation*_: Model struggles to correctly associate attributes (e.g. color, position) with the correct objects.
- _Confusion in relational prompts_ (e.g. “red cube on blue cube” vs “blue cube on red cube”).
- _Limited understanding of precise spatial relationships_.
- _Poor text rendering_ in images.
- Reason: CLIP embeddings encode high-level semantics, not exact spelling or character-level details.

== Flamingo (Vision Language Model)
- A VLM that can handle _interleaved text + visual inputs_ (images + video frames).

=== CORE COMPONENTS (3)
- _Vision encoder_ (frozen)
- _Perceiver Resampler_
- _Language model_

=== VIDEO HANDLING (SLIDES' RECIPE)
- Sample video at 1 frame/sec.
- Run each frame through the vision encoder → feature grids.
- Add learned temporal encodings, flatten, concatenate.

=== PERCEIVER RESAMPLER (WHY + HOW)
- *Problem:* images produce many spatial tokens (e.g., 14x14x1024) → too expensive for LM.
- *Solution:* compress to a _fixed-size_ smaller set of visual tokens:
  - Learn latent queries (few) that attend over all image tokens.
  - Cross-attention form:

$Z = "softmax"(Q K^T) V$

where:
- Q = latent queries (small count),
- K,V = image tokens.

- *Output:* compact visual embeddings usable by the language model.
