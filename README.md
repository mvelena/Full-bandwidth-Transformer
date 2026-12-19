# Full-bandwidth Transformer

This repository is a learning resource based on the 2026 research paper *Full-bandwidth Transformer* by Xi Wang and colleagues. It explains how the proposed architecture improves the flow of information between consecutive token-generation steps.

[Original research paper](https://arxiv.org/abs/2608.08888v2) | [Interactive presentation](https://mvelena.github.io/Full-bandwidth-Transformer/index.html)

## 1. Introduction

A standard decoder-only Transformer generates text one token at a time. The tokenizer converts text into tokens and token IDs. The embedding layer then converts these IDs into numerical vectors.

The vectors pass through the Transformer layers, producing contextual hidden states. The final contextual hidden state of the last token enters the language model (LM) head, which produces logits. Softmax and sampling determine the next token. The embedding of that new token becomes the direct input to the first Transformer layer at the next decoding step.

## 2. Research problem

The previous token's final contextual hidden state contains information processed by all the Transformer layers. However, a standard Transformer does not have a direct pathway that returns this state to the beginning of the stack for further processing.

The standard Transformer still retains information about earlier tokens in its key-value (KV) cache. However, the cache is organized by layer. The first layer cannot directly access the previous token's final, top-layer hidden state through its own KV cache.

The researchers propose a new feedback pathway that allows the previous token's fully processed representation to influence the next decoding step directly. This is called latent feedback. It complements the existing KV cache rather than replacing it.

## 3. Proposed architecture

The first major technical contribution is GLU-based latent feedback. A gated linear unit (GLU) combines the previous token's final contextual hidden state with the embedding of the newly generated token.

The GLU performs the following operations:

1. Multiply the previous final hidden state by a learned projection matrix, W_H.
2. Multiply the new token embedding by a learned gate projection matrix, W_G, and apply the sigmoid function.
3. Multiply the two resulting vectors element by element.

The simplified equation from the paper (Equation 4) is:

`x_t = (W_H × h_(t-1)) ⊙ sigmoid(W_G × e_t)`

Here, h_(t-1) is the previous final hidden state, e_t is the new token embedding, and x_t is the fused input. The symbol ⊙ represents element-wise multiplication.

The sigmoid produces gate values between zero and one. A gate close to zero suppresses a feature of the projected hidden state, while a gate close to one preserves most of its magnitude. The resulting fused vector enters the first Transformer layer at the next decoding step. The LM head still generates actual output tokens in the usual way.

The paper uses multiplication to let the new token influence which hidden-state features are retained. The authors hypothesize that addition could make it easier for the model to ignore the feedback pathway. However, their small-scale comparison does not establish that multiplication is always superior. The full implementation also includes normalization, which is omitted from this simplified explanation.

## 4. Inference modes

Inference consists of two phases: prefill, when the original prompt is processed, and decoding, when new tokens are generated.

The researchers train FBT to process both ordinary token embeddings and fused inputs. The same trained model can then be evaluated in three inference modes.

**STANDARD:** Latent feedback is disabled during both prefill and decoding. The model uses ordinary token embeddings.

**SOFT:** The prompt is processed normally. GLU-based latent feedback is enabled only during decoding.

**FUSED:** Latent feedback is used during both prefill and decoding. After the initial prefill pass, the previous position's final hidden state is combined with the original embedding at the current position. The fused representations then pass through the same Transformer layers a second time.

For example, in a four-token prompt, the first pass produces hidden states h1, h2, h3 and h4. For the second pass, the original embedding e2 is fused with h1, e3 with h2, and e4 with h3. The first embedding remains unchanged because there is no earlier prompt position. The updated final state of the last position is used to predict the first new token.

FUSED requires an additional forward pass during prefill, not during every decoding step. After prefill, FUSED and SOFT use the same decoding mechanism.

## 5. Training

The second major technical contribution is parallel multi-pass training. It teaches the model to handle the fused inputs it will encounter during inference without making training sequential across token positions.

During the first pass, the model processes ordinary token embeddings. During the second pass, the hidden states from the first pass are shifted by one position and fused with the original token embeddings. A third pass repeats this process using the hidden states from the second pass. All passes use the same Transformer weights.

The model calculates a next-token prediction loss after each pass using the correct next tokens in the training sequence. The training objective combines the first-pass loss with the average of the additional pass losses. Gradients flow through the feedback passes so that the model learns to use the fused representations.

The researchers also use prefix mix-in. During later training passes, a randomly selected initial portion of the input keeps its ordinary embeddings. This teaches the model to handle the transition from ordinary prompt input to fused generation input.

In a stability experiment using a one-billion-parameter model trained on 200 billion tokens, the researchers found that training with only one- and two-pass batches could lead to unstable feedback. Adding a small proportion of three-pass batches improved stability.

The tested schedule used 75% single-pass batches, 22% two-pass batches and 3% three-pass batches. This gives an average of 1.28 forward passes per batch, or 28% more forward-pass work than standard single-pass training. This is not a measurement of wall-clock training time.

## 6. Experimental results

In a separate experiment, the researchers evaluated approximately one-billion-parameter models after pretraining, long-context extension and instruction tuning. The selected FBT model was pretrained on 400 billion tokens. The separately trained conventional Transformer baselines used 400 billion and one trillion tokens.

Table 2 of the paper reports improvements on math and coding benchmarks. On MATH-500, the same FBT model improved from 45.40% in STANDARD mode to 49.00% in SOFT mode. On GSM8K, FUSED achieved 73.09%, compared with 68.08% in STANDARD mode.

FUSED achieved the highest score among the FBT modes in three of the four reported benchmarks, while SOFT performed best on MATH-500. However, the conventional Transformer trained on one trillion tokens outperformed every FBT mode on HumanEval, with a score of 50.01% compared with 48.77% for FUSED.

The comparison between inference modes is especially useful because the model weights stay the same. The comparison with separately trained conventional Transformers is different: the selected FBT run used 50% more token-equivalent pretraining computation than standard single-pass training on 400 billion tokens.

The authors also measured decoding throughput on an H100 GPU. STANDARD achieved 214.1 tokens per second, while SOFT achieved 209.1. This suggests that latent feedback introduces a relatively small decoding overhead in the tested setup.

## 7. Applications, limitations and open questions

FBT may be useful for mathematical reasoning, coding, and other tasks that require multiple steps of computation. It allows processed information to return to the Transformer stack without adding a complete forward pass for every generated token.

However, the method requires additional training computation and memory. FUSED also processes the original prompt twice, which can increase the time before the first token is generated.

The results are promising but do not establish that FBT is always better than a conventional Transformer. Most of the main experiments use approximately one-billion-parameter models. More research is needed to understand how well latent feedback works at larger scales and whether other fusion mechanisms could perform better.

A useful follow-up experiment would compare FBT with a conventional Transformer under the same total training-compute budget. It would also compare accuracy, time to the first generated token, and decoding throughput for different prompt lengths. This would help determine when the benefits justify the additional computation.

## 8. Interactive demonstration

[Open the interactive component](https://mvelena.github.io/Full-bandwidth-Transformer/interactive-component.html)

The demonstration uses four hidden-state features and four embedding features. It shows how the learned projections, sigmoid function, and element-wise multiplication produce the fused input.

Change the second embedding feature from -1 to +2.5. Its projected gate logit changes from -2 to +5. Observe how the sigmoid gate changes from approximately 0.119 to 0.993 and the fused feature changes from -0.477 to -3.973. The negative feature remains negative, but more of its magnitude is retained.

This is a simplified mathematical demonstration, not a trained language model. It does not require Python, a GPU, or any additional software. To use it locally, download or clone the repository and open index.html in a web browser.

## 9. Technical resources and presentation

Please see the [complete HTML presentation](https://mvelena.github.io/Full-bandwidth-Transformer/) for all diagrams, figures, equations, original research pseudocode, and benchmark comparisons. It also includes the interactive demonstration and audience question.

The presentation uses four Transformer layers for illustration; the experimental architecture in Appendix A of the paper has 24 layers.

**Discussion question:** Which inference mode would you choose for an AI assistant that needs to start answering questions about a long document quickly? Would your choice change if a slower prefill were acceptable?

SOFT is a reasonable choice because it enables latent feedback during decoding without the additional prefill pass. STANDARD disables the feedback feature and has slightly higher measured decoding throughput. If slower prefill is acceptable, FUSED could be tested to determine whether the additional computation improves accuracy enough to justify the cost.

Presentation recording: <https://drive.google.com/file/d/1m280zg2hQP9tvgucQN1JNDjjE6Xf7QWF/view?usp=sharing>

## 10. References

1. Wang, X., Cai, Z., Zhan, Z., Dong, H., Fan, Y., de Rosa, G., Pearce, T., & Langford, J. (2026). *Full-bandwidth Transformer*. arXiv:2608.08888v2. [Read the paper](https://arxiv.org/abs/2608.08888v2). This is the primary source for the architecture, training method, original figures and experimental results.
2. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., & Polosukhin, I. (2017). *Attention Is All You Need*. Advances in Neural Information Processing Systems. [Read the paper](https://arxiv.org/abs/1706.03762). This paper explains the original Transformer architecture and provides background for understanding latent feedback.
3. Dauphin, Y. N., Fan, A., Auli, M., & Grangier, D. (2017). *Language Modeling with Gated Convolutional Networks*. International Conference on Machine Learning. [Read the paper](https://arxiv.org/abs/1612.08083). This paper introduces gated linear units and provides background for the gating mechanism.

The research paper used for this project is version 2, dated October 1, 2026.
